"""Accuracy-first five-class diabetic-retinopathy grading for E049."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageOps
from scipy.optimize import differential_evolution
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import efficientnet_v2_s


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = next(parent for parent in EXPERIMENT_ROOT.parents if (parent / "pyproject.toml").is_file())
CONFIG_PATH = EXPERIMENT_ROOT / "configs/sota_accuracy_first_dr_grading_locked.yaml"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())
PROTOCOL_PATH = (
    EXPERIMENT_ROOT.parents[1]
    / "docs/experiments/E049_sota_accuracy_first_dr_grading/40_sota_accuracy_first_dr_grading_protocol_v01_ko.md"
)
E047_MANIFEST = (
    EXPERIMENT_ROOT.parent
    / "E047_foundation_five_class_dr_grading/artifacts/runs/foundation_five_class_grading_v01/grading_sample_manifest.csv"
)
IDRID_ROOT = WORKSPACE / "resources/datasets/public_dr/IDRiD/B. Disease Grading/B. Disease Grading"
DDR_ROOT = WORKSPACE / "resources/datasets/public_dr/ddr/extracted/DDR-dataset/DR_grading"
DEEPDRID_ROOT = (
    WORKSPACE
    / "resources/datasets/public_dr/deepdrid/extracted/deepdrdoc-DeepDRiD-56d8af7/regular_fundus_images"
)
INITIALIZATION = Path(CONFIG["model"]["initialization"])
LABELS = np.arange(5, dtype=int)


class E049Error(RuntimeError):
    """Raised when an E049 data or execution contract is violated."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def _manifest_row(
    *, sample_id: str, cohort_id: str, dataset: str, release_split: str,
    split_role: str, group_id: str, eye_group_id: str, image_id: str,
    grade: int, image_path: Path, exclusion_reason: str = "",
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "cohort_id": cohort_id,
        "dataset": dataset,
        "release_split": release_split,
        "split_role": split_role,
        "group_id": group_id,
        "eye_group_id": eye_group_id,
        "image_id": image_id,
        "grade": grade,
        "image_path": str(image_path.resolve()),
        "exclusion_reason": exclusion_reason,
        "protocol_id": CONFIG["protocol_id"],
    }


def _idrid_rows(split: str) -> list[dict[str, Any]]:
    label_name = (
        "a. IDRiD_Disease Grading_Training Labels.csv"
        if split == "train"
        else "b. IDRiD_Disease Grading_Testing Labels.csv"
    )
    image_name = "a. Training Set" if split == "train" else "b. Testing Set"
    labels = pd.read_csv(IDRID_ROOT / "2. Groundtruths" / label_name).iloc[:, :2]
    labels.columns = ["image_id", "grade"]
    rows = []
    for row in labels.itertuples(index=False):
        image_id = str(row.image_id).strip()
        rows.append(_manifest_row(
            sample_id=f"idrid:{split}:{image_id}", cohort_id=f"idrid_{split}",
            dataset="IDRiD", release_split=split,
            split_role="development" if split == "train" else "locked_evaluation",
            group_id=f"idrid:{image_id}", eye_group_id=f"idrid:{image_id}", image_id=image_id,
            grade=int(row.grade), image_path=IDRID_ROOT / "1. Original Images" / image_name / f"{image_id}.jpg",
        ))
    return rows


def _ddr_rows(split: str) -> list[dict[str, Any]]:
    rows = []
    for line in (DDR_ROOT / f"{split}.txt").read_text().splitlines():
        image_name, grade_text = line.split()[:2]
        grade = int(grade_text)
        image_id = Path(image_name).stem
        rows.append(_manifest_row(
            sample_id=f"ddr:{split}:{image_id}", cohort_id=f"ddr_{split}", dataset="DDR",
            release_split=split,
            split_role="development" if split in {"train", "valid"} else "locked_evaluation",
            group_id=f"ddr_image:{image_id}", eye_group_id=f"ddr_image:{image_id}", image_id=image_id,
            grade=grade, image_path=DDR_ROOT / split / image_name,
            exclusion_reason="provider_ungradable_label_5" if grade == 5 else "",
        ))
    return rows


def _deepdrid_development_rows(split: str) -> list[dict[str, Any]]:
    directory = "regular-fundus-training" if split == "train" else "regular-fundus-validation"
    table = pd.read_csv(DEEPDRID_ROOT / directory / f"{directory}.csv")
    side_is_left = table.image_id.astype(str).str.contains("_l", case=False)
    matched_grade = table["left_eye_DR_Level"].where(side_is_left, table["right_eye_DR_Level"])
    anomalous_patients = set(table.loc[matched_grade.isna(), "patient_id"].astype(str))
    rows = []
    for row in table.itertuples(index=False):
        image_id = str(row.image_id)
        side = "left" if "_l" in image_id.lower() else "right"
        patient = str(row.patient_id)
        grade_value = row.left_eye_DR_Level if side == "left" else row.right_eye_DR_Level
        exclusion_reason = "provider_eye_label_side_mismatch_patient" if patient in anomalous_patients else ""
        grade = -1 if exclusion_reason else int(grade_value)
        rows.append(_manifest_row(
            sample_id=f"deepdrid:{split}:{image_id}", cohort_id=f"deepdrid_{split}",
            dataset="DeepDRiD", release_split=split, split_role="development",
            group_id=f"deepdrid_patient:{patient}", eye_group_id=f"deepdrid_eye:{patient}:{side}",
            image_id=image_id, grade=grade,
            image_path=DEEPDRID_ROOT / directory / "Images" / patient / f"{image_id}.jpg",
            exclusion_reason=exclusion_reason,
        ))
    return rows


def _deepdrid_evaluation_rows() -> list[dict[str, Any]]:
    source = pd.read_csv(E047_MANIFEST)
    source = source[
        source.cohort_id.eq("deepdrid_target_evaluation")
        & source.exclusion_reason.fillna("").eq("")
    ]
    rows = []
    for row in source.itertuples(index=False):
        image_id = str(row.image_id_raw)
        patient = str(row.subject_id)
        side = "left" if "_l" in image_id.lower() else "right"
        rows.append(_manifest_row(
            sample_id=f"deepdrid:evaluation:{image_id}", cohort_id="deepdrid_evaluation",
            dataset="DeepDRiD", release_split="challenge_evaluation", split_role="locked_evaluation",
            group_id=f"deepdrid_patient:{patient}", eye_group_id=f"deepdrid_eye:{patient}:{side}",
            image_id=image_id, grade=int(row.grade), image_path=Path(row.image_path),
        ))
    return rows


def build_manifest() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rows.extend(_idrid_rows("train"))
    rows.extend(_idrid_rows("test"))
    for split in ("train", "valid", "test"):
        rows.extend(_ddr_rows(split))
    rows.extend(_deepdrid_development_rows("train"))
    rows.extend(_deepdrid_development_rows("validation"))
    rows.extend(_deepdrid_evaluation_rows())
    return pd.DataFrame(rows)


def audit_inputs(run_dir: Path) -> dict[str, Any]:
    if sha256_file(INITIALIZATION) != CONFIG["model"]["initialization_sha256"]:
        raise E049Error("Initialization checkpoint hash changed")
    frame = build_manifest()
    usable = frame.exclusion_reason.eq("")
    missing = frame.loc[usable & ~frame.image_path.map(lambda value: Path(value).is_file())]
    counts = frame[usable].groupby("cohort_id").size().to_dict()
    expected = {
        "idrid_train": 413, "idrid_test": 103,
        "ddr_train": 6260, "ddr_valid": 2503, "ddr_test": 3759,
        "deepdrid_train": 1184, "deepdrid_validation": 400, "deepdrid_evaluation": 400,
    }
    ddr_ungradable = frame[
        frame.dataset.eq("DDR") & frame.exclusion_reason.eq("provider_ungradable_label_5")
    ].groupby("cohort_id").size().to_dict()
    deep = frame[usable & frame.dataset.eq("DeepDRiD")]
    deep_group_overlap = {
        "train_validation": len(set(deep[deep.cohort_id.eq("deepdrid_train")].group_id) & set(deep[deep.cohort_id.eq("deepdrid_validation")].group_id)),
        "development_evaluation": len(set(deep[deep.cohort_id.isin(["deepdrid_train", "deepdrid_validation"])].group_id) & set(deep[deep.cohort_id.eq("deepdrid_evaluation")].group_id)),
    }
    initialization_root = Path("resources/datasets/kaggle_dr/aptos1519/train")
    initialization_names = {path.name for path in initialization_root.glob("*/*") if path.is_file()}
    locked_names = set(frame[usable & frame.split_role.eq("locked_evaluation")].image_path.map(lambda value: Path(value).name))
    filename_overlap = sorted(initialization_names & locked_names)
    status = "PASS"
    if counts != expected or len(missing) or frame.sample_id.duplicated().any() or any(deep_group_overlap.values()):
        status = "FAIL"
    audit = {
        "protocol_id": CONFIG["protocol_id"], "status": status,
        "usable_counts": {str(k): int(v) for k, v in counts.items()},
        "expected_usable_counts": expected,
        "ddr_ungradable_excluded_counts": {str(k): int(v) for k, v in ddr_ungradable.items()},
        "deepdrid_anomalous_patient_rows_excluded": int((frame.exclusion_reason == "provider_eye_label_side_mismatch_patient").sum()),
        "grade_counts": {
            str(cohort): {str(k): int(v) for k, v in Counter(group.grade.astype(int)).items()}
            for cohort, group in frame[usable].groupby("cohort_id")
        },
        "missing_usable_images": int(len(missing)),
        "duplicate_sample_ids": int(frame.sample_id.duplicated().sum()),
        "deepdrid_patient_group_overlap": deep_group_overlap,
        "initialization_training_files": int(len(initialization_names)),
        "initialization_to_locked_evaluation_filename_overlap": filename_overlap,
        "filename_overlap_is_not_pixel_hash_audit": True,
        "historically_opened_evaluations": ["idrid_test", "ddr_test", "deepdrid_evaluation"],
        "config_sha256": sha256_file(CONFIG_PATH),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "initialization_sha256": sha256_file(INITIALIZATION),
        "e047_manifest_sha256": sha256_file(E047_MANIFEST),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(run_dir / "grading_manifest.csv", index=False)
    write_json(run_dir / "input_audit.json", audit)
    if status != "PASS":
        raise E049Error(f"E049 input audit failed: {audit}")
    return audit


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        pooled = value.clamp(min=self.eps).pow(self.p).mean(dim=(-2, -1))
        return pooled.pow(1.0 / self.p)


class DRGrader(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = efficientnet_v2_s(weights=None, num_classes=5)
        self.features = base.features
        self.avg_pool = GeM()
        self.classifier = base.classifier
        self.classifier[0].inplace = False

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.avg_pool(self.features(image)))


def load_initial_model(path: Path = INITIALIZATION) -> DRGrader:
    safe_types = [
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        (np.dtype, "numpy.dtype"),
        np.dtypes.Float64DType,
    ]
    with torch.serialization.safe_globals(safe_types):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DRGrader()
    state = checkpoint["model_weights"] if "model_weights" in checkpoint else checkpoint["state_dict"]
    model.load_state_dict(state, strict=True)
    return model


def crop_retinal_field(image: Image.Image) -> Image.Image:
    rgb = image.convert("RGB")
    array = np.asarray(rgb)
    mask = array.max(axis=2) > 10
    if not mask.any():
        return rgb
    ys, xs = np.where(mask)
    crop = rgb.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    side = max(crop.size)
    left = (side - crop.width) // 2
    top = (side - crop.height) // 2
    return ImageOps.expand(crop, (left, top, side - crop.width - left, side - crop.height - top), fill=0)


NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def image_transform(training: bool) -> transforms.Compose:
    size = int(CONFIG["development"]["input_size"])
    if training:
        return transforms.Compose([
            transforms.Lambda(crop_retinal_field),
            transforms.RandomResizedCrop(size, scale=(0.84, 1.0), ratio=(0.96, 1.04)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(0.12, 0.12, 0.08, 0.02),
            transforms.ToTensor(), NORMALIZE,
        ])
    return transforms.Compose([
        transforms.Lambda(crop_retinal_field), transforms.Resize((size, size)),
        transforms.ToTensor(), NORMALIZE,
    ])


class GradeDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, training: bool) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = image_transform(training)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            tensor = self.transform(image)
        return tensor, int(row.grade), str(row.sample_id)


def balanced_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby(["dataset", "grade"]).size()
    datasets = frame.dataset.nunique()
    weights = np.asarray([
        1.0 / (datasets * counts.loc[(row.dataset, row.grade)])
        for row in frame.itertuples(index=False)
    ])
    return weights / weights.mean()


def make_loader(frame: pd.DataFrame, training: bool, batch_size: int, seed: int) -> DataLoader:
    sampler = None
    if training:
        weights = torch.as_tensor(balanced_weights(frame), dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(frame), replacement=True, generator=torch.Generator().manual_seed(seed))
    return DataLoader(
        GradeDataset(frame, training), batch_size=batch_size, sampler=sampler,
        shuffle=False, num_workers=int(CONFIG["development"]["num_workers"]),
        pin_memory=True, persistent_workers=int(CONFIG["development"]["num_workers"]) > 0,
    )


def hybrid_loss(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    probability = logits.softmax(dim=1)
    ce = nn.functional.cross_entropy(logits, labels)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        probability_fp32 = probability.float()
        cumulative_prediction = torch.stack([probability_fp32[:, boundary:].sum(1) for boundary in range(1, 5)], dim=1)
        boundaries = torch.arange(1, 5, device=labels.device)
        cumulative_truth = (labels[:, None] >= boundaries[None, :]).float()
        ordinal = nn.functional.binary_cross_entropy(cumulative_prediction.clamp(1e-6, 1 - 1e-6), cumulative_truth)
    expected = probability @ torch.arange(5, device=logits.device, dtype=probability.dtype)
    regression = nn.functional.smooth_l1_loss(expected, labels.float(), beta=0.5)
    weights = CONFIG["development"]["loss_weights"]
    total = float(weights["cross_entropy"]) * ce + float(weights["cumulative_ordinal"]) * ordinal + float(weights["smooth_l1_expected_grade"]) * regression
    return total, {"ce": float(ce.detach()), "ordinal": float(ordinal.detach()), "regression": float(regression.detach())}


@torch.inference_mode()
def infer(model: nn.Module, frame: pd.DataFrame, device: torch.device, batch_size: int) -> pd.DataFrame:
    model.eval()
    rows = []
    for images, labels, sample_ids in make_loader(frame, False, batch_size, int(CONFIG["seed"])):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images)
            flipped = model(torch.flip(images, dims=[3]))
            probability = (logits.softmax(1) + flipped.softmax(1)) / 2
        for sample_id, grade, values in zip(sample_ids, labels.numpy(), probability.float().cpu().numpy()):
            row = {"sample_id": sample_id, "grade": int(grade)}
            row.update({f"probability_{label}": float(values[label]) for label in LABELS})
            rows.append(row)
    result = pd.DataFrame(rows)
    return result.merge(frame[["sample_id", "cohort_id", "dataset", "group_id", "eye_group_id", "image_id"]], on="sample_id", how="left", validate="one_to_one")


def scores_to_grade(scores: np.ndarray, cutpoints: np.ndarray) -> np.ndarray:
    cutpoints = np.asarray(cutpoints, dtype=float)
    if len(cutpoints) != 4 or np.any(np.diff(cutpoints) <= 0):
        raise E049Error("Cutpoints must be four strictly increasing values")
    return np.searchsorted(cutpoints, np.asarray(scores, dtype=float), side="right")


def fit_qwk_cutpoints(truth: np.ndarray, scores: np.ndarray, seed: int) -> np.ndarray:
    truth = np.asarray(truth, dtype=int)
    scores = np.asarray(scores, dtype=float)

    def objective(raw: np.ndarray) -> float:
        cutpoints = np.sort(raw)
        if np.min(np.diff(cutpoints)) < 0.05:
            return 2.0
        prediction = np.searchsorted(cutpoints, scores, side="right")
        return -float(cohen_kappa_score(truth, prediction, labels=LABELS, weights="quadratic"))

    result = differential_evolution(objective, [(0.05, 3.95)] * 4, seed=seed, popsize=10, maxiter=60, polish=True, workers=1)
    cutpoints = np.sort(result.x)
    if np.min(np.diff(cutpoints)) < 0.05:
        raise E049Error("Cutpoint optimization produced a degenerate solution")
    return cutpoints


def metric_summary(predictions: pd.DataFrame, cutpoints: np.ndarray | None = None) -> dict[str, Any]:
    truth = predictions.grade.to_numpy(int)
    probability = predictions[[f"probability_{label}" for label in LABELS]].to_numpy(float)
    expected = probability @ LABELS
    predicted = probability.argmax(1) if cutpoints is None else scores_to_grade(expected, cutpoints)
    error = np.abs(truth - predicted)
    return {
        "n": int(len(truth)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(truth, predicted, labels=LABELS, weights="quadratic")),
        "exact_grade_accuracy": float(np.mean(error == 0)),
        "within_one_grade_accuracy": float(np.mean(error <= 1)),
        "severe_error_rate": float(np.mean(error >= 2)),
        "grade_mae": float(np.mean(error)),
        "macro_f1": float(f1_score(truth, predicted, labels=LABELS, average="macro", zero_division=0)),
        "confusion_matrix_true_rows_predicted_columns": confusion_matrix(truth, predicted, labels=LABELS).tolist(),
    }


def development_split(frame: pd.DataFrame, track: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = frame[frame.exclusion_reason.eq("")].copy()
    idrid = usable[usable.cohort_id.eq("idrid_train")].copy()
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=int(CONFIG["seed"]))
    train_index, validation_index = next(splitter.split(idrid, idrid.grade))
    idrid_train = idrid.iloc[train_index]
    idrid_validation = idrid.iloc[validation_index]
    if track == "ddr":
        return usable[usable.cohort_id.eq("ddr_train")], usable[usable.cohort_id.eq("ddr_valid")]
    if track == "deepdrid":
        return usable[usable.cohort_id.eq("deepdrid_train")], usable[usable.cohort_id.eq("deepdrid_validation")]
    if track == "idrid":
        return idrid_train, idrid_validation
    if track == "universal":
        training = pd.concat([
            usable[usable.cohort_id.eq("ddr_train")],
            usable[usable.cohort_id.eq("deepdrid_train")], idrid_train,
        ], ignore_index=True)
        validation = pd.concat([
            usable[usable.cohort_id.eq("ddr_valid")],
            usable[usable.cohort_id.eq("deepdrid_validation")], idrid_validation,
        ], ignore_index=True)
        return training, validation
    raise E049Error(f"Unknown track: {track}")


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise E049Error("E049 requires CUDA; CPU fallback is forbidden")
    return torch.device("cuda")


def train_track(run_dir: Path, track: str, *, max_epochs: int | None = None, limit: int | None = None) -> dict[str, Any]:
    audit = json.loads((run_dir / "input_audit.json").read_text())
    if audit["status"] != "PASS":
        raise E049Error("Input audit is not PASS")
    frame = pd.read_csv(run_dir / "grading_manifest.csv", keep_default_na=False)
    training, validation = development_split(frame, track)
    if limit is not None:
        training = training.groupby(["dataset", "grade"], group_keys=False).head(max(1, limit // 15)).reset_index(drop=True)
        validation = validation.groupby(["dataset", "grade"], group_keys=False).head(max(1, limit // 15)).reset_index(drop=True)
    assignments = pd.concat([training.assign(development_role="train"), validation.assign(development_role="validation")])
    assignments.to_csv(run_dir / f"development_assignments_{track}.csv", index=False)
    device = require_cuda()
    seed_everything(int(CONFIG["seed"]))
    model = load_initial_model().to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": float(CONFIG["development"]["backbone_lr"])},
        {"params": list(model.avg_pool.parameters()) + list(model.classifier.parameters()), "lr": float(CONFIG["development"]["classifier_lr"])},
    ], weight_decay=float(CONFIG["development"]["weight_decay"]))
    epochs = int(max_epochs or CONFIG["development"]["max_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    batch_size = int(CONFIG["development"]["batch_size"])
    accumulation = int(CONFIG["development"]["accumulation_steps"])
    best_key = (-np.inf, -np.inf, -np.inf)
    best_state = None
    best_epoch = 0
    history = []
    patience = int(CONFIG["development"]["early_stopping_patience"])
    remaining = patience
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        seen = 0
        train_loader = make_loader(training, True, batch_size, int(CONFIG["seed"]) + epoch)
        for step, (images, labels, _) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, _ = hybrid_loss(model(images), labels)
                scaled = loss / accumulation
            scaled.backward()
            if step % accumulation == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach()) * len(labels)
            seen += len(labels)
        scheduler.step()
        predictions = infer(model, validation, device, batch_size)
        cohort_metrics = {cohort: metric_summary(group) for cohort, group in predictions.groupby("cohort_id")}
        qwk_values = [values["quadratic_weighted_kappa"] for values in cohort_metrics.values()]
        exact = float(np.mean(predictions.grade.to_numpy(int) == predictions[[f"probability_{label}" for label in LABELS]].to_numpy().argmax(1)))
        key = (float(np.mean(qwk_values)), float(np.min(qwk_values)), exact)
        history.append({
            "epoch": epoch, "train_loss": total_loss / max(seen, 1),
            "macro_mean_development_qwk": key[0], "minimum_development_qwk": key[1],
            "exact_grade_accuracy": exact, "cohort_metrics": cohort_metrics,
        })
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            remaining = patience
        else:
            remaining -= 1
        if remaining <= 0:
            break
    if best_state is None:
        raise E049Error("No valid training epoch")
    model.load_state_dict(best_state)
    selected_predictions = infer(model, validation, device, batch_size)
    probability = selected_predictions[[f"probability_{label}" for label in LABELS]].to_numpy(float)
    cutpoints = fit_qwk_cutpoints(selected_predictions.grade.to_numpy(int), probability @ LABELS, int(CONFIG["seed"]))
    raw_metrics = metric_summary(selected_predictions)
    optimized_metrics = metric_summary(selected_predictions, cutpoints)
    checkpoint_path = run_dir / f"selected_model_{track}.pt"
    torch.save({
        "state_dict": best_state, "track": track, "best_epoch": best_epoch,
        "cutpoints": cutpoints.tolist(), "protocol_id": CONFIG["protocol_id"],
        "config_sha256": sha256_file(CONFIG_PATH), "input_audit_sha256": sha256_file(run_dir / "input_audit.json"),
    }, checkpoint_path)
    selected_predictions.to_csv(run_dir / f"development_predictions_{track}.csv", index=False)
    write_json(run_dir / f"development_history_{track}.json", history)
    summary = {
        "track": track, "best_epoch": best_epoch, "training_rows": int(len(training)),
        "validation_rows": int(len(validation)), "selection_key": list(best_key),
        "raw_metrics": raw_metrics, "qwk_optimized_metrics": optimized_metrics,
        "cutpoints": cutpoints.tolist(), "checkpoint_sha256": sha256_file(checkpoint_path),
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "historically_opened_target_used_for_selection": False,
        "smoke_limit": limit,
    }
    write_json(run_dir / f"development_summary_{track}.json", summary)
    lock = {
        "status": "DEVELOPMENT_LOCKED_BEFORE_HISTORICAL_EVALUATION",
        "track": track, "checkpoint_sha256": summary["checkpoint_sha256"],
        "cutpoints": summary["cutpoints"], "best_epoch": best_epoch,
        "target_refit": "FORBIDDEN", "target_recalibration": "FORBIDDEN",
    }
    write_json(run_dir / f"development_lock_{track}.json", lock)
    return summary


def _load_selected_model(run_dir: Path, track: str, device: torch.device) -> tuple[DRGrader, dict[str, Any]]:
    path = run_dir / f"selected_model_{track}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    lock = json.loads((run_dir / f"development_lock_{track}.json").read_text())
    if lock["checkpoint_sha256"] != sha256_file(path):
        raise E049Error("Selected checkpoint changed after development lock")
    model = DRGrader()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device), checkpoint


def dual_view_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    probability_columns = [f"probability_{label}" for label in LABELS]
    rows = []
    for eye_group, group in predictions.groupby("eye_group_id"):
        if group.grade.nunique() != 1:
            raise E049Error(f"DeepDRiD eye has inconsistent grades: {eye_group}")
        row = {"sample_id": eye_group, "eye_group_id": eye_group, "grade": int(group.grade.iloc[0]), "views": int(len(group))}
        for column in probability_columns:
            row[column] = float(group[column].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_track(run_dir: Path, track: str) -> dict[str, Any]:
    device = require_cuda()
    frame = pd.read_csv(run_dir / "grading_manifest.csv", keep_default_na=False)
    usable = frame[frame.exclusion_reason.eq("")]
    cohorts = {
        "ddr": ["ddr_test"], "idrid": ["idrid_test"],
        "deepdrid": ["deepdrid_evaluation"],
        "universal": ["ddr_test", "idrid_test", "deepdrid_evaluation"],
    }[track]
    model, checkpoint = _load_selected_model(run_dir, track, device)
    cutpoints = np.asarray(checkpoint["cutpoints"], dtype=float)
    result: dict[str, Any] = {"track": track, "cohorts": {}, "target_refit": 0, "target_recalibration": 0}
    all_predictions = []
    for cohort_id in cohorts:
        cohort = usable[usable.cohort_id.eq(cohort_id)].copy()
        predictions = infer(model, cohort, device, int(CONFIG["development"]["batch_size"]))
        predictions["threshold_predicted_grade"] = scores_to_grade(
            predictions[[f"probability_{label}" for label in LABELS]].to_numpy(float) @ LABELS, cutpoints
        )
        predictions["track"] = track
        all_predictions.append(predictions)
        values = {"raw_argmax": metric_summary(predictions), "locked_cutpoints": metric_summary(predictions, cutpoints)}
        if cohort_id == "deepdrid_evaluation":
            dual = dual_view_predictions(predictions)
            values["dual_view_locked_cutpoints"] = metric_summary(dual, cutpoints)
            dual.to_csv(run_dir / f"evaluation_predictions_{track}_{cohort_id}_dual_view.csv", index=False)
        result["cohorts"][cohort_id] = values
    pd.concat(all_predictions, ignore_index=True).to_csv(run_dir / f"evaluation_predictions_{track}.csv", index=False)
    write_json(run_dir / f"evaluation_summary_{track}.json", result)
    return result
