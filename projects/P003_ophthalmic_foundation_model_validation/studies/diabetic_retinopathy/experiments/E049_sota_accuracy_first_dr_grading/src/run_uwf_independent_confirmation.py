#!/usr/bin/env python3
"""Run the locked UWF-DR patient-level confirmation addendum for E049."""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from sota_accuracy_first_grading import (
    DRGrader,
    EXPERIMENT_ROOT,
    image_transform,
    require_cuda,
    scores_to_grade,
    sha256_file,
    write_json,
)


WORKSPACE = next(parent for parent in EXPERIMENT_ROOT.parents if (parent / "pyproject.toml").is_file())
CONFIRMATION_CONFIG_PATH = EXPERIMENT_ROOT / "configs/uwf_independent_confirmation_locked.yaml"
CONFIRMATION_CONFIG = yaml.safe_load(CONFIRMATION_CONFIG_PATH.read_text())
SOURCE_RUN = EXPERIMENT_ROOT / "artifacts/runs" / CONFIRMATION_CONFIG["model"]["checkpoint_run_id"]
ARCHIVE_PATH = WORKSPACE / CONFIRMATION_CONFIG["cohort"]["archive"]
CLASS_NAMES = {0: "Normal", 1: "NPDR", 2: "PDR"}
CLASS_DIRECTORIES = {0: "Normal512", 1: "NPDR512", 2: "PDR512"}
PROBABILITY_COLUMNS = [f"probability_{grade}" for grade in range(5)]


class ConfirmationError(RuntimeError):
    """Raised when the locked independent-confirmation contract is violated."""


def _read_provider_table(archive: zipfile.ZipFile, split: str) -> list[dict[str, str]]:
    matches = [name for name in archive.namelist() if name.endswith(f"/{split}.csv")]
    if len(matches) != 1:
        raise ConfirmationError(f"Expected one {split}.csv, found {len(matches)}")
    with archive.open(matches[0]) as raw:
        return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))


def build_uwf_manifest() -> pd.DataFrame:
    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        provider_rows: list[dict[str, Any]] = []
        for split in ("train", "val", "test"):
            for provider_row in _read_provider_table(archive, split):
                provider_rows.append({
                    "image_name": provider_row["Image Name"].strip(),
                    "provider_split": split,
                    "provider_label": int(provider_row["Label"]),
                })
        provider = pd.DataFrame(provider_rows)
        by_name = {
            image_name: group
            for image_name, group in provider.groupby("image_name", sort=False)
        }
        rows: list[dict[str, Any]] = []
        directory_to_label = {directory: label for label, directory in CLASS_DIRECTORIES.items()}
        for entry in archive.namelist():
            if not entry.lower().endswith(".png"):
                continue
            image_name = Path(entry).name
            directory = entry.split("/")[-2]
            if directory not in directory_to_label:
                raise ConfirmationError(f"Unexpected image directory: {directory}")
            label = directory_to_label[directory]
            parts = Path(image_name).stem.split("_")
            if len(parts) < 4:
                raise ConfirmationError(f"Cannot derive patient group from {image_name}")
            listed = by_name.get(image_name, provider.iloc[0:0])
            listed_labels = sorted(set(listed.provider_label.astype(int)))
            occurrences = int(len(listed))
            if occurrences == 0:
                package_status = "missing_from_provider_csv"
            elif len(listed_labels) > 1:
                package_status = "conflicting_provider_csv_labels"
            elif listed_labels[0] != label:
                package_status = "provider_csv_directory_mismatch"
            elif occurrences > 1:
                package_status = "duplicated_provider_csv_row"
            else:
                package_status = "clean"
            rows.append({
                "sample_id": f"uwf:{image_name}",
                "image_name": image_name,
                "image_entry": entry,
                "patient_group_id": f"uwf:{label}:{parts[0]}:{parts[1]}",
                "coarse_grade": label,
                "coarse_class": CLASS_NAMES[label],
                "provider_csv_occurrences": occurrences,
                "provider_csv_labels": ";".join(str(value) for value in listed_labels),
                "provider_csv_splits": ";".join(sorted(set(listed.provider_split.astype(str)))),
                "package_status": package_status,
            })
    frame = pd.DataFrame(rows)
    if frame.sample_id.duplicated().any():
        raise ConfirmationError("Duplicate UWF sample identifiers")
    return frame


def audit(run_dir: Path) -> dict[str, Any]:
    archive_hash = sha256_file(ARCHIVE_PATH)
    checkpoint_path = SOURCE_RUN / "selected_model_universal.pt"
    checkpoint_hash = sha256_file(checkpoint_path)
    frame = build_uwf_manifest()
    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        provider_rows = [
            row
            for split in ("train", "val", "test")
            for row in _read_provider_table(archive, split)
        ]
    archive_names = set(frame.image_name)
    provider_names = {row["Image Name"].strip() for row in provider_rows}
    patient_labels = frame.groupby("patient_group_id").coarse_grade.nunique()
    patient_counts = frame.drop_duplicates("patient_group_id").coarse_grade.value_counts().sort_index()
    image_counts = frame.coarse_grade.value_counts().sort_index()
    split_groups = {
        split: set(frame.loc[frame.provider_csv_splits.str.split(";").map(lambda values: split in values), "patient_group_id"])
        for split in ("train", "val", "test")
    }
    split_overlap = {
        "train_val": len(split_groups["train"] & split_groups["val"]),
        "train_test": len(split_groups["train"] & split_groups["test"]),
        "val_test": len(split_groups["val"] & split_groups["test"]),
    }
    checks = {
        "archive_sha256_matches_lock": archive_hash == CONFIRMATION_CONFIG["cohort"]["archive_sha256"],
        "checkpoint_sha256_matches_lock": checkpoint_hash == CONFIRMATION_CONFIG["model"]["checkpoint_sha256"],
        "expected_image_count": len(frame) == int(CONFIRMATION_CONFIG["cohort"]["expected_images"]),
        "expected_patient_group_count": frame.patient_group_id.nunique() == int(CONFIRMATION_CONFIG["cohort"]["expected_patient_groups"]),
        "one_label_per_patient_group": bool((patient_labels == 1).all()),
        "all_three_coarse_classes_present": set(frame.coarse_grade) == {0, 1, 2},
    }
    if not all(checks.values()):
        raise ConfirmationError(f"UWF confirmation audit failed: {checks}")
    run_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(run_dir / "uwf_confirmation_manifest.csv", index=False)
    source_lock = {
        "protocol_id": CONFIRMATION_CONFIG["protocol_id"],
        "locked_before_model_prediction": True,
        "model_track": "universal",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "archive_path": str(ARCHIVE_PATH),
        "archive_sha256": archive_hash,
        "target_refit": 0,
        "target_recalibration": 0,
        "target_model_selection": 0,
        "primary_endpoint": "patient_level_collapsed_three_class_qwk",
        "five_class_endpoint_status": "NOT_IDENTIFIABLE_FROM_PROVIDER_LABELS",
    }
    write_json(run_dir / "source_lock.json", source_lock)
    result = {
        "status": "PASS_FOR_LOCKED_COARSE_UWF_CONFIRMATION",
        "five_class_readiness": "HOLD_PROVIDER_LABELS_COLLAPSE_GRADES_1_TO_3",
        "checks": checks,
        "images": int(len(frame)),
        "patient_groups": int(frame.patient_group_id.nunique()),
        "image_class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in image_counts.items()},
        "patient_class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in patient_counts.items()},
        "provider_split_patient_overlap": split_overlap,
        "provider_package_status_counts": {
            str(k): int(v) for k, v in frame.package_status.value_counts().items()
        },
        "provider_csv_rows_in_tables": int(len(provider_rows)),
        "provider_csv_rows_matching_archive_names": int(frame.provider_csv_occurrences.sum()),
        "provider_csv_unique_archive_images": int((frame.provider_csv_occurrences > 0).sum()),
        "provider_csv_names_missing_from_archive": int(len(provider_names - archive_names)),
        "primary_label_source": "Provider class directory, as specified in the publication's Data Records section.",
        "provider_split_not_used_as_model_development_or_primary_analysis_split": True,
        "patient_group_provenance": "Derived from provider class namespace and first two filename tokens; counts reproduce the publication's class-specific patient totals.",
        "explicit_patient_table_available": False,
        "conventional_to_uwf_modality_shift": True,
    }
    write_json(run_dir / "uwf_input_audit.json", result)
    return result


class UWFZipDataset(Dataset):
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = image_transform(False)
        self._archive: zipfile.ZipFile | None = None

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        if self._archive is None:
            self._archive = zipfile.ZipFile(ARCHIVE_PATH)
        row = self.frame.iloc[index]
        with self._archive.open(row.image_entry) as raw, Image.open(raw) as image:
            tensor = self.transform(image)
        return tensor, int(row.coarse_grade), str(row.sample_id)


def collapse_probabilities(probability: np.ndarray) -> np.ndarray:
    probability = np.asarray(probability, dtype=float)
    if probability.ndim != 2 or probability.shape[1] != 5:
        raise ConfirmationError("Expected an n-by-5 probability matrix")
    return np.column_stack((probability[:, 0], probability[:, 1:4].sum(axis=1), probability[:, 4]))


def add_decodings(frame: pd.DataFrame, cutpoints: np.ndarray) -> pd.DataFrame:
    result = frame.copy()
    probability = result[PROBABILITY_COLUMNS].to_numpy(float)
    collapsed = collapse_probabilities(probability)
    for grade in range(3):
        result[f"coarse_probability_{grade}"] = collapsed[:, grade]
    result["primary_predicted_coarse_grade"] = collapsed.argmax(axis=1)
    five_grade = scores_to_grade(probability @ np.arange(5), cutpoints)
    result["secondary_locked_predicted_five_grade"] = five_grade
    result["secondary_locked_predicted_coarse_grade"] = np.where(
        five_grade == 0, 0, np.where(five_grade == 4, 2, 1)
    )
    return result


def aggregate_patients(image_predictions: pd.DataFrame, cutpoints: np.ndarray) -> pd.DataFrame:
    if (image_predictions.groupby("patient_group_id").coarse_grade.nunique() != 1).any():
        raise ConfirmationError("Patient group contains inconsistent coarse labels")
    aggregated = image_predictions.groupby("patient_group_id", as_index=False).agg(
        coarse_grade=("coarse_grade", "first"),
        image_count=("sample_id", "size"),
        **{column: (column, "mean") for column in PROBABILITY_COLUMNS},
    )
    return add_decodings(aggregated, cutpoints)


def metric_summary(frame: pd.DataFrame, prediction_column: str) -> dict[str, Any]:
    truth = frame.coarse_grade.to_numpy(int)
    predicted = frame[prediction_column].to_numpy(int)
    error = np.abs(truth - predicted)
    values: dict[str, Any] = {
        "n": int(len(frame)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(truth, predicted, labels=[0, 1, 2], weights="quadratic")),
        "exact_accuracy": float(np.mean(error == 0)),
        "severe_error_rate": float(np.mean(error == 2)),
        "coarse_grade_mae": float(np.mean(error)),
        "macro_f1": float(f1_score(truth, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
        "confusion_matrix_true_rows_predicted_columns": confusion_matrix(truth, predicted, labels=[0, 1, 2]).tolist(),
    }
    if "coarse_probability_0" in frame:
        values["any_dr_auroc"] = float(roc_auc_score(truth > 0, 1.0 - frame.coarse_probability_0))
        values["pdr_auroc"] = float(roc_auc_score(truth == 2, frame.coarse_probability_2))
    return values


def bootstrap_intervals(frame: pd.DataFrame, prediction_column: str) -> dict[str, list[float]]:
    repeats = int(CONFIRMATION_CONFIG["statistics"]["bootstrap_repeats"])
    rng = np.random.default_rng(int(CONFIRMATION_CONFIG["statistics"]["bootstrap_seed"]))
    collected: dict[str, list[float]] = {}
    for _ in range(repeats):
        sampled = frame.iloc[rng.integers(0, len(frame), size=len(frame))]
        metrics = metric_summary(sampled, prediction_column)
        for key, value in metrics.items():
            if isinstance(value, float) and np.isfinite(value):
                collected.setdefault(key, []).append(value)
    return {
        key: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
        for key, values in collected.items()
    }


@torch.inference_mode()
def evaluate(run_dir: Path) -> dict[str, Any]:
    audit_result = json.loads((run_dir / "uwf_input_audit.json").read_text())
    if audit_result["status"] != "PASS_FOR_LOCKED_COARSE_UWF_CONFIRMATION":
        raise ConfirmationError("UWF audit is not eligible")
    source_lock = json.loads((run_dir / "source_lock.json").read_text())
    checkpoint_path = Path(source_lock["checkpoint_path"])
    if sha256_file(checkpoint_path) != source_lock["checkpoint_sha256"]:
        raise ConfirmationError("Universal checkpoint changed after source lock")
    device = require_cuda()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = DRGrader()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    manifest = pd.read_csv(run_dir / "uwf_confirmation_manifest.csv")
    loader = DataLoader(
        UWFZipDataset(manifest), batch_size=24, shuffle=False, num_workers=4,
        pin_memory=True, persistent_workers=True,
    )
    rows: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats(device)
    for images, labels, sample_ids in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            probability = (model(images).softmax(1) + model(torch.flip(images, dims=[3])).softmax(1)) / 2
        for sample_id, label, values in zip(sample_ids, labels.numpy(), probability.float().cpu().numpy()):
            row: dict[str, Any] = {"sample_id": sample_id, "coarse_grade": int(label)}
            row.update({column: float(values[index]) for index, column in enumerate(PROBABILITY_COLUMNS)})
            rows.append(row)
    predictions = pd.DataFrame(rows).merge(
        manifest[["sample_id", "image_name", "patient_group_id", "package_status"]],
        on="sample_id", how="left", validate="one_to_one",
    )
    cutpoints = np.asarray(checkpoint["cutpoints"], dtype=float)
    image_predictions = add_decodings(predictions, cutpoints)
    patient_predictions = aggregate_patients(image_predictions, cutpoints)
    clean_groups = set(
        image_predictions.groupby("patient_group_id").package_status
        .apply(lambda values: bool(values.eq("clean").all()))
        .loc[lambda values: values].index
    )
    clean_patient_predictions = patient_predictions[
        patient_predictions.patient_group_id.isin(clean_groups)
    ].copy()
    image_predictions.to_csv(run_dir / "uwf_image_predictions.csv", index=False)
    patient_predictions.to_csv(run_dir / "uwf_patient_predictions.csv", index=False)
    primary_column = "primary_predicted_coarse_grade"
    secondary_column = "secondary_locked_predicted_coarse_grade"
    primary_metrics = metric_summary(patient_predictions, primary_column)
    qwk_gate = float(CONFIRMATION_CONFIG["coarse_transport_gate"]["patient_quadratic_weighted_kappa_minimum"])
    severe_gate = float(CONFIRMATION_CONFIG["coarse_transport_gate"]["patient_severe_error_rate_maximum"])
    gate_pass = (
        primary_metrics["quadratic_weighted_kappa"] >= qwk_gate
        and primary_metrics["severe_error_rate"] <= severe_gate
    )
    result = {
        "protocol_id": CONFIRMATION_CONFIG["protocol_id"],
        "status": "PASS_INDEPENDENT_COARSE_UWF_TRANSPORT" if gate_pass else "HOLD_INDEPENDENT_COARSE_UWF_TRANSPORT",
        "five_class_independent_confirmation": "NOT_PERFORMED_PROVIDER_LABELS_DO_NOT_RESOLVE_GRADES_1_TO_3",
        "primary_patient_metrics": primary_metrics,
        "primary_patient_bootstrap_95ci": bootstrap_intervals(patient_predictions, primary_column),
        "secondary_locked_cutpoint_patient_metrics": metric_summary(patient_predictions, secondary_column),
        "clean_package_patient_sensitivity_metrics": metric_summary(clean_patient_predictions, primary_column),
        "clean_package_patient_groups": int(len(clean_patient_predictions)),
        "image_level_secondary_metrics": metric_summary(image_predictions, primary_column),
        "gate": {
            "qwk_minimum": qwk_gate,
            "severe_error_rate_maximum": severe_gate,
            "pass": bool(gate_pass),
        },
        "images": int(len(image_predictions)),
        "patient_groups": int(len(patient_predictions)),
        "checkpoint_sha256": source_lock["checkpoint_sha256"],
        "target_refit": 0,
        "target_recalibration": 0,
        "target_model_selection": 0,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
    }
    write_json(run_dir / "uwf_evaluation_summary.json", result)
    return result


def finalize(run_dir: Path) -> dict[str, Any]:
    summary = json.loads((run_dir / "uwf_evaluation_summary.json").read_text())
    reproduction = (
        ".venv/bin/python -B projects/P003_ophthalmic_foundation_model_validation/studies/"
        "diabetic_retinopathy/experiments/E049_sota_accuracy_first_dr_grading/src/"
        "run_uwf_independent_confirmation.py audit --run-id sota_accuracy_first_independent_confirmation_v01\n"
        "CUDA_VISIBLE_DEVICES=<gpu> .venv/bin/python -B projects/P003_ophthalmic_foundation_model_validation/"
        "studies/diabetic_retinopathy/experiments/E049_sota_accuracy_first_dr_grading/src/"
        "run_uwf_independent_confirmation.py evaluate --run-id sota_accuracy_first_independent_confirmation_v01\n"
        ".venv/bin/python -B projects/P003_ophthalmic_foundation_model_validation/studies/"
        "diabetic_retinopathy/experiments/E049_sota_accuracy_first_dr_grading/src/"
        "run_uwf_independent_confirmation.py finalize --run-id sota_accuracy_first_independent_confirmation_v01\n"
    )
    (run_dir / "reproduction_commands.txt").write_text(reproduction)
    hashes = {
        path.name: sha256_file(path)
        for path in sorted(run_dir.iterdir())
        if path.is_file() and path.name != "artifact_hashes.json"
    }
    write_json(run_dir / "artifact_hashes.json", hashes)
    return {"status": summary["status"], "artifacts_hashed": len(hashes)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["audit", "evaluate", "finalize"])
    parser.add_argument("--run-id", default="sota_accuracy_first_independent_confirmation_v01")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = EXPERIMENT_ROOT / "artifacts/runs" / args.run_id
    result = {"audit": audit, "evaluate": evaluate, "finalize": finalize}[args.stage](run_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
