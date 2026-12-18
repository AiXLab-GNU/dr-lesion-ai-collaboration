"""Manifest-driven NV/IRMA segmentation for E068.

The module is independent of the E049 grading model. It refuses training unless
patient/group-disjoint train, validation, and test splits all contain positives
for both target lesions.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import label
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


REQUIRED_COLUMNS = {
    "sample_id",
    "patient_group_id",
    "split",
    "image_path",
    "nv_mask_path",
    "irma_mask_path",
}
SPLITS = ("train", "validation", "test")
TARGETS = ("nv", "irma")


class SegmentationContractError(RuntimeError):
    """Raised when the E068 segmenter contract is not satisfied."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_file(root: Path, relative_path: str) -> Path:
    root = root.resolve()
    path = (root / relative_path).resolve()
    if path != root and root not in path.parents:
        raise SegmentationContractError("manifest path escapes data root")
    if not path.is_file():
        raise SegmentationContractError(f"manifest file is missing: {relative_path}")
    return path


def _positive(path: Path) -> bool:
    return bool(np.asarray(Image.open(path).convert("L"), dtype=np.uint8).any())


def audit_segmentation_manifest(
    manifest_path: Path,
    data_root: Path,
    targets: tuple[str, ...] = TARGETS,
) -> dict[str, Any]:
    if not targets or len(targets) != len(set(targets)):
        raise SegmentationContractError("segmentation targets must be unique and non-empty")
    required_columns = {
        "sample_id",
        "patient_group_id",
        "split",
        "image_path",
        *(f"{target}_mask_path" for target in targets),
    }
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            missing = sorted(required_columns - set(reader.fieldnames or []))
            raise SegmentationContractError(f"manifest columns are missing: {missing}")
        rows = list(reader)
    if not rows:
        raise SegmentationContractError("segmentation manifest is empty")
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise SegmentationContractError("sample_id values must be unique")

    groups_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
    positives = {split: {target: 0 for target in targets} for split in SPLITS}
    split_counts = {split: 0 for split in SPLITS}
    audited: list[dict[str, Any]] = []
    for row in rows:
        split = row["split"].strip().lower()
        if split not in SPLITS:
            raise SegmentationContractError(f"invalid split: {split}")
        group = row["patient_group_id"].strip()
        if not group:
            raise SegmentationContractError("patient_group_id must not be empty")
        image_path = _safe_file(data_root, row["image_path"])
        mask_paths = {
            target: _safe_file(data_root, row[f"{target}_mask_path"])
            for target in targets
        }
        with Image.open(image_path) as image:
            image_size = image.size
        target_positive: dict[str, bool] = {}
        for target, mask_path in mask_paths.items():
            with Image.open(mask_path) as mask:
                if mask.size != image_size:
                    raise SegmentationContractError(
                        f"image-mask geometry mismatch: {row['sample_id']}/{target}"
                    )
            target_positive[target] = _positive(mask_path)
            positives[split][target] += int(target_positive[target])
        groups_by_split[split].add(group)
        split_counts[split] += 1
        audited.append({**row, "split": split, **target_positive})

    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            overlap = groups_by_split[left] & groups_by_split[right]
            if overlap:
                raise SegmentationContractError(
                    f"patient/group leakage between {left} and {right}: {len(overlap)}"
                )
    for split in SPLITS:
        if split_counts[split] == 0:
            raise SegmentationContractError(f"split is empty: {split}")
        for target in targets:
            if positives[split][target] == 0:
                raise SegmentationContractError(f"{split} has no positive {target} cases")
    return {
        "status": "SEGMENTATION_MANIFEST_READY",
        "samples": len(rows),
        "split_counts": split_counts,
        "positive_images": positives,
        "patient_group_counts": {
            split: len(groups_by_split[split]) for split in SPLITS
        },
        "grading_model_inputs_used": False,
        "targets": list(targets),
        "rows": audited,
    }


class FundusSegmentationDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        data_root: Path,
        image_size: int,
        targets: tuple[str, ...] = TARGETS,
        augment: bool = False,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.image_size = image_size
        self.targets = targets
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        image = Image.open(_safe_file(self.data_root, row["image_path"])).convert("RGB")
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        masks: list[Image.Image] = []
        for target in self.targets:
            mask = Image.open(_safe_file(self.data_root, row[f"{target}_mask_path"])).convert("L")
            mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            masks.append(mask)
        if self.augment:
            transform = random.choice(
                (
                    None,
                    Image.Transpose.FLIP_LEFT_RIGHT,
                    Image.Transpose.FLIP_TOP_BOTTOM,
                    Image.Transpose.ROTATE_90,
                    Image.Transpose.ROTATE_180,
                    Image.Transpose.ROTATE_270,
                )
            )
            if transform is not None:
                image = image.transpose(transform)
                masks = [mask.transpose(transform) for mask in masks]
        image_array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        mask_array = np.stack(
            [np.asarray(mask, dtype=np.uint8) > 0 for mask in masks]
        ).astype(np.float32)
        return torch.from_numpy(image_array.copy()), torch.from_numpy(mask_array)


class _DoubleConv(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class IndependentNvIrmaUNet(nn.Module):
    def __init__(
        self,
        base_channels: int = 24,
        targets: tuple[str, ...] = TARGETS,
    ) -> None:
        super().__init__()
        self.encoder1 = _DoubleConv(3, base_channels)
        self.encoder2 = _DoubleConv(base_channels, base_channels * 2)
        self.bridge = _DoubleConv(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.decoder2 = _DoubleConv(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.decoder1 = _DoubleConv(base_channels * 2, base_channels)
        self.output = nn.Conv2d(base_channels, len(targets), 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        encoder1 = self.encoder1(inputs)
        encoder2 = self.encoder2(self.pool(encoder1))
        bridge = self.bridge(self.pool(encoder2))
        decoder2 = self.decoder2(torch.cat([self.up2(bridge), encoder2], dim=1))
        decoder1 = self.decoder1(torch.cat([self.up1(decoder2), encoder1], dim=1))
        return self.output(decoder1)


def tversky_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.7,
    beta: float = 0.3,
    gamma: float = 0.75,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    axes = (0, 2, 3)
    true_positive = (probability * target).sum(dim=axes)
    false_positive = (probability * (1 - target)).sum(dim=axes)
    false_negative = ((1 - probability) * target).sum(dim=axes)
    tversky = (true_positive + epsilon) / (
        true_positive + alpha * false_negative + beta * false_positive + epsilon
    )
    return torch.pow(1 - tversky, gamma).mean()


def hybrid_bce_tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    bce_weight: float = 0.5,
    tversky_weight: float = 0.5,
) -> torch.Tensor:
    if bce_weight < 0 or tversky_weight < 0 or bce_weight + tversky_weight <= 0:
        raise SegmentationContractError("hybrid loss weights must be non-negative")
    scale = bce_weight + tversky_weight
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    tversky = tversky_focal_loss(logits, target)
    return (bce_weight * bce + tversky_weight * tversky) / scale


def binary_segmentation_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    minimum_component_pixels: int = 4,
) -> dict[str, float | int | None]:
    predicted = np.asarray(prediction, dtype=bool)
    expected = np.asarray(target, dtype=bool)
    if predicted.shape != expected.shape or predicted.ndim != 2:
        raise SegmentationContractError("prediction and target must be same-shape 2D arrays")
    intersection = int((predicted & expected).sum())
    predicted_pixels = int(predicted.sum())
    expected_pixels = int(expected.sum())
    dice = (2 * intersection) / max(predicted_pixels + expected_pixels, 1)
    union = int((predicted | expected).sum())
    iou = intersection / max(union, 1)
    predicted_components, predicted_count = label(predicted)
    target_components, target_count = label(expected)
    matched_targets = 0
    for component_id in range(1, target_count + 1):
        component = target_components == component_id
        if component.sum() >= minimum_component_pixels and np.any(component & predicted):
            matched_targets += 1
    eligible_targets = sum(
        int((target_components == component_id).sum()) >= minimum_component_pixels
        for component_id in range(1, target_count + 1)
    )
    false_positive_components = 0
    for component_id in range(1, predicted_count + 1):
        component = predicted_components == component_id
        if component.sum() >= minimum_component_pixels and not np.any(component & expected):
            false_positive_components += 1
    lesion_recall = matched_targets / eligible_targets if eligible_targets else None
    return {
        "dice": dice,
        "iou": iou,
        "target_components": eligible_targets,
        "matched_target_components": matched_targets,
        "lesion_recall": lesion_recall,
        "false_positive_components": false_positive_components,
    }


def train_segmenter(
    audit: dict[str, Any],
    data_root: Path,
    output_path: Path,
    *,
    epochs: int = 40,
    batch_size: int = 4,
    image_size: int = 512,
    learning_rate: float = 1e-3,
    seed: int = 1701,
    device: str | None = None,
    targets: tuple[str, ...] = TARGETS,
    loss_name: str = "tversky_focal",
    bce_weight: float = 0.5,
    tversky_weight: float = 0.5,
    augment: bool = False,
    protocol_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if audit.get("status") != "SEGMENTATION_MANIFEST_READY":
        raise SegmentationContractError("training requires a passing manifest audit")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if tuple(audit.get("targets", TARGETS)) != targets:
        raise SegmentationContractError("training targets do not match the manifest audit")
    rows = audit["rows"]
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    train_loader = DataLoader(
        FundusSegmentationDataset(train_rows, data_root, image_size, targets, augment),
        batch_size=batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        FundusSegmentationDataset(validation_rows, data_root, image_size, targets),
        batch_size=batch_size,
        shuffle=False,
    )
    model = IndependentNvIrmaUNet(targets=targets).to(selected_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_validation_loss = float("inf")
    history: list[dict[str, float | int]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for images, masks in train_loader:
            images, masks = images.to(selected_device), masks.to(selected_device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if loss_name == "hybrid_bce_tversky":
                loss = hybrid_bce_tversky_loss(
                    logits,
                    masks,
                    bce_weight=bce_weight,
                    tversky_weight=tversky_weight,
                )
            elif loss_name == "tversky_focal":
                loss = tversky_focal_loss(logits, masks)
            else:
                raise SegmentationContractError(f"unsupported segmentation loss: {loss_name}")
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        validation_losses = []
        with torch.no_grad():
            for images, masks in validation_loader:
                images, masks = images.to(selected_device), masks.to(selected_device)
                logits = model(images)
                validation_loss = (
                    hybrid_bce_tversky_loss(
                        logits,
                        masks,
                        bce_weight=bce_weight,
                        tversky_weight=tversky_weight,
                    )
                    if loss_name == "hybrid_bce_tversky"
                    else tversky_focal_loss(logits, masks)
                )
                validation_losses.append(float(validation_loss.detach().cpu()))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "validation_loss": float(np.mean(validation_losses)),
        }
        history.append(row)
        if row["validation_loss"] < best_validation_loss:
            best_validation_loss = row["validation_loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "targets": targets,
                    "image_size": image_size,
                    "base_channels": 24,
                    "seed": seed,
                    "best_epoch": epoch,
                    "best_validation_loss": best_validation_loss,
                    "grading_model_inputs_used": False,
                    "loss": loss_name,
                    "augmentation": augment,
                    "protocol_metadata": protocol_metadata or {},
                },
                output_path,
            )
    history_path = output_path.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "SEGMENTER_TRAINED_VALIDATION_SELECTED_TEST_UNOPENED",
        "checkpoint": output_path.as_posix(),
        "history": history_path.as_posix(),
        "best_validation_loss": best_validation_loss,
        "device": str(selected_device),
        "test_used_for_model_selection": False,
        "loss": loss_name,
        "augmentation": augment,
        "protocol_metadata": protocol_metadata or {},
    }


def evaluate_segmenter(
    audit: dict[str, Any],
    data_root: Path,
    checkpoint_path: Path,
    output_dir: Path,
    *,
    threshold: float = 0.5,
    target_thresholds: dict[str, float] | None = None,
    device: str | None = None,
    targets: tuple[str, ...] = TARGETS,
) -> dict[str, Any]:
    if audit.get("status") != "SEGMENTATION_MANIFEST_READY":
        raise SegmentationContractError("evaluation requires a passing manifest audit")
    if not 0 < threshold < 1:
        raise SegmentationContractError("threshold must be between zero and one")
    thresholds = target_thresholds or {target: threshold for target in targets}
    if set(thresholds) != set(targets) or any(
        not 0 < float(value) < 1 for value in thresholds.values()
    ):
        raise SegmentationContractError("target thresholds do not match evaluation targets")
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if tuple(audit.get("targets", TARGETS)) != targets:
        raise SegmentationContractError("evaluation targets do not match the manifest audit")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if tuple(checkpoint.get("targets", ())) != targets:
        raise SegmentationContractError("checkpoint targets do not match evaluation contract")
    model = IndependentNvIrmaUNet(checkpoint.get("base_channels", 24), targets)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(selected_device).eval()
    test_rows = [row for row in audit["rows"] if row["split"] == "test"]
    dataset = FundusSegmentationDataset(
        test_rows, data_root, checkpoint["image_size"], targets
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for index, (images, masks) in enumerate(DataLoader(dataset, batch_size=1, shuffle=False)):
            probability = torch.sigmoid(model(images.to(selected_device))).cpu().numpy()[0]
            expected = masks.numpy()[0] > 0.5
            sample_id = test_rows[index]["sample_id"]
            for target_index, target in enumerate(targets):
                prediction = probability[target_index] >= float(thresholds[target])
                metrics = binary_segmentation_metrics(prediction, expected[target_index])
                clipped = np.clip(probability[target_index], 1e-7, 1 - 1e-7)
                entropy = -(clipped * np.log(clipped) + (1 - clipped) * np.log(1 - clipped))
                prediction_name = f"{sample_id}_{target}_prediction.png"
                Image.fromarray((prediction.astype(np.uint8) * 255)).save(
                    output_dir / prediction_name
                )
                rows.append(
                    {
                        "sample_id": sample_id,
                        "target": target,
                        **metrics,
                        "pixel_brier": float(
                            np.mean((probability[target_index] - expected[target_index]) ** 2)
                        ),
                        "mean_predictive_entropy": float(entropy.mean()),
                        "prediction_mask": prediction_name,
                    }
                )
    summary: dict[str, Any] = {
        "status": "HELD_OUT_TEST_EVALUATED",
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "thresholds": {target: float(thresholds[target]) for target in targets},
        "test_images": len(test_rows),
        "test_used_for_model_selection": False,
        "grading_model_inputs_used": False,
        "targets": {},
        "rows": rows,
    }
    for target in targets:
        target_rows = [row for row in rows if row["target"] == target]
        recalls = [
            row["lesion_recall"]
            for row in target_rows
            if isinstance(row["lesion_recall"], (int, float))
            and np.isfinite(row["lesion_recall"])
        ]
        summary["targets"][target] = {
            "mean_dice": float(np.mean([row["dice"] for row in target_rows])),
            "mean_iou": float(np.mean([row["iou"] for row in target_rows])),
            "lesion_recall": float(np.mean(recalls)) if recalls else None,
            "false_positive_components_per_image": float(
                np.mean([row["false_positive_components"] for row in target_rows])
            ),
            "mean_pixel_brier": float(np.mean([row["pixel_brier"] for row in target_rows])),
            "mean_predictive_entropy": float(
                np.mean([row["mean_predictive_entropy"] for row in target_rows])
            ),
        }
    (output_dir / "held_out_test_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def calibrate_segmenter_thresholds(
    audit: dict[str, Any],
    data_root: Path,
    checkpoint_path: Path,
    output_path: Path,
    *,
    threshold_grid: tuple[float, ...],
    device: str | None = None,
    targets: tuple[str, ...] = TARGETS,
    qualification_targets: tuple[str, ...] | None = None,
    minimum_pooled_dice: dict[str, float] | None = None,
    reject_grid_boundary: bool = False,
) -> dict[str, Any]:
    if audit.get("status") != "SEGMENTATION_MANIFEST_READY":
        raise SegmentationContractError("calibration requires a passing manifest audit")
    if tuple(audit.get("targets", TARGETS)) != targets:
        raise SegmentationContractError("calibration targets do not match manifest audit")
    qualified = qualification_targets or targets
    if not qualified or not set(qualified).issubset(targets):
        raise SegmentationContractError("qualification targets must be model targets")
    if not threshold_grid or any(not 0 < value < 1 for value in threshold_grid):
        raise SegmentationContractError("calibration threshold grid is invalid")
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if tuple(checkpoint.get("targets", ())) != targets:
        raise SegmentationContractError("checkpoint targets do not match calibration contract")
    model = IndependentNvIrmaUNet(checkpoint.get("base_channels", 24), targets)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(selected_device).eval()
    validation_rows = [row for row in audit["rows"] if row["split"] == "validation"]
    dataset = FundusSegmentationDataset(
        validation_rows, data_root, checkpoint["image_size"], targets
    )
    probabilities: list[np.ndarray] = []
    expected_masks: list[np.ndarray] = []
    with torch.no_grad():
        for images, masks in DataLoader(dataset, batch_size=1, shuffle=False):
            probabilities.append(torch.sigmoid(model(images.to(selected_device))).cpu().numpy()[0])
            expected_masks.append(masks.numpy()[0] > 0.5)
    probability = np.stack(probabilities)
    expected = np.stack(expected_masks)
    selected: dict[str, float] = {}
    selected_dice: dict[str, float] = {}
    boundary_targets: list[str] = []
    curves: dict[str, list[dict[str, float]]] = {}
    for target in qualified:
        target_index = targets.index(target)
        target_rows: list[dict[str, float]] = []
        for candidate in threshold_grid:
            prediction = probability[:, target_index] >= candidate
            truth = expected[:, target_index]
            intersection = int((prediction & truth).sum())
            denominator = int(prediction.sum() + truth.sum())
            dice = (2 * intersection) / max(denominator, 1)
            target_rows.append({"threshold": float(candidate), "pooled_pixel_dice": dice})
        best = max(target_rows, key=lambda row: (row["pooled_pixel_dice"], -row["threshold"]))
        selected[target] = float(best["threshold"])
        selected_dice[target] = float(best["pooled_pixel_dice"])
        if best["threshold"] in {min(threshold_grid), max(threshold_grid)}:
            boundary_targets.append(target)
        curves[target] = target_rows
    minimums = minimum_pooled_dice or {target: 0.0 for target in qualified}
    below_minimum = [
        target
        for target in qualified
        if selected_dice[target] < float(minimums.get(target, 0.0))
    ]
    gate_pass = not below_minimum and (not reject_grid_boundary or not boundary_targets)
    result = {
        "status": (
            "VALIDATION_THRESHOLDS_LOCKED_TEST_UNOPENED"
            if gate_pass
            else "VALIDATION_GATE_FAIL_TEST_LOCKED"
        ),
        "selection_split": "validation",
        "selection_metric": "pooled_pixel_dice",
        "validation_images": len(validation_rows),
        "thresholds": selected,
        "selected_pooled_pixel_dice": selected_dice,
        "boundary_targets": boundary_targets,
        "below_minimum_targets": below_minimum,
        "validation_gate_pass": gate_pass,
        "model_targets": list(targets),
        "qualification_targets": list(qualified),
        "curves": curves,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "test_used_for_threshold_selection": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
