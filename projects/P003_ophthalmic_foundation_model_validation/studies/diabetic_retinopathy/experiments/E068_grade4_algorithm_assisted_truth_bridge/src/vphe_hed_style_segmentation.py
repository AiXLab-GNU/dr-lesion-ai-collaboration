"""Author-method-informed VPHE segmentation without copying provider code."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_erosion, label
from skimage import exposure
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import vgg16
from torchvision.transforms import functional as TF

from nv_irma_segmentation import (
    SegmentationContractError,
    audit_segmentation_manifest,
    binary_segmentation_metrics,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clahe_and_denoise(image: Image.Image) -> Image.Image:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    channels = [
        exposure.equalize_adapthist(array[:, :, index], kernel_size=(160, 160), clip_limit=0.01)
        for index in range(3)
    ]
    enhanced = Image.fromarray(
        np.clip(np.stack(channels, axis=2) * 255.0, 0, 255).astype(np.uint8), "RGB"
    )
    return enhanced.filter(ImageFilter.MedianFilter(size=3))


class VpheCropDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        data_root: Path,
        *,
        crop_size: int,
        lesion_centered_probability: float,
        rotation_degrees: float,
        augment: bool,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.crop_size = crop_size
        self.lesion_centered_probability = lesion_centered_probability
        self.rotation_degrees = rotation_degrees
        self.augment = augment
        self._cache: dict[int, tuple[Image.Image, Image.Image]] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _load(self, index: int) -> tuple[Image.Image, Image.Image]:
        if index not in self._cache:
            row = self.rows[index]
            with Image.open(self.data_root / row["image_path"]) as source:
                image = _clahe_and_denoise(source)
            with Image.open(self.data_root / row["vphe_mask_path"]) as source:
                mask = source.convert("L")
            self._cache[index] = (image, mask)
        return self._cache[index]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self._load(index)
        width, height = image.size
        crop = min(self.crop_size, width, height)
        mask_array = np.asarray(mask) > 0
        if mask_array.any() and random.random() < self.lesion_centered_probability:
            ys, xs = np.nonzero(mask_array)
            selected = random.randrange(len(xs))
            left = max(0, min(int(xs[selected]) - crop // 2, width - crop))
            top = max(0, min(int(ys[selected]) - crop // 2, height - crop))
        else:
            left = random.randint(0, max(width - crop, 0))
            top = random.randint(0, max(height - crop, 0))
        box = (left, top, left + crop, top + crop)
        image_crop, mask_crop = image.crop(box), mask.crop(box)
        if crop != self.crop_size:
            image_crop = image_crop.resize((self.crop_size, self.crop_size), Image.Resampling.BILINEAR)
            mask_crop = mask_crop.resize((self.crop_size, self.crop_size), Image.Resampling.NEAREST)
        if self.augment:
            angle = random.uniform(-self.rotation_degrees, self.rotation_degrees)
            image_crop = TF.rotate(image_crop, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask_crop = TF.rotate(mask_crop, angle, interpolation=TF.InterpolationMode.NEAREST)
            if random.random() < 0.5:
                image_crop, mask_crop = TF.hflip(image_crop), TF.hflip(mask_crop)
        image_array = np.asarray(image_crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
        image_array = (image_array - np.asarray([0.485, 0.456, 0.406])[:, None, None]) / np.asarray(
            [0.229, 0.224, 0.225]
        )[:, None, None]
        mask_array = (np.asarray(mask_crop) > 0).astype(np.float32)[None]
        return torch.from_numpy(image_array.astype(np.float32)), torch.from_numpy(mask_array)


class Vgg16HedStyleSegmenter(nn.Module):
    """VGG16 multi-scale side-output fusion, independently expressed."""

    def __init__(self, pretrained_path: Path | None = None) -> None:
        super().__init__()
        backbone = vgg16(weights=None)
        if pretrained_path is not None:
            backbone.load_state_dict(
                torch.load(pretrained_path, map_location="cpu", weights_only=True), strict=True
            )
        features = list(backbone.features.children())
        self.block1 = nn.Sequential(*features[0:4])
        self.pool1 = features[4]
        self.block2 = nn.Sequential(*features[5:9])
        self.pool2 = features[9]
        self.block3 = nn.Sequential(*features[10:16])
        self.pool3 = features[16]
        self.block4 = nn.Sequential(*features[17:23])
        self.pool4 = features[23]
        self.block5 = nn.Sequential(*features[24:30])
        self.sides = nn.ModuleList(
            [nn.Conv2d(channels, 1, 1) for channels in (64, 128, 256, 512, 512)]
        )
        self.fuse = nn.Conv2d(5, 1, 1)

    def forward(self, inputs: torch.Tensor, *, return_sides: bool = False):
        stage1 = self.block1(inputs)
        stage2 = self.block2(self.pool1(stage1))
        stage3 = self.block3(self.pool2(stage2))
        stage4 = self.block4(self.pool3(stage3))
        stage5 = self.block5(self.pool4(stage4))
        size = inputs.shape[-2:]
        sides = [
            F.interpolate(layer(stage), size=size, mode="bilinear", align_corners=False)
            for layer, stage in zip(self.sides, (stage1, stage2, stage3, stage4, stage5))
        ]
        fused = self.fuse(torch.cat(sides, dim=1))
        return (fused, sides) if return_sides else fused


def _weighted_side_loss(
    fused: torch.Tensor,
    sides: list[torch.Tensor],
    target: torch.Tensor,
    positive_weight: float,
) -> torch.Tensor:
    pos_weight = torch.tensor([positive_weight], device=target.device)
    losses = [F.binary_cross_entropy_with_logits(output, target, pos_weight=pos_weight) for output in [fused, *sides]]
    return torch.stack(losses).mean()


def train_vphe_hed_style(
    manifest: Path,
    data_root: Path,
    output_path: Path,
    pretrained_path: Path,
    *,
    seed: int,
    epochs: int = 100,
    batch_size: int = 4,
    crop_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    momentum: float = 0.93,
    positive_pixel_weight: float = 10.0,
    positive_image_sampling_weight: float = 4.0,
    lesion_centered_crop_probability: float = 0.75,
    rotation_degrees: float = 20.0,
    device: str = "cuda",
    protocol_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    audit = audit_segmentation_manifest(manifest, data_root, ("vphe",))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    selected_device = torch.device(device)
    train_rows = [row for row in audit["rows"] if row["split"] == "train"]
    dataset = VpheCropDataset(
        train_rows,
        data_root,
        crop_size=crop_size,
        lesion_centered_probability=lesion_centered_crop_probability,
        rotation_degrees=rotation_degrees,
        augment=True,
    )
    weights = [
        positive_image_sampling_weight
        if str(row["vphe_positive"]).strip().lower() in {"1", "true", "yes"}
        else 1.0
        for row in train_rows
    ]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    model = Vgg16HedStyleSegmenter(pretrained_path).to(selected_device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        momentum=momentum,
    )
    history: list[dict[str, float | int]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for images, masks in loader:
            images, masks = images.to(selected_device), masks.to(selected_device)
            optimizer.zero_grad(set_to_none=True)
            fused, sides = model(images, return_sides=True)
            loss = _weighted_side_loss(fused, sides, masks, positive_pixel_weight)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses))})
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "target": "vphe",
            "crop_size": crop_size,
            "architecture": "vgg16_hed_style_multiscale_fusion",
            "protocol_metadata": protocol_metadata or {},
            "test_used_for_model_selection": False,
        },
        output_path,
    )
    history_path = output_path.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "VPHE_HED_STYLE_TRAINED_TEST_UNOPENED",
        "checkpoint": output_path.as_posix(),
        "checkpoint_sha256": _sha256(output_path),
        "history": history_path.as_posix(),
        "final_train_loss": history[-1]["train_loss"],
        "test_used_for_model_selection": False,
    }


def _full_image_probability(
    model: nn.Module, image_path: Path, inference_size: int, device: torch.device
) -> np.ndarray:
    with Image.open(image_path) as source:
        image = _clahe_and_denoise(source).resize(
            (inference_size, inference_size), Image.Resampling.BILINEAR
        )
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    array = (array - np.asarray([0.485, 0.456, 0.406])[:, None, None]) / np.asarray(
        [0.229, 0.224, 0.225]
    )[:, None, None]
    inputs = torch.from_numpy(array.astype(np.float32))[None].to(device)
    with torch.no_grad():
        return torch.sigmoid(model(inputs))[0, 0].cpu().numpy()


def calibrate_vphe_hed_style(
    manifest: Path,
    data_root: Path,
    checkpoint_path: Path,
    output_path: Path,
    *,
    threshold_grid: tuple[float, ...],
    inference_size: int = 1280,
    device: str = "cuda",
) -> dict[str, Any]:
    audit = audit_segmentation_manifest(manifest, data_root, ("vphe",))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = Vgg16HedStyleSegmenter().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    rows = [row for row in audit["rows"] if row["split"] == "validation"]
    probabilities, truths = [], []
    for row in rows:
        probabilities.append(
            _full_image_probability(model, data_root / row["image_path"], inference_size, torch.device(device))
        )
        with Image.open(data_root / row["vphe_mask_path"]) as source:
            truth = source.convert("L").resize((inference_size, inference_size), Image.Resampling.NEAREST)
        truths.append(np.asarray(truth) > 0)
    probability, truth = np.stack(probabilities), np.stack(truths)
    curve = []
    for threshold in threshold_grid:
        prediction = probability >= threshold
        intersection = int((prediction & truth).sum())
        dice = 2 * intersection / max(int(prediction.sum() + truth.sum()), 1)
        curve.append({"threshold": float(threshold), "pooled_pixel_dice": float(dice)})
    best = max(curve, key=lambda row: (row["pooled_pixel_dice"], -row["threshold"]))
    boundary = best["threshold"] in {min(threshold_grid), max(threshold_grid)}
    result = {
        "status": "VALIDATION_SCORE_RECORDED_TEST_UNOPENED",
        "selection_split": "validation",
        "validation_images": len(rows),
        "threshold": best["threshold"],
        "pooled_pixel_dice": best["pooled_pixel_dice"],
        "threshold_is_grid_boundary": boundary,
        "curve": curve,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "test_used_for_threshold_selection": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def evaluate_vphe_hed_style(
    manifest: Path,
    data_root: Path,
    checkpoint_path: Path,
    threshold_result_path: Path,
    output_dir: Path,
    *,
    inference_size: int = 1280,
    device: str = "cuda",
) -> dict[str, Any]:
    audit = audit_segmentation_manifest(manifest, data_root, ("vphe",))
    threshold_result = json.loads(threshold_result_path.read_text(encoding="utf-8"))
    if threshold_result.get("selection_split") != "validation":
        raise SegmentationContractError("threshold must be selected on validation")
    if threshold_result.get("threshold_is_grid_boundary"):
        raise SegmentationContractError("boundary-selected threshold cannot open test")
    if threshold_result.get("checkpoint_sha256") != _sha256(checkpoint_path):
        raise SegmentationContractError("threshold and checkpoint hashes do not match")
    threshold = float(threshold_result["threshold"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = Vgg16HedStyleSegmenter().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    rows = [row for row in audit["rows"] if row["split"] == "test"]
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, Any]] = []
    pooled_intersection = pooled_prediction = pooled_truth = 0
    for row in rows:
        probability = _full_image_probability(
            model, data_root / row["image_path"], inference_size, torch.device(device)
        )
        with Image.open(data_root / row["vphe_mask_path"]) as source:
            truth_image = source.convert("L").resize(
                (inference_size, inference_size), Image.Resampling.NEAREST
            )
        truth = np.asarray(truth_image) > 0
        prediction = probability >= threshold
        metrics = binary_segmentation_metrics(prediction, truth)
        pooled_intersection += int((prediction & truth).sum())
        pooled_prediction += int(prediction.sum())
        pooled_truth += int(truth.sum())
        name = f"{row['sample_id']}_vphe_prediction.png"
        Image.fromarray(prediction.astype(np.uint8) * 255).save(output_dir / name)
        clipped = np.clip(probability, 1e-7, 1 - 1e-7)
        entropy = -(clipped * np.log(clipped) + (1 - clipped) * np.log(1 - clipped))
        metrics_rows.append(
            {
                "sample_id": row["sample_id"],
                **metrics,
                "pixel_brier": float(np.mean((probability - truth) ** 2)),
                "mean_predictive_entropy": float(entropy.mean()),
                "prediction_mask": name,
            }
        )
    pooled_dice = 2 * pooled_intersection / max(pooled_prediction + pooled_truth, 1)
    positive_rows = [row for row in metrics_rows if row["target_components"] > 0]
    recalls = [
        row["lesion_recall"]
        for row in positive_rows
        if row["lesion_recall"] is not None
    ]
    result = {
        "status": "HELD_OUT_IMAGE_GROUP_TEST_EVALUATED_ONCE",
        "checkpoint_sha256": _sha256(checkpoint_path),
        "threshold_result_sha256": _sha256(threshold_result_path),
        "threshold": threshold,
        "test_images": len(rows),
        "test_positive_images": len(positive_rows),
        "pooled_pixel_dice": float(pooled_dice),
        "mean_positive_image_dice": float(
            np.mean([row["dice"] for row in positive_rows]) if positive_rows else 0.0
        ),
        "lesion_recall": float(np.mean(recalls) if recalls else 0.0),
        "false_positive_components_per_image": float(
            np.mean([row["false_positive_components"] for row in metrics_rows])
        ),
        "mean_pixel_brier": float(np.mean([row["pixel_brier"] for row in metrics_rows])),
        "mean_predictive_entropy": float(
            np.mean([row["mean_predictive_entropy"] for row in metrics_rows])
        ),
        "test_used_for_model_or_threshold_selection": False,
        "patient_level_claim_allowed": False,
        "clinical_truth_claim_allowed": False,
        "rows": metrics_rows,
    }
    (output_dir / "held_out_test_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "held_out_test_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics_rows[0]))
        writer.writeheader()
        writer.writerows(metrics_rows)
    return result


def generate_vphe_candidate_overlays(
    input_manifest: Path,
    checkpoint_path: Path,
    threshold_result_path: Path,
    output_dir: Path,
    *,
    inference_size: int = 1280,
    device: str = "cuda",
) -> dict[str, Any]:
    threshold_result = json.loads(threshold_result_path.read_text(encoding="utf-8"))
    if threshold_result.get("checkpoint_sha256") != _sha256(checkpoint_path):
        raise SegmentationContractError("threshold and checkpoint hashes do not match")
    if threshold_result.get("threshold_is_grid_boundary"):
        raise SegmentationContractError("boundary-selected threshold cannot generate candidates")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = Vgg16HedStyleSegmenter().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with input_manifest.open(encoding="utf-8", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    rows = [row for row in source_rows if int(row["grade"]) == 4]
    if len(rows) != 21 or any(row.get("grading_split") != "test" for row in rows):
        raise SegmentationContractError("DDR Grade 4 worklist must be 21 official-test images")
    output_dir.mkdir(parents=True, exist_ok=True)
    review_rows: list[dict[str, Any]] = []
    threshold = float(threshold_result["threshold"])
    for row in rows:
        image_path = Path(row["grading_image_path"])
        probability = _full_image_probability(
            model, image_path, inference_size, torch.device(device)
        )
        prediction = probability >= threshold
        _, component_count = label(prediction)
        with Image.open(image_path) as source:
            display = source.convert("RGB").resize(
                (inference_size, inference_size), Image.Resampling.BILINEAR
            )
        display_array = np.asarray(display).copy()
        overlay = display_array.astype(np.float32)
        overlay[prediction] = 0.45 * overlay[prediction] + 0.55 * np.asarray(
            [255, 32, 32], dtype=np.float32
        )
        boundary = prediction & ~binary_erosion(prediction)
        overlay[boundary] = np.asarray([255, 255, 0], dtype=np.float32)
        image_id = row["image_id"]
        original_name = f"{image_id}_original.jpg"
        probability_name = f"{image_id}_vphe_probability.png"
        mask_name = f"{image_id}_vphe_candidate_mask.png"
        overlay_name = f"{image_id}_vphe_candidate_overlay.jpg"
        display.save(output_dir / original_name, quality=95)
        Image.fromarray(np.round(probability * 65535).astype(np.uint16), "I;16").save(
            output_dir / probability_name
        )
        Image.fromarray(prediction.astype(np.uint8) * 255).save(output_dir / mask_name)
        Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(
            output_dir / overlay_name, quality=95
        )
        review_rows.append(
            {
                "sample_id": row["sample_id"],
                "image_id": image_id,
                "grade": 4,
                "original_image": original_name,
                "probability_map": probability_name,
                "candidate_mask": mask_name,
                "candidate_overlay": overlay_name,
                "candidate_target": "vphe",
                "candidate_components": int(component_count),
                "candidate_area_fraction": float(prediction.mean()),
                "candidate_threshold": threshold,
                "candidate_role": "WEAK_AUXILIARY_DRAFT_NOT_TRUTH",
                "review_decision": "unreviewed",
                "corrected_mask": "",
                "reviewer_id": "",
                "reviewed_at": "",
                "review_notes": "",
            }
        )
    review_path = output_dir / "ddr_grade4_vphe_candidate_review_manifest.csv"
    with review_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_rows[0]))
        writer.writeheader()
        writer.writerows(review_rows)
    result = {
        "status": "DDR_GRADE4_WEAK_AUXILIARY_CANDIDATES_READY_FOR_SPECIALIST_REVIEW",
        "images": len(review_rows),
        "grade": 4,
        "grading_split": "official_test",
        "target": "vphe",
        "candidate_role": "WEAK_AUXILIARY_DRAFT_NOT_TRUTH",
        "mean_candidate_components": float(
            np.mean([row["candidate_components"] for row in review_rows])
        ),
        "mean_candidate_area_fraction": float(
            np.mean([row["candidate_area_fraction"] for row in review_rows])
        ),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "threshold_result_sha256": _sha256(threshold_result_path),
        "input_manifest_sha256": _sha256(input_manifest),
        "grading_model_output_included": False,
        "clinical_truth_claim_allowed": False,
        "functional_intervention_allowed": False,
        "required_review_actions": ["accept", "correct", "reject", "uncertain"],
        "manual_search_for_missed_lesions_required": True,
        "review_manifest": review_path.as_posix(),
    }
    (output_dir / "candidate_package_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
