"""Audit and lock the RET-Amrita Grade 4 auxiliary cohort."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import yaml

from grade4_algorithm_assisted_truth_bridge import E068Error, REPOSITORY_ROOT, sha256_file, sha256_json


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = EXPERIMENT_ROOT / "configs/ret_amrita_auxiliary_split_v01.yaml"
DEFAULT_RUN_DIR = EXPERIMENT_ROOT / "artifacts/runs/ret_amrita_auxiliary_readiness_v01"
IMAGE_RE = re.compile(r"opth_(\d{3})_(\d{3})_([LR])_FUNDUS\.jpg$")
MASK_RE = re.compile(r"opth_(\d{3})_(\d{3})_(FP|PRP)\.png$")


def load_ret_amrita_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _mask_pixels(path: Path) -> tuple[int, tuple[int, int]]:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
        return int(np.any(rgb > 0, axis=2).sum()), image.size


def _split_map(config: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for split, patient_ids in config["locked_patient_splits"].items():
        for patient_id in patient_ids:
            if patient_id in mapping:
                raise E068Error(f"RET-Amrita patient appears in multiple splits: {patient_id}")
            mapping[patient_id] = split
    return mapping


def audit_ret_amrita_auxiliary(
    config: dict[str, Any], repository_root: Path = REPOSITORY_ROOT
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dataset_root = repository_root / config["dataset_root"]
    image_paths = sorted((dataset_root / "FUNDUS").glob("*.jpg"))
    images: dict[str, tuple[str, str, Path, tuple[int, int]]] = {}
    for path in image_paths:
        match = IMAGE_RE.fullmatch(path.name)
        if not match:
            raise E068Error(f"unexpected RET-Amrita image filename: {path.name}")
        image_id, patient_id, laterality = match.groups()
        if image_id in images:
            raise E068Error(f"duplicate RET-Amrita image ID: {image_id}")
        with Image.open(path) as image:
            images[image_id] = (patient_id, laterality, path, image.size)
    if len(images) != 500:
        raise E068Error(f"RET-Amrita fundus count mismatch: {len(images)}")

    split_by_patient = _split_map(config)
    required_size = tuple(config["quality_gate"]["required_image_size"])
    maximum_fraction = float(config["quality_gate"]["maximum_mask_area_fraction"])
    rows: list[dict[str, Any]] = []
    observed_patients: set[str] = set()
    for provider_label, label_config in config["provider_labels"].items():
        mask_paths = sorted(
            (dataset_root / "MASK" / label_config["mask_directory"]).glob("*.png")
        )
        for mask_path in mask_paths:
            match = MASK_RE.fullmatch(mask_path.name)
            if not match or match.group(3) != provider_label:
                raise E068Error(f"unexpected RET-Amrita mask filename: {mask_path.name}")
            image_id, patient_id, _ = match.groups()
            source = images.get(image_id)
            if source is None or source[0] != patient_id:
                raise E068Error(f"RET-Amrita mask-image identity mismatch: {mask_path.name}")
            split = split_by_patient.get(patient_id)
            if split is None:
                raise E068Error(f"RET-Amrita auxiliary patient lacks locked split: {patient_id}")
            source_patient, laterality, image_path, image_size = source
            mask_pixels, mask_size = _mask_pixels(mask_path)
            area_fraction = mask_pixels / (mask_size[0] * mask_size[1])
            if image_size != required_size or mask_size != required_size:
                raise E068Error(f"RET-Amrita geometry gate failed: {image_id}")
            if config["quality_gate"]["require_nonempty_mask"] and mask_pixels == 0:
                raise E068Error(f"RET-Amrita auxiliary mask is empty: {mask_path.name}")
            if area_fraction > maximum_fraction:
                raise E068Error(f"RET-Amrita auxiliary mask exceeds area gate: {mask_path.name}")
            observed_patients.add(source_patient)
            rows.append(
                {
                    "sample_id": f"ret_amrita_{image_id}",
                    "image_id": image_id,
                    "patient_group_id": patient_id,
                    "laterality": laterality,
                    "split": split,
                    "provider_label": provider_label,
                    "concept": label_config["concept"],
                    "image_path": image_path.relative_to(repository_root).as_posix(),
                    "mask_path": mask_path.relative_to(repository_root).as_posix(),
                    "image_sha256": sha256_file(image_path),
                    "mask_sha256": sha256_file(mask_path),
                    "mask_pixels": mask_pixels,
                    "mask_area_fraction": area_fraction,
                    "clinical_semantics_status": config["clinical_semantics_gate"]["status_before_review"],
                    "clinical_truth": False,
                    "eligible_for_nv_or_irma_head": False,
                    "eligible_for_active_pdr_truth": False,
                    "missing_other_mask_means_negative": False,
                }
            )

    configured_patients = set(split_by_patient)
    if observed_patients != configured_patients:
        missing = sorted(observed_patients - configured_patients)
        extra = sorted(configured_patients - observed_patients)
        raise E068Error(f"RET-Amrita split coverage mismatch: missing={missing}, extra={extra}")
    if len(rows) != 20 or len({row["image_id"] for row in rows}) != 20:
        raise E068Error(f"RET-Amrita auxiliary mask count mismatch: {len(rows)}")

    positive_patients: dict[str, dict[str, int]] = {}
    positive_images: dict[str, dict[str, int]] = {}
    for split in config["locked_patient_splits"]:
        positive_patients[split] = {}
        positive_images[split] = {}
        for concept in ("fibrous_proliferation", "prp_scar"):
            selected = [row for row in rows if row["split"] == split and row["concept"] == concept]
            positive_images[split][concept] = len(selected)
            positive_patients[split][concept] = len({row["patient_group_id"] for row in selected})
            required = int(config["minimum_positive_patients"][split][concept])
            if positive_patients[split][concept] < required:
                raise E068Error(f"RET-Amrita {split}/{concept} positive-patient gate failed")

    patient_splits = {
        split: sorted({row["patient_group_id"] for row in rows if row["split"] == split})
        for split in config["locked_patient_splits"]
    }
    for left, left_ids in patient_splits.items():
        for right, right_ids in patient_splits.items():
            if left < right and set(left_ids) & set(right_ids):
                raise E068Error(f"RET-Amrita patient leakage: {left}/{right}")
    summary = {
        "status": "TECHNICAL_AUXILIARY_SPLIT_LOCKED_CLINICAL_SEMANTICS_PENDING",
        "dataset_id": config["dataset_id"],
        "fundus_images": len(images),
        "auxiliary_mask_rows": len(rows),
        "auxiliary_patients": len(observed_patients),
        "patient_splits": patient_splits,
        "positive_images": positive_images,
        "positive_patients": positive_patients,
        "patient_overlap": 0,
        "geometry_failures": 0,
        "area_gate_failures": 0,
        "clinical_semantics_confirmed": False,
        "negative_supervision_available": False,
        "eligible_for_nv_or_irma_head": False,
        "eligible_for_active_pdr_truth": False,
    }
    return rows, summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _portable_path(path: Path, repository_root: Path = REPOSITORY_ROOT) -> str:
    try:
        return path.relative_to(repository_root).as_posix()
    except ValueError:
        return path.as_posix()


def _render_review_panel(
    repository_root: Path,
    row: dict[str, Any],
    output_path: Path,
) -> None:
    with Image.open(repository_root / row["image_path"]) as source_image:
        source = source_image.convert("RGB")
    with Image.open(repository_root / row["mask_path"]) as mask_image:
        mask = np.any(np.asarray(mask_image.convert("RGB")) > 0, axis=2)

    original = source.resize((768, 576), Image.Resampling.LANCZOS)
    resized_mask = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        original.size, Image.Resampling.NEAREST
    )
    overlay = original.copy()
    highlight = Image.new("RGB", original.size, (255, 0, 255))
    overlay.paste(Image.blend(original, highlight, 0.45), mask=resized_mask)
    panel = Image.new("RGB", (1536, 624), "white")
    panel.paste(original, (0, 48))
    panel.paste(overlay, (768, 48))
    draw = ImageDraw.Draw(panel)
    draw.text(
        (12, 15),
        f"{row['sample_id']} | patient {row['patient_group_id']} | "
        f"provider label {row['provider_label']} | original",
        fill="black",
    )
    draw.text((780, 15), "magenta = provider mask (not clinical truth)", fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(output_path, quality=90, subsampling=0)


def validate_ret_amrita_semantics_review(
    review_path: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    config = load_ret_amrita_config(config_path)
    manifest_rows, _ = audit_ret_amrita_auxiliary(config)
    expected = {row["sample_id"]: row for row in manifest_rows}
    with review_path.open(newline="", encoding="utf-8") as handle:
        review_rows = list(csv.DictReader(handle))
    observed_ids = [row.get("sample_id", "") for row in review_rows]
    if len(observed_ids) != len(set(observed_ids)):
        raise E068Error("RET-Amrita semantics review contains duplicate sample IDs")
    if set(observed_ids) != set(expected):
        raise E068Error("RET-Amrita semantics review does not cover the locked 20-sample manifest")

    allowed = set(config["clinical_semantics_gate"]["allowed_decisions"])
    required_role = config["clinical_semantics_gate"]["required_role"]
    decision_counts = {decision: 0 for decision in sorted(allowed)}
    eligible_provider_labels = 0
    for row in review_rows:
        sample_id = row["sample_id"]
        source = expected[sample_id]
        if row.get("provider_label") != source["provider_label"]:
            raise E068Error(f"RET-Amrita provider label changed in review: {sample_id}")
        decision = row.get("review_decision", "")
        if decision not in allowed:
            raise E068Error(f"RET-Amrita review decision is incomplete or invalid: {sample_id}")
        if row.get("reviewer_role") != required_role:
            raise E068Error(f"RET-Amrita review requires a retina specialist: {sample_id}")
        if not row.get("reviewer_id") or not row.get("reviewed_at"):
            raise E068Error(f"RET-Amrita reviewer identity/time is incomplete: {sample_id}")
        if decision == "correct_label" and not row.get("corrected_concept"):
            raise E068Error(f"RET-Amrita corrected label is missing: {sample_id}")
        decision_counts[decision] += 1
        if decision == "confirm_provider_label":
            eligible_provider_labels += 1

    return {
        "status": "CLINICAL_SEMANTICS_REVIEW_COMPLETE_AUXILIARY_LABELS_ONLY",
        "reviewed_samples": len(review_rows),
        "decision_counts": decision_counts,
        "eligible_provider_auxiliary_labels": eligible_provider_labels,
        "clinical_truth": False,
        "eligible_for_nv_or_irma_head": False,
        "eligible_for_active_pdr_truth": False,
    }


def prepare_ret_amrita_auxiliary(
    config_path: Path = DEFAULT_CONFIG_PATH,
    run_dir: Path = DEFAULT_RUN_DIR,
) -> dict[str, Any]:
    config = load_ret_amrita_config(config_path)
    rows, summary = audit_ret_amrita_auxiliary(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(run_dir / "ret_amrita_auxiliary_manifest_v01.csv", rows)
    review_panel_dir = run_dir / "review_panels"
    for row in rows:
        panel_path = review_panel_dir / f"{row['sample_id']}_{row['provider_label']}.jpg"
        _render_review_panel(REPOSITORY_ROOT, row, panel_path)
    review_rows = [
        {
            "sample_id": row["sample_id"],
            "patient_group_id": row["patient_group_id"],
            "provider_label": row["provider_label"],
            "concept": row["concept"],
            "image_path": row["image_path"],
            "mask_path": row["mask_path"],
            "review_panel_path": _portable_path(
                review_panel_dir / f"{row['sample_id']}_{row['provider_label']}.jpg"
            ),
            "review_decision": "",
            "corrected_concept": "",
            "reviewer_id": "",
            "reviewer_role": "",
            "reviewed_at": "",
            "comment": "",
        }
        for row in rows
    ]
    _write_csv(run_dir / "ret_amrita_clinician_semantics_review_v01.csv", review_rows)
    archive_path = REPOSITORY_ROOT / config["archive_path"]
    source_metadata_path = REPOSITORY_ROOT / config["source_metadata_path"]
    source_lock = {
        "status": "SOURCE_AND_PATIENT_SPLIT_LOCKED_BEFORE_AUXILIARY_FITTING",
        "archive_path": config["archive_path"],
        "archive_sha256": sha256_file(archive_path),
        "source_metadata_sha256": sha256_file(source_metadata_path),
        "config_sha256": sha256_file(config_path),
        "implementation_sha256": sha256_file(Path(__file__)),
        "manifest_sha256": sha256_json(rows),
        "clinical_semantics_confirmed": False,
    }
    (run_dir / "source_lock.json").write_text(
        json.dumps(source_lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_markdown = f"""# RET-Amrita auxiliary readiness v01

- status: **{summary['status']}**
- fundus: {summary['fundus_images']} images
- auxiliary masks: {summary['auxiliary_mask_rows']} images / {summary['auxiliary_patients']} patients
- review panels: {summary['auxiliary_mask_rows']} original/overlay pairs
- patient overlap across train/validation/test: {summary['patient_overlap']}
- geometry/area failures: {summary['geometry_failures']}/{summary['area_gate_failures']}
- clinical semantics confirmed: **NO**
- negative supervision available: **NO**

FP and PRP are independent auxiliary concepts. They are not NV/IRMA truth, missing masks are not
negative labels, and no row is eligible for active-PDR truth or E049 intervention before retina-specialist
review.
"""
    (run_dir / "summary.md").write_text(summary_markdown, encoding="utf-8")
    (run_dir / "reproduction_command.txt").write_text(
        "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "
        "projects/P003_ophthalmic_foundation_model_validation/studies/diabetic_retinopathy/"
        "experiments/E068_grade4_algorithm_assisted_truth_bridge/src/"
        "run_grade4_algorithm_assisted_truth_bridge.py prepare-ret-amrita-auxiliary\n",
        encoding="utf-8",
    )
    return {**summary, "source_lock": source_lock}
