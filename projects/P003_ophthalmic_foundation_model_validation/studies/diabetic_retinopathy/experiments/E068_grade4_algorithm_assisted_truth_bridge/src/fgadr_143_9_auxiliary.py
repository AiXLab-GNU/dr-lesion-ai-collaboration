"""Audit and lock the public FGADR-143-9 Grade 4 auxiliary source."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import yaml

from grade4_algorithm_assisted_truth_bridge import (
    E068Error,
    REPOSITORY_ROOT,
    sha256_file,
    sha256_json,
)


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = EXPERIMENT_ROOT / "configs/fgadr_143_9_auxiliary_audit_v01.yaml"
DEFAULT_RUN_DIR = EXPERIMENT_ROOT / "artifacts/runs/fgadr_143_9_readiness_v01"


def load_fgadr_143_9_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _git_commit(repository: Path) -> str:
    head = (repository / ".git/HEAD").read_text(encoding="utf-8").strip()
    if head.startswith("ref: "):
        ref = repository / ".git" / head.removeprefix("ref: ")
        if ref.is_file():
            return ref.read_text(encoding="utf-8").strip()
        packed = (repository / ".git/packed-refs").read_text(encoding="utf-8")
        for line in packed.splitlines():
            if line and not line.startswith("#") and line.endswith(head.removeprefix("ref: ")):
                return line.split()[0]
        raise E068Error("FGADR-143-9 Git ref cannot be resolved")
    return head


def _split_strata(
    rows: list[dict[str, Any]], seed: int, fractions: dict[str, float]
) -> None:
    if abs(sum(float(value) for value in fractions.values()) - 1.0) > 1e-9:
        raise E068Error("FGADR-143-9 split fractions must sum to one")
    strata: dict[tuple[bool, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[(row["fip_positive"], row["vphe_positive"])].append(row)
    for stratum_rows in strata.values():
        ordered = sorted(
            stratum_rows,
            key=lambda row: hashlib.sha256(
                f"{seed}:{row['provider_image_id']}".encode("utf-8")
            ).hexdigest(),
        )
        size = len(ordered)
        validation_count = max(1, round(size * float(fractions["validation"])))
        test_count = max(1, round(size * float(fractions["test"])))
        if validation_count + test_count >= size:
            raise E068Error("FGADR-143-9 label stratum is too small for three splits")
        for index, row in enumerate(ordered):
            if index < validation_count:
                row["split"] = "validation"
            elif index < validation_count + test_count:
                row["split"] = "test"
            else:
                row["split"] = "train"


def audit_fgadr_143_9(
    config: dict[str, Any], repository_root: Path = REPOSITORY_ROOT
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dataset_root = repository_root / config["dataset_root"]
    provider_root = dataset_root / config["provider_repository"]
    commit = _git_commit(provider_root)
    if commit != config["locked_commit"]:
        raise E068Error(f"FGADR-143-9 commit mismatch: {commit}")

    required_size = tuple(config["required_image_size"])
    maximum_fraction = float(config["maximum_mask_area_fraction"])
    concepts = tuple(config["provider_concepts"])
    records: list[dict[str, Any]] = []
    direct_mask_counts: dict[str, dict[str, int]] = {}
    missing_masks: list[str] = []
    geometry_failures: list[str] = []
    binary_failures: list[str] = []
    area_failures: list[str] = []

    for partition in config["provider_partitions"]:
        image_paths = sorted((provider_root / partition / "original").glob("*.png"))
        direct_mask_counts[partition] = {}
        for concept in concepts:
            direct_mask_counts[partition][concept] = len(
                list((provider_root / partition / f"{concept}WB").glob(f"*_{concept}.png"))
            )
        for image_path in image_paths:
            provider_image_id = image_path.stem
            with Image.open(image_path) as image:
                image_size = image.size
            if image_size != required_size:
                geometry_failures.append(f"{partition}/{provider_image_id}/image")
            row: dict[str, Any] = {
                "provider_record_id": f"{partition}_{provider_image_id}",
                "provider_partition": partition,
                "provider_image_id": provider_image_id,
                "image_path": image_path.relative_to(dataset_root).as_posix(),
                "image_sha256": sha256_file(image_path),
            }
            complete = image_size == required_size
            for concept in concepts:
                target = concept.lower()
                mask_path = (
                    provider_root
                    / partition
                    / f"{concept}WB"
                    / f"{provider_image_id}_{concept}.png"
                )
                if not mask_path.is_file():
                    missing_masks.append(f"{partition}/{provider_image_id}/{concept}")
                    complete = False
                    row[f"{target}_mask_path"] = ""
                    row[f"{target}_positive"] = False
                    continue
                with Image.open(mask_path) as mask_image:
                    mask = np.asarray(mask_image.convert("L"), dtype=np.uint8)
                    mask_size = mask_image.size
                values = set(np.unique(mask).tolist())
                if mask_size != required_size:
                    geometry_failures.append(f"{partition}/{provider_image_id}/{concept}")
                    complete = False
                if not values.issubset({0, 255}):
                    binary_failures.append(f"{partition}/{provider_image_id}/{concept}")
                    complete = False
                pixels = int(np.count_nonzero(mask))
                area_fraction = pixels / mask.size
                if area_fraction > maximum_fraction:
                    area_failures.append(f"{partition}/{provider_image_id}/{concept}")
                    complete = False
                row[f"{target}_mask_path"] = mask_path.relative_to(dataset_root).as_posix()
                row[f"{target}_mask_sha256"] = sha256_file(mask_path)
                row[f"{target}_positive"] = pixels > 0
                row[f"{target}_pixels"] = pixels
                row[f"{target}_area_fraction"] = area_fraction
            row["complete_four_mask_record"] = complete
            records.append(row)

    records_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        records_by_id[row["provider_image_id"]].append(row)
    duplicate_ids = sorted(key for key, values in records_by_id.items() if len(values) > 1)
    complete_rows: list[dict[str, Any]] = []
    excluded_replicates: list[str] = []
    for provider_image_id, candidates in sorted(records_by_id.items()):
        eligible = sorted(
            (row for row in candidates if row["complete_four_mask_record"]),
            key=lambda row: row["provider_partition"],
        )
        if not eligible:
            continue
        selected = eligible[0]
        excluded_replicates.extend(row["provider_record_id"] for row in eligible[1:])
        complete_rows.append(
            {
                "sample_id": f"fgadr_143_9_{provider_image_id}",
                "patient_group_id": f"provider_image_{provider_image_id}",
                "group_identity_kind": "PROVIDER_IMAGE_ID_NOT_PATIENT_ID",
                **selected,
                "provider_annotation_truth": True,
                "local_clinical_truth": False,
                "eligible_for_e049_intervention": False,
            }
        )
    _split_strata(complete_rows, int(config["split_seed"]), config["split_fractions"])

    target_names = tuple(config["candidate_generator_targets"])
    split_counts: dict[str, int] = {}
    positive_images: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        selected = [row for row in complete_rows if row["split"] == split]
        split_counts[split] = len(selected)
        positive_images[split] = {
            target: sum(bool(row[f"{target}_positive"]) for row in selected)
            for target in target_names
        }
        if not selected or any(count == 0 for count in positive_images[split].values()):
            raise E068Error(f"FGADR-143-9 split lacks samples or target positives: {split}")

    unique_originals = len(records_by_id)
    summary = {
        "status": "EXPLORATORY_IMAGE_GROUP_AUXILIARY_READY_PATIENT_AND_GRADE_KEYS_ABSENT",
        "dataset_id": config["dataset_id"],
        "provider_commit": commit,
        "provider_claimed_images": int(config["provider_claimed_images"]),
        "provider_original_records": len(records),
        "provider_unique_image_ids": unique_originals,
        "provider_claim_discrepancy": unique_originals - int(config["provider_claimed_images"]),
        "complete_four_mask_records": sum(
            bool(row["complete_four_mask_record"]) for row in records
        ),
        "canonical_complete_images": len(complete_rows),
        "duplicate_provider_image_ids": duplicate_ids,
        "excluded_duplicate_records": excluded_replicates,
        "direct_mask_file_counts": direct_mask_counts,
        "missing_expected_masks": missing_masks,
        "geometry_failures": geometry_failures,
        "binary_mask_failures": binary_failures,
        "area_gate_failures": area_failures,
        "positive_images": {
            concept.lower(): sum(bool(row[f"{concept.lower()}_positive"]) for row in complete_rows)
            for concept in concepts
        },
        "split_counts": split_counts,
        "split_positive_images": positive_images,
        "formal_license_file_present": False,
        "readme_public_use_statement_present": True,
        "grade_table_present": False,
        "patient_key_present": False,
        "grading_model_inputs_used": False,
        "exploratory_candidate_generation_eligible": True,
        "patient_level_confirmation_eligible": False,
        "e049_intervention_eligible": False,
    }
    return complete_rows, summary


def _write_csv(path: Path, rows: list[dict[str, Any]], targets: tuple[str, ...]) -> None:
    fields = [
        "sample_id",
        "patient_group_id",
        "split",
        "image_path",
        *(f"{target}_mask_path" for target in targets),
        "provider_record_id",
        "provider_partition",
        "provider_image_id",
        "group_identity_kind",
        *(f"{target}_positive" for target in targets),
        "provider_annotation_truth",
        "local_clinical_truth",
        "eligible_for_e049_intervention",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare_fgadr_143_9(
    config_path: Path = DEFAULT_CONFIG_PATH,
    run_dir: Path = DEFAULT_RUN_DIR,
) -> dict[str, Any]:
    config = load_fgadr_143_9_config(config_path)
    rows, summary = audit_fgadr_143_9(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    targets = tuple(config["candidate_generator_targets"])
    manifest_path = run_dir / "fgadr_143_9_fip_vphe_manifest_v01.csv"
    _write_csv(manifest_path, rows, targets)
    source_lock = {
        "status": "PUBLIC_PROVIDER_COMMIT_AND_EXPLORATORY_SPLIT_LOCKED",
        "provider_url": config["provider_url"],
        "provider_commit": summary["provider_commit"],
        "provider_readme_sha256": sha256_file(
            REPOSITORY_ROOT
            / config["dataset_root"]
            / config["provider_repository"]
            / "README.md"
        ),
        "config_sha256": sha256_file(config_path),
        "implementation_sha256": sha256_file(Path(__file__)),
        "manifest_sha256": sha256_json(rows),
        "patient_key_present": False,
        "grade_table_present": False,
        "e049_intervention_eligible": False,
    }
    (run_dir / "source_lock.json").write_text(
        json.dumps(source_lock, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "summary.md").write_text(
        "# FGADR-143-9 readiness v01\n\n"
        f"- status: **{summary['status']}**\n"
        f"- provider claimed / observed unique images: {summary['provider_claimed_images']} / "
        f"{summary['provider_unique_image_ids']}\n"
        f"- canonical four-mask images: {summary['canonical_complete_images']}\n"
        f"- FIP / VPHE positives: {summary['positive_images']['fip']} / "
        f"{summary['positive_images']['vphe']}\n"
        f"- train/validation/test: {summary['split_counts']}\n"
        "- patient key / grade table / formal license file: NO / NO / NO\n\n"
        "This source is eligible only for an exploratory FIP/VPHE candidate generator. Provider masks "
        "are not local clinical truth and cannot open E049 functional intervention.\n",
        encoding="utf-8",
    )
    (run_dir / "reproduction_command.txt").write_text(
        "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python "
        "projects/P003_ophthalmic_foundation_model_validation/studies/diabetic_retinopathy/"
        "experiments/E068_grade4_algorithm_assisted_truth_bridge/src/"
        "run_grade4_algorithm_assisted_truth_bridge.py prepare-fgadr-143-9\n",
        encoding="utf-8",
    )
    return {**summary, "source_lock": source_lock}
