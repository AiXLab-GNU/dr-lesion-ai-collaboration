"""E068 Grade 4 algorithm-assisted clinical-truth bridge."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, label
import yaml


REPOSITORY_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "PROJECT_STRUCTURE_CODEX.md").is_file()
)
EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = EXPERIMENT_ROOT / "configs/grade4_algorithm_assisted_truth_bridge.yaml"
PROTOCOL_PATH = (
    REPOSITORY_ROOT
    / "projects/P003_ophthalmic_foundation_model_validation/studies/diabetic_retinopathy/"
    "docs/experiments/E068_grade4_algorithm_assisted_truth_bridge/"
    "40_grade4_algorithm_assisted_truth_bridge_protocol_v01_ko.md"
)
DEFAULT_RUN = EXPERIMENT_ROOT / "artifacts/runs/input_readiness_v01"
SAMPLE_NUMBER_RE = re.compile(r"IDRiD_(\d+)")


class E068Error(RuntimeError):
    """Raised when the Grade 4 candidate-bridge contract fails."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def decode_unified_mask(path: Path, label_ids: dict[str, int]) -> dict[str, np.ndarray]:
    values = np.asarray(Image.open(path).convert("L"))
    known = set(label_ids.values())
    unknown = set(np.unique(values).tolist()) - known
    if unknown:
        raise E068Error(f"unknown unified-mask values in {path.name}: {sorted(unknown)}")
    return {name: values == value for name, value in label_ids.items()}


def _idrid_image_map(directory: Path) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for path in directory.iterdir():
        match = SAMPLE_NUMBER_RE.search(path.name)
        if path.is_file() and match:
            result[int(match.group(1))] = path
    return result


def audit_refined_idrid(root: Path, label_ids: dict[str, int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    expected = {"Train": 54, "Test": 27}
    for split, expected_count in expected.items():
        images = _idrid_image_map(root / split / "Images")
        labels = _idrid_image_map(root / split / "Labels")
        if len(images) != expected_count or len(labels) != expected_count:
            raise E068Error(f"Refined IDRiD {split} count mismatch: {len(images)}/{len(labels)}")
        if set(images) != set(labels):
            raise E068Error(f"Refined IDRiD {split} image-label IDs differ")
        for number in sorted(images):
            image_path, label_path = images[number], labels[number]
            with Image.open(image_path) as image:
                image_size = image.size
            with Image.open(label_path) as target:
                label_size = target.size
            if image_size != label_size or image_size != (1024, 1024):
                raise E068Error(f"Refined IDRiD geometry mismatch: IDRiD_{number:02d}")
            masks = decode_unified_mask(label_path, label_ids)
            record: dict[str, Any] = {
                "sample_id": f"IDRiD_{number:02d}",
                "provider_split": split.lower(),
                "image_path": image_path.relative_to(REPOSITORY_ROOT).as_posix(),
                "label_path": label_path.relative_to(REPOSITORY_ROOT).as_posix(),
                "image_sha256": sha256_file(image_path),
                "label_sha256": sha256_file(label_path),
            }
            for concept, mask in masks.items():
                record[f"{concept}_pixels"] = int(mask.sum())
                record[f"{concept}_present"] = bool(mask.any())
            records.append(record)

    advanced = ("neovascularization", "irma", "vitreous_hemorrhage")
    summary = {
        "images": len(records),
        "split_counts": {
            split: sum(row["provider_split"] == split for row in records)
            for split in ("train", "test")
        },
        "advanced_positive_images": {
            concept: sum(bool(row[f"{concept}_present"]) for row in records)
            for concept in advanced
        },
        "advanced_test_positive_images": {
            concept: sum(
                row["provider_split"] == "test" and bool(row[f"{concept}_present"])
                for row in records
            )
            for concept in advanced
        },
    }
    return records, summary


def audit_maples(root: Path) -> dict[str, Any]:
    folders = {
        "neovascularization": "Neovascularization",
        "hemorrhage": "Hemorrhages",
        "vessel": "Vessels",
        "optic_disc": "OpticDisc",
    }
    summary: dict[str, Any] = {"split_counts": {}, "positive_images": {}}
    for split in ("train", "test"):
        split_root = root / split
        reference = sorted((split_root / "Vessels").glob("*.png"))
        summary["split_counts"][split] = len(reference)
        for concept, folder in folders.items():
            masks = sorted((split_root / folder).glob("*.png"))
            if len(masks) != len(reference):
                raise E068Error(f"MAPLES {split}/{concept} count mismatch")
            positive = 0
            for path in masks:
                positive += bool(np.asarray(Image.open(path).convert("L")).max())
            summary["positive_images"].setdefault(concept, {})[split] = positive
    summary["images"] = sum(summary["split_counts"].values())
    return summary


def derive_nv_site_masks(
    neovascularization: np.ndarray,
    optic_disc: np.ndarray,
    max_distance_disc_diameters: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    nv = np.asarray(neovascularization, dtype=bool)
    disc = np.asarray(optic_disc, dtype=bool)
    if nv.shape != disc.shape or nv.ndim != 2:
        raise E068Error("NV and optic-disc masks must be same-shape 2D arrays")
    if not disc.any():
        raise E068Error("optic-disc mask is empty")
    if max_distance_disc_diameters < 0:
        raise E068Error("NVD distance threshold must be non-negative")

    disc_diameter = 2.0 * math.sqrt(float(disc.sum()) / math.pi)
    threshold_pixels = max_distance_disc_diameters * disc_diameter
    distance_from_disc = distance_transform_edt(~disc)
    components, component_count = label(nv)
    nvd = np.zeros_like(nv)
    nve = np.zeros_like(nv)
    rows: list[dict[str, Any]] = []
    for component_id in range(1, component_count + 1):
        component = components == component_id
        minimum_distance = float(distance_from_disc[component].min())
        candidate_site = "nvd" if minimum_distance <= threshold_pixels else "nve"
        (nvd if candidate_site == "nvd" else nve)[component] = True
        rows.append(
            {
                "component_id": component_id,
                "pixels": int(component.sum()),
                "minimum_distance_pixels": minimum_distance,
                "minimum_distance_disc_diameters": minimum_distance / disc_diameter,
                "candidate_site": candidate_site,
                "clinical_truth": False,
            }
        )
    if np.any(nvd & nve) or not np.array_equal(nvd | nve, nv):
        raise E068Error("NVD/NVE partition failed")
    return nvd, nve, rows


def extract_hemorrhage_component_features(
    hemorrhage: np.ndarray,
    vessel: np.ndarray,
    retina: np.ndarray | None = None,
    *,
    minimum_component_pixels: int = 16,
    vessel_proximity_pixels: int = 2,
    high_area_fraction: float = 0.001,
    medium_area_fraction: float = 0.0002,
    high_elongation: float = 3.0,
    vessel_contact_fraction: float = 0.05,
) -> list[dict[str, Any]]:
    """Measure HE components and assign unvalidated clinician-review priority.

    The returned priority is workflow triage, not a retinal-layer diagnosis.
    """
    he = np.asarray(hemorrhage, dtype=bool)
    vessels = np.asarray(vessel, dtype=bool)
    retinal = np.ones_like(he) if retina is None else np.asarray(retina, dtype=bool)
    if he.ndim != 2 or he.shape != vessels.shape or he.shape != retinal.shape:
        raise E068Error("hemorrhage, vessel, and retina masks must be same-shape 2D arrays")
    if minimum_component_pixels < 1 or vessel_proximity_pixels < 0:
        raise E068Error("hemorrhage component thresholds must be non-negative")
    retinal_pixels = int(retinal.sum())
    if retinal_pixels == 0:
        raise E068Error("retina mask is empty")

    vessel_neighbourhood = (
        vessels
        if vessel_proximity_pixels == 0
        else binary_dilation(vessels, iterations=vessel_proximity_pixels)
    )
    components, component_count = label(he)
    rows: list[dict[str, Any]] = []
    for component_id in range(1, component_count + 1):
        component = components == component_id
        pixels = int(component.sum())
        if pixels < minimum_component_pixels:
            continue
        coordinates = np.argwhere(component)
        height = int(coordinates[:, 0].max() - coordinates[:, 0].min() + 1)
        width = int(coordinates[:, 1].max() - coordinates[:, 1].min() + 1)
        if len(coordinates) > 1:
            eigenvalues = np.linalg.eigvalsh(np.cov(coordinates, rowvar=False))
            elongation = math.sqrt(float(eigenvalues[-1]) / max(float(eigenvalues[0]), 1e-12))
        else:
            elongation = 1.0
        boundary = component & ~binary_erosion(component)
        area_fraction = pixels / retinal_pixels
        contact_fraction = float((component & vessel_neighbourhood).sum()) / pixels
        vessel_overlap_fraction = float((component & vessels).sum()) / pixels
        if area_fraction >= high_area_fraction or (
            elongation >= high_elongation and contact_fraction >= vessel_contact_fraction
        ):
            priority = "high"
        elif area_fraction >= medium_area_fraction or contact_fraction >= vessel_contact_fraction:
            priority = "medium"
        else:
            priority = "low"
        rows.append(
            {
                "component_id": component_id,
                "pixels": pixels,
                "retinal_area_fraction": area_fraction,
                "bbox_height": height,
                "bbox_width": width,
                "elongation": elongation,
                "boundary_fraction": float(boundary.sum()) / pixels,
                "vessel_contact_fraction": contact_fraction,
                "vessel_overlap_fraction": vessel_overlap_fraction,
                "layer_candidate": "unresolved_requires_clinician",
                "review_priority": priority,
                "clinical_truth": False,
            }
        )
    return rows


def validate_candidate_review(document: dict[str, Any]) -> dict[str, Any]:
    allowed = {"not_reviewed", "accepted", "corrected", "rejected", "uncertain"}
    if document.get("clinical_truth_status") != "NOT_CLINICAL_TRUTH":
        raise E068Error("browser candidate review cannot promote clinical truth")
    annotations = document.get("annotations", [])
    corrected_concepts = {
        item.get("lesion_id") for item in annotations if isinstance(item, dict)
    }
    candidates = document.get("algorithm_candidates")
    if not isinstance(candidates, dict):
        raise E068Error("algorithm_candidates must be an object")
    for concept, value in candidates.items():
        if not isinstance(value, dict) or value.get("review_status") not in allowed:
            raise E068Error(f"invalid candidate review status: {concept}")
        if value.get("review_status") == "corrected" and concept not in corrected_concepts:
            raise E068Error(f"corrected candidate requires manual annotation: {concept}")
        if value.get("promoted_to_clinical_truth") is not False:
            raise E068Error(f"candidate truth promotion must remain false: {concept}")
    return document


def _safe_existing_file(root: Path, relative_path: str) -> Path:
    root = root.resolve()
    path = (root / relative_path).resolve()
    if path != root and root not in path.parents:
        raise E068Error("path escapes the approved root")
    if not path.is_file():
        raise E068Error(f"required file does not exist: {relative_path}")
    return path


def build_clinician_truth_bundle(
    review_document: dict[str, Any],
    adjudication: dict[str, Any],
    mask_root: Path,
    *,
    minimum_confirmers: int = 2,
) -> dict[str, Any]:
    """Create truth provenance only after independent retina-specialist confirmation."""
    validate_candidate_review(review_document)
    if adjudication.get("status") != "CONFIRMED":
        raise E068Error("adjudication status must be CONFIRMED")
    adjudication_id = adjudication.get("adjudication_id")
    source_image_sha256 = adjudication.get("source_image_sha256")
    source_image_size = adjudication.get("source_image_size")
    if not isinstance(adjudication_id, str) or not adjudication_id:
        raise E068Error("adjudication_id is required")
    if not isinstance(source_image_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", source_image_sha256
    ):
        raise E068Error("source_image_sha256 must be a lowercase SHA-256")
    if (
        not isinstance(source_image_size, list)
        or len(source_image_size) != 2
        or not all(isinstance(value, int) and value > 0 for value in source_image_size)
    ):
        raise E068Error("source_image_size must be [width, height]")
    confirmers = adjudication.get("confirmed_by")
    if not isinstance(confirmers, list):
        raise E068Error("confirmed_by must be a list")
    reviewer_ids = {
        item.get("reviewer_id")
        for item in confirmers
        if isinstance(item, dict)
        and item.get("role") == "retina_specialist"
        and item.get("signature")
        and item.get("signed_at")
    }
    reviewer_ids.discard(None)
    if len(reviewer_ids) < minimum_confirmers:
        raise E068Error(f"at least {minimum_confirmers} signed retina specialists are required")
    concepts = adjudication.get("concepts")
    if not isinstance(concepts, dict):
        raise E068Error("adjudication concepts must be an object")

    items: list[dict[str, Any]] = []
    for concept, candidate in review_document["algorithm_candidates"].items():
        status = candidate["review_status"]
        if status not in {"accepted", "corrected"}:
            continue
        decision = concepts.get(concept)
        if not isinstance(decision, dict) or decision.get("decision") != "confirmed":
            raise E068Error(f"accepted/corrected candidate lacks confirmation: {concept}")
        relative_mask = decision.get("mask_path")
        expected_hash = decision.get("mask_sha256")
        if not isinstance(relative_mask, str) or not isinstance(expected_hash, str):
            raise E068Error(f"confirmed mask provenance is incomplete: {concept}")
        mask_path = _safe_existing_file(mask_root, relative_mask)
        actual_hash = sha256_file(mask_path)
        if actual_hash != expected_hash:
            raise E068Error(f"confirmed mask hash mismatch: {concept}")
        with Image.open(mask_path) as mask_image:
            if list(mask_image.size) != source_image_size:
                raise E068Error(f"confirmed mask geometry mismatch: {concept}")
            if not np.asarray(mask_image.convert("L"), dtype=np.uint8).any():
                raise E068Error(f"confirmed mask is empty: {concept}")
        if status == "corrected" and decision.get("mask_origin") != "clinician_corrected":
            raise E068Error(f"corrected mask origin is invalid: {concept}")
        items.append(
            {
                "concept": concept,
                "review_status": status,
                "mask_path": relative_mask,
                "mask_sha256": actual_hash,
                "mask_origin": decision.get("mask_origin", "algorithm_accepted"),
                "clinical_truth": True,
            }
        )
    if not items:
        raise E068Error("no clinician-confirmed masks are eligible for truth promotion")
    return {
        "schema_version": 1,
        "status": "CLINICIAN_CONFIRMED_TRUTH",
        "sample_id": adjudication.get("sample_id"),
        "source_image_sha256": source_image_sha256,
        "source_image_size": source_image_size,
        "adjudication_id": adjudication_id,
        "confirmed_reviewer_ids": sorted(reviewer_ids),
        "browser_review_sha256": sha256_json(review_document),
        "items": items,
    }


def validate_functional_intervention_request(
    truth_bundle: dict[str, Any],
    request: dict[str, Any],
    artifact_root: Path,
) -> dict[str, Any]:
    """Fail closed unless intervention inputs are clinician-confirmed and immutable."""
    if truth_bundle.get("status") != "CLINICIAN_CONFIRMED_TRUTH":
        raise E068Error("functional intervention requires clinician-confirmed truth")
    if len(set(truth_bundle.get("confirmed_reviewer_ids", []))) < 2:
        raise E068Error("functional intervention requires two confirmed retina specialists")
    bundle_hash = sha256_json(truth_bundle)
    if request.get("truth_bundle_sha256") != bundle_hash:
        raise E068Error("truth bundle hash mismatch")
    if set(request.get("fills", [])) != {"gaussian_blur", "fov_mean"}:
        raise E068Error("functional intervention requires both prespecified fills")
    checkpoint_path = _safe_existing_file(artifact_root, request.get("checkpoint_path", ""))
    if sha256_file(checkpoint_path) != request.get("checkpoint_sha256"):
        raise E068Error("grading checkpoint hash mismatch")

    truth_items = {item["concept"]: item for item in truth_bundle.get("items", [])}
    requested_concepts = request.get("concepts")
    if not isinstance(requested_concepts, list) or not requested_concepts:
        raise E068Error("at least one intervention concept is required")
    selected: list[dict[str, Any]] = []
    for concept in requested_concepts:
        item = truth_items.get(concept)
        if not item or item.get("clinical_truth") is not True:
            raise E068Error(f"intervention concept lacks confirmed truth: {concept}")
        mask_path = _safe_existing_file(artifact_root, item["mask_path"])
        if sha256_file(mask_path) != item["mask_sha256"]:
            raise E068Error(f"intervention mask hash mismatch: {concept}")
        selected.append(item)
    return {
        "schema_version": 1,
        "status": "READY_FOR_FUNCTIONAL_INTERVENTION",
        "sample_id": truth_bundle.get("sample_id"),
        "truth_bundle_sha256": bundle_hash,
        "checkpoint_path": request["checkpoint_path"],
        "checkpoint_sha256": request["checkpoint_sha256"],
        "fills": sorted(request["fills"]),
        "concepts": requested_concepts,
        "masks": selected,
        "requires_exact_area_control": True,
        "requires_original_prediction_parity": True,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise E068Error(f"cannot write empty table: {path.name}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(run_dir: Path = DEFAULT_RUN) -> dict[str, Any]:
    config = load_config()
    refined_root = REPOSITORY_ROOT / config["inputs"]["refined_idrid_root"]
    maples_root = REPOSITORY_ROOT / config["inputs"]["maples_root"]
    fgadr_root = REPOSITORY_ROOT / config["inputs"]["fgadr_full_root"]
    records, refined = audit_refined_idrid(refined_root, config["label_ids"])
    maples = audit_maples(maples_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(run_dir / "refined_idrid_manifest.csv", records)

    hemorrhage_rows: list[dict[str, Any]] = []
    triage_config = config["hemorrhage_layer_triage"]
    for row in records:
        masks = decode_unified_mask(
            REPOSITORY_ROOT / row["label_path"], config["label_ids"]
        )
        features = extract_hemorrhage_component_features(
            masks["hemorrhage"],
            masks["vessel"],
            masks["retina"],
            minimum_component_pixels=triage_config["minimum_component_pixels"],
            vessel_proximity_pixels=triage_config["vessel_proximity_pixels"],
            high_area_fraction=triage_config["high_area_fraction"],
            medium_area_fraction=triage_config["medium_area_fraction"],
            high_elongation=triage_config["high_elongation"],
            vessel_contact_fraction=triage_config["vessel_contact_fraction"],
        )
        hemorrhage_rows.extend({"sample_id": row["sample_id"], **item} for item in features)
    _write_csv(run_dir / "hemorrhage_component_triage.csv", hemorrhage_rows)

    by_id = {row["sample_id"]: row for row in records}
    nv_site_rows: list[dict[str, Any]] = []
    portal_samples: list[dict[str, Any]] = []
    for requested in config["portal_reference_replay_samples"]:
        sample_id = requested["sample_id"]
        row = by_id[sample_id]
        mask_path = REPOSITORY_ROOT / row["label_path"]
        masks = decode_unified_mask(mask_path, config["label_ids"])
        site_summary: dict[str, int] = {}
        if masks["neovascularization"].any():
            nvd, nve, component_rows = derive_nv_site_masks(
                masks["neovascularization"],
                masks["optic_disc"],
                config["nv_site_rule"]["nvd_max_distance_from_disc_margin_disc_diameters"],
            )
            site_summary = {"nvd_pixels": int(nvd.sum()), "nve_pixels": int(nve.sum())}
            nv_site_rows.extend({"sample_id": sample_id, **item} for item in component_rows)
        portal_samples.append(
            {
                "sample_id": sample_id,
                "provider_split": row["provider_split"],
                "concepts": requested["concepts"],
                "candidate_kind": "expert_reference_replay_for_wiring_only",
                "clinical_truth_status": "NOT_CLINICAL_TRUTH_IN_BROWSER",
                **site_summary,
            }
        )

    _write_csv(run_dir / "nv_site_reference_replay.csv", nv_site_rows)
    _write_json(run_dir / "portal_reference_replay_manifest.json", {"samples": portal_samples})
    full_fgadr_available = fgadr_root.is_dir()
    training_gate = {
        "status": "READY" if full_fgadr_available else "BLOCKED_FULL_FGADR_NOT_AVAILABLE",
        "full_fgadr_available": full_fgadr_available,
        "refined_idrid_advanced_test_positive": refined["advanced_test_positive_images"],
        "refined_idrid_is_primary_performance_target": False,
        "maples_is_primary_performance_target": False,
    }
    summary = {
        "protocol_id": config["protocol_id"],
        "status": "INPUT_READINESS_COMPLETE_BRIDGE_IMPLEMENTATION_ACTIVE",
        "refined_idrid": refined,
        "maples": maples,
        "hemorrhage_layer_triage": {
            "components": len(hemorrhage_rows),
            "images": len({row["sample_id"] for row in hemorrhage_rows}),
            "review_priority_counts": {
                priority: sum(row["review_priority"] == priority for row in hemorrhage_rows)
                for priority in ("high", "medium", "low")
            },
            "output_is_layer_truth": False,
        },
        "training_gate": training_gate,
        "algorithm_candidate_is_clinical_truth": False,
    }
    _write_json(run_dir / "input_readiness.json", summary)
    lock = {
        "protocol_id": config["protocol_id"],
        "status": "LOCKED_BEFORE_MODEL_FITTING",
        "lock_scope": "model_fitting_candidate_evaluation_and_truth_promotion",
        "readiness_outcomes_opened_at_lock": True,
        "hashes": {
            "config": sha256_file(CONFIG_PATH),
            "protocol": sha256_file(PROTOCOL_PATH),
            "source": sha256_file(Path(__file__)),
            "segmenter_source": sha256_file(Path(__file__).with_name("nv_irma_segmentation.py")),
            "runner_source": sha256_file(
                Path(__file__).with_name("run_grade4_algorithm_assisted_truth_bridge.py")
            ),
            "refined_train_archive": "e1d19eb415bea20c9d812276499e1f2b",
            "refined_test_archive": "47b3e3d51edee912cd05bd61f66307cf",
        },
    }
    _write_json(run_dir / "protocol_lock.json", lock)
    return summary
