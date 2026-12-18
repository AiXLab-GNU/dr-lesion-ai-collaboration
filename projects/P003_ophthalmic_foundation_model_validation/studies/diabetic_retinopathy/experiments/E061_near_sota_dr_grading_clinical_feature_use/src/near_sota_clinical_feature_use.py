"""Locked E061 functional-use test for known DR grading lesions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, special
from sklearn.metrics import cohen_kappa_score
import torch
import yaml


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
STUDY_ROOT = EXPERIMENT_ROOT.parents[1]
PROJECT_ROOT = STUDY_ROOT.parents[1]
WORKSPACE = next(
    parent for parent in EXPERIMENT_ROOT.parents
    if (parent / "PROJECT_STRUCTURE_CODEX.md").is_file()
)
CONFIG_PATH = EXPERIMENT_ROOT / "configs/near_sota_clinical_feature_use_locked.yaml"
PROTOCOL_PATH = STUDY_ROOT / (
    "docs/experiments/E061_near_sota_dr_grading_clinical_feature_use/"
    "40_near_sota_dr_grading_clinical_feature_use_protocol_v01_ko.md"
)
E049_ROOT = EXPERIMENT_ROOT.parent / "E049_sota_accuracy_first_dr_grading"
E049_RUN = E049_ROOT / "artifacts/runs/sota_accuracy_first_dr_grading_v01"
E032_RUN = EXPERIMENT_ROOT.parent / (
    "E032_dr_grading_human_ai_feature_alignment/artifacts/runs/"
    "grade_boundary_functional_validation_v01"
)
DDR_ROOT = WORKSPACE / "resources/datasets/public_dr/ddr/extracted/DDR-dataset"
DEFAULT_RUN = EXPERIMENT_ROOT / "artifacts/runs/near_sota_clinical_feature_use_v01"
INDIVIDUAL_CONCEPTS = (
    "hemorrhage", "microaneurysm", "hard_exudate", "soft_exudate"
)
ALL_CONCEPTS = (*INDIVIDUAL_CONCEPTS, "lesion_union")
MASK_CODES = {
    "hemorrhage": "HE",
    "microaneurysm": "MA",
    "hard_exudate": "EX",
    "soft_exudate": "SE",
}
ENDPOINTS = (
    "expected_grade",
    "boundary_ge_1_log_odds",
    "boundary_ge_2_log_odds",
    "boundary_ge_3_log_odds",
    "boundary_ge_4_log_odds",
)

sys.path.insert(0, str(E049_ROOT / "src"))
from sota_accuracy_first_grading import (  # noqa: E402
    _load_selected_model,
    image_transform,
    scores_to_grade,
)


class E061Error(RuntimeError):
    """Raised when an E061 lock or input contract fails."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def endpoint_values(probability: np.ndarray) -> dict[str, float]:
    probability = np.asarray(probability, dtype=float)
    output = {"expected_grade": float(probability @ np.arange(5, dtype=float))}
    for boundary in range(1, 5):
        cumulative = float(np.clip(probability[boundary:].sum(), 1e-8, 1 - 1e-8))
        output[f"boundary_ge_{boundary}_log_odds"] = float(special.logit(cumulative))
    return output


def bh_qvalues(pvalues: np.ndarray) -> np.ndarray:
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate(
        (ranked * len(values) / np.arange(1, len(values) + 1))[::-1]
    )[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.clip(adjusted, 0, 1)
    return output


def radial_exact_area_match(
    target: np.ndarray,
    eligible: np.ndarray,
    fov: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Match target pixel count while preserving eight radial strata."""
    target, eligible, fov = map(
        lambda value: np.asarray(value, dtype=bool), (target, eligible, fov)
    )
    if not target.any():
        return np.zeros_like(target)
    yy, xx = np.indices(target.shape)
    center_y = float(yy[fov].mean())
    center_x = float(xx[fov].mean())
    radius = np.hypot(yy - center_y, xx - center_x)
    maximum = max(float(radius[fov].max()), 1.0)
    bins = np.minimum(7, np.floor(radius / maximum * 8).astype(int))
    matched = np.zeros_like(target)
    for bin_id in range(8):
        count = int((target & (bins == bin_id)).sum())
        candidates = np.flatnonzero(eligible & (bins == bin_id) & ~matched)
        take = min(count, len(candidates))
        if take:
            matched.flat[rng.choice(candidates, take, replace=False)] = True
    deficit = int(target.sum() - matched.sum())
    candidates = np.flatnonzero(eligible & ~matched)
    if len(candidates) < deficit:
        raise E061Error("insufficient non-lesion FOV pixels for exact-area control")
    if deficit:
        matched.flat[rng.choice(candidates, deficit, replace=False)] = True
    return matched


def retinal_fov(rgb: np.ndarray) -> np.ndarray:
    green = rgb[..., 1].astype(float)
    mask = green > max(5.0, float(np.quantile(green, 0.05)))
    mask = ndimage.binary_fill_holes(mask)
    labels, count = ndimage.label(mask)
    if count:
        sizes = ndimage.sum(mask, labels, range(1, count + 1))
        mask = labels == int(np.argmax(sizes) + 1)
    return np.asarray(mask, dtype=bool)


def replacement_images(rgb: np.ndarray, fov: np.ndarray) -> dict[str, np.ndarray]:
    config = load_config()
    sigma_model = float(
        config["intervention"]["gaussian_sigma_at_model_resolution"]
    )
    sigma_native = sigma_model * min(rgb.shape[:2]) / 384.0
    blurred = np.stack(
        [
            ndimage.gaussian_filter(rgb[..., channel].astype(float), sigma=sigma_native)
            for channel in range(3)
        ],
        axis=-1,
    ).clip(0, 255).astype(np.uint8)
    mean = np.rint(rgb[fov].mean(axis=0)).clip(0, 255).astype(np.uint8)
    mean_image = np.broadcast_to(mean, rgb.shape).copy()
    return {"gaussian_blur": blurred, "fov_channel_mean": mean_image}


def _grade_lookup() -> dict[str, int]:
    rows = {}
    for line in (DDR_ROOT / "DR_grading/test.txt").read_text().splitlines():
        image_name, grade = line.split()[:2]
        rows[Path(image_name).stem] = int(grade)
    return rows


def build_manifest() -> pd.DataFrame:
    grading = DDR_ROOT / "DR_grading/test"
    segmentation = DDR_ROOT / "lesion_segmentation/test"
    grade_lookup = _grade_lookup()
    grading_ids = {path.stem for path in grading.glob("*.jpg")}
    segmentation_ids = {path.stem for path in (segmentation / "image").glob("*.jpg")}
    rows = []
    for image_id in sorted(grading_ids & segmentation_ids):
        grading_path = grading / f"{image_id}.jpg"
        segmentation_path = segmentation / "image" / f"{image_id}.jpg"
        mask_paths = {
            concept: segmentation / "label" / code / f"{image_id}.tif"
            for concept, code in MASK_CODES.items()
        }
        if not all(path.is_file() for path in mask_paths.values()):
            continue
        if sha256_file(grading_path) != sha256_file(segmentation_path):
            continue
        rows.append(
            {
                "sample_id": f"ddr:test:{image_id}",
                "image_id": image_id,
                "grade": grade_lookup[image_id],
                "grading_image_path": str(grading_path.resolve()),
                "segmentation_image_path": str(segmentation_path.resolve()),
                **{
                    f"{concept}_mask_path": str(path.resolve())
                    for concept, path in mask_paths.items()
                },
            }
        )
    return pd.DataFrame(rows)


def prepare(run_dir: Path = DEFAULT_RUN) -> dict[str, Any]:
    config = load_config()
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = E049_RUN / "selected_model_ddr.pt"
    if sha256_file(checkpoint) != config["model"]["checkpoint_sha256"]:
        raise E061Error("E049 DDR checkpoint hash mismatch")
    manifest = build_manifest()
    if manifest.empty:
        raise E061Error("no byte-identical DDR test/mask intersection")
    prediction = pd.read_csv(E049_RUN / "evaluation_predictions_ddr.csv")
    missing_prediction = sorted(set(manifest.sample_id) - set(prediction.sample_id))
    nonempty = Counter()
    mask_shape_failures = []
    for row in manifest.itertuples(index=False):
        with Image.open(row.grading_image_path) as image:
            shape = np.asarray(image).shape[:2]
        for concept in INDIVIDUAL_CONCEPTS:
            with Image.open(getattr(row, f"{concept}_mask_path")) as mask_image:
                mask = np.asarray(mask_image) > 0
            if mask.shape != shape:
                mask_shape_failures.append(f"{row.sample_id}:{concept}")
            nonempty[concept] += int(mask.any())
    manifest.to_csv(run_dir / "sample_manifest.csv", index=False)
    audit = {
        "protocol_id": config["protocol_id"],
        "status": "PASS" if not missing_prediction and not mask_shape_failures else "FAIL",
        "intersection_images": int(len(manifest)),
        "byte_identical_images": int(len(manifest)),
        "grade_counts": {
            str(key): int(value)
            for key, value in sorted(Counter(manifest.grade).items())
        },
        "nonempty_mask_counts": {
            concept: int(nonempty[concept]) for concept in INDIVIDUAL_CONCEPTS
        },
        "missing_e049_predictions": missing_prediction,
        "mask_shape_failures": mask_shape_failures,
        "patient_key_available": False,
        "historically_opened_test": True,
    }
    write_json(run_dir / "input_audit.json", audit)
    source_path = Path(__file__)
    lock = {
        "protocol_id": config["protocol_id"],
        "status": "LOCKED_BEFORE_INTERVENTION_OUTCOME",
        "config_sha256": sha256_file(CONFIG_PATH),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "source_sha256": sha256_file(source_path),
        "runner_sha256": sha256_file(source_path.parent / "run_near_sota_clinical_feature_use.py"),
        "checkpoint_sha256": sha256_file(checkpoint),
        "e049_predictions_sha256": sha256_file(E049_RUN / "evaluation_predictions_ddr.csv"),
        "sample_manifest_sha256": sha256_file(run_dir / "sample_manifest.csv"),
        "input_audit_sha256": sha256_file(run_dir / "input_audit.json"),
        "concepts": list(ALL_CONCEPTS),
        "outcomes_opened_at_lock": False,
    }
    write_json(run_dir / "protocol_lock.json", lock)
    if audit["status"] != "PASS":
        raise E061Error(f"input audit failed: {audit}")
    return audit


def _verify_lock(run_dir: Path) -> dict[str, Any]:
    lock = json.loads((run_dir / "protocol_lock.json").read_text())
    checks = {
        CONFIG_PATH: lock["config_sha256"],
        PROTOCOL_PATH: lock["protocol_sha256"],
        Path(__file__): lock["source_sha256"],
        Path(__file__).parent / "run_near_sota_clinical_feature_use.py": lock["runner_sha256"],
        E049_RUN / "selected_model_ddr.pt": lock["checkpoint_sha256"],
        E049_RUN / "evaluation_predictions_ddr.csv": lock["e049_predictions_sha256"],
        run_dir / "sample_manifest.csv": lock["sample_manifest_sha256"],
        run_dir / "input_audit.json": lock["input_audit_sha256"],
    }
    changed = [str(path) for path, expected in checks.items() if sha256_file(path) != expected]
    if changed:
        raise E061Error(f"locked input changed: {changed}")
    return lock


def _load_masks(row: Any, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    masks = {}
    for concept in INDIVIDUAL_CONCEPTS:
        with Image.open(getattr(row, f"{concept}_mask_path")) as image:
            value = np.asarray(image) > 0
        if value.shape != shape:
            raise E061Error(f"mask shape mismatch: {row.sample_id}/{concept}")
        masks[concept] = value
    masks["lesion_union"] = np.logical_or.reduce(list(masks.values()))
    return masks


@torch.inference_mode()
def _predict_tensors(
    model: torch.nn.Module,
    tensors: list[torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    values = []
    model.eval()
    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[start:start + batch_size]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(batch)
            flipped = model(torch.flip(batch, dims=[3]))
            probability = (logits.softmax(1) + flipped.softmax(1)) / 2
        values.append(probability.float().cpu().numpy())
    return np.concatenate(values)


def score(run_dir: Path = DEFAULT_RUN, batch_size: int = 24) -> dict[str, Any]:
    _verify_lock(run_dir)
    if not torch.cuda.is_available():
        raise E061Error("CUDA is required for E049 parity")
    config = load_config()
    device = torch.device("cuda")
    model, checkpoint = _load_selected_model(E049_RUN, "ddr", device)
    transform = image_transform(False)
    manifest = pd.read_csv(run_dir / "sample_manifest.csv")
    rows = []
    mask_qc = []
    original_tensors: list[torch.Tensor] = []
    for image_index, row in enumerate(manifest.itertuples(index=False), start=1):
        with Image.open(row.grading_image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        fov = retinal_fov(rgb)
        masks = _load_masks(row, rgb.shape[:2])
        union = masks["lesion_union"]
        eligible = fov & ~ndimage.binary_dilation(union, iterations=1)
        replacements = replacement_images(rgb, fov)
        variants: list[tuple[str, str, str, np.ndarray]] = [
            ("original", "none", "original", rgb)
        ]
        for concept_index, concept in enumerate(ALL_CONCEPTS):
            target = masks[concept] & fov
            if not target.any():
                continue
            rng = np.random.default_rng(
                int(config["seed"]) + image_index * 100 + concept_index
            )
            matched = radial_exact_area_match(target, eligible, fov, rng)
            mask_qc.append(
                {
                    "sample_id": row.sample_id,
                    "concept": concept,
                    "target_pixels": int(target.sum()),
                    "matched_pixels": int(matched.sum()),
                    "fov_pixels": int(fov.sum()),
                    "target_fraction_fov": float(target.sum() / fov.sum()),
                    "overlap_with_lesion_union": int((matched & union).sum()),
                }
            )
            for method, replacement in replacements.items():
                variants.append(
                    (concept, method, "target", np.where(target[..., None], replacement, rgb))
                )
                variants.append(
                    (concept, method, "matched", np.where(matched[..., None], replacement, rgb))
                )
        tensors = [transform(Image.fromarray(value)) for _, _, _, value in variants]
        original_tensors.append(tensors[0])
        probabilities = _predict_tensors(model, tensors, device, batch_size)
        for (concept, method, role, _), probability in zip(variants, probabilities, strict=True):
            result = {
                "sample_id": row.sample_id,
                "image_id": row.image_id,
                "grade": int(row.grade),
                "concept": concept,
                "method": method,
                "role": role,
            }
            result.update(
                {f"probability_{grade}": float(probability[grade]) for grade in range(5)}
            )
            result.update(endpoint_values(probability))
            rows.append(result)
        print(f"e061_score={image_index}/{len(manifest)}", flush=True)
    predictions = pd.DataFrame(rows)
    embedded_original = predictions[predictions.role.eq("original")].set_index("sample_id")
    reference_batch_size = int(config["parity"]["e049_reference_batch_size"])
    original_count = len(original_tensors)
    padding_count = (-original_count) % reference_batch_size
    if bool(config["parity"]["pad_final_batch_to_reference_size"]) and padding_count:
        original_tensors.extend([original_tensors[-1]] * padding_count)
    replay_probability = _predict_tensors(
        model, original_tensors, device, reference_batch_size
    )[:original_count]
    replay = {
        row.sample_id: probability
        for row, probability in zip(manifest.itertuples(index=False), replay_probability, strict=True)
    }
    for row_index in predictions.index[predictions.role.eq("original")]:
        sample_id = predictions.at[row_index, "sample_id"]
        probability = replay[sample_id]
        for grade in range(5):
            predictions.at[row_index, f"probability_{grade}"] = float(probability[grade])
        for endpoint, value in endpoint_values(probability).items():
            predictions.at[row_index, endpoint] = value
    predictions.to_csv(run_dir / "variant_predictions.csv", index=False)
    qc = pd.DataFrame(mask_qc)
    qc.to_csv(run_dir / "mask_control_qc.csv", index=False)

    original = predictions[predictions.role.eq("original")].set_index("sample_id")
    upstream = pd.read_csv(E049_RUN / "evaluation_predictions_ddr.csv").set_index("sample_id")
    probability_columns = [f"probability_{grade}" for grade in range(5)]
    difference = np.abs(
        original[probability_columns].to_numpy(float)
        - upstream.loc[original.index, probability_columns].to_numpy(float)
    )
    embedded_difference = np.abs(
        embedded_original[probability_columns].to_numpy(float)
        - upstream.loc[embedded_original.index, probability_columns].to_numpy(float)
    )
    maximum_difference = float(difference.max())
    parity_pass = maximum_difference <= float(
        config["parity"]["maximum_probability_absolute_difference"]
    )
    expected = original.expected_grade.to_numpy(float)
    predicted_grade = scores_to_grade(expected, np.asarray(checkpoint["cutpoints"], float))
    baseline_qwk = float(
        cohen_kappa_score(
            original.grade.to_numpy(int), predicted_grade,
            labels=np.arange(5), weights="quadratic"
        )
    )
    scoring = {
        "status": "PASS" if parity_pass else "FAIL",
        "images": int(len(original)),
        "variant_rows": int(len(predictions)),
        "maximum_probability_absolute_difference_from_e049": maximum_difference,
        "embedded_variable_batch_maximum_probability_difference": float(
            embedded_difference.max()
        ),
        "e049_reference_batch_size": reference_batch_size,
        "parity_padding_count": padding_count,
        "parity_threshold": float(config["parity"]["maximum_probability_absolute_difference"]),
        "baseline_subset_qwk_locked_cutpoints": baseline_qwk,
        "exact_area_control_failures": int((qc.target_pixels != qc.matched_pixels).sum()),
        "matched_lesion_overlap_pixels": int(qc.overlap_with_lesion_union.sum()),
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
    }
    write_json(run_dir / "scoring_summary.json", scoring)
    if not parity_pass or scoring["exact_area_control_failures"] or scoring["matched_lesion_overlap_pixels"]:
        raise E061Error(f"scoring/parity gate failed: {scoring}")
    return scoring


def _bootstrap_mean(values: np.ndarray, repeats: int, seed: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = np.asarray(
        [values[rng.integers(0, len(values), len(values))].mean() for _ in range(repeats)]
    )
    return float(values.mean()), float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def _sign_flip_pvalue(values: np.ndarray, repeats: int, seed: int) -> float:
    values = np.asarray(values, dtype=float)
    observed = abs(float(values.mean()))
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(repeats):
        estimate = abs(float(np.mean(values * rng.choice((-1.0, 1.0), len(values)))))
        exceed += estimate >= observed
    return float((exceed + 1) / (repeats + 1))


def classify_concept(
    rows: pd.DataFrame,
    *,
    union_pass: bool,
    minimum_n: int,
    alpha: float,
    minimum_positive_fraction: float,
) -> str:
    if len(rows) != 2 or int(rows.nonempty_images.min()) < minimum_n:
        return "NOT_EVALUABLE"
    passed = (
        (rows.mean_specific_contrast > 0)
        & (rows.ci_low > 0)
        & (rows.qvalue < alpha)
        & (rows.positive_fraction >= minimum_positive_fraction)
    )
    if union_pass and bool(passed.all()):
        return "CONFIRMED_CURRENT_MODEL_USE"
    if bool((rows.mean_specific_contrast > 0).all()) and bool(passed.any()):
        return "SUGGESTIVE_METHOD_SENSITIVE"
    return "NOT_CONFIRMED"


def analyze(run_dir: Path = DEFAULT_RUN) -> dict[str, Any]:
    _verify_lock(run_dir)
    scoring = json.loads((run_dir / "scoring_summary.json").read_text())
    if scoring["status"] != "PASS":
        raise E061Error("score parity gate did not pass")
    config = load_config()
    prediction = pd.read_csv(run_dir / "variant_predictions.csv")
    original = prediction[prediction.role.eq("original")].set_index("sample_id")
    repeats = int(config["statistics"]["bootstrap_repeats"])
    sign_repeats = int(config["statistics"]["sign_flip_repeats"])
    seed = int(config["seed"])
    rows = []
    effects = []
    for index, ((concept, method), frame) in enumerate(
        prediction[prediction.role.isin(("target", "matched"))]
        .groupby(["concept", "method"], sort=True)
    ):
        for endpoint_index, endpoint in enumerate(ENDPOINTS):
            pivot = frame.pivot(index="sample_id", columns="role", values=endpoint).dropna()
            common_original = original.loc[pivot.index, endpoint]
            specific = pivot.matched - pivot.target
            target_delta = common_original - pivot.target
            matched_delta = common_original - pivot.matched
            mean, low, high = _bootstrap_mean(
                specific.to_numpy(float), repeats, seed + index * 20 + endpoint_index
            )
            pvalue = _sign_flip_pvalue(
                specific.to_numpy(float), sign_repeats,
                seed + 10000 + index * 20 + endpoint_index,
            )
            rows.append(
                {
                    "concept": concept,
                    "method": method,
                    "endpoint": endpoint,
                    "nonempty_images": int(len(pivot)),
                    "mean_specific_contrast": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "mean_target_delta": float(target_delta.mean()),
                    "mean_matched_delta": float(matched_delta.mean()),
                    "positive_fraction": float((specific > 0).mean()),
                    "sign_flip_p": pvalue,
                }
            )
            for sample_id in pivot.index:
                effects.append(
                    {
                        "sample_id": sample_id,
                        "concept": concept,
                        "method": method,
                        "endpoint": endpoint,
                        "specific_contrast": float(specific.loc[sample_id]),
                        "target_delta": float(target_delta.loc[sample_id]),
                        "matched_delta": float(matched_delta.loc[sample_id]),
                    }
                )
    summary = pd.DataFrame(rows)
    summary["qvalue"] = np.nan
    individual = summary.concept.isin(INDIVIDUAL_CONCEPTS)
    for (_, _), indices in summary[individual].groupby(["method", "endpoint"]).groups.items():
        summary.loc[indices, "qvalue"] = bh_qvalues(
            summary.loc[indices, "sign_flip_p"].to_numpy(float)
        )
    summary.to_csv(run_dir / "functional_effect_summary.csv", index=False)
    pd.DataFrame(effects).to_csv(run_dir / "sample_effects.csv", index=False)

    primary = summary[summary.endpoint.eq("expected_grade")]
    union = primary[primary.concept.eq("lesion_union")]
    alpha = float(config["statistics"]["alpha"])
    union_pass = len(union) == 2 and bool(
        ((union.mean_specific_contrast > 0) & (union.ci_low > 0) & (union.sign_flip_p < alpha)).all()
    )
    classifications = []
    for concept in INDIVIDUAL_CONCEPTS:
        selected = primary[primary.concept.eq(concept)]
        classifications.append(
            {
                "clinical_feature": concept,
                "clinical_role": config["concepts"][concept]["clinical_role"],
                "evidence_class": classify_concept(
                    selected,
                    union_pass=union_pass,
                    minimum_n=int(config["statistics"]["minimum_nonempty_images"]),
                    alpha=alpha,
                    minimum_positive_fraction=float(
                        config["statistics"]["minimum_positive_fraction"]
                    ),
                ),
            }
        )
    for feature in config["not_evaluable_features"]:
        classifications.append(
            {
                "clinical_feature": feature,
                "clinical_role": "direct",
                "evidence_class": "NOT_EVALUABLE",
            }
        )
    classification = pd.DataFrame(classifications)
    classification.to_csv(run_dir / "clinical_feature_evidence.csv", index=False)

    e032 = pd.read_csv(E032_RUN / "source_concept_functional_summary.csv")
    e032 = e032[
        e032.endpoint.eq("expected_grade")
        & e032.concept.isin(set(INDIVIDUAL_CONCEPTS) & set(e032.concept))
    ][["concept", "method", "mean_contrast", "ci_low", "ci_high", "qvalue"]]
    e032 = e032.rename(
        columns={column: f"e032_{column}" for column in e032.columns if column not in {"concept", "method"}}
    )
    comparison = primary[primary.concept.isin(INDIVIDUAL_CONCEPTS)].merge(
        e032, on=["concept", "method"], how="left"
    )
    comparison["positive_direction_both_models"] = (
        (comparison.mean_specific_contrast > 0) & (comparison.e032_mean_contrast > 0)
    )
    comparison.to_csv(run_dir / "cross_model_comparison.csv", index=False)

    result = {
        "protocol_id": config["protocol_id"],
        "status": "COMPLETE",
        "model": "E049 DDR specialist EfficientNetV2-S+GeM",
        "images": int(scoring["images"]),
        "positive_control_union_pass": bool(union_pass),
        "classifications": classifications,
        "confirmed_features": classification.loc[
            classification.evidence_class.eq("CONFIRMED_CURRENT_MODEL_USE"),
            "clinical_feature",
        ].tolist(),
        "suggestive_features": classification.loc[
            classification.evidence_class.eq("SUGGESTIVE_METHOD_SENSITIVE"),
            "clinical_feature",
        ].tolist(),
        "not_confirmed_features": classification.loc[
            classification.evidence_class.eq("NOT_CONFIRMED"),
            "clinical_feature",
        ].tolist(),
        "not_evaluable_features": classification.loc[
            classification.evidence_class.eq("NOT_EVALUABLE"),
            "clinical_feature",
        ].tolist(),
        "claim_level": "HISTORICAL_IMAGE_LEVEL_FUNCTIONAL_USE",
        "patient_level_independence": False,
        "external_replication": False,
        "human_ai_shared_rationale": False,
        "biomarker": False,
    }
    write_json(run_dir / "result_summary.json", result)
    return result
