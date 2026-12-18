#!/usr/bin/env python3
"""Aggregate the prelocked E049 development and evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = EXPERIMENT_ROOT / "configs/sota_accuracy_first_dr_grading_locked.yaml"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required E049 artifact is missing: {path}")
    return json.loads(path.read_text())


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finalize_results(run_dir: Path) -> dict[str, Any]:
    """Create a transparent gate summary without refitting any target output."""
    config = yaml.safe_load(CONFIG_PATH.read_text())
    development = {
        track: _read_json(run_dir / f"development_summary_{track}.json")
        for track in ("ddr", "idrid", "deepdrid", "universal")
    }
    evaluation = {
        track: _read_json(run_dir / f"evaluation_summary_{track}.json")
        for track in ("ddr", "idrid", "deepdrid", "universal")
    }
    idrid_oof_path = run_dir / "evaluation_summary_idrid_oof_ensemble.json"
    if idrid_oof_path.is_file():
        evaluation["idrid_oof_ensemble"] = _read_json(idrid_oof_path)
    gates = config["performance_gates"]
    specifications = {
        "ddr_specialist": ("ddr", "ddr_test", "locked_cutpoints", gates["ddr_official_test_qwk_minimum"]),
        "idrid_specialist": ("idrid", "idrid_test", "locked_cutpoints", gates["idrid_official_test_qwk_minimum"]),
        "deepdrid_specialist_single": (
            "deepdrid", "deepdrid_evaluation", "locked_cutpoints", gates["deepdrid_single_image_qwk_minimum"]
        ),
        "deepdrid_specialist_dual": (
            "deepdrid", "deepdrid_evaluation", "dual_view_locked_cutpoints", gates["deepdrid_dual_view_qwk_minimum"]
        ),
        "ddr_universal": ("universal", "ddr_test", "locked_cutpoints", gates["ddr_official_test_qwk_minimum"]),
        "idrid_universal": ("universal", "idrid_test", "locked_cutpoints", gates["idrid_official_test_qwk_minimum"]),
        "deepdrid_universal_single": (
            "universal", "deepdrid_evaluation", "locked_cutpoints", gates["deepdrid_single_image_qwk_minimum"]
        ),
        "deepdrid_universal_dual": (
            "universal", "deepdrid_evaluation", "dual_view_locked_cutpoints", gates["deepdrid_dual_view_qwk_minimum"]
        ),
    }
    registry = []
    severe_limit = float(gates["severe_error_rate_maximum"])
    for candidate, (track, cohort, decoding, minimum_qwk) in specifications.items():
        metrics = evaluation[track]["cohorts"][cohort][decoding]
        registry.append({
            "candidate": candidate,
            "track": track,
            "cohort": cohort,
            "decoding": decoding,
            "checkpoint_sha256": development[track]["checkpoint_sha256"],
            "qwk": metrics["quadratic_weighted_kappa"],
            "minimum_qwk": float(minimum_qwk),
            "qwk_gate_pass": bool(metrics["quadratic_weighted_kappa"] >= float(minimum_qwk)),
            "severe_error_rate": metrics["severe_error_rate"],
            "maximum_severe_error_rate": severe_limit,
            "severe_error_gate_pass": bool(metrics["severe_error_rate"] <= severe_limit),
            "target_refit": evaluation[track]["target_refit"],
            "target_recalibration": evaluation[track]["target_recalibration"],
        })
    if "idrid_oof_ensemble" in evaluation:
        for decoding in ("raw_argmax", "locked_cutpoints"):
            metrics = evaluation["idrid_oof_ensemble"]["cohorts"]["idrid_test"][decoding]
            registry.append({
                "candidate": f"idrid_oof_ensemble_{decoding}",
                "track": "idrid_oof_ensemble",
                "cohort": "idrid_test",
                "decoding": decoding,
                "qwk": metrics["quadratic_weighted_kappa"],
                "minimum_qwk": float(gates["idrid_official_test_qwk_minimum"]),
                "qwk_gate_pass": bool(
                    metrics["quadratic_weighted_kappa"] >= float(gates["idrid_official_test_qwk_minimum"])
                ),
                "severe_error_rate": metrics["severe_error_rate"],
                "maximum_severe_error_rate": severe_limit,
                "severe_error_gate_pass": bool(metrics["severe_error_rate"] <= severe_limit),
                "target_refit": evaluation["idrid_oof_ensemble"]["target_refit"],
                "target_recalibration": evaluation["idrid_oof_ensemble"]["target_recalibration"],
                "independent_confirmation": False,
            })
    result = {
        "protocol_id": config["protocol_id"],
        "status": "HISTORICAL_BENCHMARK_EVALUATED",
        "primary_decoding": "development_locked_cutpoints",
        "registry": registry,
        "all_specialist_accuracy_gates_pass": all(
            row["qwk_gate_pass"] and row["severe_error_gate_pass"]
            for row in registry
            if row["candidate"] in {
                "ddr_specialist", "idrid_specialist", "deepdrid_specialist_single", "deepdrid_specialist_dual"
            }
        ),
        "independent_confirmation": False,
        "biomarker_evidence": False,
        "claim_boundary": config["claim_boundary"],
    }
    _write_json(run_dir / "performance_gate_summary.json", result)

    excluded = {"artifact_hashes.json"}
    hashes = {
        str(path.relative_to(EXPERIMENT_ROOT)): _sha256(path)
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.name not in excluded
    }
    for directory in ("src", "tests"):
        for path in sorted((EXPERIMENT_ROOT / directory).glob("*.py")):
            hashes[str(path.relative_to(EXPERIMENT_ROOT))] = _sha256(path)
    hashes[str(CONFIG_PATH.relative_to(EXPERIMENT_ROOT))] = _sha256(CONFIG_PATH)
    _write_json(run_dir / "artifact_hashes.json", hashes)
    return result
