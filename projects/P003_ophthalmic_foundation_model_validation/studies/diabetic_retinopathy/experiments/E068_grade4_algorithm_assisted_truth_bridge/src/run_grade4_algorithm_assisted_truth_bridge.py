#!/usr/bin/env python3
"""Run E068 Grade 4 algorithm-assisted truth bridge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grade4_algorithm_assisted_truth_bridge import (
    build_clinician_truth_bundle,
    prepare,
    sha256_file,
    validate_functional_intervention_request,
)
from fgadr_143_9_auxiliary import (
    DEFAULT_CONFIG_PATH as FGADR_143_9_CONFIG_PATH,
    DEFAULT_RUN_DIR as FGADR_143_9_RUN_DIR,
    load_fgadr_143_9_config,
    prepare_fgadr_143_9,
)
from nv_irma_segmentation import (
    audit_segmentation_manifest,
    calibrate_segmenter_thresholds,
    evaluate_segmenter,
    train_segmenter,
)
from ret_amrita_auxiliary import (
    DEFAULT_CONFIG_PATH as RET_AMRITA_CONFIG_PATH,
    DEFAULT_RUN_DIR as RET_AMRITA_RUN_DIR,
    prepare_ret_amrita_auxiliary,
    validate_ret_amrita_semantics_review,
)
from vphe_hed_style_segmentation import (
    calibrate_vphe_hed_style,
    evaluate_vphe_hed_style,
    generate_vphe_candidate_overlays,
    train_vphe_hed_style,
)


FGADR_143_9_TRAINING_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs/fgadr_143_9_candidate_segmenter_v02.yaml"
)


def _read_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str, value: dict) -> None:
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=(
            "prepare",
            "prepare-ret-amrita-auxiliary",
            "validate-ret-amrita-review",
            "prepare-fgadr-143-9",
            "train-fgadr-143-9",
            "calibrate-fgadr-143-9",
            "evaluate-fgadr-143-9",
            "train-vphe-hed-style",
            "calibrate-vphe-hed-style",
            "evaluate-vphe-hed-style",
            "generate-ddr-grade4-vphe-candidates",
            "audit-segmentation-manifest",
            "train-segmenter",
            "evaluate-segmenter",
            "promote-truth",
            "gate-intervention",
        ),
    )
    parser.add_argument("--manifest")
    parser.add_argument("--data-root")
    parser.add_argument("--checkpoint-output")
    parser.add_argument("--checkpoint")
    parser.add_argument("--evaluation-output-dir")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds-json")
    parser.add_argument("--training-seed", type=int)
    parser.add_argument("--pretrained-weights")
    parser.add_argument("--device")
    parser.add_argument("--review-json")
    parser.add_argument("--adjudication-json")
    parser.add_argument("--truth-bundle-json")
    parser.add_argument("--request-json")
    parser.add_argument("--artifact-root")
    parser.add_argument("--output-json")
    parser.add_argument("--minimum-confirmers", type=int, default=2)
    parser.add_argument("--ret-amrita-config", default=str(RET_AMRITA_CONFIG_PATH))
    parser.add_argument("--ret-amrita-review")
    parser.add_argument("--fgadr-143-9-config", default=str(FGADR_143_9_CONFIG_PATH))
    parser.add_argument(
        "--fgadr-143-9-training-config", default=str(FGADR_143_9_TRAINING_CONFIG_PATH)
    )
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.stage == "prepare":
        print(prepare())
    elif args.stage == "prepare-ret-amrita-auxiliary":
        result = prepare_ret_amrita_auxiliary(
            Path(args.ret_amrita_config),
            Path(args.output_dir) if args.output_dir else RET_AMRITA_RUN_DIR,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "validate-ret-amrita-review":
        if not args.ret_amrita_review:
            parser.error("validate-ret-amrita-review requires --ret-amrita-review")
        result = validate_ret_amrita_semantics_review(
            Path(args.ret_amrita_review), Path(args.ret_amrita_config)
        )
        if args.output_json:
            _write_json(args.output_json, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "prepare-fgadr-143-9":
        result = prepare_fgadr_143_9(
            Path(args.fgadr_143_9_config),
            Path(args.output_dir) if args.output_dir else FGADR_143_9_RUN_DIR,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "train-fgadr-143-9":
        if not args.manifest or not args.data_root or not args.checkpoint_output:
            parser.error(
                "train-fgadr-143-9 requires --manifest, --data-root, and --checkpoint-output"
            )
        training_config_path = Path(args.fgadr_143_9_training_config)
        training_protocol = load_fgadr_143_9_config(training_config_path)
        targets = tuple(training_protocol["targets"])
        locked = training_protocol["training"]
        if "seeds" in locked:
            allowed_seeds = tuple(int(value) for value in locked["seeds"])
            if args.training_seed not in allowed_seeds:
                parser.error(
                    "--training-seed must be one of the values locked in training.seeds"
                )
            training_seed = args.training_seed
        else:
            training_seed = int(locked["seed"])
        audit = audit_segmentation_manifest(
            Path(args.manifest), Path(args.data_root), targets
        )
        result = train_segmenter(
            audit,
            Path(args.data_root),
            Path(args.checkpoint_output),
            epochs=int(locked["epochs"]),
            batch_size=int(locked["batch_size"]),
            image_size=int(locked["image_size"]),
            learning_rate=float(locked["learning_rate"]),
            seed=training_seed,
            device=args.device,
            targets=targets,
            loss_name=locked["loss"],
            bce_weight=float(locked["bce_weight"]),
            tversky_weight=float(locked["tversky_weight"]),
            augment=True,
            protocol_metadata={
                "protocol_id": training_protocol["protocol_id"],
                "training_config_sha256": sha256_file(training_config_path),
            },
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "calibrate-fgadr-143-9":
        required = (args.manifest, args.data_root, args.checkpoint, args.output_json)
        if not all(required):
            parser.error(
                "calibrate-fgadr-143-9 requires --manifest, --data-root, --checkpoint, "
                "and --output-json"
            )
        protocol = load_fgadr_143_9_config(Path(args.fgadr_143_9_training_config))
        targets = tuple(protocol["targets"])
        qualification_targets = tuple(protocol.get("qualification_targets", targets))
        selection = protocol["threshold_selection"]
        gate = protocol["validation_gate"]
        audit = audit_segmentation_manifest(
            Path(args.manifest), Path(args.data_root), targets
        )
        result = calibrate_segmenter_thresholds(
            audit,
            Path(args.data_root),
            Path(args.checkpoint),
            Path(args.output_json),
            threshold_grid=tuple(float(value) for value in selection["grid"]),
            device=args.device,
            targets=targets,
            qualification_targets=qualification_targets,
            minimum_pooled_dice={
                target: float(gate["minimum_pooled_pixel_dice"][target])
                for target in qualification_targets
            },
            reject_grid_boundary=bool(gate["selected_threshold_must_not_be_grid_boundary"]),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "evaluate-fgadr-143-9":
        required = (
            args.manifest,
            args.data_root,
            args.checkpoint,
            args.evaluation_output_dir,
            args.thresholds_json,
        )
        if not all(required):
            parser.error(
                "evaluate-fgadr-143-9 requires --manifest, --data-root, --checkpoint, "
                "--evaluation-output-dir, and --thresholds-json"
            )
        protocol = load_fgadr_143_9_config(Path(args.fgadr_143_9_training_config))
        targets = tuple(protocol["targets"])
        audit = audit_segmentation_manifest(
            Path(args.manifest), Path(args.data_root), targets
        )
        threshold_result = _read_json(args.thresholds_json)
        if threshold_result.get("status") != "VALIDATION_THRESHOLDS_LOCKED_TEST_UNOPENED":
            parser.error("--thresholds-json is not a locked validation result")
        result = evaluate_segmenter(
            audit,
            Path(args.data_root),
            Path(args.checkpoint),
            Path(args.evaluation_output_dir),
            target_thresholds={
                target: float(threshold_result["thresholds"][target]) for target in targets
            },
            device=args.device,
            targets=targets,
        )
        printable = {key: value for key, value in result.items() if key != "rows"}
        print(json.dumps(printable, ensure_ascii=False, indent=2))
    elif args.stage == "train-vphe-hed-style":
        required = (
            args.manifest,
            args.data_root,
            args.checkpoint_output,
            args.pretrained_weights,
            args.training_seed,
        )
        if not all(value is not None for value in required):
            parser.error(
                "train-vphe-hed-style requires --manifest, --data-root, "
                "--checkpoint-output, --pretrained-weights, and --training-seed"
            )
        config_path = Path(args.fgadr_143_9_training_config)
        protocol = load_fgadr_143_9_config(config_path)
        locked = protocol["training"]
        if args.training_seed not in tuple(int(value) for value in locked["seeds"]):
            parser.error("--training-seed is not locked in the HED-style protocol")
        result = train_vphe_hed_style(
            Path(args.manifest),
            Path(args.data_root),
            Path(args.checkpoint_output),
            Path(args.pretrained_weights),
            seed=args.training_seed,
            epochs=int(locked["epochs"]),
            batch_size=int(locked["batch_size"]),
            crop_size=int(locked["crop_size"]),
            learning_rate=float(locked["learning_rate"]),
            weight_decay=float(locked["weight_decay"]),
            momentum=float(locked["momentum"]),
            positive_pixel_weight=float(locked["positive_pixel_weight"]),
            positive_image_sampling_weight=float(
                locked["positive_image_sampling_weight"]
            ),
            lesion_centered_crop_probability=float(
                locked["lesion_centered_crop_probability"]
            ),
            rotation_degrees=float(locked["rotation_degrees"]),
            device=args.device or "cuda",
            protocol_metadata={
                "protocol_id": protocol["protocol_id"],
                "training_config_sha256": sha256_file(config_path),
                "pretrained_weights_sha256": sha256_file(Path(args.pretrained_weights)),
            },
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "calibrate-vphe-hed-style":
        required = (args.manifest, args.data_root, args.checkpoint, args.output_json)
        if not all(required):
            parser.error(
                "calibrate-vphe-hed-style requires --manifest, --data-root, "
                "--checkpoint, and --output-json"
            )
        protocol = load_fgadr_143_9_config(Path(args.fgadr_143_9_training_config))
        selection = protocol["threshold_selection"]
        result = calibrate_vphe_hed_style(
            Path(args.manifest),
            Path(args.data_root),
            Path(args.checkpoint),
            Path(args.output_json),
            threshold_grid=tuple(float(value) for value in selection["grid"]),
            inference_size=int(selection["inference_size"]),
            device=args.device or "cuda",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "evaluate-vphe-hed-style":
        required = (
            args.manifest,
            args.data_root,
            args.checkpoint,
            args.thresholds_json,
            args.evaluation_output_dir,
        )
        if not all(required):
            parser.error(
                "evaluate-vphe-hed-style requires --manifest, --data-root, "
                "--checkpoint, --thresholds-json, and --evaluation-output-dir"
            )
        protocol = load_fgadr_143_9_config(Path(args.fgadr_143_9_training_config))
        result = evaluate_vphe_hed_style(
            Path(args.manifest),
            Path(args.data_root),
            Path(args.checkpoint),
            Path(args.thresholds_json),
            Path(args.evaluation_output_dir),
            inference_size=int(protocol["threshold_selection"]["inference_size"]),
            device=args.device or "cuda",
        )
        printable = {key: value for key, value in result.items() if key != "rows"}
        print(json.dumps(printable, ensure_ascii=False, indent=2))
    elif args.stage == "generate-ddr-grade4-vphe-candidates":
        required = (
            args.manifest,
            args.checkpoint,
            args.thresholds_json,
            args.output_dir,
        )
        if not all(required):
            parser.error(
                "generate-ddr-grade4-vphe-candidates requires --manifest, --checkpoint, "
                "--thresholds-json, and --output-dir"
            )
        protocol = load_fgadr_143_9_config(Path(args.fgadr_143_9_training_config))
        result = generate_vphe_candidate_overlays(
            Path(args.manifest),
            Path(args.checkpoint),
            Path(args.thresholds_json),
            Path(args.output_dir),
            inference_size=int(protocol["threshold_selection"]["inference_size"]),
            device=args.device or "cuda",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "audit-segmentation-manifest":
        if not args.manifest or not args.data_root:
            parser.error("audit-segmentation-manifest requires --manifest and --data-root")
        audit = audit_segmentation_manifest(Path(args.manifest), Path(args.data_root))
        printable = {key: value for key, value in audit.items() if key != "rows"}
        print(json.dumps(printable, ensure_ascii=False, indent=2))
    elif args.stage == "train-segmenter":
        if not args.manifest or not args.data_root or not args.checkpoint_output:
            parser.error(
                "train-segmenter requires --manifest, --data-root, and --checkpoint-output"
            )
        audit = audit_segmentation_manifest(Path(args.manifest), Path(args.data_root))
        result = train_segmenter(
            audit,
            Path(args.data_root),
            Path(args.checkpoint_output),
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            learning_rate=args.learning_rate,
            device=args.device,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "evaluate-segmenter":
        required = (
            args.manifest,
            args.data_root,
            args.checkpoint,
            args.evaluation_output_dir,
        )
        if not all(required):
            parser.error(
                "evaluate-segmenter requires --manifest, --data-root, --checkpoint, "
                "and --evaluation-output-dir"
            )
        audit = audit_segmentation_manifest(Path(args.manifest), Path(args.data_root))
        result = evaluate_segmenter(
            audit,
            Path(args.data_root),
            Path(args.checkpoint),
            Path(args.evaluation_output_dir),
            threshold=args.threshold,
            device=args.device,
        )
        printable = {key: value for key, value in result.items() if key != "rows"}
        print(json.dumps(printable, ensure_ascii=False, indent=2))
    elif args.stage == "promote-truth":
        required = (args.review_json, args.adjudication_json, args.artifact_root, args.output_json)
        if not all(required):
            parser.error(
                "promote-truth requires --review-json, --adjudication-json, "
                "--artifact-root, and --output-json"
            )
        bundle = build_clinician_truth_bundle(
            _read_json(args.review_json),
            _read_json(args.adjudication_json),
            Path(args.artifact_root),
            minimum_confirmers=args.minimum_confirmers,
        )
        _write_json(args.output_json, bundle)
        print(bundle["status"])
    elif args.stage == "gate-intervention":
        required = (args.truth_bundle_json, args.request_json, args.artifact_root, args.output_json)
        if not all(required):
            parser.error(
                "gate-intervention requires --truth-bundle-json, --request-json, "
                "--artifact-root, and --output-json"
            )
        manifest = validate_functional_intervention_request(
            _read_json(args.truth_bundle_json),
            _read_json(args.request_json),
            Path(args.artifact_root),
        )
        _write_json(args.output_json, manifest)
        print(manifest["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
