#!/usr/bin/env python3
"""Five-fold IDRiD ensemble required by the locked E049 OOF contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from sota_accuracy_first_grading import (
    CONFIG,
    CONFIG_PATH,
    EXPERIMENT_ROOT,
    LABELS,
    DRGrader,
    fit_qwk_cutpoints,
    hybrid_loss,
    infer,
    load_initial_model,
    make_loader,
    metric_summary,
    require_cuda,
    scores_to_grade,
    seed_everything,
    sha256_file,
    write_json,
)


FOLDS = 5


def _idrid_development(run_dir: Path) -> pd.DataFrame:
    audit = json.loads((run_dir / "input_audit.json").read_text())
    if audit["status"] != "PASS":
        raise RuntimeError("E049 input audit is not PASS")
    frame = pd.read_csv(run_dir / "grading_manifest.csv", keep_default_na=False)
    return frame[frame.cohort_id.eq("idrid_train") & frame.exclusion_reason.eq("")].reset_index(drop=True)


def _split(frame: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=int(CONFIG["seed"]))
    splits = list(splitter.split(frame, frame.grade))
    train_index, validation_index = splits[fold]
    return frame.iloc[train_index].copy(), frame.iloc[validation_index].copy()


def train_fold(run_dir: Path, fold: int) -> dict:
    frame = _idrid_development(run_dir)
    training, validation = _split(frame, fold)
    assignments = pd.concat([
        training.assign(development_role="train", fold=fold),
        validation.assign(development_role="validation", fold=fold),
    ])
    assignments.to_csv(run_dir / f"idrid_oof_assignments_fold_{fold}.csv", index=False)
    device = require_cuda()
    seed_everything(int(CONFIG["seed"]) + fold)
    model = load_initial_model().to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": float(CONFIG["development"]["backbone_lr"])},
        {"params": list(model.avg_pool.parameters()) + list(model.classifier.parameters()), "lr": float(CONFIG["development"]["classifier_lr"])},
    ], weight_decay=float(CONFIG["development"]["weight_decay"]))
    epochs = int(CONFIG["development"]["max_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    batch_size = int(CONFIG["development"]["batch_size"])
    accumulation = int(CONFIG["development"]["accumulation_steps"])
    patience = int(CONFIG["development"]["early_stopping_patience"])
    remaining = patience
    best_key = (-np.inf, -np.inf)
    best_state = None
    best_epoch = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        seen = 0
        loader = make_loader(training, True, batch_size, int(CONFIG["seed"]) + 100 * fold + epoch)
        for step, (images, labels, _) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, _ = hybrid_loss(model(images), labels)
            (loss / accumulation).backward()
            if step % accumulation == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach()) * len(labels)
            seen += len(labels)
        scheduler.step()
        predictions = infer(model, validation, device, batch_size)
        metrics = metric_summary(predictions)
        key = (metrics["quadratic_weighted_kappa"], metrics["exact_grade_accuracy"])
        history.append({"epoch": epoch, "train_loss": total_loss / seen, "metrics": metrics})
        print(json.dumps({"fold": fold, **history[-1]}, ensure_ascii=False), flush=True)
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
        raise RuntimeError(f"No valid state for IDRiD fold {fold}")
    model.load_state_dict(best_state)
    predictions = infer(model, validation, device, batch_size)
    predictions["fold"] = fold
    checkpoint_path = run_dir / f"selected_model_idrid_oof_fold_{fold}.pt"
    torch.save({
        "state_dict": best_state,
        "fold": fold,
        "best_epoch": best_epoch,
        "protocol_id": CONFIG["protocol_id"],
        "config_sha256": sha256_file(CONFIG_PATH),
    }, checkpoint_path)
    predictions.to_csv(run_dir / f"idrid_oof_predictions_fold_{fold}.csv", index=False)
    write_json(run_dir / f"idrid_oof_history_fold_{fold}.json", history)
    summary = {
        "fold": fold,
        "best_epoch": best_epoch,
        "training_rows": len(training),
        "validation_rows": len(validation),
        "raw_metrics": metric_summary(predictions),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "target_rows_used": 0,
    }
    write_json(run_dir / f"idrid_oof_summary_fold_{fold}.json", summary)
    return summary


def lock_oof(run_dir: Path) -> dict:
    frame = _idrid_development(run_dir)
    predictions = pd.concat([
        pd.read_csv(run_dir / f"idrid_oof_predictions_fold_{fold}.csv")
        for fold in range(FOLDS)
    ], ignore_index=True)
    if len(predictions) != len(frame) or predictions.sample_id.nunique() != len(frame):
        raise RuntimeError("IDRiD OOF predictions do not cover each development image exactly once")
    probability = predictions[[f"probability_{label}" for label in LABELS]].to_numpy(float)
    cutpoints = fit_qwk_cutpoints(predictions.grade.to_numpy(int), probability @ LABELS, int(CONFIG["seed"]))
    checkpoint_hashes = {
        str(fold): sha256_file(run_dir / f"selected_model_idrid_oof_fold_{fold}.pt")
        for fold in range(FOLDS)
    }
    predictions.to_csv(run_dir / "development_predictions_idrid_oof_ensemble.csv", index=False)
    result = {
        "status": "DEVELOPMENT_LOCKED_BEFORE_OOF_ENSEMBLE_EVALUATION",
        "folds": FOLDS,
        "development_rows": len(predictions),
        "raw_metrics": metric_summary(predictions),
        "qwk_optimized_metrics": metric_summary(predictions, cutpoints),
        "cutpoints": cutpoints.tolist(),
        "checkpoint_sha256": checkpoint_hashes,
        "target_rows_used": 0,
        "temporal_note": "OOF implementation correction completed after the historical target had been opened; not independent confirmation.",
    }
    write_json(run_dir / "development_lock_idrid_oof_ensemble.json", result)
    return result


@torch.inference_mode()
def evaluate_oof(run_dir: Path) -> dict:
    lock = json.loads((run_dir / "development_lock_idrid_oof_ensemble.json").read_text())
    frame = pd.read_csv(run_dir / "grading_manifest.csv", keep_default_na=False)
    target = frame[frame.cohort_id.eq("idrid_test") & frame.exclusion_reason.eq("")].copy()
    device = require_cuda()
    probability_columns = [f"probability_{label}" for label in LABELS]
    fold_predictions = []
    for fold in range(FOLDS):
        path = run_dir / f"selected_model_idrid_oof_fold_{fold}.pt"
        if sha256_file(path) != lock["checkpoint_sha256"][str(fold)]:
            raise RuntimeError(f"IDRiD OOF fold {fold} checkpoint changed after lock")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = DRGrader().to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        prediction = infer(model, target, device, int(CONFIG["development"]["batch_size"]))
        fold_predictions.append(prediction[probability_columns].to_numpy(float))
    result_frame = target[["sample_id", "cohort_id", "dataset", "group_id", "eye_group_id", "image_id", "grade"]].copy()
    averaged = np.mean(fold_predictions, axis=0)
    for index, column in enumerate(probability_columns):
        result_frame[column] = averaged[:, index]
    cutpoints = np.asarray(lock["cutpoints"], dtype=float)
    result_frame["threshold_predicted_grade"] = scores_to_grade(averaged @ LABELS, cutpoints)
    result_frame.to_csv(run_dir / "evaluation_predictions_idrid_oof_ensemble.csv", index=False)
    result = {
        "track": "idrid_oof_ensemble",
        "cohorts": {"idrid_test": {
            "raw_argmax": metric_summary(result_frame),
            "locked_cutpoints": metric_summary(result_frame, cutpoints),
        }},
        "target_refit": 0,
        "target_recalibration": 0,
        "target_selected_ensemble_weight": 0,
        "independent_confirmation": False,
    }
    write_json(run_dir / "evaluation_summary_idrid_oof_ensemble.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train-fold", "lock", "evaluate"])
    parser.add_argument("--run-id", default="sota_accuracy_first_dr_grading_v01")
    parser.add_argument("--fold", type=int, choices=range(FOLDS))
    args = parser.parse_args()
    run_dir = EXPERIMENT_ROOT / "artifacts/runs" / args.run_id
    if args.stage == "train-fold":
        if args.fold is None:
            parser.error("--fold is required for train-fold")
        result = train_fold(run_dir, args.fold)
    elif args.stage == "lock":
        result = lock_oof(run_dir)
    else:
        result = evaluate_oof(run_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
