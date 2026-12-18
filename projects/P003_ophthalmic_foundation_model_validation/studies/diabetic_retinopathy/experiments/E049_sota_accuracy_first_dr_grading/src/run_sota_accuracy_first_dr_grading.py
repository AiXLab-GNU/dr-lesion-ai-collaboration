#!/usr/bin/env python3
"""Command-line entry point for E049."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finalize_sota_accuracy_first_grading import finalize_results
from sota_accuracy_first_grading import EXPERIMENT_ROOT, audit_inputs, evaluate_track, train_track


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["audit", "smoke", "develop", "evaluate", "finalize"])
    parser.add_argument("--run-id", default="sota_accuracy_first_dr_grading_v01")
    parser.add_argument("--track", choices=["universal", "ddr", "idrid", "deepdrid"], default="universal")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = EXPERIMENT_ROOT / "artifacts/runs" / args.run_id
    if args.stage == "audit":
        result = audit_inputs(run_dir)
    elif args.stage == "smoke":
        result = train_track(run_dir, args.track, max_epochs=args.max_epochs or 1, limit=args.limit or 90)
    elif args.stage == "develop":
        result = train_track(run_dir, args.track, max_epochs=args.max_epochs, limit=args.limit)
    elif args.stage == "evaluate":
        result = evaluate_track(run_dir, args.track)
    else:
        result = finalize_results(run_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
