"""CLI for E061 near-SOTA clinical-feature functional-use analysis."""

from __future__ import annotations

import argparse

from near_sota_clinical_feature_use import analyze, prepare, score


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "score", "analyze"))
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.stage == "prepare":
        result = prepare()
    elif args.stage == "score":
        result = score(batch_size=args.batch_size)
    else:
        result = analyze()
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

