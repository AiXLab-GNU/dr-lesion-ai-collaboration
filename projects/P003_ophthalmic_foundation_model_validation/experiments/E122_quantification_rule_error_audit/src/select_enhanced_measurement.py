"""E122 amendment 4: choose the BRSET measurement setting per lesion on the development half only, lock it, and write
the analysis feature file.

For each lesion the eight settings (pixel threshold locked|0.95|0.97|0.99 x filtering raw|filt) are scored by the
Youden J of "count > 0" against the reference (microaneurysm: ICDR >= 1; hemorrhage, hard exudate, cotton-wool spot:
ICDR >= 2). Ties go to the stricter setting (higher threshold, then filtering on). Confirmation-half labels are not read.

Usage: select_enhanced_measurement.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

EXP = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((EXP / "configs/brset_rule_error_audit_locked.yaml").read_text())
ROW = Path(CFG["row_level_dir"])
RUN = EXP / "artifacts/runs/brset_measurement_enhanced_v01"
TARGETS = ["microaneurysm", "hemorrhage", "hard_exudate", "cotton_wool_spot"]
REF_MIN = {"microaneurysm": 1, "hemorrhage": 2, "hard_exudate": 2, "cotton_wool_spot": 2}
ORDER = [(tag, f) for tag in ["locked", "095", "097", "099"] for f in ["raw", "filt"]]  # increasing strictness


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    grid = pd.read_csv(ROW / "brset_lesion_features_enhanced_grid.csv")
    man = pd.read_csv(ROW / "brset_split_manifest.csv")[["image_id", "role", "DR_ICDR"]]
    old = pd.read_csv(ROW / "brset_lesion_features.csv")
    d = man.merge(grid, on="image_id", validate="one_to_one")
    dev = d[d.role == "development"]; dev_old = man[man.role == "development"].merge(old, on="image_id")
    sel, table = {}, []
    for t in TARGETS:
        y = (dev.DR_ICDR >= REF_MIN[t]).to_numpy(); g0 = (dev.DR_ICDR == 0).to_numpy()
        best = None
        for rank, (tag, f) in enumerate(ORDER):
            c = dev[f"{t}__{tag}__{f}__count_per_million_fov"].to_numpy(); pres = c > 0
            j = pres[y].mean() + (~pres[~y]).mean() - 1
            row = {"lesion": t, "threshold": tag, "filtering": f, "youden_j": float(j), "sensitivity": float(pres[y].mean()),
                   "grade0_presence_rate": float(pres[g0].mean()), "count_auroc": float(roc_auc_score(y, c))}
            table.append(row)
            if best is None or j >= best["youden_j"] - 1e-12:
                best = {**row, "rank": rank}
        sel[t] = best
        if t in old.columns.str.replace("_count_per_million_fov", "").tolist() or f"{t}_count_per_million_fov" in old.columns:
            c = dev_old[f"{t}_count_per_million_fov"].to_numpy(); yo = (dev_old.DR_ICDR >= REF_MIN[t]).to_numpy(); pres = c > 0
            sel[t]["v01_measurement"] = {"youden_j": float(pres[yo].mean() + (~pres[~yo]).mean() - 1),
                                         "grade0_presence_rate": float(pres[(dev_old.DR_ICDR == 0).to_numpy()].mean()), "count_auroc": float(roc_auc_score(yo, c))}
    feats = grid[["image_id"]].copy()
    for t, s in sel.items():
        for q in ["count_per_million_fov", "area_fraction_fov"]:
            feats[f"{t}_{q}"] = grid[f"{t}__{s['threshold']}__{s['filtering']}__{q}"]
    feats = feats.merge(old[["image_id", "hemorrhage_seed_dice"]], on="image_id", validate="one_to_one")  # v01 seed agreement, used for quality strata only
    out = ROW / "brset_lesion_features_enhanced.csv"; feats.to_csv(out, index=False)
    lock = {"amendment": "60_measurement_enhancement_step1_amendment_v01_ko.md", "selection_rule": "max Youden J of count>0 on development half; ties to stricter",
            "grid_file_sha256": sha(ROW / "brset_lesion_features_enhanced_grid.csv"), "selected": sel, "feature_file_sha256": sha(out)}
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "measurement_selection_locked.json").write_text(json.dumps(lock, indent=1))
    (RUN / "measurement_selection_lock_hash.json").write_text(json.dumps({"measurement_selection_locked.json": sha(RUN / "measurement_selection_locked.json")}, indent=1))
    pd.DataFrame(table).to_csv(RUN / "measurement_selection_grid_development.csv", index=False)
    print(pd.DataFrame(table).round(3).to_string()); print(json.dumps(sel, indent=1))
