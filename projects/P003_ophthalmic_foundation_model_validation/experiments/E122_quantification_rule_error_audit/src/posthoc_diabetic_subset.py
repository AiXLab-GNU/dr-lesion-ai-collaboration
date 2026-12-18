"""E122 amendment 6, post hoc: the selected combination rules (amendments 5 and 6, no re-selection) evaluated on the
confirmation images of patients recorded as diabetic, plus referable rates by diabetes record and the share of AI
referrals in non-diabetic patients. Aggregates only -> artifacts/runs/brset_clinical_record_combination_v05/posthoc_*.

Usage: posthoc_diabetic_subset.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

EXP = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], "evaluate", "configs/brset_feature_combination_locked.yaml"]; sys.path.insert(0, str(EXP / "src"))
import combine_ai_lesion_features as C  # noqa: E402

rows, rates = [], {}
for cfg in ["brset_feature_combination_locked.yaml", "brset_clinical_record_combination_locked.yaml", "brset_clinical_record_only_combination_locked.yaml"]:
    C.CFG = yaml.safe_load(open(EXP / "configs" / cfg)); C.OUT = EXP / "artifacts/runs" / C.CFG["run_id"]
    d = C.data(); dev, con = d[d.role == "development"].reset_index(drop=True), d[d.role == "confirmation"].reset_index(drop=True)
    sel = json.loads((C.OUT / "combination_selection.json").read_text())["selection"]; s = {"AI": con.expected_grade.to_numpy(), **C.fit_scores(dev, con)}
    lab = pd.read_csv(C.E.PROJECT / "resources/datasets/public_dr/brset/label_brset.csv")[["image_id", "diabetes"]].rename(columns={"diabetes": "dm"})
    con = con.merge(lab, on="image_id", how="left"); dmk = (con.dm.str.lower() == "yes").to_numpy(); y = con.y.to_numpy()
    rng = np.random.default_rng(20261119); pats = con[dmk].patient_id.unique(); g = {p: np.where((con.patient_id == p).to_numpy() & dmk)[0] for p in pats}
    idx = [np.concatenate([g[p] for p in rng.choice(pats, len(pats))]) for _ in range(2000)]; dm = np.where(dmk)[0]
    for m in ("accuracy", "balanced_accuracy"):
        th = sel[m]["thresholds"]; ai = C.calls("K0", s, th); fin = C.calls(sel[m]["selected"], s, th); v = lambda c, i: C.score(y[i], c[i], m)
        b = [v(fin, i) - v(ai, i) for i in idx]
        rows.append({"run": C.CFG["run_id"], "metric": m, "population": "diabetic_only", "n_images": int(dmk.sum()), "ai": v(ai, dm), "combination": v(fin, dm),
                     "delta": v(fin, dm) - v(ai, dm), "ci_low": float(np.percentile(b, 2.5)), "ci_high": float(np.percentile(b, 97.5)), "changed": int((ai != fin)[dm].sum())})
        if cfg.startswith("brset_clinical_record_combination") and m == "balanced_accuracy":
            rates = {"referable_rate_non_diabetic": float(y[~dmk].mean()), "n_non_diabetic": int((~dmk).sum()), "referable_rate_diabetic": float(y[dmk].mean()),
                     "n_diabetic": int(dmk.sum()), "ai_positive": int(ai.sum()), "ai_positive_non_diabetic": int((ai[~dmk]).sum())}
out = EXP / "artifacts/runs/brset_clinical_record_combination_v05"
pd.DataFrame(rows).to_csv(out / "posthoc_diabetic_subset.csv", index=False); (out / "posthoc_diabetes_rates.json").write_text(json.dumps(rates, indent=1))
print(pd.DataFrame(rows).round(4).to_string()); print(rates)
