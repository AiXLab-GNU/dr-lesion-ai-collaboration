"""E122 amendment 11, POST HOC (after the pre-specified P1 verdict 'not replicated'): separate annotation-style transfer
from the independent-grader (upper-bound) explanation.

Within each external cohort, the lesion classifier is refitted by cluster-grouped nested cross-validation (outer 5-fold
StratifiedGroupKFold repeated 10 times; inner grouped 4-fold selection over the amendment-9 grid) on the expert-mask
features (counts + areas) and, separately, on presence only (amendment-12 checklist C1). Out-of-fold probabilities
(mean over repeats) are combined with the frozen E049 by equal average. Cluster bootstrap 2,000 for delta QWK,
delta accuracy and the disagreement flag (AI accuracy when agreeing minus when disagreeing; added 2026-12-08 with the
disagreement rate and the share of AI errors inside disagreement). If the within-cohort model gains while the FGADR-transferred one loses, the failure is transfer, not
the absence of information in independently annotated lesions.

Usage: python src/posthoc_external_within_cohort_lesion_model.py   (CPU)
"""
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("OMP_NUM_THREADS", "1")
from joblib import Parallel, delayed  # noqa: E402

warnings.filterwarnings("ignore")
EXP = Path(__file__).resolve().parents[1]
ROW = Path("work/e122_external")
RUN = EXP / "artifacts/runs/external_lesion_ai_replication_v11"
COH_LES = {"maples": ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate", "neovascularization"],
           "ddr": ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate"]}
CAND = [("LR", dict(C=c)) for c in (0.01, 0.1, 1, 10)] + [("HGB", dict(learning_rate=lr, max_depth=md)) for lr in (0.03, 0.1) for md in (2, 3, None)]


def mk(n, p):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **p)) if n == "LR" else HistGradientBoostingClassifier(max_iter=300, random_state=0, **p)


def fq(y, p, k=5):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    e = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    return 1.0 - (w * cm).sum() / (w * e).sum()


def proba_full(model, X, classes):
    P = np.zeros((len(X), 5)); P[:, classes] = model.predict_proba(X); return P


def one_repeat(X, y, groups, r):
    oof = np.zeros((len(y), 5))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=r).split(X, y, groups):
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=100 + r).split(X[tr], y[tr], groups[tr]))

        def score(c):
            pred = np.zeros(len(tr), int)
            for a, b in inner:
                pred[b] = mk(*c).fit(X[tr][a], y[tr][a]).predict(X[tr][b])
            return fq(y[tr], pred)
        best = max(CAND, key=score)
        m = mk(*best).fit(X[tr], y[tr])
        oof[te] = proba_full(m, X[te], m.classes_ if hasattr(m, "classes_") else m[-1].classes_)
    return oof


def nested_oof(X, y, groups, repeats=10):
    return np.mean(Parallel(n_jobs=repeats)(delayed(one_repeat)(X, y, groups, r) for r in range(repeats)), 0)


def main():
    m = pd.read_csv(ROW / "external_manifest.csv"); m["uid"] = m.cohort + ":" + m.image_id
    d0 = m.merge(pd.read_csv(ROW / "external_gt_features.csv"), on="uid").merge(pd.read_csv(ROW / "external_ai_probabilities.csv"), on="uid")
    res = pd.read_csv(RUN / "external_replication_results_v01.csv")
    rng = np.random.default_rng(20261207); rows = []
    for coh, les in COH_LES.items():
        d = d0[d0.cohort == coh].reset_index(drop=True); y = d.grade.to_numpy(); grp = d.cluster.to_numpy()
        A = d[[f"frozen_p{k}" for k in range(5)]].to_numpy(); a = A.argmax(1)
        feats = {"counts + areas": np.log1p(np.column_stack([d[f"gt_{l}_{mm}"].to_numpy(float) * (1e4 if mm.startswith("area") else 1)
                                                             for l in les for mm in ("count_per_million_fov", "area_fraction_fov")])),
                 "presence only (checklist C1)": np.column_stack([(d[f"gt_{l}_count_per_million_fov"] > 0).astype(float) for l in les])}
        uc = np.unique(grp); members = {c: np.where(grp == c)[0] for c in uc}
        boots = [np.concatenate([members[c] for c in rng.choice(uc, len(uc))]) for _ in range(2000)]
        for name, X in feats.items():
            L = nested_oof(X, y, grp); c = ((L + A) / 2).argmax(1); l = L.argmax(1)

            def st(i):
                ok, di = a[i] == y[i], a[i] != l[i]
                flag = ok[~di].mean() - ok[di].mean() if di.any() and (~di).any() else np.nan
                return np.array([fq(y[i], c[i]) - fq(y[i], a[i]), (c[i] == y[i]).mean() - (a[i] == y[i]).mean(), flag])
            full = st(np.arange(len(y))); B = np.array([st(i) for i in boots]); lo, hi = np.nanpercentile(B, [2.5, 97.5], axis=0)
            aw, dis = a != y, a != l
            rows.append({"cohort": coh, "lesion_model": f"within-cohort nested CV, {name}", "n": len(y), "ai_qwk": fq(y, a), "lesion_only_qwk": fq(y, l),
                         "combined_qwk": fq(y, c), "delta_qwk": full[0], "delta_qwk_lo": lo[0], "delta_qwk_hi": hi[0],
                         "delta_accuracy": full[1], "delta_accuracy_lo": lo[1], "delta_accuracy_hi": hi[1],
                         "fixed": int((aw & (c == y)).sum()), "broken": int(((~aw) & (c != y)).sum()),
                         "ai_acc_agree": (a == y)[~dis].mean(), "ai_acc_disagree": (a == y)[dis].mean() if dis.any() else np.nan,
                         "flag_agree_minus_disagree": full[2], "flag_lo": lo[2], "flag_hi": hi[2],
                         "ai_errors": int(aw.sum()), "disagreement_rate": dis.mean(), "ai_error_share_in_disagreement": (aw & dis).sum() / max(aw.sum(), 1),
                         **{f"grade{g}_fixed_broken": f"{int((aw & (c == y) & (y == g)).sum())}/{int(((~aw) & (c != y) & (y == g)).sum())}" for g in range(5)}})
        pre = res[(res.cohort == coh) & (res.ai == "frozen") & (res.lesions == "expert")].iloc[0]
        rows.append({"cohort": coh, "lesion_model": "FGADR-transferred (pre-specified P1, for reference)", "n": int(pre.n), "ai_qwk": pre.ai_qwk,
                     "lesion_only_qwk": pre.lesion_only_qwk, "combined_qwk": pre.combined_qwk, "delta_qwk": pre.P1_delta_qwk, "delta_qwk_lo": pre.P1_lo,
                     "delta_qwk_hi": pre.P1_hi, "delta_accuracy": pre.P3_fixed_minus_broken_per_image, "delta_accuracy_lo": pre.P3_lo,
                     "delta_accuracy_hi": pre.P3_hi, "fixed": int(pre.fixed), "broken": int(pre.broken), "ai_acc_agree": pre.ai_acc_agree, "ai_acc_disagree": pre.ai_acc_disagree,
                     "flag_agree_minus_disagree": pre.P2_acc_agree_minus_disagree, "flag_lo": pre.P2_lo, "flag_hi": pre.P2_hi,
                     "ai_errors": int(pre.ai_errors), "disagreement_rate": pre.disagreement_rate, "ai_error_share_in_disagreement": pre.ai_error_share_in_disagreement})
    t = pd.DataFrame(rows); t.to_csv(RUN / "posthoc_within_cohort_lesion_model_v01.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.drop(columns=[c for c in t if c.endswith("_fixed_broken")]).round(3).to_string())
    print(t[["cohort", "lesion_model"] + [c for c in t if c.endswith("_fixed_broken")]].to_string())


if __name__ == "__main__":
    main()
