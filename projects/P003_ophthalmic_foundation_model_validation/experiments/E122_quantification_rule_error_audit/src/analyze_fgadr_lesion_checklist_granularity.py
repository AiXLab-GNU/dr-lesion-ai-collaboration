"""E122 amendment 12 (post hoc exploratory; conditions fixed in the decision doc before computing):
does checklist-level lesion information (presence, count bins) combined with the image AI give the amendment-9 gain?

Levels from FGADR expert masks: C1 presence, C2 count bins (0 / 1-4 / 5-19 / >=20), C3 exact counts, C4 counts + areas
(amendment-9 GT6). Secondary: C1/C2 on the four common lesions. Classifier grid and validation-QWK selection as in
amendment 9; fixed FGADR-fine-tuned AI (3-seed mean); equal probability average; test bootstrap 2,000.

Usage: python src/analyze_fgadr_lesion_checklist_granularity.py   (CPU)
"""
import glob
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
EXP = Path(__file__).resolve().parents[1]
ROW = Path("work/e122_fgadr")
OUT = EXP / "artifacts/runs/fgadr_lesion_checklist_granularity_v12"
LES = ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate", "irma", "neovascularization"]
COMMON = LES[:4]
CAND = [("LR", dict(C=c)) for c in (0.01, 0.1, 1, 10)] + [("HGB", dict(learning_rate=lr, max_depth=md)) for lr in (0.03, 0.1) for md in (2, 3, None)]


def mk(n, p):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **p)) if n == "LR" else HistGradientBoostingClassifier(max_iter=300, random_state=0, **p)


def fq(y, p, k=5):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    e = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    return 1.0 - (w * cm).sum() / (w * e).sum()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(ROW / "measurer_v08_split/fgadr_split.csv")[["image_id", "grade", "split"]]
    d = sp.merge(pd.read_csv(ROW / "fgadr_gt_features.csv"), on="image_id")
    cnt = pd.DataFrame({l: np.rint(d[f"gt_{l}_count_per_million_fov"] * d.gt_fov_pixels / 1e6) for l in LES})
    area = pd.DataFrame({l: d[f"gt_{l}_area_fraction_fov"] for l in LES})
    bins = cnt.apply(lambda c: np.digitize(c, [1, 5, 20]))
    X = {"C1 presence (6)": (cnt[LES] > 0).astype(float).to_numpy(),
         "C2 count bins (6)": bins[LES].to_numpy(float),
         "C3 exact counts (6)": np.log1p(d[[f"gt_{l}_count_per_million_fov" for l in LES]].to_numpy(float)),
         "C4 counts + areas (6, amendment-9 GT6)": np.log1p(np.column_stack([d[f"gt_{l}_{m}"].to_numpy(float) * (1e4 if m.startswith("area") else 1)
                                                                             for l in LES for m in ("count_per_million_fov", "area_fraction_fov")])),
         "C1 presence (4 common)": (cnt[COMMON] > 0).astype(float).to_numpy(),
         "C2 count bins (4 common)": bins[COMMON].to_numpy(float)}
    idx = {s: np.where(d.split == s)[0] for s in ("train", "validation", "test")}
    y = d.grade.to_numpy()
    yt = y[idx["test"]]
    ids = d.image_id.to_numpy()[idx["test"]]
    AI = np.mean([pd.read_csv(p).set_index("image_id").loc[ids][[f"probability_{k}" for k in range(5)]].to_numpy()
                  for p in sorted(glob.glob(str(ROW / "image_ai_finetune/predictions_test_seed-2026120[456].csv")))], 0)
    a = AI.argmax(1)
    probs, chosen = {}, {}
    for name, x in X.items():
        tr, va, te = x[idx["train"]], x[idx["validation"]], x[idx["test"]]
        best = max(CAND, key=lambda c: cohen_kappa_score(y[idx["validation"]], mk(*c).fit(tr, y[idx["train"]]).predict(va), weights="quadratic"))
        probs[name] = mk(*best).fit(tr, y[idx["train"]]).predict_proba(te)
        chosen[name] = f"{best[0]} {best[1]}"
    check = fq(yt, ((probs["C4 counts + areas (6, amendment-9 GT6)"] + AI) / 2).argmax(1)) - fq(yt, a)
    assert abs(check - 0.081) < 0.002, f"C4 must reproduce amendment 9 (+0.081), got {check:+.4f}"

    def stat(P, i):
        yy, aa, l, c = yt[i], a[i], P[i].argmax(1), ((P[i] + AI[i]) / 2).argmax(1)
        aw = aa != yy
        return np.array([fq(yy, c) - fq(yy, aa), (c == yy).mean() - (aa == yy).mean(),
                         ((aw & (c == yy)).sum() - ((~aw) & (c != yy)).sum()) / len(yy)])
    rng = np.random.default_rng(20261207)
    boot = []
    while len(boot) < 2000:
        i = rng.integers(0, len(yt), len(yt))
        if len(set(yt[i])) == 5:
            boot.append(i)
    rows = []
    allidx = np.arange(len(yt))
    for name, P in probs.items():
        full = stat(P, allidx)
        B = np.array([stat(P, i) for i in boot])
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        l, c = P.argmax(1), ((P + AI) / 2).argmax(1)
        dis = a != l
        aw = a != yt
        rows.append({"level": name, "model": chosen[name], "lesion_only_qwk": fq(yt, l), "lesion_only_referable_auroc": roc_auc_score(yt >= 2, P[:, 2:].sum(1)),
                     "combined_qwk": fq(yt, c), "combined_accuracy": (c == yt).mean(),
                     "delta_qwk": full[0], "delta_qwk_lo": lo[0], "delta_qwk_hi": hi[0],
                     "delta_accuracy": full[1], "delta_accuracy_lo": lo[1], "delta_accuracy_hi": hi[1],
                     "fixed_minus_broken_per_image": full[2], "fixed_minus_broken_lo": lo[2], "fixed_minus_broken_hi": hi[2],
                     "fixed": int((aw & (c == yt)).sum()), "broken": int(((~aw) & (c != yt)).sum()),
                     "disagreement_rate": dis.mean(), "ai_error_share_in_disagreement": (aw & dis).sum() / aw.sum(),
                     "gain_share_of_c4": full[0] / check})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "lesion_checklist_granularity_v01.csv", index=False)
    info = {"ai_qwk": fq(yt, a), "ai_accuracy": float((a == yt).mean()), "c4_reproduces_amendment_9": float(check),
            "count_bins": [0, "1-4", "5-19", ">=20"],
            "bin_distribution_test": {l: np.bincount(bins[l].to_numpy()[idx["test"]], minlength=4).tolist() for l in LES}, "compute": "CPU"}
    (OUT / "lesion_checklist_granularity_summary_v01.json").write_text(json.dumps(info, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(json.dumps(info, default=float))
    print(tab.drop(columns=["model"]).round(3).to_string())
    print(tab[["level", "model"]].to_string())


if __name__ == "__main__":
    main()
