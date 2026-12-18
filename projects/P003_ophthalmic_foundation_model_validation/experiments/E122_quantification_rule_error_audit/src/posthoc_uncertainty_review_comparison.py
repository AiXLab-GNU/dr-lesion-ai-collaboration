"""E122 amendment 14, POST HOC (2026-12-14, requested in co-author review): compare review by disagreement between the
image AI and the lesion-based DR model with review by AI uncertainty at the same review budget.

For each setting, the disagreement set D (AI call != lesion-model call) fixes the budget k = |D|. The uncertainty
baseline re-reads the k images with the lowest AI confidence (probability of the AI's own call; ties broken by
image order). Further uncertainty rankings (added the same day at the co-author's request):
  - entropy of the AI probabilities
  - temperature-scaled confidence: one temperature fitted by negative log-likelihood (log-probabilities as logits);
    FGADR per seed on the FGADR validation split, then averaged; external without retraining: the public-data AI on
    the FGADR validation split (development-site calibration); external after local refitting: cross-fitted within
    the cohort (grouped 5-fold, temperature from the other folds; local calibration)
  - ensemble disagreement (FGADR only; the public-data AI used in external data is a single model): mutual
    information between the three seeds (entropy of the mean minus mean entropy) and the variance across seeds of
    the probability of the ensemble call
Reported per setting and ranking:
  - share of AI errors found by each strategy and the difference (disagreement - uncertainty), with 95% bootstrap CI
    (image bootstrap in FGADR, cluster bootstrap in external data; 2000 samples)
  - "confident AI errors": AI errors outside the k least-confident images, i.e. errors the uncertainty baseline misses
    at this budget, and how many of them the disagreement set catches
  - referable misses (true grade >= 2 called 0 or 1 by the AI) found by each strategy
  - AI errors found by the union of both sets and its size
Settings: FGADR test (FGADR-tuned AI, expert-lesion model), MAPLES and DDR applied without retraining (public-data AI,
FGADR-trained expert-lesion model), MAPLES and DDR after local refitting (public-data AI, nested-CV out-of-fold
expert-lesion model, counts + areas, as in posthoc_external_within_cohort_lesion_model.py).
Row-level inputs stay in work/ (no redistribution);
only aggregate values are written.

Usage: python src/posthoc_uncertainty_review_comparison.py   (CPU)
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize_scalar
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posthoc_external_within_cohort_lesion_model import COH_LES, nested_oof  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "artifacts/runs/uncertainty_review_comparison_v14"
TMP = Path("work")
FG, ROW = TMP / "e122_fgadr", TMP / "e122_external"
CAND = [("LR", dict(C=c)) for c in (0.01, 0.1, 1, 10)] + [("HGB", dict(learning_rate=lr, max_depth=md)) for lr in (0.03, 0.1) for md in (2, 3, None)]
B = 2000


def mk(n, p):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **p)) if n == "LR" else HistGradientBoostingClassifier(max_iter=300, random_state=0, **p)


def feats(frame, prefix, lesions):
    return np.log1p(np.column_stack([frame[f"{prefix}{l}_{m}"].to_numpy(float) * (1e4 if m.startswith("area") else 1)
                                     for l in lesions for m in ("count_per_million_fov", "area_fraction_fov")]))


def lowest_k(score, k):
    """Mask of the k lowest scores; stable order breaks ties."""
    sel = np.zeros(len(score), bool); sel[np.argsort(score, kind="stable")[:k]] = True
    return sel


def fit_t(P, y):
    lp = np.log(np.clip(P, 1e-12, 1))

    def nll(T):
        z = lp / T; z = z - z.max(1, keepdims=True)
        return -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def scale(P, T):
    z = np.log(np.clip(P, 1e-12, 1)) / T; z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)


def entropy(P):
    return -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)


def stats(y, a, l, U, idx):
    """U: dict name -> ordering score (lower = re-read first)."""
    a, yy, ll = a[idx], y[idx], l[idx]; err = a != yy; dis = a != ll; k = int(dis.sum()); ne = max(err.sum(), 1)
    ref_miss = (yy >= 2) & (a <= 1)
    out = dict(n=len(idx), ai_errors=int(err.sum()), budget=k, budget_frac=k / len(idx), found_disagree=(err & dis).sum() / ne,
               referable_misses=int(ref_miss.sum()), ref_miss_found_disagree=int((ref_miss & dis).sum()))
    for name, s in U.items():
        sel = lowest_k(s[idx], k); conf_err = err & ~sel
        out.update({f"found_{name}": (err & sel).sum() / ne, f"diff_{name}": ((err & dis).sum() - (err & sel).sum()) / ne,
                    f"confident_errors_{name}": int(conf_err.sum()), f"caught_by_disagree_{name}": int((conf_err & dis).sum()),
                    f"ref_miss_found_{name}": int((ref_miss & sel).sum()), f"union_frac_{name}": (dis | sel).mean(),
                    f"found_union_{name}": (err & (dis | sel)).sum() / ne})
    return out


def run(name, y, a, l, U, groups, seed):
    full = stats(y, a, l, U, np.arange(len(y)))
    rng = np.random.default_rng(seed)
    uc = np.unique(groups); members = {c: np.where(groups == c)[0] for c in uc}
    keys = ["found_disagree"] + [f"found_{u}" for u in U] + [f"diff_{u}" for u in U]
    d = []
    for _ in range(B):
        s = stats(y, a, l, U, np.concatenate([members[c] for c in rng.choice(uc, len(uc))])); d.append([s[k_] for k_ in keys])
    lo, hi = np.percentile(np.array(d), [2.5, 97.5], axis=0)
    for i, k_ in enumerate(keys):
        full[f"{k_}_lo"], full[f"{k_}_hi"] = lo[i], hi[i]
    return {"setting": name, **full}


def single_model_scores(A, Tdev, Tcross=None):
    U = {"max_prob": A.max(1), "entropy": -entropy(A), "temperature_dev": scale(A, Tdev).max(1)}
    if Tcross is not None:
        U["temperature_local"] = Tcross
    return U


def main():
    rows, temps = [], {}
    # FGADR test: FGADR-tuned AI, 3 seeds
    tst = pd.read_csv(FG / "grade_from_lesions_test_probabilities.csv")
    L = tst[[f"GT (6 lesions, count+area)|p{k}" for k in range(5)]].to_numpy()
    y = tst.grade.to_numpy(); cols = [f"probability_{k}" for k in range(5)]
    seeds = sorted(p.split("seed-")[1][:8] for p in glob.glob(str(FG / "image_ai_finetune/predictions_test_seed-*.csv")))
    S, Sc = [], []
    for s in seeds:
        te = pd.read_csv(FG / f"image_ai_finetune/predictions_test_seed-{s}.csv").set_index("image_id").loc[tst.image_id]
        va = pd.read_csv(FG / f"image_ai_finetune/predictions_validation_seed-{s}.csv")
        T = fit_t(va[cols].to_numpy(), va.grade.to_numpy()); temps[f"fgadr_tuned_seed{s}"] = T
        S.append(te[cols].to_numpy()); Sc.append(scale(te[cols].to_numpy(), T))
    S = np.array(S); A = S.mean(0); a = A.argmax(1); Ac = np.mean(Sc, 0)
    U = {"max_prob": A.max(1), "entropy": -entropy(A), "temperature_dev": Ac.max(1),
         "ensemble_mutual_info": -(entropy(A) - np.mean([entropy(P) for P in S], 0)),
         "ensemble_variance": -S[:, np.arange(len(a)), a].var(0)}
    rows.append(run("FGADR test (development)", y, a, L.argmax(1), U, np.arange(len(y)), 20261214))

    # public-data AI temperature from the FGADR validation split
    sp = pd.read_csv(FG / "measurer_v08_split/fgadr_split.csv")[["image_id", "grade", "split"]]
    pub = sp.merge(pd.read_csv(FG / "fgadr_ai_predictions.csv"), on="image_id")
    pv = pub[pub.split == "validation"]; Tpub = fit_t(pv[cols].to_numpy(), pv.grade.to_numpy()); temps["public_ai_fgadr_validation"] = Tpub
    fg = sp.merge(pd.read_csv(FG / "fgadr_gt_features.csv"), on="image_id")
    tr, va = fg[fg.split == "train"], fg[fg.split == "validation"]
    man = pd.read_csv(ROW / "external_manifest.csv"); man["uid"] = man.cohort + ":" + man.image_id
    ext = man.merge(pd.read_csv(ROW / "external_gt_features.csv"), on="uid").merge(pd.read_csv(ROW / "external_ai_probabilities.csv"), on="uid")
    for coh, les in COH_LES.items():
        xtr, xva = feats(tr, "gt_", les), feats(va, "gt_", les)
        best = max(CAND, key=lambda c: cohen_kappa_score(va.grade, mk(*c).fit(xtr, tr.grade).predict(xva), weights="quadratic"))
        m = mk(*best).fit(xtr, tr.grade)
        d = ext[ext.cohort == coh].reset_index(drop=True); y = d.grade.to_numpy(); grp = d.cluster.to_numpy()
        A = d[[f"frozen_p{g}" for g in range(5)]].to_numpy(); a = A.argmax(1)
        Lt = np.zeros((len(d), 5)); cls = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
        Lt[:, cls] = m.predict_proba(feats(d, "gt_", les))
        rows.append(run(f"{coh.upper()} without retraining", y, a, Lt.argmax(1), single_model_scores(A, Tpub), grp, 20261215))
        cross = np.zeros(len(y)); ts = []
        for trn, hold in GroupKFold(5).split(A, y, grp):
            T = fit_t(A[trn], y[trn]); ts.append(T); cross[hold] = scale(A[hold], T).max(1)
        temps[f"public_ai_{coh}_local_folds"] = ts
        cache = ROW / f"posthoc_refit_oof_{coh}.npy"
        if cache.exists():
            Lo = np.load(cache)
        else:
            Lo = nested_oof(feats(d, "gt_", les), y, grp); np.save(cache, Lo)
        rows.append(run(f"{coh.upper()} local refit", y, a, Lo.argmax(1), single_model_scores(A, Tpub, cross), grp, 20261216))

    OUT.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(rows); tab.to_csv(OUT / "uncertainty_review_comparison_v01.csv", index=False)
    (OUT / "temperatures_v01.json").write_text(__import__("json").dumps(temps, indent=1))
    print(temps)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(tab.round(3).T.to_string())


if __name__ == "__main__":
    main()
