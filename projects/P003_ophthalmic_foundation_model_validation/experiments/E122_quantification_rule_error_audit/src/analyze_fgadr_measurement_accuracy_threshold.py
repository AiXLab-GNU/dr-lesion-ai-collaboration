"""E122 amendment 10 (pre-specified exploratory, fixed before computation): measurement-accuracy threshold.

FGADR ground-truth lesion features are degraded image-lesion cell by cell with probability s (count and area together):
  arm A (realistic)   -> the v08 measurement of the same image
  arm B (independent) -> the ground truth of a random other image in the same split
on train, validation and test alike. Per replicate the lesion classifier is re-selected (amendment-9 grid, validation QWK)
and combined with the fixed FGADR-fine-tuned AI (3-seed mean) by equal probability average. Accuracy axis: mean
presence kappa / count Spearman vs ground truth on test. Outcome: delta QWK (combination - AI) and secondary metrics;
CI by test-image bootstrap of the replicate mean.

Usage: python src/analyze_fgadr_measurement_accuracy_threshold.py [--replicates N] [--jobs J]   (CPU; tabular models only)
Config: configs/fgadr_measurement_accuracy_threshold_locked.yaml. Row-level outputs stay in /tmp; summary to
artifacts/runs/fgadr_measurement_accuracy_threshold_v10/.
"""
import argparse
import glob
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
EXP = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((EXP / "configs/fgadr_measurement_accuracy_threshold_locked.yaml").read_text())
ROW = Path(CFG["row_level_dir"])
OUT = EXP / "artifacts/runs" / CFG["run_id"]
LES = CFG["lesions"]
MET = CFG["features"]
CAND = [("LR", dict(C=c)) for c in CFG["lesion_classifier"]["candidates"]["LR_C"]] + [
    ("HGB", dict(learning_rate=lr, max_depth=md))
    for lr in CFG["lesion_classifier"]["candidates"]["HGB_learning_rate"]
    for md in CFG["lesion_classifier"]["candidates"]["HGB_max_depth"]]


def make_model(name, params):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **params))
    return HistGradientBoostingClassifier(max_iter=CFG["lesion_classifier"]["candidates"]["HGB_max_iter"], random_state=0, **params)


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic")


def fast_qwk(y, p, k=5):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    n = cm.sum()
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    e = np.outer(cm.sum(1), cm.sum(0)) / n
    return 1.0 - (w * cm).sum() / (w * e).sum()


def load():
    sp = pd.read_csv(ROW / CFG["split"])[["image_id", "grade", "split"]]
    gt = pd.read_csv(ROW / "fgadr_gt_features.csv")
    v8 = pd.read_csv(ROW / "fgadr_measurer_v08_features.csv")
    d = sp.merge(gt, on="image_id").merge(v8[["image_id"] + [f"{l}_{m}" for l in LES for m in MET]], on="image_id")
    G = {s: np.stack([d.loc[d.split == s, [f"gt_{l}_{m}" for m in MET]].to_numpy(float) for l in LES], 1) for s in ("train", "validation", "test")}
    A = {s: np.stack([d.loc[d.split == s, [f"{l}_{m}" for m in MET]].to_numpy(float) for l in LES], 1) for s in ("train", "validation", "test")}
    Y = {s: d.loc[d.split == s, "grade"].to_numpy() for s in ("train", "validation", "test")}
    ids = {s: d.loc[d.split == s, "image_id"].to_numpy() for s in ("train", "validation", "test")}

    def ai(split):
        ps = [pd.read_csv(p).set_index("image_id").loc[ids[split]][[f"probability_{k}" for k in range(5)]].to_numpy()
              for p in sorted(glob.glob(str(ROW / f"image_ai_finetune/predictions_{split}_seed-2026120[456].csv")))]
        assert len(ps) == 3
        return np.mean(ps, 0)
    return G, A, Y, ai("test"), ids


def to_x(F):  # F: n x lesion x (count, area) -> log1p with area x 1e4, same column order as amendment 9
    return np.log1p(F * np.array([1.0, 1e4])).reshape(len(F), -1)


def degrade(G, A, s, arm, rng):
    out = {}
    for split, g in G.items():
        f = g.copy()
        if s > 0:
            m = rng.random(g.shape[:2]) < s
            if arm == "A":
                src = A[split]
            else:
                src = np.stack([g[rng.permutation(len(g)), j] for j in range(g.shape[1])], 1)
            f[m] = src[m]
        out[split] = f
    return out


def replicate(G, A, Y, s, arm, seed):
    rng = np.random.default_rng(seed)
    F = degrade(G, A, s, arm, rng)
    Xtr, Xva, Xte = to_x(F["train"]), to_x(F["validation"]), to_x(F["test"])
    best = max(CAND, key=lambda c: qwk(Y["validation"], make_model(*c).fit(Xtr, Y["train"]).predict(Xva)))
    P = make_model(*best).fit(Xtr, Y["train"]).predict_proba(Xte)
    g, f = G["test"][:, :, 0], F["test"][:, :, 0]
    kap = []
    for j in range(len(LES)):
        a, b = g[:, j] > 0, f[:, j] > 0
        kap.append(1.0 if (a == b).all() else cohen_kappa_score(a, b))
    rho = [spearmanr(g[:, j], f[:, j]).correlation if np.std(f[:, j]) > 0 and np.std(g[:, j]) > 0 else np.nan for j in range(len(LES))]
    return dict(s=s, arm=arm, seed=seed, model=f"{best[0]} {best[1]}", P=P, kappa=np.array(kap), rho=np.array(rho))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=CFG["degradation"]["replicates"])
    ap.add_argument("--jobs", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    G, A, Y, AI, ids = load()
    y = Y["test"]
    S = CFG["degradation"]["mixing_fraction"]
    seed0 = CFG["degradation"]["seed"]
    jobs = []
    for arm in ("A", "B"):
        for i, s in enumerate(S):
            deterministic = s == 0 or (arm == "A" and s == 1.0)
            if s == 0 and arm == "B":
                continue  # identical to arm A s=0; shared below
            n = 1 if deterministic else args.replicates
            jobs += [(s, arm, seed0 + 100000 * (arm == "B") + 1000 * i + r) for r in range(n)]
    res = Parallel(n_jobs=args.jobs, verbose=5)(delayed(replicate)(G, A, Y, s, arm, sd) for s, arm, sd in jobs)
    base = [r for r in res if r["s"] == 0]
    res += [dict(r, arm="B") for r in base]
    np.savez_compressed(ROW / "measurement_accuracy_threshold_v10_replicates.npz",
                        P=np.stack([r["P"] for r in res]), s=[r["s"] for r in res], arm=[r["arm"] for r in res],
                        seed=[r["seed"] for r in res], kappa=np.stack([r["kappa"] for r in res]), rho=np.stack([r["rho"] for r in res]),
                        image_id=ids["test"])
    a = AI.argmax(1)
    q_ai = fast_qwk(y, a)
    rng = np.random.default_rng(seed0)
    boot = []
    while len(boot) < CFG["inference"]["bootstrap"]:
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 5:
            boot.append(i)
    rows = []
    for arm in ("A", "B"):
        for s in S:
            R = [r for r in res if r["arm"] == arm and r["s"] == s]
            C = np.stack([((r["P"] + AI) / 2).argmax(1) for r in R])
            L = np.stack([r["P"].argmax(1) for r in R])

            def stat(idx):
                yy, aa = y[idx], a[idx]
                aw = aa != yy
                out = []
                for c, l in zip(C[:, idx], L[:, idx]):
                    dis = aa != l
                    out.append([fast_qwk(yy, c) - fast_qwk(yy, aa), (c == yy).mean() - (aa == yy).mean(),
                                (aw & dis).sum() / max(aw.sum(), 1), ((aw & (c == yy)).sum() - ((~aw) & (c != yy)).sum()) / len(yy)])
                return np.mean(out, 0)
            full = stat(np.arange(len(y)))
            B = np.array([stat(i) for i in boot])
            lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
            kap = np.stack([r["kappa"] for r in R])
            rho = np.stack([r["rho"] for r in R])
            rows.append(dict(arm=arm, s=s, replicates=len(R), mean_presence_kappa=kap.mean(), mean_count_spearman=np.nanmean(rho),
                             **{f"kappa_{l}": v for l, v in zip(LES, kap.mean(0))},
                             lesion_only_qwk=np.mean([fast_qwk(y, l) for l in L]),
                             combined_qwk=np.mean([fast_qwk(y, c) for c in C]),
                             delta_qwk=full[0], delta_qwk_lo=lo[0], delta_qwk_hi=hi[0],
                             delta_accuracy=full[1], delta_accuracy_lo=lo[1], delta_accuracy_hi=hi[1],
                             ai_error_share_in_disagreement=full[2], fixed_minus_broken_per_image=full[3],
                             fixed_minus_broken_lo=lo[3], fixed_minus_broken_hi=hi[3],
                             selected_models=pd.Series([r["model"] for r in R]).value_counts().to_dict()))
            print(f"arm {arm} s {s:.1f} kappa {kap.mean():.3f} dQWK {full[0]:+.3f} ({lo[0]:+.3f}~{hi[0]:+.3f})", flush=True)
    tab = pd.DataFrame(rows)
    tab.drop(columns=["selected_models"]).to_csv(OUT / "measurement_accuracy_threshold_curve_v01.csv", index=False)
    summary = {"ai_qwk": q_ai}
    for arm in ("A", "B"):
        t = tab[tab.arm == arm].sort_values("s")
        rho_s = spearmanr(t.s, t.delta_qwk).correlation
        ok = t[t.delta_qwk_lo > 0]
        thr = ok.loc[ok.s.idxmax()] if len(ok) else None
        summary[arm] = {"Q1_spearman_s_vs_delta_qwk": rho_s, "Q1_holds": bool(rho_s < 0),
                        "Q3_largest_s_with_ci_lower_gt_0": None if thr is None else float(thr.s),
                        "Q3_mean_presence_kappa_at_threshold": None if thr is None else float(thr.mean_presence_kappa),
                        "endpoint_s0": float(t.delta_qwk.iloc[0]), "endpoint_s1": float(t.delta_qwk.iloc[-1])}
    summary["Q2_arm_A_reproduces_amendment_9"] = bool(abs(summary["A"]["endpoint_s0"] - 0.081) < 0.002 and abs(summary["A"]["endpoint_s1"] + 0.003) < 0.002)
    grid = np.linspace(0.2, 0.8, 61)
    interp = {}
    for arm in ("A", "B"):
        t = tab[tab.arm == arm].sort_values("mean_presence_kappa")
        if t.mean_presence_kappa.min() <= 0.2 and t.mean_presence_kappa.max() >= 0.8:
            interp[arm] = np.interp(grid, t.mean_presence_kappa, t.delta_qwk)
    summary["Q4_mean_B_minus_A_at_matched_kappa_0.2_0.8"] = float(np.mean(interp["B"] - interp["A"])) if len(interp) == 2 else None
    summary["Q4_note"] = None if len(interp) == 2 else "kappa range 0.2-0.8 not covered by both arms; reported on the common range instead"
    if len(interp) < 2:
        lo_k = max(tab[tab.arm == x].mean_presence_kappa.min() for x in "AB")
        hi_k = min(tab[tab.arm == x].mean_presence_kappa.max() for x in "AB")
        if hi_k > lo_k:
            g2 = np.linspace(lo_k, hi_k, 61)
            ia = {x: np.interp(g2, tab[tab.arm == x].sort_values("mean_presence_kappa").mean_presence_kappa,
                               tab[tab.arm == x].sort_values("mean_presence_kappa").delta_qwk) for x in "AB"}
            summary["Q4_common_kappa_range"] = [float(lo_k), float(hi_k)]
            summary["Q4_mean_B_minus_A_on_common_range"] = float(np.mean(ia["B"] - ia["A"]))
    summary.update(seconds=round(time.time() - t0), replicates=args.replicates, jobs=args.jobs, compute="CPU",
                   config_sha256=__import__("hashlib").sha256((EXP / "configs/fgadr_measurement_accuracy_threshold_locked.yaml").read_bytes()).hexdigest(),
                   selected_models={f"{r.arm} {r.s}": r.selected_models for r in tab.itertuples()})
    (OUT / "measurement_accuracy_threshold_summary_v01.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "selected_models"}, indent=1, default=float))


if __name__ == "__main__":
    main()
