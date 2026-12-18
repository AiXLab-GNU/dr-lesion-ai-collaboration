"""E122 amendment 13 (decision 60_lesion_model_data_efficiency_amendment, fixed before computation): data efficiency of the
lesion-based DR model (expert marks L1, checklist presence L2, UAE lesion measurer L3) vs the fine-tuned image AI on FGADR,
10 grade-stratified draws per training size, plus an external secondary on MAPLES-DR x Messidor-2 (independent graders).

Usage: python src/analyze_fgadr_data_efficiency.py   (CPU; needs the amendment-13 image-AI predictions from finetune_fgadr_image_ai.py)
Config: configs/fgadr_data_efficiency_locked.yaml. Row-level inputs/outputs stay in
work/e122_fgadr/ (FGADR: non-commercial research use, no redistribution).
Summary output: artifacts/runs/fgadr_data_efficiency_v13/.
"""
import hashlib, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

EXP = Path(__file__).resolve().parents[1]
CFG_PATH = EXP / "configs/fgadr_data_efficiency_locked.yaml"; CFG = yaml.safe_load(CFG_PATH.read_text())
ROW = Path(CFG["row_level_dir"]); EXT = ROW.parent / "e122_external"
RUN = EXP / "artifacts/runs" / CFG["run_id"]; RUN.mkdir(parents=True, exist_ok=True)
OUT = ROW / "data_efficiency_v13"; OUT.mkdir(exist_ok=True)
LES = ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate", "irma", "neovascularization"]
SIZES = CFG["train_sizes"]; DRAWS = [20261209 + r for r in range(CFG["draws"]["count"])]
cand = [("LR", dict(C=c)) for c in (0.01, 0.1, 1, 10)] + [("HGB", dict(learning_rate=lr, max_depth=md)) for lr in (0.03, 0.1) for md in (2, 3, None)]
mk = lambda n, p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **p)) if n == "LR" else HistGradientBoostingClassifier(max_iter=300, random_state=0, **p)
fq = lambda y, p: cohen_kappa_score(y, p, weights="quadratic")


def num(frame, pre, les):
    return np.log1p(np.column_stack([frame[f"{pre}{l}_{m}"].to_numpy(float) * (1e4 if m.startswith("area") else 1)
                                     for l in les for m in ("count_per_million_fov", "area_fraction_fov")]))


def metrics(y, P):
    return {"qwk": fq(y, P.argmax(1)), "referable_auroc": roc_auc_score(y >= 2, P[:, 2:].sum(1)), "any_dr_auroc": roc_auc_score(y >= 1, P[:, 1:].sum(1))}


def full_proba(model, X, k=5):
    P = np.zeros((len(X), k)); P[:, model.classes_] = model.predict_proba(X); return P


# ---------- FGADR ----------
sp = pd.read_csv(ROW / CFG["split"])[["image_id", "grade", "split"]]
d = sp.merge(pd.read_csv(ROW / "fgadr_gt_features.csv"), on="image_id") \
      .merge(pd.read_csv(ROW / "fgadr_measurer_v08_features.csv").add_prefix("v8_").rename(columns={"v8_image_id": "image_id"}), on="image_id")
tr0, va, te = [d[d.split == s].reset_index(drop=True) for s in ("train", "validation", "test")]
ARMS = {"L1_expert_marks": lambda f: num(f, "gt_", LES),
        "L2_checklist": lambda f: (f[[f"gt_{l}_count_per_million_fov" for l in LES]].to_numpy(float) > 0).astype(float),
        "L3_uae_measurer": lambda f: num(f, "v8_", LES)}
yte = te.grade.to_numpy(); rows, PROB = [], {}
for n in SIZES:
    for r, ds in enumerate(DRAWS if n < 1290 else [None]):
        tr = tr0 if ds is None else train_test_split(tr0, train_size=n, stratify=tr0.grade, random_state=ds)[0]
        for arm, fx in ARMS.items():
            best = max(cand, key=lambda c: fq(va.grade, mk(*c).fit(fx(tr), tr.grade).predict(fx(va))))
            P = full_proba(mk(*best).fit(fx(tr), tr.grade), fx(te)); PROB[(arm, n, r)] = P
            rows.append({"model": arm, "n": n, "draw": r, "choice": f"{best[0]} {best[1]}", **metrics(yte, P)})
        if ds is None:
            for s in (20261204, 20261205, 20261206):
                a = pd.read_csv(ROW / f"image_ai_finetune/predictions_test_seed-{s}.csv").set_index("image_id").loc[te.image_id]
                P = a[[f"probability_{k}" for k in range(5)]].to_numpy(); PROB[("AI", n, s)] = P
                rows.append({"model": "AI", "n": n, "draw": s, "choice": "finetune full", **metrics(yte, P)})
        else:
            f = ROW / f"image_ai_finetune/predictions_test_n{n}_draw-{ds}_seed-20261204.csv"
            a = pd.read_csv(f).set_index("image_id").loc[te.image_id]
            P = a[[f"probability_{k}" for k in range(5)]].to_numpy(); PROB[("AI", n, r)] = P
            meta = json.loads((RUN / f"finetune_n{n}_draw-{ds}_seed-20261204.json").read_text())
            rows.append({"model": "AI", "n": n, "draw": r, "choice": f"epoch {meta['best_epoch']} gpu {meta['cuda_visible_devices']}", **metrics(yte, P)})
fr = pd.read_csv(ROW / "fgadr_ai_predictions.csv").set_index("image_id").loc[te.image_id]
P0 = fr[[f"probability_{k}" for k in range(5)]].to_numpy(); PROB[("AI", 0, 0)] = P0
rows.append({"model": "AI", "n": 0, "draw": 0, "choice": "3-set AI (no FGADR training)", **metrics(yte, P0)})
R = pd.DataFrame(rows); R.to_csv(RUN / "fgadr_data_efficiency_per_draw.csv", index=False)

S = R.groupby(["model", "n"]).agg(**{f"{m}_{s}": (m, f) for m in ("qwk", "referable_auroc", "any_dr_auroc")
                                     for s, f in (("mean", "mean"), ("p2.5", lambda x: np.percentile(x, 2.5)), ("p97.5", lambda x: np.percentile(x, 97.5)))},
                                  draws=("qwk", "size")).reset_index()
S.to_csv(RUN / "fgadr_data_efficiency_summary.csv", index=False)

rng = np.random.default_rng(20261213)
boots = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
pair, eff = [], {}
for arm in ARMS:
    full_mean = S[(S.model == arm) & (S.n == 1290)].qwk_mean.item()
    eff[arm] = next((n for n in SIZES if S[(S.model == arm) & (S.n == n)].qwk_mean.item() >= 0.95 * full_mean), None)
    for n in SIZES:
        keys = range(len(DRAWS)) if n < 1290 else [0]
        Lm = np.mean([PROB[(arm, n, r)] for r in keys], 0)
        Am = np.mean([PROB[("AI", n, k)] for k in (range(len(DRAWS)) if n < 1290 else (20261204, 20261205, 20261206))], 0)
        dq = [R[(R.model == arm) & (R.n == n) & (R.draw == r)].qwk.item() - R[(R.model == "AI") & (R.n == n) & (R.draw == r)].qwk.item() for r in keys] if n < 1290 else \
             [R[(R.model == arm) & (R.n == n)].qwk.mean() - R[(R.model == "AI") & (R.n == n)].qwk.mean()]
        bd = np.array([fq(yte[i], Lm[i].argmax(1)) - fq(yte[i], Am[i].argmax(1)) for i in boots])
        pair.append({"model": arm, "n": n, "mean_draw_qwk_diff_vs_ai": float(np.mean(dq)), "draws_with_diff_gt0": int(np.sum(np.array(dq) > 0)),
                     "drawmean_prob_qwk_diff": fq(yte, Lm.argmax(1)) - fq(yte, Am.argmax(1)),
                     "boot_lo": float(np.percentile(bd, 2.5)), "boot_hi": float(np.percentile(bd, 97.5))})
ai_full = S[(S.model == "AI") & (S.n == 1290)].qwk_mean.item()
eff["AI"] = next((n for n in SIZES if S[(S.model == "AI") & (S.n == n)].qwk_mean.item() >= 0.95 * ai_full), None)
PR = pd.DataFrame(pair); PR.to_csv(RUN / "fgadr_data_efficiency_paired.csv", index=False)

q = lambda m, n: S[(S.model == m) & (S.n == n)].qwk_mean.item()
p2 = PR[(PR.model == "L1_expert_marks") & (PR.n == 100)].iloc[0]
cross = next((n for n in SIZES if q("AI", n) >= q("L1_expert_marks", n)), None)
pred = {"P1": {"L1_n100": q("L1_expert_marks", 100), "L1_full": q("L1_expert_marks", 1290), "holds": q("L1_expert_marks", 100) >= 0.95 * q("L1_expert_marks", 1290)},
        "P2": {"diff": float(p2.drawmean_prob_qwk_diff), "lo": float(p2.boot_lo), "hi": float(p2.boot_hi), "holds": bool(p2.boot_lo > 0)},
        "P3": {"crossing_n": cross, "holds": cross is not None and cross >= 600},
        "P4": {"L2_efficiency_n": eff["L2_checklist"], "L2_n100": q("L2_checklist", 100)},
        "P5": {"L3_below_ai_all_n": bool(all(q("L3_uae_measurer", n) < q("AI", n) for n in SIZES))},
        "efficiency_n_95pct_of_full": eff}

# ---------- external secondary: MAPLES-DR x Messidor-2 ----------
EC = CFG["external_secondary"]; EL = ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate", "neovascularization"]
man = pd.read_csv(EXT / "external_manifest.csv"); man["uid"] = man.cohort + ":" + man.image_id
e = man[man.cohort == EC["cohort"]].merge(pd.read_csv(EXT / "external_gt_features.csv"), on="uid") \
       .merge(pd.read_csv(EXT / "external_ai_probabilities.csv"), on="uid").reset_index(drop=True)
ye, ge, Xe = e.grade.to_numpy(), e.cluster.to_numpy(), num(e, "gt_", EL)
ai_ext = fq(ye, e[[f"frozen_p{k}" for k in range(5)]].to_numpy().argmax(1))
bestU = max(cand, key=lambda c: fq(va.grade, mk(*c).fit(num(tr0, "gt_", EL), tr0.grade).predict(num(va, "gt_", EL))))
uae_ext = fq(ye, mk(*bestU).fit(num(tr0, "gt_", EL), tr0.grade).predict(Xe))
ext_rows = []
for r in range(EC["cv"]["repeats"]):
    oof = {n: np.full(len(ye), -1) for n in EC["train_sizes"] + ["all"]}
    for trn, tst in StratifiedGroupKFold(EC["cv"]["StratifiedGroupKFold"], shuffle=True, random_state=r).split(Xe, ye, ge):
        for n in EC["train_sizes"] + ["all"]:
            if n == "all" or n >= len(trn):
                idx = trn
            else:
                strat = np.minimum(ye[trn], 3)          # grade 4 has 3 images in the cohort; merge 3-4 for sampling only
                idx = train_test_split(trn, train_size=n, stratify=strat, random_state=r)[0]
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=EC["model"]["LR_C"])).fit(Xe[idx], ye[idx])
            oof[n][tst] = m.predict(Xe[tst])
    for n, p in oof.items():
        ext_rows.append({"repeat": r, "n": n, "qwk": fq(ye, p)})
ER = pd.DataFrame(ext_rows); ER.to_csv(RUN / "external_maples_local_lesion_model_per_repeat.csv", index=False)
ES = ER.groupby("n", sort=False).qwk.agg(mean="mean", p2_5=lambda x: np.percentile(x, 2.5), p97_5=lambda x: np.percentile(x, 97.5)).reset_index()
pred["P6"] = {"local_L1": ES.set_index("n")["mean"].to_dict(),
              "three_set_ai_frozen": ai_ext, "uae_set_lesion_model_no_refit": uae_ext, "uae_set_choice": f"{bestU[0]} {bestU[1]}",
              "n100_beats_both": bool(ES.set_index("n").loc[100, "mean"] > max(ai_ext, uae_ext))}

res = {"config_sha256": hashlib.sha256(CFG_PATH.read_bytes()).hexdigest(), "predictions": pred,
       "summary_qwk_mean": {m: {int(n): round(q(m, n), 4) for n in S[S.model == m].n} for m in S.model.unique()}}
(RUN / "fgadr_data_efficiency_results.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float)); print(S.round(3).to_string()); print(PR.round(3).to_string()); print(ES.round(3).to_string())
