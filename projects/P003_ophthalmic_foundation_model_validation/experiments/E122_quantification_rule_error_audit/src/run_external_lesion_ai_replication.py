"""E122 amendment 11 (pre-specified confirmation, fixed before computation): external replication of the amendment-9
lesion-feature + AI combination where lesion annotators and graders differ.

manifest  (CPU): MAPLES-DR ∩ Messidor-2 (primary; Google adjudicated ICDR grades) and DDR lesion images in the DDR
                 grading test split (secondary); counts and grade distributions checked against the locked config.
infer     (GPU): frozen E049 universal (SHA-256 vs lock, flip TTA, probabilities), FGADR-fine-tuned E049 (3 seeds, mean),
                 amendment-8 v08 lesion measurer (two-seed intersection, validation thresholds) -> E122 quantify.
features  (CPU): expert-mask features (connected components inside the retinal FOV per million FOV pixels, area fraction),
                 same method as the FGADR ground-truth features (amendment 7).
evaluate  (CPU): lesion classifiers trained on FGADR train and selected on FGADR validation only (no external refit);
                 equal probability average with the AI; P1-P4 with cluster bootstrap; secondary AI and DDR as secondary.

Usage: python run_external_lesion_ai_replication.py manifest
       CUDA_VISIBLE_DEVICES=<gpu> python run_external_lesion_ai_replication.py infer
       python run_external_lesion_ai_replication.py features | evaluate
Config: configs/external_lesion_ai_replication_locked.yaml. Row-level files stay in the configured /tmp directory.
"""
import glob
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy import ndimage

warnings.filterwarnings("ignore")
EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
REPO = PROJECT.parents[1]
CFG_PATH = EXP / "configs/external_lesion_ai_replication_locked.yaml"
CFG = yaml.safe_load(CFG_PATH.read_text())
ROW = Path(CFG["row_level_dir"])
RUN = EXP / "artifacts/runs" / CFG["run_id"]
FG = Path("work/e122_fgadr")
PD = REPO / "resources/datasets/public_dr"
LES6 = ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate", "irma", "neovascularization"]
COH_LES = {"maples": ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate", "neovascularization"],
           "ddr": ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate"]}


# ---------------------------------------------------------------- manifest
def manifest():
    ROW.mkdir(parents=True, exist_ok=True); RUN.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(PD / "messidor2/google_adjudicated_grades/messidor_data.csv")
    g["name"] = g.image_id.str.rsplit(".", n=1).str[0]
    g = g.set_index("name")
    pairs = pd.read_csv(PD / "messidor2/provider_archive/messidor-2.csv", sep=";", header=0, names=["left", "right"])
    cluster = {}
    for k, r in enumerate(pairs.itertuples()):
        for f in (r.left, r.right):
            cluster[str(f).strip().rsplit(".", 1)[0]] = f"messidor2_pair_{k:04d}"
    rows = []
    mfold = {"microaneurysm": "Microaneurysms", "hemorrhage": "Hemorrhages", "hard_exudate": "Exudates",
             "soft_exudate": "CottonWoolSpots", "neovascularization": "Neovascularization"}
    for split in ("train", "test"):
        for r in pd.read_csv(PD / f"maples_dr/extracted/{split}/diagnosis.csv").itertuples():
            if r.name not in g.index or int(g.loc[r.name, "adjudicated_gradable"]) != 1:
                continue
            rows.append({"cohort": "maples", "image_id": r.name, "image_path": str(PD / f"messidor2/extracted/IMAGES/{r.name}.png"),
                         "grade": int(g.loc[r.name, "adjudicated_dr_grade"]), "cluster": cluster[r.name], "maples_split": split,
                         "maples_dr_grade": r.DR,
                         **{f"mask_{l}": str(PD / f"maples_dr/extracted/{split}/{f}/{r.name}.png") for l, f in mfold.items()}})
    dd = PD / "ddr/extracted/DDR-dataset"
    gr = {}
    for s in ("train", "valid", "test"):
        for line in (dd / "DR_grading" / f"{s}.txt").read_text().split("\n"):
            if line.strip():
                n, v = line.split()[:2]; gr[Path(n).stem] = (s, int(v))
    dfold = {"microaneurysm": "MA", "hemorrhage": "HE", "hard_exudate": "EX", "soft_exudate": "SE"}
    for s in ("train", "valid", "test"):
        for p in sorted((dd / "lesion_segmentation" / s / "image").iterdir()):
            if gr.get(p.stem, ("none",))[0] != "test":
                continue
            rows.append({"cohort": "ddr", "image_id": p.stem, "image_path": str(p), "grade": gr[p.stem][1], "cluster": f"ddr_{p.stem}",
                         "ddr_lesion_split": s, **{f"mask_{l}": str(dd / "lesion_segmentation" / s / ("segmentation label" if s == "valid" else "label") / f / f"{p.stem}.tif")
                            for l, f in dfold.items()}})   # provider folder name differs in the valid split
    m = pd.DataFrame(rows)
    missing = [c for c in m if c.startswith("mask_") or c == "image_path"]
    miss = {c: int((~m[c].dropna().map(lambda x: Path(x).exists())).sum()) for c in missing}
    checks = {}
    for coh, key in (("maples", "maples_messidor2"), ("ddr", "ddr_grading_test")):
        sub = m[m.cohort == coh]
        exp = CFG["cohorts"][key]
        checks[coh] = {"n": len(sub), "expected_n": exp["expected_n"],
                       "grade_counts": {int(k): int(v) for k, v in sub.grade.value_counts().sort_index().items()},
                       "expected_grade_counts": exp["expected_grade_counts"]}
        assert len(sub) == exp["expected_n"], checks[coh]
        assert checks[coh]["grade_counts"] == {int(k): v for k, v in exp["expected_grade_counts"].items()}, checks[coh]
    assert not any(miss.values()), miss
    m.to_csv(ROW / "external_manifest.csv", index=False)
    meta = {"checks": checks, "missing_files": miss, "maples_clusters": int(m[m.cohort == "maples"].cluster.nunique()),
            "config_sha256": __import__("hashlib").sha256(CFG_PATH.read_bytes()).hexdigest()}
    (RUN / "manifest_metadata.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- infer (GPU)
def infer():
    import torch
    assert os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available(), "CUDA is required; CPU fallback is forbidden"
    sys.path.insert(0, str(EXP / "src"))
    import infer_brset_ai_and_lesions as V2
    dev = torch.device("cuda"); t0 = time.time()
    man = pd.read_csv(ROW / "external_manifest.csv")[["cohort", "image_id", "image_path"]]   # grades not read here
    man["uid"] = man.cohort + ":" + man.image_id
    path_of = dict(zip(man.uid, man.image_path))
    src_run = PROJECT / "studies/diabetic_retinopathy/experiments/E049_sota_accuracy_first_dr_grading/artifacts/runs/sota_accuracy_first_dr_grading_v01"
    ck_path = src_run / "selected_model_universal.pt"; lock = json.loads((src_run / "development_lock_universal.json").read_text())
    assert V2.sha256(ck_path) == lock["checkpoint_sha256"], "E049 checkpoint changed after its development lock"
    graders = {}
    m = V2.DRGrader(); m.load_state_dict(torch.load(ck_path, map_location="cpu", weights_only=True)["state_dict"], strict=True); graders["frozen"] = m.to(dev).eval()
    ft_hash = {}
    for s in (20261204, 20261205, 20261206):
        p = FG / f"image_ai_finetune/model_seed-{s}.pt"; ft_hash[s] = V2.sha256(p)
        m = V2.DRGrader(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["state_dict"], strict=True); graders[f"ft_{s}"] = m.to(dev).eval()
    segs, seg_info = {}, {}
    for t in LES6:
        segs[t] = []
        for s in (20261202, 20261203):
            thr = float(json.loads((FG / "measurer_v08" / t / f"validation_seed-{s}.json").read_text())["threshold"])
            p = FG / "measurer_v08" / t / f"model_seed-{s}.pt"; seg_info[f"{t}_{s}"] = {"threshold": thr, "sha256": V2.sha256(p)}
            sm = V2.Vgg16HedStyleSegmenter().to(dev); sm.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"]); sm.eval()
            segs[t].append((sm, thr))
    ds = V2.BrsetDataset(man.rename(columns={"image_id": "orig", "uid": "image_id"})[["image_id", "image_path"]])
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=16, pin_memory=True)
    rows, futs = [], []
    pool = ProcessPoolExecutor(24)
    with torch.inference_mode():
        for ai, seg, ids in loader:
            ai = ai.to(dev, non_blocking=True); seg = seg.to(dev, non_blocking=True).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probs = {k: ((g(ai).softmax(1) + g(torch.flip(ai, dims=[3])).softmax(1)) / 2).float().cpu().numpy() for k, g in graders.items()}
                masks = {t: [(torch.sigmoid(sm(seg)[:, 0].float()) >= thr).cpu().numpy() for sm, thr in ms] for t, ms in segs.items()}
            for k, uid in enumerate(ids):
                rows.append({"uid": uid, **{f"{a}_p{g}": float(probs[a][k, g]) for a in probs for g in range(5)}})
                futs.append(pool.submit(V2.quantify, (uid, path_of[uid], {t: [np.packbits(x[k]) for x in v] for t, v in masks.items()})))
    ai = pd.DataFrame(rows)
    v8 = pd.DataFrame([f.result() for f in futs]).rename(columns={"image_id": "uid"}); pool.shutdown()
    ai.to_csv(ROW / "external_ai_probabilities.csv", index=False); v8.to_csv(ROW / "external_v08_features.csv", index=False)
    meta = {"cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "gpu": torch.cuda.get_device_name(0), "images": len(ai),
            "seconds": round(time.time() - t0), "e049_checkpoint_sha256": lock["checkpoint_sha256"], "finetuned_sha256": ft_hash, "v08": seg_info}
    (RUN / "inference_metadata.json").write_text(json.dumps(meta, indent=1)); print(json.dumps({k: meta[k] for k in ("cuda_visible_devices", "gpu", "images", "seconds")}))


# ---------------------------------------------------------------- features (CPU)
def _gt(args):
    uid, path, masks = args
    sys.path.insert(0, str(EXP / "src"))
    from infer_brset_ai_and_lesions import retinal_fov
    with Image.open(path) as src:
        rgb = np.asarray(src.convert("RGB"))
    fov = retinal_fov(rgb); nf = max(int(fov.sum()), 1); out = {"uid": uid, "gt_fov_pixels": nf}
    for l, p in masks.items():
        a = np.asarray(Image.open(p)); mm = (a.max(2) if a.ndim == 3 else a) > 0
        if mm.shape != fov.shape:
            mm = np.asarray(Image.fromarray(mm.astype(np.uint8) * 255).resize(fov.shape[::-1], Image.Resampling.NEAREST)) > 0
        mm &= fov; _, n = ndimage.label(mm)
        out[f"gt_{l}_count_per_million_fov"] = n / nf * 1e6; out[f"gt_{l}_area_fraction_fov"] = float(mm.sum()) / nf
    return out


def features():
    man = pd.read_csv(ROW / "external_manifest.csv")
    jobs = [(f"{r.cohort}:{r.image_id}", r.image_path, {l: getattr(r, f"mask_{l}") for l in COH_LES[r.cohort]}) for r in man.itertuples()]
    with ProcessPoolExecutor(32) as pool:
        gt = pd.DataFrame(list(pool.map(_gt, jobs, chunksize=4)))
    gt.to_csv(ROW / "external_gt_features.csv", index=False)
    pres = {c: {l: float((gt[gt.uid.str.startswith(c)][f"gt_{l}_count_per_million_fov"] > 0).mean()) for l in COH_LES[c]} for c in COH_LES}
    (RUN / "features_metadata.json").write_text(json.dumps({"images": len(gt), "expert_presence_fraction": pres}, indent=1)); print(json.dumps(pres, indent=1))


# ---------------------------------------------------------------- evaluate (CPU)
def fq(y, p, k=5):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    e = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    den = (w * e).sum()
    return 1.0 - (w * cm).sum() / den if den > 0 else np.nan


def evaluate():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cand = [("LR", dict(C=c)) for c in (0.01, 0.1, 1, 10)] + [("HGB", dict(learning_rate=lr, max_depth=md)) for lr in (0.03, 0.1) for md in (2, 3, None)]
    mk = lambda n, p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **p)) if n == "LR" else HistGradientBoostingClassifier(max_iter=300, random_state=0, **p)

    def X(frame, prefix, lesions):
        return np.log1p(np.column_stack([frame[f"{prefix}{l}_{m}"].to_numpy(float) * (1e4 if m.startswith("area") else 1)
                                         for l in lesions for m in ("count_per_million_fov", "area_fraction_fov")]))
    sp = pd.read_csv(FG / "measurer_v08_split/fgadr_split.csv")[["image_id", "grade", "split"]]
    fg = sp.merge(pd.read_csv(FG / "fgadr_gt_features.csv"), on="image_id").merge(pd.read_csv(FG / "fgadr_measurer_v08_features.csv").add_prefix("v8_").rename(columns={"v8_image_id": "image_id"}), on="image_id")
    tr, va = fg[fg.split == "train"], fg[fg.split == "validation"]
    man = pd.read_csv(ROW / "external_manifest.csv"); man["uid"] = man.cohort + ":" + man.image_id
    ext = man.merge(pd.read_csv(ROW / "external_gt_features.csv"), on="uid").merge(pd.read_csv(ROW / "external_ai_probabilities.csv"), on="uid") \
             .merge(pd.read_csv(ROW / "external_v08_features.csv").add_prefix("v8_").rename(columns={"v8_uid": "uid"}), on="uid")
    models, out = {}, {"config_sha256": __import__("hashlib").sha256(CFG_PATH.read_bytes()).hexdigest()}
    for coh, les in COH_LES.items():
        for src, pre in (("expert", "gt_"), ("v08", "v8_")):
            xtr, xva = X(tr, pre, les), X(va, pre, les)
            best = max(cand, key=lambda c: cohen_kappa_score(va.grade, mk(*c).fit(xtr, tr.grade).predict(xva), weights="quadratic"))
            models[(coh, src)] = (mk(*best).fit(xtr, tr.grade), pre, les, f"{best[0]} {best[1]}")
    rng = np.random.default_rng(int(CFG["inference"]["seed"]))
    rows = []
    for coh in ("maples", "ddr"):
        d = ext[ext.cohort == coh].reset_index(drop=True); y = d.grade.to_numpy()
        AI = {"frozen": d[[f"frozen_p{g}" for g in range(5)]].to_numpy(),
              "finetuned": np.mean([d[[f"ft_{s}_p{g}" for g in range(5)]].to_numpy() for s in (20261204, 20261205, 20261206)], 0)}
        L = {src: models[(coh, src)][0].predict_proba(X(d, models[(coh, src)][1], models[(coh, src)][2])) for src in ("expert", "v08")}
        cl = d.cluster.to_numpy(); uc = np.unique(cl); members = {c: np.where(cl == c)[0] for c in uc}
        boots = [np.concatenate([members[c] for c in rng.choice(uc, len(uc))]) for _ in range(int(CFG["inference"]["bootstrap"]))]
        for ai_name, A in AI.items():
            a = A.argmax(1)

            def stats(i, src):
                yy, aa = y[i], a[i]; l = L[src][i].argmax(1); c = ((L[src][i] + A[i]) / 2).argmax(1)
                aw, dis = aa != yy, aa != l
                acc_ag = (aa == yy)[~dis].mean() if (~dis).any() else np.nan
                acc_dis = (aa == yy)[dis].mean() if dis.any() else np.nan
                return np.array([fq(yy, c) - fq(yy, aa), acc_ag - acc_dis, ((aw & (c == yy)).sum() - ((~aw) & (c != yy)).sum()) / len(yy)])
            full = {s: stats(np.arange(len(y)), s) for s in L}
            B = {s: np.array([stats(i, s) for i in boots]) for s in L}
            p4 = np.array([b1[0] - b2[0] for b1, b2 in zip(B["expert"], B["v08"])])
            for src in L:
                l = L[src].argmax(1); c = ((L[src] + A) / 2).argmax(1); aw = a != y; dis = a != l
                lo, hi = np.nanpercentile(B[src], [2.5, 97.5], axis=0)
                r = {"cohort": coh, "ai": ai_name, "lesions": src, "lesion_model": models[(coh, src)][3], "n": len(y), "clusters": len(uc),
                     "ai_qwk": fq(y, a), "ai_accuracy": (a == y).mean(), "lesion_only_qwk": fq(y, l), "combined_qwk": fq(y, c),
                     "combined_accuracy": (c == y).mean(),
                     "P1_delta_qwk": full[src][0], "P1_lo": lo[0], "P1_hi": hi[0],
                     "P2_acc_agree_minus_disagree": full[src][1], "P2_lo": lo[1], "P2_hi": hi[1],
                     "P3_fixed_minus_broken_per_image": full[src][2], "P3_lo": lo[2], "P3_hi": hi[2],
                     "fixed": int((aw & (c == y)).sum()), "broken": int(((~aw) & (c != y)).sum()), "ai_errors": int(aw.sum()),
                     "disagreement_rate": dis.mean(), "ai_error_share_in_disagreement": (aw & dis).sum() / max(aw.sum(), 1),
                     "ai_acc_agree": (a == y)[~dis].mean() if (~dis).any() else np.nan, "ai_acc_disagree": (a == y)[dis].mean() if dis.any() else np.nan}
                if src == "expert":
                    q = np.nanpercentile(p4, [2.5, 97.5])
                    r.update(P4_expert_minus_v08_delta_qwk=full["expert"][0] - full["v08"][0], P4_lo=q[0], P4_hi=q[1])
                yr = y >= 2
                if yr.any() and (~yr).any():
                    for nm, P in (("ai", A), ("lesion", L[src]), ("combined", (L[src] + A) / 2)):
                        pr = P.argmax(1) >= 2
                        r[f"{nm}_referable_auroc"] = roc_auc_score(yr, P[:, 2:].sum(1))
                        r[f"{nm}_referable_sens"] = pr[yr].mean(); r[f"{nm}_referable_spec"] = (~pr)[~yr].mean()
                for g in range(5):
                    mg = y == g
                    r[f"grade{g}_n"] = int(mg.sum()); r[f"grade{g}_fixed"] = int((aw & (c == y) & mg).sum()); r[f"grade{g}_broken"] = int(((~aw) & (c != y) & mg).sum())
                rows.append(r)
    tab = pd.DataFrame(rows)
    RUN.mkdir(parents=True, exist_ok=True); tab.to_csv(RUN / "external_replication_results_v01.csv", index=False)
    prim = tab[(tab.cohort == "maples") & (tab.ai == "frozen") & (tab.lesions == "expert")].iloc[0]
    verdict = "replicated" if prim.P1_lo > 0 else ("direction only" if prim.P1_delta_qwk > 0 else "not replicated")
    out.update(P1_verdict=verdict, P1=[prim.P1_delta_qwk, prim.P1_lo, prim.P1_hi], P2_holds=bool(prim.P2_lo > 0), P3_holds=bool(prim.P3_lo > 0),
               P4_holds=bool(prim.P4_lo > 0), bootstrap_note="cluster bootstrap without requiring all grades in each resample")
    (RUN / "external_replication_summary_v01.json").write_text(json.dumps(out, indent=1, default=float))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(json.dumps(out, indent=1, default=float))
    print(tab[["cohort", "ai", "lesions", "n", "ai_qwk", "lesion_only_qwk", "combined_qwk", "P1_delta_qwk", "P1_lo", "P1_hi", "P2_acc_agree_minus_disagree", "P2_lo",
               "P3_fixed_minus_broken_per_image", "P3_lo", "fixed", "broken", "P4_expert_minus_v08_delta_qwk", "P4_lo"]].round(3).to_string())


if __name__ == "__main__":
    {"manifest": manifest, "infer": infer, "features": features, "evaluate": evaluate}[sys.argv[1]]()
