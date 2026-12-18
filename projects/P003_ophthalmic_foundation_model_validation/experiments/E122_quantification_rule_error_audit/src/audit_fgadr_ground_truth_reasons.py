"""E122 amendment 7: ground-truth vs automatic lesion features as reasons for the frozen AI's DR decisions (FGADR Seg-set).

infer   (GPU): frozen E049 grader (flip TTA, expected grade), E109 lesion segmenters with the amendment-1 settings (auto
               v02) and with the amendment-4 enhanced settings (auto v03: selected thresholds, vessel and disc filtering),
               on every FGADR Seg-set image; ground-truth lesion counts from the provider masks (CPU). Labels are not read.
               Reuses the E122 BRSET inference modules (datasets, quantifiers) unchanged.
analyze (CPU): AI performance, rule-reference agreement, reason validity (AI accuracy when the rule supports vs opposes),
               false reassurance, phi(rule error, AI error), paired comparisons between feature sources, error-detection
               AUROC (A0 vs A2, stratified 5-fold OOF), and automatic-vs-ground-truth measurement agreement.

Usage: CUDA_VISIBLE_DEVICES=<gpu> audit_fgadr_ground_truth_reasons.py infer [workers] | audit_fgadr_ground_truth_reasons.py analyze
Row-level outputs go to the configured /tmp directory only (FGADR may not be redistributed).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy import ndimage, stats

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
REPO = PROJECT.parents[1]
CFG = yaml.safe_load((EXP / "configs/fgadr_ground_truth_reason_locked.yaml").read_text())
RUN = EXP / "artifacts/runs" / CFG["run_id"]
ROW = Path(CFG["row_level_dir"])
ROOT = REPO / CFG["fgadr_root"]
DELTA = 0.5          # same count offset as the BRSET analysis
V3_COLUMN = {"cotton_wool_spot": "soft_exudate"}   # automatic cotton-wool spot = FGADR soft exudate


def labels():
    d = pd.read_csv(ROOT / CFG["labels_file"], header=None, names=["image_id", "grade"])
    return d.assign(image_path=[str(ROOT / "Original_Images" / i) for i in d.image_id])


def gt_features(args):
    """Connected components of each provider mask inside the retinal FOV, per million FOV pixels."""
    image_id, retinal_fov = args
    with Image.open(ROOT / "Original_Images" / image_id) as src:
        rgb = np.asarray(src.convert("RGB"))
    fov = retinal_fov(rgb); nf = max(int(fov.sum()), 1); out = {"image_id": image_id, "gt_fov_pixels": nf}
    for lesion, folder in CFG["gt_masks"].items():
        p = ROOT / folder / image_id
        if p.exists():
            a = np.asarray(Image.open(p)); m = (a.max(2) if a.ndim == 3 else a) > 0
            if m.shape != fov.shape:
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(fov.shape[::-1], Image.Resampling.NEAREST)) > 0
            m &= fov; _, n = ndimage.label(m); area = float(m.sum())
        else:
            n, area = 0, 0.0
        out[f"gt_{lesion}_count_per_million_fov"] = n / nf * 1e6
        out[f"gt_{lesion}_area_fraction_fov"] = area / nf
    return out


def infer():
    import torch
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    assert os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available(), "CUDA is required; CPU fallback is forbidden"
    sys.path.insert(0, str(EXP / "src"))
    import infer_brset_ai_and_lesions as V2  # noqa: E402  (E049 grader, v02 segmenter settings, dataset, quantifier)
    import infer_brset_enhanced_measurement as V3  # noqa: E402  (enhanced dataset, quantifier, AutoMorph models)
    ROW.mkdir(parents=True, exist_ok=True); RUN.mkdir(parents=True, exist_ok=True); dev = torch.device("cuda")
    man = labels()[["image_id", "image_path"]]; path_of = dict(zip(man.image_id, man.image_path)); t0 = time.time()

    src_run = PROJECT / CFG["ai"]["checkpoint_run"]; ck_path = src_run / "selected_model_universal.pt"
    lock = json.loads((src_run / "development_lock_universal.json").read_text())
    assert V2.sha256(ck_path) == lock["checkpoint_sha256"], "E049 checkpoint changed after its development lock"
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    grader = V2.DRGrader(); grader.load_state_dict(ck["state_dict"], strict=True); grader.to(dev).eval(); cut = np.asarray(ck["cutpoints"], float)

    def segmenters(targets):
        out, hashes = {}, {}
        for t, thr in targets.items():
            out[t] = []
            for s, th in zip(V3.SEEDS, thr):
                p = V3.GEN / t / f"model_seed-{s}.pt"; hashes[f"{t}_{s}"] = V2.sha256(p)
                m = V2.Vgg16HedStyleSegmenter().to(dev); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"]); m.eval()
                out[t].append((m, float(th)))
        return out, hashes

    # pass 1: AI + auto v02 (amendment-1 settings, original resolution quantifier)
    v2_targets = {t: v["thresholds"] for t, v in V2.CFG["lesions"]["targets"].items()}
    segs2, h2 = segmenters(v2_targets); ai_rows, futures = [], []
    pool = ProcessPoolExecutor(max(8, workers // 2))
    loader = torch.utils.data.DataLoader(V2.BrsetDataset(man), batch_size=8, num_workers=workers, pin_memory=True)
    with torch.inference_mode():
        for ai, seg, ids in loader:
            ai = ai.to(dev, non_blocking=True); seg = seg.to(dev, non_blocking=True).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prob = ((grader(ai).softmax(1) + grader(torch.flip(ai, dims=[3])).softmax(1)) / 2).float().cpu().numpy()
                masks = {t: [(torch.sigmoid(m(seg)[:, 0].float()) >= thr).cpu().numpy() for m, thr in ms] for t, ms in segs2.items()}
            for k, iid in enumerate(ids):
                ai_rows.append({"image_id": iid, **{f"probability_{g}": float(prob[k, g]) for g in range(5)}})
                futures.append(pool.submit(V2.quantify, (iid, path_of[iid], {t: [np.packbits(s[k]) for s in v] for t, v in masks.items()})))
    v2 = pd.DataFrame([f.result() for f in futures]); del segs2; torch.cuda.empty_cache()
    ai = pd.DataFrame(ai_rows); pr = ai[[f"probability_{g}" for g in range(5)]].to_numpy()
    ai["expected_grade"] = pr @ np.arange(5); ai["predicted_grade"] = V2.scores_to_grade(ai.expected_grade.to_numpy(), cut)
    t1 = time.time()

    # pass 2: auto v03 (amendment-4 selected cells only: threshold tag + vessel/disc filtering)
    sel = json.loads((EXP / "artifacts/runs" / CFG["auto_v03"]["selection_run"] / "measurement_selection_locked.json").read_text())["selected"]
    segs3, h3 = segmenters(V3.TARGETS)
    vessels, discs = [], []
    for s in range(24, 44, 2):
        p = V3.AM / f"M2_Vessel_seg/Saved_model/train_on_ALL-SIX/20210630_uniform_thres40_ALL-SIX_savebest_randomseed_{s}/G_best_F1_epoch.pth"
        m = V3.Segmenter(input_channels=3, n_filters=32, n_classes=1, bilinear=False); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); vessels.append(m.eval().to(dev))
    for s in range(28, 44, 2):
        p = V3.AM / f"M2_lwnet_disc_cup/experiments/wnet_All_three_1024_disc_cup/{s}/model_checkpoint.pth"
        m = V3.get_arch("wnet", n_classes=3); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"]); discs.append(m.eval().to(dev))
    F = torch.nn.functional; futures = []
    loader = torch.utils.data.DataLoader(V3.Brset(man), batch_size=4, num_workers=workers, pin_memory=True)
    with torch.inference_mode():
        for seg, ves, disc, ids in loader:
            seg, ves, disc = seg.to(dev, non_blocking=True), ves.to(dev, non_blocking=True), disc.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probs = {t: [torch.sigmoid(m(seg)[:, 0].float()) for m, _ in ms] for t, ms in segs3.items()}
                vp = sum(torch.sigmoid(m(ves).float()) for m in vessels) / len(vessels)
                dp = sum(F.softmax(m(disc)[1].float(), 1) for m in discs) / len(discs)
            vmask = (F.interpolate(vp, size=(V3.SIZE, V3.SIZE), mode="bilinear", align_corners=False)[:, 0] >= 0.5).cpu().numpy()
            dmask = (F.interpolate(dp, size=(V3.SIZE, V3.SIZE), mode="bilinear", align_corners=False).argmax(1) != 0).cpu().numpy()
            cells = {}
            for t, (p1, p2) in probs.items():
                tag = sel[t]["threshold"]; thr = V3.GRID[tag]; a, b = (V3.TARGETS[t] if thr is None else (thr, thr))
                cells[(t, tag)] = ((p1 >= a) & (p2 >= b)).cpu().numpy()
            for k, iid in enumerate(ids):
                futures.append(pool.submit(V3.quantify, (iid, path_of[iid], {key: np.packbits(v[k]) for key, v in cells.items()}, np.packbits(vmask[k]), np.packbits(dmask[k]))))
    v3 = pd.DataFrame([f.result() for f in futures])
    keep = {f"{t}__{sel[t]['threshold']}__{sel[t]['filtering']}__count_per_million_fov": f"{t}_count_per_million_fov" for t in V3.TARGETS}
    v3 = v3[["image_id", "disc_found"] + list(keep)].rename(columns=keep)
    gt = pd.DataFrame(list(pool.map(gt_features, [(i, V2.retinal_fov) for i in man.image_id], chunksize=8))); pool.shutdown()

    ai.to_csv(ROW / "fgadr_ai_predictions.csv", index=False); v2.to_csv(ROW / "fgadr_auto_v02_features.csv", index=False)
    v3.to_csv(ROW / "fgadr_auto_v03_features.csv", index=False); gt.to_csv(ROW / "fgadr_gt_features.csv", index=False)
    meta = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": torch.cuda.get_device_name(0), "images": len(ai),
            "seconds_pass1_ai_v02": round(t1 - t0), "seconds_total": round(time.time() - t0), "torch": torch.__version__,
            "e049_checkpoint_sha256": lock["checkpoint_sha256"], "e049_cutpoints": cut.tolist(), "segmenter_sha256_v02": h2, "segmenter_sha256_v03": h3,
            "v03_selected_cells": {t: [sel[t]["threshold"], sel[t]["filtering"]] for t in V3.TARGETS}, "v03_disc_found_fraction": float(v3.disc_found.mean()),
            "predicted_grade_counts": ai.predicted_grade.value_counts().sort_index().to_dict(),
            "gt_presence_fraction": {c.split("_count")[0]: float((gt[c] > 0).mean()) for c in gt.columns if c.endswith("_count_per_million_fov")}}
    (RUN / "inference_metadata.json").write_text(json.dumps(meta, indent=1, default=int)); print(json.dumps(meta, indent=1, default=int))


# ---------------------------------------------------------------- analysis
def load():
    d = labels().drop(columns="image_path")
    for f in ["fgadr_ai_predictions.csv", "fgadr_gt_features.csv"]:
        d = d.merge(pd.read_csv(ROW / f), on="image_id", validate="one_to_one")
    v2 = pd.read_csv(ROW / "fgadr_auto_v02_features.csv"); v3 = pd.read_csv(ROW / "fgadr_auto_v03_features.csv")
    d = d.merge(v2[["image_id"] + [c for c in v2.columns if c.endswith("_count_per_million_fov")]].add_prefix("v02_").rename(columns={"v02_image_id": "image_id"}), on="image_id", validate="one_to_one")
    d = d.merge(v3[["image_id"] + [c for c in v3.columns if c.endswith("_count_per_million_fov")]].add_prefix("v03_").rename(columns={"v03_image_id": "image_id"}), on="image_id", validate="one_to_one")
    return d.reset_index(drop=True)


def sources(decision):
    """source -> (column prefix, {lesion: count threshold})."""
    key = {"referable": "referable_icdr", "any_dr": "any_dr_icdr"}[decision]; out = {}
    for name, lesions in CFG["rules"][decision].items():
        out[name] = ("gt_", {t: 0.0 for t in lesions})
    for v in ("v02", "v03"):
        L = json.loads((EXP / "artifacts/runs" / CFG[f"auto_{v}"]["auditor_run"] / "auditor_definitions_locked.json").read_text())
        out[f"auto_{v}"] = (f"{v}_", dict(L["decisions"][key]["rule"]["count_thresholds_per_million_fov"]))
    return out


def rule(d, prefix, k):
    c = np.column_stack([d[f"{prefix}{t}_count_per_million_fov"].to_numpy() for t in k]); kk = np.array(list(k.values()))
    pos = (c > kk).any(1); margin = np.log(((c + DELTA) / (kk + DELTA)).max(1)); return pos.astype(int), margin


def validity(ai, y, pos, idx=None):
    if idx is not None:
        ai, y, pos = ai[idx], y[idx], pos[idx]
    err = (ai != y); sup = pos == ai; out = {}
    for side, m in [("all", np.ones(len(ai), bool)), ("ai_positive", ai == 1), ("ai_negative", ai == 0)]:
        s, e = sup[m], err[m]; c = ~e
        acc_s = c[s].mean() if s.any() else np.nan; acc_o = c[~s].mean() if (~s).any() else np.nan
        out[side] = {"images": int(m.sum()), "support": int(s.sum()), "oppose": int((~s).sum()), "ai_accuracy_support": float(acc_s),
                     "ai_accuracy_oppose": float(acc_o), "validity_difference": float(acc_s - acc_o),
                     "false_reassurance": float(s[e].mean()) if e.any() else np.nan, "false_alarm": float((~s)[~e].mean()) if (~e).any() else np.nan}
    rule_err = (pos != y).astype(float); ai_err = err.astype(float)
    out["phi_rule_error_ai_error"] = float(np.corrcoef(rule_err, ai_err)[0, 1]) if rule_err.std() and ai_err.std() else np.nan
    return out


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def oof(x, y, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(CFG["analysis"]["cv_folds"], shuffle=True, random_state=seed).split(x, y):
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=CFG["analysis"]["C"], max_iter=5000)).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    return p


def analyze():
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    d = load(); A = CFG["analysis"]; RUN.mkdir(parents=True, exist_ok=True); rng = np.random.RandomState(A["seed"]); n = len(d)
    B = [rng.randint(0, n, n) for _ in range(A["bootstrap"])]
    meta = json.loads((RUN / "inference_metadata.json").read_text()); cut = np.asarray(meta["e049_cutpoints"])
    L2 = json.loads((EXP / "artifacts/runs" / CFG["ai"]["referable_threshold_from"] / "auditor_definitions_locked.json").read_text())
    thr = {"referable": float(L2["decision_thresholds"]["referable_icdr"]), "any_dr": float(cut[0])}
    eg = d.expected_grade.to_numpy(); res = {"exploratory": True, "images": n, "grade_counts": d.grade.value_counts().sort_index().to_dict(),
                                            "ai_thresholds": thr, "e049_cutpoints": cut.tolist()}
    rows = []
    for decision, mg in [("referable", 2), ("any_dr", 1)]:
        y = (d.grade.to_numpy() >= mg).astype(int); ai = (eg >= thr[decision]).astype(int); err = (ai != y).astype(int)
        R = {"ai": {"auroc_expected_grade": float(roc_auc_score(y, eg)), "sensitivity": float(ai[y == 1].mean()), "specificity": float(ai[y == 0].mean()),
                    "errors": int(err.sum()), "false_negatives": int(((ai == 0) & (y == 1)).sum()), "false_positives": int(((ai == 1) & (y == 0)).sum()),
                    "reference_positive_share": float(y.mean())}}
        if decision == "referable":
            nat = (eg >= cut[1]).astype(int); R["ai"]["native_e049_cutpoint"] = {"sensitivity": float(nat[y == 1].mean()), "specificity": float(nat[y == 0].mean())}
        s = (eg - thr[decision]); a = np.abs(s); sgn = 2 * ai - 1; x0 = np.column_stack([a, np.log(a + 0.01), sgn, a * sgn])
        p0 = oof(x0, err, A["seed"]); R["sources"] = {}; boot = {}
        for name, (prefix, k) in sources(decision).items():
            pos, margin = rule(d, prefix, k); v = validity(ai, y, pos)
            v["rule_vs_reference"] = {"sensitivity": float(pos[y == 1].mean()), "specificity": float(1 - pos[y == 0].mean()), "kappa": float(cohen_kappa_score(y, pos)),
                                      "rule_positive_share": float(pos.mean())}
            v["lesions_and_thresholds"] = k
            bv = [validity(ai, y, pos, i)["all"]["validity_difference"] for i in B]; v["all"]["ci"] = ci(bv)
            for side in ("ai_positive", "ai_negative"):
                v[side]["ci"] = ci([validity(ai, y, pos, i)[side]["validity_difference"] for i in B])
            dis = (pos != ai).astype(float); am = np.abs(margin); p2 = oof(np.column_stack([x0, dis, am, dis * am]), err, A["seed"])
            dauc = [roc_auc_score(err[i], p2[i]) - roc_auc_score(err[i], p0[i]) for i in B if err[i].std()]
            v["error_detection"] = {"auroc_A0": float(roc_auc_score(err, p0)), "auroc_A2": float(roc_auc_score(err, p2)),
                                    "delta": float(roc_auc_score(err, p2) - roc_auc_score(err, p0)), "delta_ci": ci(dauc)}
            v["phi_flag"] = bool(v["phi_rule_error_ai_error"] > A["phi_flag"]); R["sources"][name] = v; boot[name] = (pos, np.asarray(bv))
            rows.append({"decision": decision, "source": name, "validity_all": v["all"]["validity_difference"], "ci_low": v["all"]["ci"][0], "ci_high": v["all"]["ci"][1],
                         "validity_ai_positive": v["ai_positive"]["validity_difference"], "validity_ai_negative": v["ai_negative"]["validity_difference"],
                         "false_reassurance_all": v["all"]["false_reassurance"], "phi": v["phi_rule_error_ai_error"], "rule_kappa": v["rule_vs_reference"]["kappa"],
                         "auroc_A0": v["error_detection"]["auroc_A0"], "auroc_A2": v["error_detection"]["auroc_A2"], "delta_auroc": v["error_detection"]["delta"]})
        R["comparisons"] = {}
        for a_, b_ in CFG["comparisons"]:
            dv = boot[a_][1] - boot[b_][1]; pt = R["sources"][a_]["all"]["validity_difference"] - R["sources"][b_]["all"]["validity_difference"]
            R["comparisons"][f"{a_}_minus_{b_}"] = {"difference": float(pt), "ci": ci(dv), "supported": bool(ci(dv)[0] > 0)}
        R["reading"] = {"gt_full_valid_reason": bool(R["sources"]["gt_full"]["all"]["ci"][0] > 0),
                        "measurement_is_bottleneck_v02": R["comparisons"]["gt_v02_minus_auto_v02"]["supported"],
                        "measurement_is_bottleneck_v03": R["comparisons"]["gt_v03_minus_auto_v03"]["supported"],
                        "out_of_range_lesions_add_v02": R["comparisons"]["gt_full_minus_gt_v02"]["supported"]}
        res[decision] = R
    # automatic vs ground-truth measurement agreement (presence per image, counts)
    agree = []
    for t, gtc in [("microaneurysm", "microaneurysm"), ("hemorrhage", "hemorrhage"), ("hard_exudate", "hard_exudate"), ("cotton_wool_spot", "soft_exudate")]:
        g = d[f"gt_{gtc}_count_per_million_fov"].to_numpy(); gp = g > 0
        for v in ("v02", "v03"):
            col = f"{v}_{t}_count_per_million_fov"
            if col not in d:
                continue
            a = d[col].to_numpy(); ap = a > 0
            agree.append({"lesion": gtc, "auto": v, "gt_presence": float(gp.mean()), "auto_presence": float(ap.mean()), "sensitivity": float(ap[gp].mean()) if gp.any() else np.nan,
                          "specificity": float((~ap)[~gp].mean()) if (~gp).any() else np.nan, "kappa_presence": float(cohen_kappa_score(gp, ap)),
                          "spearman_count": float(stats.spearmanr(g, a).statistic)})
    res["measurement_agreement"] = agree
    pd.DataFrame(rows).to_csv(RUN / "reason_by_source.csv", index=False); pd.DataFrame(agree).to_csv(RUN / "measurement_agreement.csv", index=False)
    (RUN / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(pd.DataFrame(rows).round(3).to_string()); print(json.dumps({k: res[k]["comparisons"] for k in ("referable", "any_dr")}, indent=1)); print(pd.DataFrame(agree).round(3).to_string())


if __name__ == "__main__":
    {"infer": infer, "analyze": analyze}[sys.argv[1]]()
