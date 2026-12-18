"""E122 amendment 8: lesion segmenters trained on FGADR ground-truth masks; reason value on FGADR test images and BRSET.

split                       near-duplicate groups + grade-stratified 70/15/15 image split; per-target manifests (absolute
                            paths, data root '/'; empty masks written for missing provider files) -> row-level dir
train <target> <seed>       E068 train_vphe_hed_style (same architecture and recipe as the E109 v02 segmenters)   [GPU]
calibrate <target> <seed>   validation pooled-Dice pixel threshold (E068 calibrate_vphe_hed_style)               [GPU]
measure fgadr|brset         two-seed intersection masks at 1280 px -> E122 quantifier (counts, areas); FGADR also
                            pooled pixel Dice on test images                                                        [GPU]
evaluate                    FGADR: count rule per lesion by validation Youden J vs ground-truth presence; test-image
                            reason analysis vs ground truth and automatic v02/v03 (amendment-7 functions). BRSET: paired
                            patient bootstrap of the amendment-2 central validity, v08 vs v02 and v03 (run the E122
                            analysis with configs/brset_rule_error_audit_fgadr_measurer_locked.yaml first)

Usage: [CUDA_VISIBLE_DEVICES=<gpu>] train_fgadr_lesion_measurer.py <mode> [...]
FGADR-derived weights and row-level files stay in the configured /tmp directories.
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

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
REPO = PROJECT.parents[1]
CFG = yaml.safe_load((EXP / "configs/fgadr_lesion_measurer_locked.yaml").read_text())
RUN = EXP / "artifacts/runs" / CFG["run_id"]
ROW = Path(CFG["row_level_dir"]); MODELS = Path(CFG["model_dir"])
SPLIT_DIR = ROW / "measurer_v08_split"
TARGETS = list(CFG["targets"])
sys.path.insert(0, str(PROJECT / "studies/diabetic_retinopathy/experiments/E068_grade4_algorithm_assisted_truth_bridge/src"))
sys.path.insert(0, str(EXP / "src"))


def fgadr_root():
    import audit_fgadr_ground_truth_reasons as A7
    return A7.ROOT, A7


def rel(p):
    return str(Path(p).resolve()).lstrip("/")      # manifest paths are relative to data root '/'


# ---------------------------------------------------------------- split
def thumbs(args):
    path, px = args
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((px, px), Image.Resampling.BILINEAR), np.float32).ravel()


def zcorr(x):
    x = x - x.mean(1, keepdims=True); x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9; return x


def split():
    root, A7 = fgadr_root(); d = A7.labels(); nd = CFG["split"]["near_duplicate"]; SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(32) as ex:
        coarse = zcorr(np.stack(list(ex.map(thumbs, [(p, nd["coarse_px"]) for p in d.image_path], chunksize=16))))
        fine = zcorr(np.stack(list(ex.map(thumbs, [(p, nd["fine_px"]) for p in d.image_path], chunksize=16))))
    C = coarse @ coarse.T; np.fill_diagonal(C, -1); parent = list(range(len(d))); pairs = []
    find = lambda i: i if parent[i] == i else find(parent[i])
    for i in range(len(d)):
        for j in np.argsort(-C[i])[: nd["top_k"]]:
            if j > i and float(fine[i] @ fine[j]) >= nd["min_correlation"]:
                pairs.append((d.image_id[i], d.image_id[j], float(fine[i] @ fine[j]))); parent[find(i)] = find(int(j))
    d["group"] = [d.image_id[find(i)] for i in range(len(d))]
    g = d.groupby("group").grade.max().reset_index(); rng = np.random.RandomState(CFG["split"]["seed"]); fr = CFG["split"]["fractions"]; role = {}
    for _, s in g.groupby("grade"):
        ids = rng.permutation(s.group.to_numpy()); a = int(round(fr["train"] * len(ids))); b = a + int(round(fr["validation"] * len(ids)))
        role.update({x: "train" for x in ids[:a]}); role.update({x: "validation" for x in ids[a:b]}); role.update({x: "test" for x in ids[b:]})
    d["split"] = d.group.map(role); d.to_csv(SPLIT_DIR / "fgadr_split.csv", index=False)
    empty = SPLIT_DIR / "empty_mask_1280.png"; Image.fromarray(np.zeros((1280, 1280), np.uint8)).save(empty)
    for t, v in CFG["targets"].items():
        rows = []
        for r in d.itertuples():
            mp = root / v["folder"] / r.image_id; mp = mp if mp.exists() else empty
            pos = bool(np.asarray(Image.open(mp).convert("L")).any()) if mp != empty else False
            rows.append({"sample_id": r.image_id, "patient_group_id": f"fgadr:{r.group}", "split": r.split, "image_path": rel(r.image_path),
                         "vphe_mask_path": rel(mp), "vphe_positive": pos})
        pd.DataFrame(rows).to_csv(SPLIT_DIR / f"{t}_manifest.csv", index=False)
    s = {"images": len(d), "near_duplicate_pairs": len(pairs), "groups": int(d.group.nunique()), "split_images": d.split.value_counts().to_dict(),
         "split_grade": {k: v.grade.value_counts().sort_index().to_dict() for k, v in d.groupby("split")},
         "positives": {t: pd.read_csv(SPLIT_DIR / f"{t}_manifest.csv").groupby("split").vphe_positive.sum().to_dict() for t in TARGETS}}
    RUN.mkdir(parents=True, exist_ok=True); (RUN / "split_summary.json").write_text(json.dumps(s, indent=1, default=int)); print(json.dumps(s, indent=1, default=int))
    pd.DataFrame(pairs, columns=["image_a", "image_b", "fine_correlation"]).to_csv(SPLIT_DIR / "near_duplicate_pairs.csv", index=False)


# ---------------------------------------------------------------- train / calibrate
def ckpt(t, s):
    return MODELS / t / f"model_seed-{s}.pt"


def train(t, s):
    import torch
    from vphe_hed_style_segmentation import train_vphe_hed_style
    assert os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available(), "CUDA is required; CPU fallback is forbidden"
    tr = CFG["training"]; t0 = time.time()
    r = train_vphe_hed_style(SPLIT_DIR / f"{t}_manifest.csv", Path("/"), ckpt(t, s), REPO / CFG["pretrained_weights"], seed=s, epochs=tr["epochs"],
                             batch_size=tr["batch_size"], crop_size=tr["crop_size"], learning_rate=tr["learning_rate"], weight_decay=tr["weight_decay"],
                             momentum=tr["momentum"], positive_pixel_weight=CFG["targets"][t]["positive_pixel_weight"],
                             positive_image_sampling_weight=tr["positive_image_sampling_weight"], lesion_centered_crop_probability=tr["lesion_centered_crop_probability"],
                             rotation_degrees=tr["rotation_degrees"], device="cuda", protocol_metadata={"amendment": 8, "target": t, "data": "FGADR train split"})
    r.update({"target": t, "seed": s, "minutes": round((time.time() - t0) / 60, 1), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "gpu": torch.cuda.get_device_name(0)})
    RUN.mkdir(parents=True, exist_ok=True); (RUN / f"train_{t}_seed-{s}.json").write_text(json.dumps({k: v for k, v in r.items() if k != "checkpoint"}, indent=1)); print(r)


def calibrate(t, s):
    from vphe_hed_style_segmentation import calibrate_vphe_hed_style
    c = CFG["calibration"]; out = MODELS / t / f"validation_seed-{s}.json"
    r = calibrate_vphe_hed_style(SPLIT_DIR / f"{t}_manifest.csv", Path("/"), ckpt(t, s), out, threshold_grid=tuple(c["threshold_grid"]), inference_size=c["inference_size"], device="cuda")
    keep = {k: r[k] for k in ("threshold", "pooled_pixel_dice", "threshold_is_grid_boundary", "validation_images", "checkpoint_sha256")}
    (RUN / f"calibrate_{t}_seed-{s}.json").write_text(json.dumps({"target": t, "seed": s, **keep}, indent=1)); print(t, s, keep)


# ---------------------------------------------------------------- measure
def dice_stats(args):
    image_id, gt_paths, packed, size = args
    out = {"image_id": image_id}
    for t, bits in packed.items():
        m = np.unpackbits(bits[0])[: size * size].reshape(size, size).astype(bool) & np.unpackbits(bits[1])[: size * size].reshape(size, size).astype(bool)
        g = np.asarray(Image.open(gt_paths[t]).convert("L").resize((size, size), Image.Resampling.NEAREST)) > 0
        out.update({f"{t}_inter": int((m & g).sum()), f"{t}_pred": int(m.sum()), f"{t}_truth": int(g.sum())})
    return out


def measure(which):
    import torch
    import infer_brset_ai_and_lesions as V2
    assert os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available(), "CUDA is required; CPU fallback is forbidden"
    dev = torch.device("cuda"); t0 = time.time(); segs = {}; info = {}
    for t in TARGETS:
        segs[t] = []
        for s in CFG["training"]["seeds"]:
            thr = json.loads((MODELS / t / f"validation_seed-{s}.json").read_text())["threshold"]
            m = V2.Vgg16HedStyleSegmenter().to(dev); m.load_state_dict(torch.load(ckpt(t, s), map_location="cpu", weights_only=True)["model_state_dict"]); m.eval()
            segs[t].append((m, float(thr))); info[f"{t}_{s}"] = {"threshold": thr, "sha256": V2.sha256(ckpt(t, s))}
    if which == "fgadr":
        man = pd.read_csv(SPLIT_DIR / "fgadr_split.csv")[["image_id", "image_path", "split"]]
        gtp = {t: {r.sample_id: "/" + r.vphe_mask_path for r in pd.read_csv(SPLIT_DIR / f"{t}_manifest.csv").itertuples()} for t in TARGETS}
    else:
        man = pd.read_csv(Path(V2.CFG["row_level_dir"]) / "brset_split_manifest.csv")[["image_id", "image_path"]]
    path_of = dict(zip(man.image_id, man.image_path)); futs, dfuts = [], []
    pool = ProcessPoolExecutor(32)
    loader = torch.utils.data.DataLoader(V2.BrsetDataset(man), batch_size=8, num_workers=24, pin_memory=True)
    with torch.inference_mode():
        for _, seg, ids in loader:
            seg = seg.to(dev, non_blocking=True).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                masks = {t: [(torch.sigmoid(m(seg)[:, 0].float()) >= thr).cpu().numpy() for m, thr in ms] for t, ms in segs.items()}
            for k, iid in enumerate(ids):
                packed = {t: [np.packbits(x[k]) for x in v] for t, v in masks.items()}
                futs.append(pool.submit(V2.quantify, (iid, path_of[iid], packed)))
                if which == "fgadr":
                    dfuts.append(pool.submit(dice_stats, (iid, {t: gtp[t][iid] for t in TARGETS}, packed, V2.SIZE)))
    f = pd.DataFrame([x.result() for x in futs]); meta = {"which": which, "images": len(f), "seconds": round(time.time() - t0), "models": info,
                                                       "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "gpu": torch.cuda.get_device_name(0)}
    if which == "fgadr":
        f.to_csv(ROW / "fgadr_measurer_v08_features.csv", index=False)
        ds = pd.DataFrame([x.result() for x in dfuts]).merge(man[["image_id", "split"]], on="image_id"); ds.to_csv(ROW / "fgadr_measurer_v08_dice_stats.csv", index=False)
        meta["pooled_dice"] = {sp: {t: float(2 * g[f"{t}_inter"].sum() / max(g[f"{t}_pred"].sum() + g[f"{t}_truth"].sum(), 1)) for t in TARGETS} for sp, g in ds.groupby("split")}
    else:
        f.to_csv(Path(V2.CFG["row_level_dir"]) / "brset_lesion_features_fgadr_measurer.csv", index=False)
        lab = pd.read_csv(Path(V2.CFG["row_level_dir"]) / "brset_split_manifest.csv")[["image_id", "DR_ICDR"]].merge(f, on="image_id")
        meta["presence_in_icdr0"] = {t: float((lab[lab.DR_ICDR == 0][f"{t}_count_per_million_fov"] > 0).mean()) for t in TARGETS}
    pool.shutdown(); RUN.mkdir(parents=True, exist_ok=True); (RUN / f"measure_{which}_metadata.json").write_text(json.dumps(meta, indent=1, default=float)); print(json.dumps(meta, indent=1, default=float))


# ---------------------------------------------------------------- evaluate
def youden_count(c, gt):
    best = (-2, 0.0)
    for k in np.r_[0.0, np.unique(c)]:
        p = c > k; j = p[gt].mean() + (~p)[~gt].mean() - 1 if gt.any() and (~gt).any() else -1
        if j > best[0] + 1e-12:
            best = (float(j), float(k))
    return best


def evaluate():
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    _, A7 = fgadr_root(); d = A7.load(); sp = pd.read_csv(SPLIT_DIR / "fgadr_split.csv")[["image_id", "split"]]
    nf = pd.read_csv(ROW / "fgadr_measurer_v08_features.csv"); nf = nf[["image_id"] + [c for c in nf.columns if c.endswith("_count_per_million_fov")]]
    d = d.merge(sp, on="image_id").merge(nf.add_prefix("new_").rename(columns={"new_image_id": "image_id"}), on="image_id", validate="one_to_one")
    va, te = d[d.split == "validation"].reset_index(drop=True), d[d.split == "test"].reset_index(drop=True)
    k = {t: youden_count(va[f"new_{t}_count_per_million_fov"].to_numpy(), va[f"gt_{t}_count_per_million_fov"].to_numpy() > 0) for t in TARGETS}
    res = {"exploratory": True, "test_images": len(te), "validation_images": len(va), "count_rule_validation": {t: {"youden_j": v[0], "count_threshold": v[1]} for t, v in k.items()}}
    meta7 = json.loads((A7.RUN / "inference_metadata.json").read_text()); cut = np.asarray(meta7["e049_cutpoints"])
    L2 = json.loads((EXP / "artifacts/runs/brset_rule_error_audit_v02_recalibrated/auditor_definitions_locked.json").read_text())
    thr = {"referable": float(L2["decision_thresholds"]["referable_icdr"]), "any_dr": float(cut[0])}
    A = CFG["analysis"]; rng = np.random.RandomState(A["seed"]); B = [rng.randint(0, len(te), len(te)) for _ in range(A["bootstrap"])]; rows = []
    for decision, mg, pre in [("referable", 2, ""), ("any_dr", 1, "any_dr_")]:
        y = (te.grade.to_numpy() >= mg).astype(int); eg = te.expected_grade.to_numpy(); ai = (eg >= thr[decision]).astype(int); err = (ai != y).astype(int)
        s_ = eg - thr[decision]; a_ = np.abs(s_); sg = 2 * ai - 1; x0 = np.column_stack([a_, np.log(a_ + 0.01), sg, a_ * sg]); p0 = A7.oof(x0, err, A["seed"])
        src = A7.sources(decision); src["new_full"] = ("new_", {t: k[t][1] for t in CFG["rules"][f"{pre}new_full"]}); src["new_v03"] = ("new_", {t: k[t][1] for t in CFG["rules"][f"{pre}new_v03"]})
        R = {"ai": {"errors": int(err.sum()), "auroc": float(roc_auc_score(y, eg))}, "sources": {}}; boot = {}
        for name, (prefix, kk) in src.items():
            pos, margin = A7.rule(te, prefix, kk); v = A7.validity(ai, y, pos); bv = np.array([A7.validity(ai, y, pos, i)["all"]["validity_difference"] for i in B])
            v["all"]["ci"] = A7.ci(bv); v["rule_vs_reference_kappa"] = float(cohen_kappa_score(y, pos))
            dis = (pos != ai).astype(float); am = np.abs(margin); p2 = A7.oof(np.column_stack([x0, dis, am, dis * am]), err, A["seed"])
            v["error_detection"] = {"auroc_A0": float(roc_auc_score(err, p0)), "auroc_A2": float(roc_auc_score(err, p2)),
                                    "delta_ci": A7.ci([roc_auc_score(err[i], p2[i]) - roc_auc_score(err[i], p0[i]) for i in B if err[i].std()])}
            R["sources"][name] = v; boot[name] = bv
            rows.append({"decision": decision, "source": name, "validity_all": v["all"]["validity_difference"], "ci_low": v["all"]["ci"][0], "ci_high": v["all"]["ci"][1],
                         "validity_ai_positive": v["ai_positive"]["validity_difference"], "validity_ai_negative": v["ai_negative"]["validity_difference"],
                         "false_reassurance": v["all"]["false_reassurance"], "phi": v["phi_rule_error_ai_error"], "rule_kappa": v["rule_vs_reference_kappa"],
                         "auroc_A0": v["error_detection"]["auroc_A0"], "auroc_A2": v["error_detection"]["auroc_A2"]})
        R["comparisons"] = {f"{a}_minus_{b}": {"difference": float(R["sources"][a]["all"]["validity_difference"] - R["sources"][b]["all"]["validity_difference"]),
                                               "ci": A7.ci(boot[a] - boot[b])} for a, b in CFG["comparisons_fgadr_test"]}
        for c in R["comparisons"].values():
            c["supported"] = bool(c["ci"][0] > 0)
        res[f"fgadr_test_{decision}"] = R
    ds = pd.read_csv(ROW / "fgadr_measurer_v08_dice_stats.csv"); ds = ds[ds.split == "test"]
    res["fgadr_test_pooled_dice"] = {t: float(2 * ds[f"{t}_inter"].sum() / max(ds[f"{t}_pred"].sum() + ds[f"{t}_truth"].sum(), 1)) for t in TARGETS}
    agree = []
    for t in TARGETS:
        g = te[f"gt_{t}_count_per_million_fov"].to_numpy() > 0; p = te[f"new_{t}_count_per_million_fov"].to_numpy() > k[t][1]
        agree.append({"lesion": t, "gt_presence": float(g.mean()), "sensitivity": float(p[g].mean()) if g.any() else np.nan,
                      "specificity": float((~p)[~g].mean()) if (~g).any() else np.nan, "kappa": float(cohen_kappa_score(g, p))})
    res["fgadr_test_presence_agreement"] = agree
    res["brset"] = brset_compare()
    RUN.mkdir(parents=True, exist_ok=True); (RUN / "evaluation_summary.json").write_text(json.dumps(res, indent=1, default=float))
    pd.DataFrame(rows).to_csv(RUN / "fgadr_test_reason_by_source.csv", index=False); pd.DataFrame(agree).to_csv(RUN / "fgadr_test_presence_agreement.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string()); print(json.dumps({k_: res[k_]["comparisons"] for k_ in ("fgadr_test_referable", "fgadr_test_any_dr")}, indent=1))
    print(json.dumps(res["fgadr_test_pooled_dice"], indent=1)); print(pd.DataFrame(agree).round(3).to_string()); print(json.dumps(res["brset"], indent=1, default=float))


def brset_compare():
    """Paired patient bootstrap on the BRSET confirmation half: amendment-2 central validity (referable, AI positive) and all images."""
    sys.argv = [sys.argv[0], "reasons", CFG["brset"]["config"]]
    import analyze_brset_rule_error_audit as E  # noqa: E402  (v08 config: v08 features)
    runs = CFG["brset"]["compare_runs"] + [E.CFG["run_id"]]; feats = {}
    for r in runs:
        c = yaml.safe_load((EXP / ("configs/brset_rule_error_audit_fgadr_measurer_locked.yaml" if r == E.CFG["run_id"] else
                                   {"brset_rule_error_audit_v02_recalibrated": "configs/brset_rule_error_audit_recalibrated_locked.yaml",
                                    "brset_rule_error_audit_v03_measurement_enhanced": "configs/brset_rule_error_audit_measurement_enhanced_locked.yaml"}[r])).read_text())
        feats[r] = pd.read_csv(E.ROW / c.get("lesion_features_file", "brset_lesion_features.csv"))
    man = pd.read_csv(E.ROW / "brset_split_manifest.csv"); ai = pd.read_csv(E.ROW / "brset_ai_predictions.csv")
    base = man[man.role == "confirmation"].merge(ai, on="image_id").reset_index(drop=True); out = {"runs": runs}; sup = {}
    for r in runs:
        L = json.loads((EXP / "artifacts/runs" / r / "auditor_definitions_locked.json").read_text()); key = "referable_icdr"
        x = base.merge(feats[r], on="image_id", how="left")
        x["signed"] = x.expected_grade - L["decision_thresholds"][key]; x["ai_pos"] = (x.signed >= 0).astype(int); x["y_ref"] = (x.DR_ICDR >= 2).astype(int)
        kk = L["decisions"][key]["rule"]["count_thresholds_per_million_fov"]
        pos = np.column_stack([x[f"{t}_count_per_million_fov"].to_numpy() > v for t, v in kk.items()]).any(1).astype(int)
        sup[r] = (pos, x.ai_pos.to_numpy(), x.y_ref.to_numpy()); out[r] = {"rule": L["decisions"][key]["rule"], "phi": float(np.corrcoef(pos != x.y_ref, x.ai_pos != x.y_ref)[0, 1])}
    pid = base.patient_id.to_numpy(); up = np.unique(pid); g = {p: np.where(pid == p)[0] for p in up}; rng = np.random.RandomState(CFG["analysis"]["seed"])
    B = [np.concatenate([g[p] for p in rng.choice(up, len(up))]) for _ in range(CFG["analysis"]["bootstrap"])]
    import audit_fgadr_ground_truth_reasons as A7
    val = {r: {side: [] for side in ("all", "ai_positive")} for r in runs}
    for r in runs:
        pos, ai_, y_ = sup[r]; v = A7.validity(ai_, y_, pos)
        out[r].update({side: {k_: v[side][k_] for k_ in ("validity_difference", "ai_accuracy_support", "ai_accuracy_oppose", "false_reassurance", "support")} for side in ("all", "ai_positive")})
        for i in B:
            vb = A7.validity(ai_, y_, pos, i)
            for side in ("all", "ai_positive"):
                val[r][side].append(vb[side]["validity_difference"])
    new = E.CFG["run_id"]; out["comparisons"] = {}
    for r in CFG["brset"]["compare_runs"]:
        for side in ("ai_positive", "all"):
            dv = np.array(val[new][side]) - np.array(val[r][side])
            out["comparisons"][f"v08_minus_{r}_{side}"] = {"difference": float(out[new][side]["validity_difference"] - out[r][side]["validity_difference"]), "ci": A7.ci(dv), "supported": bool(A7.ci(dv)[0] > 0)}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "split":
        split()
    elif a[0] == "train":
        train(a[1], int(a[2]))
    elif a[0] == "calibrate":
        calibrate(a[1], int(a[2]))
    elif a[0] == "measure":
        measure(a[1])
    else:
        evaluate()
