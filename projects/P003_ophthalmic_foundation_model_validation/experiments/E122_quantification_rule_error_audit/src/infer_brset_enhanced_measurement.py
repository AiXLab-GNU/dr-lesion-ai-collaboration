"""E122 amendment 4 (measurement enhancement step 1, no retraining): GPU re-measurement of BRSET lesions.

Four fixed E109 segmenters (microaneurysm, hemorrhage, hard exudate, cotton-wool spot; two seeds each, 1280 px, CLAHE +
median) with a pixel-threshold grid (locked E109 per-seed values, 0.95, 0.97, 0.99; two-seed intersection), plus
false-positive filtering: AutoMorph vessel ensemble (10 models, 912 px, mean >= 0.5, dilated 2 px) removes red-lesion
detections, AutoMorph lwnet optic-disc ensemble (8 models, 512 px, dilated by 20% of the disc radius) removes all
detections, and components < 3 px (and microaneurysm > 150 px) are dropped. Counts and area fractions are computed in
the 1280 px retinal FOV for every (target, threshold, raw|filtered) cell. Labels are not read.

Usage: CUDA_VISIBLE_DEVICES=<gpu> infer_brset_enhanced_measurement.py [workers] [smoke_n]
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
REPO = PROJECT.parents[1]
DR = PROJECT / "studies/diabetic_retinopathy/experiments"
for sub in ["E068_grade4_algorithm_assisted_truth_bridge/src", "E061_near_sota_dr_grading_clinical_feature_use/src"]:
    sys.path.insert(0, str(DR / sub))
from vphe_hed_style_segmentation import Vgg16HedStyleSegmenter, _clahe_and_denoise  # noqa: E402
from near_sota_clinical_feature_use import retinal_fov  # noqa: E402

AM = REPO / "resources/third_party/AutoMorph-sparse"
sys.path.insert(0, str(AM / "M2_Vessel_seg"))
from model import Segmenter  # noqa: E402
sys.path.insert(0, str(AM / "M2_lwnet_disc_cup"))
from models.get_model import get_arch  # noqa: E402

CFG = yaml.safe_load((EXP / "configs/brset_rule_error_audit_locked.yaml").read_text())
ROW = Path(CFG["row_level_dir"])
RUN = EXP / "artifacts/runs/brset_measurement_enhanced_v01"
GEN = PROJECT / CFG["lesions"]["generator_run"]
SIZE, VSIZE, DSIZE = 1280, 912, 512
TARGETS = {"microaneurysm": [0.90, 0.90], "hemorrhage": [0.90, 0.90], "hard_exudate": [0.90, 0.85], "cotton_wool_spot": [0.85, 0.85]}
SEEDS = [109031, 109032]
GRID = {"locked": None, "095": 0.95, "097": 0.97, "099": 0.99}
RED = {"microaneurysm", "hemorrhage"}
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Brset(Dataset):
    def __init__(self, frame):
        self.f = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        r = self.f.iloc[i]
        with Image.open(r.image_path) as src:
            im = src.convert("RGB")
        seg = np.asarray(_clahe_and_denoise(im).resize((SIZE, SIZE), Image.Resampling.BILINEAR), np.float32) / 255.0
        seg = torch.from_numpy(((seg - MEAN) / STD).transpose(2, 0, 1).copy())
        v = np.asarray(im.resize((VSIZE, VSIZE), Image.Resampling.BILINEAR), np.float32)  # AutoMorph/E011 FOV normalisation
        valid = v[..., 0] > 40
        if valid.sum() < 100:
            valid = v.max(2) > 10
        mu, sd = v[valid].mean(0), v[valid].std(0); sd[sd < 1e-6] = 1.0
        ves = torch.from_numpy(((v - mu) / sd).transpose(2, 0, 1).copy())
        disc = torch.from_numpy((np.asarray(im.resize((DSIZE, DSIZE), Image.Resampling.BILINEAR), np.float32) / 255.0).transpose(2, 0, 1).copy())
        return seg, ves, disc, r.image_id


def quantify(args):
    image_id, path, packed, vessel_bits, disc_bits = args
    unpack = lambda b: np.unpackbits(b)[: SIZE * SIZE].reshape(SIZE, SIZE).astype(bool)
    with Image.open(path) as src:
        rgb = np.asarray(src.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    fov = retinal_fov(rgb); nf = max(int(fov.sum()), 1)
    vessel = ndimage.binary_dilation(unpack(vessel_bits), iterations=2)
    disc = unpack(disc_bits); out = {"image_id": image_id, "fov_pixels_1280": nf, "vessel_area_fraction": float((vessel & fov).sum() / nf)}
    lab, n = ndimage.label(disc)
    if n:
        sizes = ndimage.sum(disc, lab, range(1, n + 1)); keep = lab == (int(np.argmax(sizes)) + 1)
        r = np.sqrt(keep.sum() / np.pi); disc_ex = ndimage.binary_dilation(keep, iterations=max(1, int(round(0.2 * r))))
        out["disc_found"] = 1; out["disc_area_fraction"] = float(keep.sum() / nf)
    else:
        disc_ex = np.zeros_like(disc); out["disc_found"] = 0; out["disc_area_fraction"] = 0.0
    for (t, tag), bits in packed.items():
        raw = unpack(bits) & fov
        filt = raw & ~disc_ex
        if t in RED:
            filt &= ~vessel
        for name, m in [("raw", raw), ("filt", filt)]:
            lab, n = ndimage.label(m)
            if name == "filt" and n:
                sizes = ndimage.sum(m, lab, range(1, n + 1))
                ok = sizes >= 3
                if t == "microaneurysm":
                    ok &= sizes <= 150
                n = int(ok.sum()); area = float(sizes[ok].sum())
            else:
                area = float(m.sum())
            out[f"{t}__{tag}__{name}__count_per_million_fov"] = n / nf * 1e6
            out[f"{t}__{tag}__{name}__area_fraction_fov"] = area / nf
    return out


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "set CUDA_VISIBLE_DEVICES"
    assert torch.cuda.is_available(), "CUDA is required; CPU fallback is forbidden"
    dev = torch.device("cuda")
    man = pd.read_csv(ROW / "brset_split_manifest.csv")[["image_id", "image_path"]]  # no labels or roles used
    smoke = len(sys.argv) > 2
    if smoke:  # smoke test: first N images, outputs go to the temporary directory only
        man = man.head(int(sys.argv[2])); RUN = Path("work/e122_smoke"); ROW = RUN
    path_of = dict(zip(man.image_id, man.image_path))
    RUN.mkdir(parents=True, exist_ok=True); hashes = {}
    segs = {}
    for t, thr in TARGETS.items():
        segs[t] = []
        for s, th in zip(SEEDS, thr):
            p = GEN / t / f"model_seed-{s}.pt"; hashes[f"{t}_{s}"] = sha256(p)
            m = Vgg16HedStyleSegmenter().to(dev); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"]); m.eval()
            segs[t].append((m, th))
    vessels = []
    for s in range(24, 44, 2):
        p = AM / f"M2_Vessel_seg/Saved_model/train_on_ALL-SIX/20210630_uniform_thres40_ALL-SIX_savebest_randomseed_{s}/G_best_F1_epoch.pth"
        m = Segmenter(input_channels=3, n_filters=32, n_classes=1, bilinear=False); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); vessels.append(m.eval().to(dev))
    discs = []
    for s in range(28, 44, 2):
        p = AM / f"M2_lwnet_disc_cup/experiments/wnet_All_three_1024_disc_cup/{s}/model_checkpoint.pth"
        m = get_arch("wnet", n_classes=3); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"]); discs.append(m.eval().to(dev))

    loader = DataLoader(Brset(man), batch_size=4, num_workers=workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    pool = ProcessPoolExecutor(max(8, workers)); futures = []; t0 = time.time(); done = 0
    with torch.inference_mode():
        for seg, ves, disc, ids in loader:
            seg, ves, disc = seg.to(dev, non_blocking=True), ves.to(dev, non_blocking=True), disc.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probs = {t: [torch.sigmoid(m(seg)[:, 0].float()) for m, _ in ms] for t, ms in segs.items()}
                vp = sum(torch.sigmoid(m(ves).float()) for m in vessels) / len(vessels)
                dp = sum(F.softmax(m(disc)[1].float(), 1) for m in discs) / len(discs)
            vmask = (F.interpolate(vp, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0] >= 0.5).cpu().numpy()
            dmask = (F.interpolate(dp, size=(SIZE, SIZE), mode="bilinear", align_corners=False).argmax(1) != 0).cpu().numpy()
            cells = {}
            for t, (p1, p2) in probs.items():
                for tag, thr in GRID.items():
                    a, b = (TARGETS[t] if thr is None else (thr, thr))
                    cells[(t, tag)] = ((p1 >= a) & (p2 >= b)).cpu().numpy()
            for k, iid in enumerate(ids):
                packed = {key: np.packbits(v[k]) for key, v in cells.items()}
                futures.append(pool.submit(quantify, (iid, path_of[iid], packed, np.packbits(vmask[k]), np.packbits(dmask[k]))))
            done += len(ids)
            if done % 800 < len(ids):
                print(f"{done}/{len(man)} images, {time.time() - t0:.0f}s", flush=True)
    feats = pd.DataFrame([f.result() for f in futures]); pool.shutdown()
    out = ROW / "brset_lesion_features_enhanced_grid.csv"; feats.to_csv(out, index=False)
    meta = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": torch.cuda.get_device_name(0), "images": len(feats),
            "seconds": round(time.time() - t0), "torch": torch.__version__, "lesion_segmenter_sha256": hashes, "targets_locked_thresholds": TARGETS,
            "threshold_grid": GRID, "vessel_models": 10, "disc_models": 8, "disc_found_fraction": float(feats.disc_found.mean()),
            "median_vessel_area_fraction": float(feats.vessel_area_fraction.median()), "grid_file_sha256": sha256(out)}
    (RUN / "measurement_metadata.json").write_text(json.dumps(meta, indent=1, default=int)); print(json.dumps(meta, indent=1, default=int))
