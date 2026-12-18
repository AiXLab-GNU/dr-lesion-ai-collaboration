"""E122 GPU step: frozen E049 universal grader and fixed E109 lesion segmenters on every usable BRSET image.

AI: E049 universal checkpoint (SHA-256 checked against its development lock), horizontal-flip TTA, expected grade
decoded with the locked cutpoints (no BRSET tuning). Lesions: microaneurysm, hemorrhage, hard exudate; two seeds
each at 1280 px after CLAHE + median filter with the locked thresholds, intersection of the two seed masks within
the retinal FOV at original resolution (same as the E109 Messidor external application). Labels are not read.

Usage: CUDA_VISIBLE_DEVICES=<gpu> infer_brset_ai_and_lesions.py [workers]
Row-level outputs go to the configured /tmp directory only.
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
import yaml
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
DR = PROJECT / "studies/diabetic_retinopathy/experiments"
for sub in ["E049_sota_accuracy_first_dr_grading/src", "E068_grade4_algorithm_assisted_truth_bridge/src", "E061_near_sota_dr_grading_clinical_feature_use/src"]:
    sys.path.insert(0, str(DR / sub))
from sota_accuracy_first_grading import DRGrader, image_transform, scores_to_grade  # noqa: E402
from vphe_hed_style_segmentation import Vgg16HedStyleSegmenter, _clahe_and_denoise  # noqa: E402
from near_sota_clinical_feature_use import retinal_fov  # noqa: E402

CFG = yaml.safe_load((EXP / "configs/brset_rule_error_audit_locked.yaml").read_text())
RUN = EXP / "artifacts/runs" / CFG["run_id"]
ROW = Path(CFG["row_level_dir"])
SIZE = int(CFG["lesions"]["inference_size"])
TARGETS = list(CFG["lesions"]["targets"])
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class BrsetDataset(Dataset):
    def __init__(self, frame):
        self.f = frame.reset_index(drop=True); self.t = image_transform(False)

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        r = self.f.iloc[i]
        with Image.open(r.image_path) as src:
            im = src.convert("RGB")
            ai = self.t(im)
            seg = np.asarray(_clahe_and_denoise(im).resize((SIZE, SIZE), Image.Resampling.BILINEAR), np.float32) / 255.0
        seg = torch.from_numpy(((seg - MEAN) / STD).transpose(2, 0, 1).copy()).half()
        return ai, seg, r.image_id


def quantify(args):
    """Original-resolution intersection masks within the FOV -> per-target features."""
    image_id, path, packed = args
    with Image.open(path) as src:
        rgb = np.asarray(src.convert("RGB"))
    h, w = rgb.shape[:2]
    fov = retinal_fov(rgb); nf = max(int(fov.sum()), 1)
    cy = float(np.nonzero(fov)[0].mean()) if fov.any() else h / 2
    out = {"image_id": image_id, "width": w, "height": h, "fov_pixels": nf}
    for t, bits in packed.items():
        seeds = []
        for b in bits:
            m = np.unpackbits(b)[: SIZE * SIZE].reshape(SIZE, SIZE).astype(np.uint8) * 255
            seeds.append((np.asarray(Image.fromarray(m).resize((w, h), Image.Resampling.NEAREST)) > 0) & fov)
        inter = seeds[0] & seeds[1]
        lab, n = ndimage.label(inter)
        out[f"{t}_count_per_million_fov"] = n / nf * 1e6
        out[f"{t}_area_fraction_fov"] = float(inter.sum()) / nf
        out[f"{t}_seed_dice"] = float(2 * inter.sum() / max(seeds[0].sum() + seeds[1].sum(), 1))
        if t == "hemorrhage":
            if n:
                rows = np.asarray(ndimage.center_of_mass(inter, lab, range(1, n + 1)))[:, 0]
                sup = int((rows < cy).sum())
            else:
                sup = 0
            out["hemorrhage_superior_count"], out["hemorrhage_inferior_count"] = sup, n - sup
    return out


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    assert torch.cuda.is_available(), "CUDA is required; CPU fallback is forbidden"
    dev = torch.device("cuda")
    man = pd.read_csv(ROW / "brset_split_manifest.csv")[["image_id", "image_path"]]  # no labels or roles used
    path_of = dict(zip(man.image_id, man.image_path))

    src_run = PROJECT / CFG["ai"]["checkpoint_run"]
    ck_path = src_run / "selected_model_universal.pt"; lock = json.loads((src_run / "development_lock_universal.json").read_text())
    assert sha256(ck_path) == lock["checkpoint_sha256"], "E049 checkpoint changed after its development lock"
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    grader = DRGrader(); grader.load_state_dict(ck["state_dict"], strict=True); grader.to(dev).eval()
    cut = np.asarray(ck["cutpoints"], float)

    gen = PROJECT / CFG["lesions"]["generator_run"]; segs = {}; ck_hash = {}
    for t, v in CFG["lesions"]["targets"].items():
        segs[t] = []
        for seed, thr in zip(v["seeds"], v["thresholds"]):
            p = gen / t / f"model_seed-{seed}.pt"; ck_hash[f"{t}_{seed}"] = sha256(p)
            m = Vgg16HedStyleSegmenter().to(dev); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model_state_dict"]); m.eval()
            segs[t].append((m, float(thr)))

    loader = DataLoader(BrsetDataset(man), batch_size=8, num_workers=workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    ai_rows, futures = [], []
    pool = ProcessPoolExecutor(max(8, workers // 2)); t0 = time.time(); done = 0
    with torch.inference_mode():
        for ai, seg, ids in loader:
            ai = ai.to(dev, non_blocking=True); seg = seg.to(dev, non_blocking=True).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prob = ((grader(ai).softmax(1) + grader(torch.flip(ai, dims=[3])).softmax(1)) / 2).float().cpu().numpy()
                masks = {t: [(torch.sigmoid(m(seg)[:, 0].float()) >= thr).cpu().numpy() for m, thr in ms] for t, ms in segs.items()}
            for k, iid in enumerate(ids):
                ai_rows.append({"image_id": iid, **{f"probability_{g}": float(prob[k, g]) for g in range(5)}})
                packed = {t: [np.packbits(s[k]) for s in v] for t, v in masks.items()}
                futures.append(pool.submit(quantify, (iid, path_of[iid], packed)))
            done += len(ids)
            if done % 800 < len(ids):
                print(f"{done}/{len(man)} images, {time.time() - t0:.0f}s", flush=True)
    feats = pd.DataFrame([f.result() for f in futures]); pool.shutdown()

    ai = pd.DataFrame(ai_rows)
    pr = ai[[f"probability_{g}" for g in range(5)]].to_numpy()
    ai["expected_grade"] = pr @ np.arange(5)
    ai["predicted_grade"] = scores_to_grade(ai.expected_grade.to_numpy(), cut)
    ai.to_csv(ROW / "brset_ai_predictions.csv", index=False)
    feats.to_csv(ROW / "brset_lesion_features.csv", index=False)
    meta = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": torch.cuda.get_device_name(0),
            "images": len(ai), "seconds": round(time.time() - t0), "e049_checkpoint_sha256": lock["checkpoint_sha256"],
            "e049_cutpoints": cut.tolist(), "segmenter_checkpoint_sha256": ck_hash, "torch": torch.__version__,
            "predicted_grade_counts": ai.predicted_grade.value_counts().sort_index().to_dict(),
            "lesion_positive_fraction": {t: float((feats[f"{t}_count_per_million_fov"] > 0).mean()) for t in TARGETS},
            "median_seed_dice": {t: float(feats[f"{t}_seed_dice"].median()) for t in TARGETS}}
    (RUN / "inference_metadata.json").write_text(json.dumps(meta, indent=1, default=int)); print(json.dumps(meta, indent=1, default=int))
