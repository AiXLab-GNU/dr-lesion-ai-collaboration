"""E122 step 0: BRSET data audit and patient-level development/confirmation split (protocol sections 3.1 and 5).

Checks label/file agreement, provider SHA-256 for present files, and duplicates against every image in the E049 grading
manifest: exact (SHA-256) and near duplicates. Near duplicates (decision 60_brset_duplicate_audit_criterion, 2026-11-16):
the 64-bit difference hash at Hamming <= 4 is reported but not used, because it flagged 74% of BRSET as similar to
different eyes; instead the nearest E049 image by 32x32 retinal-field correlation is found for every BRSET image, the 50
most similar pairs are re-compared at 128x128, and a pair is a near duplicate when that correlation is >= 0.995. Then splits patients 50:50, stratified by
patient-maximum ICDR grade x camera, and writes the hashed split manifest. No AI output is read here.

Usage: prepare_brset_audit_split.py [workers]
"""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "studies/diabetic_retinopathy/experiments/E049_sota_accuracy_first_dr_grading/src"))
from sota_accuracy_first_grading import crop_retinal_field  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
CFG = yaml.safe_load((EXP / "configs/brset_rule_error_audit_locked.yaml").read_text())
RUN = EXP / "artifacts/runs" / CFG["run_id"]
ROW = Path(CFG["row_level_dir"])
BRSET = PROJECT / CFG["brset_root"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dhash(path):
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def hash_row(path):
    try:
        return str(path), sha256(path), dhash(path)
    except Exception as e:  # recorded, not fatal
        return str(path), f"error:{type(e).__name__}", -1


def fingerprint(path, size=32):
    with Image.open(path) as im:
        v = np.asarray(crop_retinal_field(im).convert("L").resize((size, size), Image.Resampling.BILINEAR), np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def fingerprint128(path):
    return fingerprint(path, 128)


def popcount64(x):
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (x * 0x0101010101010101) >> 56


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    RUN.mkdir(parents=True, exist_ok=True); ROW.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(BRSET / "label_brset.csv")
    lab["image_path"] = [str(BRSET / "fundus_photos" / f"{i}.jpg") for i in lab.image_id]
    lab["file_present"] = [Path(p).is_file() for p in lab.image_path]
    sums = dict(reversed(l.split()) for l in (BRSET / "SHA256SUMS.txt").read_text().splitlines() if l.strip())
    present = lab[lab.file_present]

    e049 = pd.read_csv(PROJECT / CFG["overlap_audit"]["e049_manifest"])
    with ProcessPoolExecutor(workers) as ex:
        b = list(ex.map(hash_row, present.image_path, chunksize=16))
        s = list(ex.map(hash_row, e049.image_path, chunksize=16))
    bh = pd.DataFrame(b, columns=["image_path", "sha256", "dhash"])
    sh = pd.DataFrame(s, columns=["image_path", "sha256", "dhash"])
    bh["provider_sha256"] = [sums.get(f"fundus_photos/{Path(p).name}") for p in bh.image_path]
    bh["sha256_match"] = bh.sha256 == bh.provider_sha256

    exact = set(bh.sha256) & set(sh.sha256)
    src = np.array([v for v in sh.dhash if v >= 0], dtype=np.uint64)
    near = []
    maxh = int(CFG["overlap_audit"]["dhash64_maximum_hamming_distance_reported_only"])
    for p, v in zip(bh.image_path, bh.dhash):
        if v < 0:
            continue
        d = popcount64(np.bitwise_xor(src, np.uint64(v))).astype(int)
        m = int(d.min())
        if m <= maxh:
            near.append({"image_path": p, "min_hamming": m, "n_within": int((d <= maxh).sum())})

    with ProcessPoolExecutor(workers) as ex:
        fx = np.stack(list(ex.map(fingerprint, bh.image_path, chunksize=32))); fy = np.stack(list(ex.map(fingerprint, sh.image_path, chunksize=32)))
    best, arg = np.empty(len(fx)), np.empty(len(fx), int)
    for i in range(0, len(fx), 2000):
        s_ = fx[i:i + 2000] @ fy.T; arg[i:i + 2000] = s_.argmax(1); best[i:i + 2000] = s_.max(1)
    top = np.argsort(-best)[:50]
    with ProcessPoolExecutor(workers) as ex:
        c128 = [float(a @ b) for a, b in zip(ex.map(fingerprint128, bh.image_path.iloc[top]), ex.map(fingerprint128, sh.image_path.iloc[arg[top]]))]
    near_fp = [bh.image_path.iloc[i] for i, c in zip(top, c128) if c >= 0.995]
    exact_paths = set(bh.image_path[bh.sha256.isin(exact)])
    ok = lab.merge(bh[["image_path", "sha256_match"]], on="image_path", how="left")
    ok["usable"] = ok.file_present & ok.sha256_match.fillna(False).astype(bool) & ~ok.image_path.isin(exact_paths | set(near_fp))
    use = ok[ok.usable].copy()
    pat = use.groupby("patient_id").agg(max_icdr=("DR_ICDR", "max"), camera=("camera", "first")).reset_index()
    pat["stratum"] = pat.max_icdr.astype(str) + "|" + pat.camera
    rng = np.random.default_rng(int(CFG["split"]["seed"]))
    pat["role"] = ""
    for _, g in pat.groupby("stratum"):
        idx = rng.permutation(g.index.to_numpy())
        k = int(np.floor(len(idx) / 2 + rng.uniform()))  # unbiased rounding of odd strata
        pat.loc[idx[:k], "role"] = "development"; pat.loc[idx[k:], "role"] = "confirmation"
    use = use.merge(pat[["patient_id", "role"]], on="patient_id")
    cams = use.groupby("patient_id").camera.nunique()

    keep = ["image_id", "patient_id", "role", "image_path", "camera", "exam_eye", "DR_ICDR", "DR_SDRG", "quality", "focus",
            "illumination", "image_field", "artifacts", "hemorrhage", "macular_edema", "diabetic_retinopathy", "diabetes"]
    split_path = ROW / "brset_split_manifest.csv"
    use[keep].sort_values("image_id").to_csv(split_path, index=False)
    audit = {
        "labels": len(lab), "patients": int(lab.patient_id.nunique()), "files_present": int(lab.file_present.sum()),
        "files_missing": int((~lab.file_present).sum()), "missing_listed_in_provider_sha256sums": int(sum(f"fundus_photos/{Path(p).name}" in sums for p in lab.image_path[~lab.file_present])),
        "sha256_mismatch_or_error": int((~bh.sha256_match).sum()),
        "e049_manifest_images": len(e049), "e049_hash_errors": int((sh.dhash < 0).sum()),
        "exact_duplicates_with_e049": len(exact), "dhash64_hamming_le4_reported_not_used": len(near),
        "fingerprint32_max_corr": {"median": float(np.median(best)), "max": float(best.max())},
        "fingerprint128_top50_corr": {"min": min(c128), "max": max(c128)}, "near_duplicates_with_e049": len(near_fp),
        "near_duplicate_rule": "top-50 by 32px retinal-field correlation, re-compared at 128px, duplicate if >= 0.995",
        "usable_images": len(use), "usable_patients": int(use.patient_id.nunique()),
        "patients_with_two_cameras": int((cams > 1).sum()),
        "split": {r: {"images": int((use.role == r).sum()), "patients": int(use[use.role == r].patient_id.nunique()),
                      "icdr": use[use.role == r].DR_ICDR.value_counts().sort_index().to_dict(),
                      "referable_icdr_ge2": int((use[use.role == r].DR_ICDR >= 2).sum())} for r in ["development", "confirmation"]},
        "split_manifest_sha256": sha256(split_path),
    }
    (RUN / "data_audit.json").write_text(json.dumps(audit, indent=1, default=int))
    (RUN / "split_manifest_hash.json").write_text(json.dumps({"path": "row-level (not in repository)", "sha256": audit["split_manifest_sha256"], "seed": CFG["split"]["seed"]}, indent=1))
    pd.DataFrame(near).to_csv(ROW / "near_duplicates_with_e049.csv", index=False)
    print(json.dumps(audit, indent=1, default=int))
