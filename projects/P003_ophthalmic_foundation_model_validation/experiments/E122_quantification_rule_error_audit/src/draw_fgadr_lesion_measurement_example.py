"""E122 amendment 9-10 illustration: one FGADR test image — expert lesion masks vs v08 measurer, full view, a zoomed
region and the measured numbers (count per image, area % of the retinal field) that enter the lesion classifier.

Usage: CUDA_VISIBLE_DEVICES=<gpu> python src/draw_fgadr_lesion_measurement_example.py <image_id.png> <out.png>   [GPU]
The figure contains FGADR pixels: keep it in the gitignored run folder; never commit, publish or put it in decks.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation, label

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import infer_brset_ai_and_lesions as V2  # noqa: E402

assert os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available(), "GPU required"
WS = SRC.parents[4]
R = WS / "resources/datasets/public_dr/fgadr/seg_set"
M = Path("work/e122_fgadr/measurer_v08")
L = [("microaneurysm", "Microaneurysms_Masks", "Microaneurysm", (255, 255, 0)),
     ("hemorrhage", "Hemohedge_Masks", "Hemorrhage", (255, 0, 0)),
     ("hard_exudate", "HardExudate_Masks", "Hard exudate", (0, 255, 255)),
     ("soft_exudate", "SoftExudate_Masks", "Soft exudate", (255, 0, 255)),
     ("irma", "IRMA_Masks", "IRMA", (0, 255, 0)),
     ("neovascularization", "Neovascularization_Masks", "Neovascularization", (255, 140, 0))]
iid, out = sys.argv[1], sys.argv[2]
dev = torch.device("cuda")
im = np.asarray(Image.open(R / "Original_Images" / iid).convert("RGB"))
h, w = im.shape[:2]
fov = V2.retinal_fov(im)
ds = V2.BrsetDataset(__import__("pandas").DataFrame({"image_id": [iid], "image_path": [str(R / "Original_Images" / iid)]}))
_, seg, _ = ds[0]
seg = seg[None].to(dev).float()
gt, pr = {}, {}
with torch.inference_mode():
    for t, d, _, _ in L:
        p = R / d / iid
        gt[t] = (np.asarray(Image.open(p).convert("L")) > 127) if p.exists() else np.zeros((h, w), bool)
        ups = []
        for s in (20261202, 20261203):
            thr = float(json.loads((M / t / f"validation_seed-{s}.json").read_text())["threshold"])
            m = V2.Vgg16HedStyleSegmenter().to(dev)
            m.load_state_dict(torch.load(M / t / f"model_seed-{s}.pt", map_location="cpu", weights_only=True)["model_state_dict"])
            m.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = (torch.sigmoid(m(seg)[:, 0].float()) >= thr)[0].cpu().numpy()
            ups.append((np.asarray(Image.fromarray(q.astype(np.uint8) * 255).resize((w, h), Image.Resampling.NEAREST)) > 0) & fov)
        pr[t] = ups[0] & ups[1]


def overlay(masks, dil):
    ov = im.astype(float).copy()
    for t, _, _, col in L:
        m = masks[t]
        if not m.any():
            continue
        m2 = binary_dilation(m, iterations=dil) if dil else m
        ov[m2] = 0.3 * ov[m2] + 0.7 * np.array(col)
    return ov.astype(np.uint8)


def stats(masks):
    nfov = fov.sum()
    return {t: (label(masks[t] & fov)[1], 100 * (masks[t] & fov).sum() / nfov) for t, *_ in L}


sg, sp = stats(gt), stats(pr)
dens = sum(gt[t].astype(float) for t, *_ in L) + sum(pr[t].astype(float) for t, *_ in L)
k = 401
ii = np.cumsum(np.cumsum(np.pad(dens, ((1, 0), (1, 0))), 0), 1)
sums = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
y0, x0 = np.unravel_index(np.argmax(sums), sums.shape)
fig = plt.figure(figsize=(21, 15))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.12, wspace=0.04)
titles = ["Original", "Expert masks (dilated)", "v08 measurer (dilated)"]
for j, img in enumerate([im, overlay(gt, 3), overlay(pr, 3)]):
    a = fig.add_subplot(gs[0, j]); a.imshow(img); a.set_title(titles[j], fontsize=16); a.axis("off")
    a.add_patch(Rectangle((x0, y0), k, k, fill=False, ec="white", lw=2))
for j, img in enumerate([im, overlay(gt, 0), overlay(pr, 0)]):
    a = fig.add_subplot(gs[1, j]); a.imshow(img[y0:y0 + k, x0:x0 + k], interpolation="nearest")
    a.set_title(["Zoom (white box)", "Zoom: expert (no dilation)", "Zoom: v08 (no dilation)"][j], fontsize=14); a.axis("off")
rows = [f"{n:<19}{sg[t][0]:>6}{sg[t][1]:>9.3f}%{sp[t][0]:>8}{sp[t][1]:>9.3f}%" for t, _, n, _ in L]
txt = f"{'lesion':<19}{'expert n':>6}{'area':>10}{'v08 n':>8}{'area':>10}\n" + "\n".join(rows)
fig.text(0.5, 0.03, txt, ha="center", va="top", family="monospace", fontsize=13)
fig.legend(handles=[Patch(color=np.array(c) / 255, label=n) for *_, n, c in L], loc="upper center", bbox_to_anchor=(0.5, 0.085),
           ncol=6, fontsize=13, frameon=False)
fig.suptitle(f"FGADR test image {iid}: lesion measurement, expert vs v08 (n = connected components in the retinal field)", fontsize=17, y=0.93)
plt.savefig(out, dpi=60, bbox_inches="tight")
print(json.dumps({"cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "gpu": torch.cuda.get_device_name(0), "out": out,
                  "zoom_box_xywh": [int(x0), int(y0), k, k], "expert": sg, "v08": sp}, default=float))
