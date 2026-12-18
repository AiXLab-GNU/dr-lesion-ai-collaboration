#!/usr/bin/env python3
"""Render the external-site figure of the DR collaboration study (TVST manuscript v02 Figure 6, trust deck v02 slide 33).

Panel A: median microaneurysm count per grade (per million field pixels), FGADR vs MAPLES-DR.
Panel B: combined ΔQWK vs the public-data AI (95% CI) with the FGADR-trained lesion-based DR model (no retraining)
         and with the model refitted on each external dataset.

The numbers are summary values copied from the manuscript (Results 3.4 (1)-(3)); no images or per-image data are read.
Labels describe what was observed and do not attribute the difference to a cause (marking habit, image scale or grading
practice cannot be separated with these data).

Moved from the temporary deck chart script (make_dr_charts_v02.py, chart 9) on 2026-12-16; drawing code and style are
unchanged, only the labels were made neutral.

Outputs
  manuscript (default): docs/manuscript/figures/dr_collab_fig06_site_marking_v02_ko.png (200 dpi)
                        docs/manuscript/figures/dr_collab_fig06_site_marking_v02.png (300 dpi, panel letters A/B)
                        docs/manuscript/tvst_latex_submission/figures/figure_6_site_marking_v02.tif (300 dpi, LZW)
  deck (--deck-dir DIR): DIR/dr_external_marking_ko.png and DIR/dr_external_marking_en.png (200 dpi, deck wording)

Usage (repository root):
  .venv/bin/python projects/P003_ophthalmic_foundation_model_validation/studies/diabetic_retinopathy/code/render_dr_collab_site_marking_figure.py [--deck-dir DIR]
"""
import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STUDY = Path(__file__).resolve().parents[1]
FIG_DIR = STUDY / "docs/manuscript/figures"
TIF_DIR = STUDY / "docs/manuscript/tvst_latex_submission/figures"
FONT_FILES = [Path.home() / ".local/share/fonts/NotoSansCJK-Regular.ttc", Path.home() / ".local/share/fonts/NotoSansCJK-Bold.ttc"]
NAVY, TEAL, ORANGE, GRAY, INK, GRID, LIGHT = "#1F3A68", "#0F766E", "#C2410C", "#64748B", "#1F2937", "#DDE1E8", "#94A3B8"

# Summary values (manuscript Results 3.4).
MA_FGADR = [0, 2.3, 2.3, 4.7, 2.5]          # median microaneurysm count per million field pixels, grades 0-4
MA_MAPLES = [2.4, 11.6, 34.7, 66.8, 48.9]
NO_RETRAIN = ([-0.146, -0.059], [-0.266, -0.145], [-0.043, 0.021])   # ΔQWK, CI low, CI high: MAPLES, DDR
REFIT = ([0.027, 0.081], [-0.016, 0.030], [0.078, 0.137])
DEV_GAIN = 0.081                                                      # FGADR development-set gain (dashed line)

KO_GRADES = ["0\n없음", "1\n경증", "2\n중등도", "3\n중증", "4\n증식성"]
EN_GRADES = ["0\nnone", "1\nmild", "2\nmoderate", "3\nsevere", "4\nPDR"]
LABELS = {
    "ms_ko": dict(grades=KO_GRADES, a_left="FGADR", a_right="MAPLES", a_title="같은 등급, 다른 미세동맥류 개수",
                  a_ylabel="미세동맥류 개수 중앙값 (백만 화소당)", sites=["MAPLES", "DDR"],
                  b_no="재학습 없음 (FGADR로 학습)", b_refit="재학습 (각 자료로)", b_dev="FGADR +0.081",
                  b_ylabel="AI 대비 결합 ΔQWK (95% CI)", b_title="결합 이득: 재학습 없음 대 재학습"),
    "ms_en": dict(grades=EN_GRADES, a_left="FGADR", a_right="MAPLES", a_title="Same grade, different microaneurysm counts",
                  a_ylabel="median microaneurysm count\n(per million field pixels)", sites=["MAPLES", "DDR"],
                  b_no="no retraining (FGADR-trained)", b_refit="refitted on each dataset", b_dev="FGADR +0.081",
                  b_ylabel="combined ΔQWK vs AI (95% CI)", b_title="Combined gain: no retraining vs refitted"),
    "deck_ko": dict(grades=KO_GRADES, a_left="UAE 자료", a_right="외부 자료", a_title="같은 등급, 다른 미세동맥류 개수",
                    a_ylabel="미세동맥류 개수 중앙값 (백만 화소당)", sites=["외부 ①", "외부 ②"],
                    b_no="UAE 학습 병변 기반 DR 모델", b_refit="현지 재학습 병변 기반 DR 모델", b_dev="UAE 자료 +0.081",
                    b_ylabel="AI 대비 결합 ΔQWK (95% CI)", b_title="결합 이득: UAE 학습 대 현지 재학습"),
    "deck_en": dict(grades=EN_GRADES, a_left="UAE set", a_right="external set", a_title="Same grade, different microaneurysm counts",
                    a_ylabel="median microaneurysm count\n(per million field pixels)", sites=["external ①", "external ②"],
                    b_no="UAE-set lesion-based DR model", b_refit="site-refit lesion-based DR model", b_dev="UAE set +0.081",
                    b_ylabel="combined ΔQWK vs AI (95% CI)", b_title="Combined gain: UAE-set vs site-refit"),
}


def set_style(korean):
    for f in FONT_FILES:
        if f.exists():
            fm.fontManager.addfont(str(f))
    cjk = [f.name for f in fm.fontManager.ttflist if "CJK" in f.name and "Mono" not in f.name]
    if korean and not cjk:
        raise SystemExit("Noto Sans CJK font not found; Korean labels would not render")
    plt.rcParams.update({"font.family": cjk[0] if korean else "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRAY,
                         "axes.labelcolor": GRAY, "axes.unicode_minus": False, "xtick.color": GRAY, "ytick.color": GRAY,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "axes.titlesize": 11.5, "axes.titlecolor": INK, "savefig.dpi": "figure"})


def render(variant, path, manuscript_en=False):
    L = LABELS[variant]
    set_style(variant.endswith("_ko"))
    if manuscript_en:
        plt.rcParams["savefig.dpi"] = 300
    f, (a, b) = plt.subplots(1, 2, figsize=(8.69, 3.4), dpi=200)
    for ax in (a, b):
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    x = np.arange(5); w = 0.36
    a.bar(x - w / 2, MA_FGADR, w, color=NAVY, label=L["a_left"])
    a.bar(x + w / 2, MA_MAPLES, w, color=ORANGE, label=L["a_right"])
    for i in range(5):
        a.text(x[i] - w / 2, MA_FGADR[i] + 1.2, f"{MA_FGADR[i]:.1f}", ha="center", fontsize=7.5, color=NAVY, fontweight="bold")
        a.text(x[i] + w / 2, MA_MAPLES[i] + 1.2, f"{MA_MAPLES[i]:.1f}", ha="center", fontsize=7.5, color=ORANGE, fontweight="bold")
    a.set_xticks(x, L["grades"], fontsize=8.5); a.set_ylim(0, 80); a.set_ylabel(L["a_ylabel"])
    a.legend(frameon=False, fontsize=8, loc="upper left"); a.set_title(L["a_title"])
    (tr, trl, trh), (wi, wil, wih) = NO_RETRAIN, REFIT
    x = np.arange(2)
    b.bar(x - w / 2, tr, w, color=LIGHT, yerr=[np.array(tr) - trl, np.array(trh) - tr], capsize=3, ecolor=GRAY, label=L["b_no"])
    b.bar(x + w / 2, wi, w, color=TEAL, yerr=[np.array(wi) - wil, np.array(wih) - wi], capsize=3, ecolor=GRAY, label=L["b_refit"])
    for i in range(2):
        b.text(x[i] - w / 2, trl[i] - 0.025, f"{tr[i]:+.3f}", ha="center", fontsize=8, color=GRAY, fontweight="bold", va="top")
        b.text(x[i] + w / 2, wih[i] + 0.012, f"{wi[i]:+.3f}", ha="center", fontsize=8, color=TEAL, fontweight="bold")
    b.axhline(0, color=INK, lw=0.9); b.axhline(DEV_GAIN, color=NAVY, lw=1, ls="--")
    b.text(-0.58, 0.062, L["b_dev"], fontsize=7.5, color=NAVY, ha="left", va="top")
    b.set_xticks(x, L["sites"], fontsize=8.5); b.set_ylim(-0.33, 0.2); b.set_xlim(-0.6, 1.6); b.set_ylabel(L["b_ylabel"])
    b.legend(frameon=False, fontsize=7.5, loc="lower right"); b.set_title(L["b_title"])
    f.tight_layout(w_pad=3)
    f.savefig(path, facecolor="white", **({"bbox_inches": "tight", "pad_inches": 0.12} if manuscript_en else {}))
    plt.close(f)


def add_panel_letters(src, dst):
    """Add a 40-pixel top margin and bold panel letters A/B, as for the other English manuscript figures."""
    font = ImageFont.truetype(fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold")), 64)
    im = Image.open(src).convert("RGB")
    pad = Image.new("RGB", (im.width, im.height + 40), "white"); pad.paste(im, (0, 40))
    d = ImageDraw.Draw(pad)
    for fx, lab in [(0, "A"), (0.5, "B")]:
        d.text((int(fx * pad.width) + 8, 4), lab, font=font, fill="#1F2937")
    pad.save(dst, dpi=(300, 300))
    return pad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck-dir", type=Path, help="also write the deck charts (deck wording) to this directory")
    args = ap.parse_args()
    render("ms_ko", FIG_DIR / "dr_collab_fig06_site_marking_v02_ko.png")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "fig06_en_nopanel.png"
        render("ms_en", raw, manuscript_en=True)
        en = add_panel_letters(raw, FIG_DIR / "dr_collab_fig06_site_marking_v02.png")
    en.save(TIF_DIR / "figure_6_site_marking_v02.tif", compression="tiff_lzw", dpi=(300, 300))
    print("wrote manuscript Figure 6 (ko, en, tif)")
    if args.deck_dir:
        args.deck_dir.mkdir(parents=True, exist_ok=True)
        render("deck_ko", args.deck_dir / "dr_external_marking_ko.png")
        render("deck_en", args.deck_dir / "dr_external_marking_en.png")
        print(f"wrote deck charts to {args.deck_dir}")


if __name__ == "__main__":
    main()
