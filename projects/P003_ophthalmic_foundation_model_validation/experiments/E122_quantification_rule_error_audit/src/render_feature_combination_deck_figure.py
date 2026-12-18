"""E122 amendment 5 deck figure (KO/EN): AI alone vs the selected AI + lesion-feature combination on the confirmation
half, and who is right when the AI and the lesion features agree or disagree. Reads artifacts/runs/brset_feature_combination_v04.

Usage: render_feature_combination_deck_figure.py <out_dir>
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

OUT = sys.argv[1]
RUN = Path(__file__).resolve().parents[1] / "artifacts/runs/brset_feature_combination_v04"
r = pd.read_csv(RUN / "confirmation_results.csv"); S = json.loads((RUN / "confirmation_summary.json").read_text())
acc = r[r.metric == "accuracy"].set_index("rule"); bal = r[r.metric == "balanced_accuracy"].set_index("rule")
best_other_bal = bal.drop(index=["K0", "SEL", "K5"]).balanced_accuracy.max()
fm.fontManager.addfont("fonts/NotoSansCJK-Regular.ttc")
NAVY, ORANGE, TEAL, GREY, INK = "#1F3A68", "#C2410C", "#0F766E", "#64748B", "#1F2937"
L = {"ko": dict(t1="정확도 기준으로 고른 조합", t2="어긋난 사례에서 누가 맞혔나", ai="AI 단독", cmb="AI + 병변 특징",
                m=["정확도", "민감도", "특이도"], y="맞힌 비율 (%)", ag="합의\n영상의 {:.0f}%", dg="어긋남\n영상의 {:.0f}%", a="AI", f="병변 특징",
                note="균형 정확도: AI {:.1f}%, 가장 나은 조합 {:.1f}%"),
     "en": dict(t1="Combination chosen for accuracy", t2="Who is right when they disagree", ai="AI alone", cmb="AI + lesion features",
                m=["accuracy", "sensitivity", "specificity"], y="correct (%)", ag="agree\n{:.0f}% of images", dg="disagree\n{:.0f}% of images", a="AI", f="lesion features",
                note="balanced accuracy: AI {:.1f}%, best combination {:.1f}%")}
for lang, T in L.items():
    plt.rcParams.update({"font.family": "Noto Sans CJK JP" if lang == "ko" else "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#D5D9E0", "xtick.color": GREY, "ytick.color": GREY, "axes.labelcolor": GREY, "axes.grid": True, "grid.color": "#DDE1E8"})
    fig, axs = plt.subplots(1, 2, figsize=(1738 / 200, 680 / 200), dpi=200, gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]; x = np.arange(3)
    a = [100 * acc.loc["K0", k] for k in ("accuracy", "sensitivity", "specificity")]; c = [100 * acc.loc["SEL", k] for k in ("accuracy", "sensitivity", "specificity")]
    ax.bar(x - 0.19, a, 0.36, color="#B8BFCA", label=T["ai"]); ax.bar(x + 0.19, c, 0.36, color=NAVY, label=T["cmb"])
    for i in range(3):
        ax.text(i - 0.19, a[i] + 1.5, f"{a[i]:.1f}" if i == 0 else f"{a[i]:.0f}", ha="center", fontsize=9.5, color=GREY)
        ax.text(i + 0.19, c[i] + 1.5, f"{c[i]:.1f}" if i == 0 else f"{c[i]:.0f}", ha="center", fontsize=9.5, color=ORANGE if i == 1 else NAVY, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(T["m"], fontsize=10); ax.set_ylim(0, 112); ax.grid(axis="x", visible=False); ax.set_ylabel(T["y"])
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.04))
    ax.set_title(T["t1"], loc="left", fontweight="bold", fontsize=12.5, color=INK, pad=16)
    ax.text(0, -0.2, T["note"].format(100 * bal.loc["K0", "balanced_accuracy"], 100 * best_other_bal), transform=ax.transAxes, fontsize=8.5, color=GREY)
    ax = axs[1]; s = S["balanced_accuracy"]
    ax.bar([0], [100 * s["ai_accuracy_when_agree"]], 0.5, color=NAVY); ax.text(0, 100 * s["ai_accuracy_when_agree"] + 2, f"{100 * s['ai_accuracy_when_agree']:.0f}", ha="center", fontsize=9.5, color=NAVY, fontweight="bold")
    xs, v, cols = [0.85, 1.35], [100 * s["ai_accuracy_when_disagree"], 100 * s["f_accuracy_when_disagree"]], [NAVY, TEAL]
    ax.bar(xs, v, 0.45, color=cols)
    for xi, vi, ci, t in zip(xs, v, cols, [T["a"], T["f"]]):
        ax.text(xi, vi + 2, f"{vi:.0f}", ha="center", fontsize=9.5, color=ci, fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=NAVY, label=T["a"]), Patch(color=TEAL, label=T["f"])], frameon=False, fontsize=9, loc="upper right")
    ag = 100 * s["agreement_share"]
    ax.set_xticks([0, 1.1]); ax.set_xticklabels([T["ag"].format(ag), T["dg"].format(100 - ag)], fontsize=9.5); ax.set_ylim(0, 112); ax.set_xlim(-0.45, 1.75)
    ax.grid(axis="x", visible=False); ax.set_ylabel(T["y"]); ax.axhline(50, color=GREY, lw=0.8, ls=":")
    ax.set_title(T["t2"], loc="left", fontweight="bold", fontsize=12.5, color=INK, pad=16)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f"dr_combo_result_{lang}.png"), facecolor="white"); plt.close()
print("ok")
