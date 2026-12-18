"""E122 amendment 6 deck figure (KO/EN): accuracy gain of the selected combination over the AI by feature set, in all
confirmation images vs diabetic patients only (post hoc), and where the AI referrals sit by diabetes record.
Reads artifacts/runs/brset_feature_combination_v04 and brset_clinical_record*_v05 (incl. posthoc_* files).

Usage: render_clinical_record_deck_figure.py <out_dir>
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

OUT = sys.argv[1]; RUNS = Path(__file__).resolve().parents[1] / "artifacts/runs"
runs = ["brset_feature_combination_v04", "brset_clinical_record_combination_v05", "brset_clinical_record_only_combination_v05"]
allp = [pd.read_csv(RUNS / r / "confirmation_results.csv").query("metric == 'accuracy' and rule == 'SEL'").iloc[0] for r in runs]
ph = pd.read_csv(RUNS / runs[1] / "posthoc_diabetic_subset.csv").query("metric == 'accuracy'").set_index("run")
rates = json.loads((RUNS / runs[1] / "posthoc_diabetes_rates.json").read_text())
fm.fontManager.addfont("fonts/NotoSansCJK-Regular.ttc")
NAVY, ORANGE, TEAL, GREY, INK = "#1F3A68", "#C2410C", "#0F766E", "#64748B", "#1F2937"
L = {"ko": dict(t1="AI 대비 정확도 변화", t2="AI 의뢰 판정은 어디에 있었나", sets=["병변만", "병변 +\n임상 기록", "임상 기록만"], all="전체 (당뇨·비당뇨 혼합)",
                dm="당뇨 환자만 (사후)", y="정확도 차이 (%p)", r1="AI 의뢰 판정 중\n비당뇨인", r2="의뢰 필요 비율\n비당뇨인", r3="의뢰 필요 비율\n당뇨인", y2="%"),
     "en": dict(t1="Accuracy change vs the AI", t2="Where the AI referrals were", sets=["lesions", "lesions +\nclinical records", "clinical\nrecords only"], all="all (diabetic and non-diabetic)",
                dm="diabetic patients only (post hoc)", y="accuracy difference (pp)", r1="AI referrals in\nnon-diabetic", r2="referable rate\nnon-diabetic", r3="referable rate\ndiabetic", y2="%")}
for lang, T in L.items():
    plt.rcParams.update({"font.family": "Noto Sans CJK JP" if lang == "ko" else "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#D5D9E0", "xtick.color": GREY, "ytick.color": GREY, "axes.labelcolor": GREY, "axes.grid": True, "grid.color": "#DDE1E8"})
    fig, axs = plt.subplots(1, 2, figsize=(1738 / 200, 680 / 200), dpi=200, gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]; x = np.arange(3)
    a = [100 * r.delta_vs_ai for r in allp]; ae = [[100 * (r.delta_vs_ai - r.ci_low) for r in allp], [100 * (r.ci_high - r.delta_vs_ai) for r in allp]]
    d = [100 * ph.loc[r, "delta"] for r in runs]; de = [[100 * (ph.loc[r, "delta"] - ph.loc[r, "ci_low"]) for r in runs], [100 * (ph.loc[r, "ci_high"] - ph.loc[r, "delta"]) for r in runs]]
    ax.bar(x - 0.19, a, 0.36, color=NAVY, yerr=ae, capsize=3, ecolor=GREY, label=T["all"]); ax.bar(x + 0.19, d, 0.36, color=ORANGE, yerr=de, capsize=3, ecolor=GREY, label=T["dm"])
    for i in range(3):
        ax.text(i - 0.19, max(a[i], 0) + ae[1][i] + 0.25, f"{a[i]:+.1f}", ha="center", fontsize=9, color=NAVY, fontweight="bold")
        ax.text(i + 0.19, (d[i] + de[1][i] + 0.25) if d[i] >= 0 else (d[i] - de[0][i] - 0.6), f"{d[i]:+.1f}", ha="center", fontsize=9, color=ORANGE, fontweight="bold")
    ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(x); ax.set_xticklabels(T["sets"], fontsize=9.5); ax.set_ylim(-6, 5.5); ax.grid(axis="x", visible=False); ax.set_ylabel(T["y"])
    ax.legend(frameon=False, fontsize=8.5, loc="upper right"); ax.set_title(T["t1"], loc="left", fontweight="bold", fontsize=12.5, color=INK)
    ax = axs[1]; v = [100 * rates["ai_positive_non_diabetic"] / rates["ai_positive"], 100 * rates["referable_rate_non_diabetic"], 100 * rates["referable_rate_diabetic"]]
    ax.bar(range(3), v, 0.55, color=[ORANGE, GREY, NAVY])
    for i, val in enumerate(v): ax.text(i, val + 2, f"{val:.0f}%" if i == 0 else f"{val:.1f}%", ha="center", fontsize=9.5, fontweight="bold", color=[ORANGE, GREY, NAVY][i])
    ax.set_xticks(range(3)); ax.set_xticklabels([T["r1"], T["r2"], T["r3"]], fontsize=8.5); ax.set_ylim(0, 80); ax.grid(axis="x", visible=False); ax.set_ylabel(T["y2"])
    ax.set_title(T["t2"], loc="left", fontweight="bold", fontsize=12.5, color=INK)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f"dr_clinical_record_{lang}.png"), facecolor="white"); plt.close()
print("ok")
