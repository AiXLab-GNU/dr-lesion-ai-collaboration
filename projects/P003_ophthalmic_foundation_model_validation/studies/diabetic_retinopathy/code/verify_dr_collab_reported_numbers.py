#!/usr/bin/env python3
"""Check the key numbers reported in the DR collaboration manuscript (TVST v02) against the released aggregate results.

Reads only the summary files under experiments/E122_quantification_rule_error_audit/artifacts/runs/ (no images, no
per-image data) and compares each reported value with the value recomputed from those files, at the precision
printed in the manuscript. Exit code 0 when every check passes.

Usage (repository or release root):
  python projects/P003_ophthalmic_foundation_model_validation/studies/diabetic_retinopathy/code/verify_dr_collab_reported_numbers.py
"""
import csv
import json
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
RUNS = PROJECT / "experiments/E122_quantification_rule_error_audit/artifacts/runs"
results = []


def check(item, reported, value, digits):
    ok = round(value, digits) == round(reported, digits)
    results.append((ok, item, reported, value))


def table_row(text, label):
    m = re.search(re.escape(label) + r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d/]+)", text)
    qwk, acc, ref, anydr, by_grade = m.groups()
    return float(qwk), float(acc), float(ref), float(anydr), [int(x) for x in by_grade.split("/")]


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# Development data: stand-alone models and combination (Table 3, Abstract)
comb = (RUNS / "fgadr_ai_lesion_combination_v09/fgadr_ai_lesion_combination_results_v01.txt").read_text()
n_test = sum(int(x) for x in re.search(r"test n per grade: \[([\d ]+)\]", comb).group(1).split())
check("FGADR test images", 277, n_test, 0)
ai = table_row(comb, "Fine-tuned image AI")
les = table_row(comb, "Expert lesion masks")
avg = table_row(comb, "Expert lesion masks + AI: equal average")
stk = table_row(comb, "Expert lesion masks + AI: stacked LR (fit on val, C=0.1)")
check("Image AI QWK", 0.826, ai[0], 3)
check("Image AI accuracy (%)", 71.8, ai[1] * 100, 1)
check("Lesion-based model QWK", 0.807, les[0], 3)
check("Combination QWK", 0.907, avg[0], 3)
check("Combination accuracy (%)", 84.5, avg[1] * 100, 1)
check("Stacking QWK", 0.916, stk[0], 3)
check("Stacking accuracy (%)", 87.0, stk[1] * 100, 1)
check("Image AI errors", 78, n_test - sum(ai[4]), 0)
check("Lesion-based model errors", 74, n_test - sum(les[4]), 0)
check("Combination errors", 43, n_test - sum(avg[4]), 0)
g = re.search(r"equal average  vs  Fine-tuned image AI: QWK \+([\d.]+) \(\+([\d.]+)~\+([\d.]+)\)", comb).groups()
check("Combination QWK gain", 0.081, float(g[0]), 3)
check("Combination QWK gain, CI lower", 0.036, float(g[1]), 3)
check("Combination QWK gain, CI upper", 0.132, float(g[2]), 3)

# Why combination works (Figure 3)
mech = next((RUNS / "fgadr_combination_confidence_mechanism_v09").glob("*.txt")).read_text()
m = re.search(r"disagreeing images (\d+): combination = call of the more confident model (\d+)", mech)
check("Disagreeing images", 108, int(m.group(1)), 0)
check("Combination took the more confident call", 101, int(m.group(2)), 0)
check("Exactly one model right", 98, int(re.search(r"exactly one model right: (\d+)", mech).group(1)), 0)
check("Right model more confident", 79, int(re.search(r"all\s+right model surer\s+n\s+(\d+)", mech).group(1)), 0)

# Review of disagreeing images vs AI uncertainty (Table 4, Figure 5)
unc = {r["setting"]: r for r in rows(RUNS / "uncertainty_review_comparison_v14/uncertainty_review_comparison_v01.csv")}
dev = unc["FGADR test (development)"]
check("Development: share re-read (%)", 39, float(dev["budget_frac"]) * 100, 0)
check("Development: AI errors found (%)", 78, float(dev["found_disagree"]) * 100, 0)
for name, frac, found in [("MAPLES local refit", 43, 78), ("DDR local refit", 29, 80)]:
    if name in unc:
        check(f"{name}: share re-read (%)", frac, float(unc[name]["budget_frac"]) * 100, 0)
        check(f"{name}: AI errors found (%)", found, float(unc[name]["found_disagree"]) * 100, 0)

# External test without retraining (primary verdict and review signal)
ext = {(r["cohort"], r["ai"], r["lesions"]): r for r in rows(RUNS / "external_lesion_ai_replication_v11/external_replication_results_v01.csv")}
mp, dd = ext[("maples", "frozen", "expert")], ext[("ddr", "frozen", "expert")]
check("MAPLES primary: combination dQWK", -0.146, float(mp["P1_delta_qwk"]), 3)
check("MAPLES review signal: accuracy difference", 0.176, float(mp["P2_acc_agree_minus_disagree"]), 3)
check("MAPLES review signal: CI lower", 0.025, float(mp["P2_lo"]), 3)
check("MAPLES review signal: CI upper", 0.325, float(mp["P2_hi"]), 3)
check("DDR review signal: accuracy difference", 0.139, float(dd["P2_acc_agree_minus_disagree"]), 3)
check("DDR review signal: CI lower", 0.017, float(dd["P2_lo"]), 3)
check("DDR review signal: CI upper", 0.268, float(dd["P2_hi"]), 3)

# Local refitting (Figure 6B)
loc = {(r["cohort"], r["lesion_model"]): r for r in rows(RUNS / "external_lesion_ai_replication_v11/posthoc_within_cohort_lesion_model_v01.csv")}
check("MAPLES refitted: combination dQWK", 0.027, float(loc[("maples", "within-cohort nested CV, counts + areas")]["delta_qwk"]), 3)
check("DDR refitted: combination dQWK", 0.081, float(loc[("ddr", "within-cohort nested CV, counts + areas")]["delta_qwk"]), 3)
check("DDR refitted: CI lower", 0.030, float(loc[("ddr", "within-cohort nested CV, counts + areas")]["delta_qwk_lo"]), 3)
check("DDR refitted: CI upper", 0.137, float(loc[("ddr", "within-cohort nested CV, counts + areas")]["delta_qwk_hi"]), 3)

# Training-free lesion rule (Supplementary Table S6); specificity is recomputed from the stored counts
gt = json.loads((RUNS / "fgadr_ground_truth_reason_v07/summary.json").read_text())
ref = gt["referable"]["ai"]
neg = gt["grade_counts"]["0"] + gt["grade_counts"]["1"]
check("S6: AI errors at the referral threshold", 286, ref["errors"], 0)
check("S6: specificity (from counts)", 0.805, (neg - ref["false_positives"]) / neg, 3)
check("S6: sensitivity", 0.853, ref["sensitivity"], 3)
allr = gt["referable"]["sources"]["gt_full"]["all"]
check("S6: AI accuracy where the rule supports (%)", 97.7, allr["ai_accuracy_support"] * 100, 1)
check("S6: AI accuracy where the rule opposes (%)", 22.0, allr["ai_accuracy_oppose"] * 100, 1)

width = max(len(r[1]) for r in results)
for ok, item, reported, value in results:
    print(f"{'PASS' if ok else 'FAIL'}  {item:<{width}}  reported {reported:<8}  recomputed {value:.4f}")
failed = sum(not r[0] for r in results)
print(f"\n{len(results) - failed}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
