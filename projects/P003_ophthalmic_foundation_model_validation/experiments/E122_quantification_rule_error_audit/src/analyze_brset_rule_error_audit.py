"""E122 analysis: error auditors on BRSET (protocol sections 4-7).

develop  : uses only development-half labels. Selects the rule calibration percentile and L2 strength by patient-grouped
           5-fold CV, fits A0 (AI confidence), A1 (rule inputs, free combination), A1-full (all lesion features), A2
           (ICDR rule disagreement + distance to the cut-off) and A3 (reader findings, circular reference only) for the
           primary decision and the two secondaries, and writes auditor_definitions_locked.json with its SHA-256.
confirm  : verifies the lock, opens confirmation-half labels and computes every pre-specified metric.

Decisions: primary = referable DR (AI predicted grade >= 2 vs ICDR >= 2); secondary = Any-DR (>= 1 vs ICDR >= 1) and
referable against the SDRG reference (SDRG >= 2). Error = AI decision != reference.

Amendment 1 (decision 60_recalibrated_decision_and_confidence_hypothesis, 2026-11-17), active when the config sets
ai.decision_threshold = youden_development: the AI decision threshold on the expected grade is re-chosen on the
development half (Youden J against ICDR >= min_grade) and locked with the auditors; confirm additionally tests H-C
(clinical features raise confidence in AI decisions): Mantel-Haenszel OR of AI correctness for rule agreement vs
disagreement within AI-confidence strata (AI side x development quintiles of |distance to the AI threshold|), and the
selective-risk AURC of A2 vs A0.

Amendment 2 (decision 60_clinical_reason_hypothesis, exploratory): reasons reports agreeing/disagreeing rule findings
as reasons for or against the AI decision (validity per AI side, strength, false reassurance/alarm, noise dependence).

Amendment 3 (decision 60_clinical_reason_and_explanation_hypotheses, exploratory): explanations tests H-E (lesion
absence explains low AI confidence) and R5 (strong opposing reason beyond AI confidence) on the AI-positive side.

Usage: analyze_brset_rule_error_audit.py develop|confirm|reasons|explanations [config, default configs/brset_rule_error_audit_locked.yaml]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
CFG_PATH = EXP / (sys.argv[2] if len(sys.argv) > 2 else "configs/brset_rule_error_audit_locked.yaml")
CFG = yaml.safe_load(CFG_PATH.read_text())
RECAL = CFG["ai"].get("decision_threshold") == "youden_development"
HC = CFG.get("confidence_hypothesis", {})
A = CFG["analysis"]
RUN = EXP / "artifacts/runs" / CFG["run_id"]
ROW = Path(CFG["row_level_dir"])
LOCK = RUN / "auditor_definitions_locked.json"
LES = CFG.get("analysis_lesions", ["microaneurysm", "hemorrhage", "hard_exudate"])
FEAT = ROW / CFG.get("lesion_features_file", "brset_lesion_features.csv")  # amendment 4 points this at the enhanced measurement
CNT = {t: f"{t}_count_per_million_fov" for t in LES}
AREA = {t: f"{t}_area_fraction_fov" for t in LES}
DELTA = 0.5  # per-million-FOV count offset (about one component in a 2 Mpx FOV) for ratios to the cut-off
DECISIONS = {
    "referable_icdr": {"ref": "DR_ICDR", "min_grade": 2, "cut_index": 1, "rule": ["hemorrhage", "hard_exudate"]},
    "any_dr_icdr": {"ref": "DR_ICDR", "min_grade": 1, "cut_index": 0, "rule": ["microaneurysm", "hemorrhage", "hard_exudate"]},
    "referable_sdrg": {"ref": "DR_SDRG", "min_grade": 2, "cut_index": 1, "rule": ["hemorrhage", "hard_exudate"]},
}
for _k, _v in CFG.get("rule_lesions", {}).items():
    DECISIONS[_k]["rule"] = list(_v)
PRIMARY = "referable_icdr"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load():
    m = pd.read_csv(ROW / "brset_split_manifest.csv")
    ai = pd.read_csv(ROW / "brset_ai_predictions.csv"); f = pd.read_csv(FEAT)
    d = m.merge(ai, on="image_id", validate="one_to_one").merge(f, on="image_id", validate="one_to_one")
    meta = json.loads((EXP / "artifacts/runs" / CFG.get("inference_run", CFG["run_id"]) / "inference_metadata.json").read_text())
    return d, np.asarray(meta["e049_cutpoints"], float)


def add_decision(d, thr, key):
    """thr: decision -> threshold on the expected grade (locked E049 cut-point, or amendment-1 development Youden)."""
    s = DECISIONS[key]
    out = d.copy()
    out["signed"] = out.expected_grade - thr[key]
    out["ai_pos"] = (out.signed >= 0).astype(int)  # identical to predicted_grade >= min_grade for locked cut-points
    out["y_ref"] = (out[s["ref"]] >= s["min_grade"]).astype(int)
    out["err"] = (out.ai_pos != out.y_ref).astype(int)
    return out


def logf(x):
    return np.log1p(np.asarray(x, float))


def base_x(d):
    a = np.abs(d.signed.to_numpy()); sgn = 2 * d.ai_pos.to_numpy() - 1
    return np.column_stack([a, np.log(a + 0.01), sgn, a * sgn])


def rule_terms(d, key, k):
    ratios = np.column_stack([(d[CNT[t]].to_numpy() + DELTA) / (k[t] + DELTA) for t in DECISIONS[key]["rule"]])
    pos = np.column_stack([d[CNT[t]].to_numpy() > k[t] for t in DECISIONS[key]["rule"]]).any(1).astype(int)
    margin = np.log(ratios.max(1))
    return pos, margin


def design(d, kind, key, k=None):
    x0 = base_x(d); sgn = (2 * d.ai_pos.to_numpy() - 1)[:, None]
    if kind == "A0":
        return x0
    if kind == "A1":
        f = np.column_stack([logf(d[CNT[t]]) for t in DECISIONS[key]["rule"]])
        return np.column_stack([x0, f, f * sgn])
    if kind == "A1_full":
        f = np.column_stack([logf(d[CNT[t]]) for t in LES] + [logf(d[AREA[t]] * 1e4) for t in LES])
        return np.column_stack([x0, f, f * sgn])
    if kind == "A2":
        pos, m = rule_terms(d, key, k); dis = (pos != d.ai_pos.to_numpy()).astype(float); am = np.abs(m)
        return np.column_stack([x0, dis, am, dis * am])
    if kind == "A3":
        f = d[["hemorrhage", "macular_edema"]].to_numpy(float)
        return np.column_stack([x0, f, f * sgn])
    raise ValueError(kind)


def model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))


def cv_auc(x, y, g, c):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(int(A["cv_folds"])).split(x, y, g):
        p[te] = model(c).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    return roc_auc_score(y, p)


def thresholds(d, key, pct):
    neg = d[d[DECISIONS[key]["ref"]] == 0]
    return {t: float(np.percentile(neg[CNT[t]], pct)) for t in DECISIONS[key]["rule"]}


def youden(d, min_grade):
    y = (d.DR_ICDR >= min_grade).to_numpy(); s = d.expected_grade.to_numpy(); u = np.unique(s)
    cand = (u[1:] + u[:-1]) / 2; best, bj = None, -1
    for c in cand:
        j = (s[y] >= c).mean() + (s[~y] < c).mean() - 1
        if j > bj:
            best, bj = float(c), float(j)
    return best, bj


def decision_thresholds(dev, cut):
    if not RECAL:
        return {k: float(cut[v["cut_index"]]) for k, v in DECISIONS.items()}, None
    yo = {g: youden(dev, g) for g in sorted({v["min_grade"] for v in DECISIONS.values()})}
    return {k: yo[v["min_grade"]][0] for k, v in DECISIONS.items()}, {f"icdr_ge{g}": {"threshold": t, "youden_j": j} for g, (t, j) in yo.items()}


def develop():
    d, cut = load(); dev = d[d.role == "development"]
    thr, yinfo = decision_thresholds(dev, cut)
    lock = {"protocol": "40_quantification_rule_error_audit_protocol_v01_ko.md", "config_sha256": sha(EXP / "configs/brset_rule_error_audit_locked.yaml"),
            "split_manifest_sha256": sha(ROW / "brset_split_manifest.csv"), "ai_predictions_sha256": sha(ROW / "brset_ai_predictions.csv"),
            "lesion_features_file": FEAT.name, "lesion_features_sha256": sha(FEAT), "cutpoints": cut.tolist(), "count_offset": DELTA,
            "decision_threshold_rule": "youden_development" if RECAL else "locked_e049_cutpoints", "decision_thresholds": thr, "youden": yinfo, "decisions": {}}
    for key in DECISIONS:
        x = add_decision(dev, thr, key); y = x.err.to_numpy(); g = x.patient_id.to_numpy()
        entry = {"confidence_quintile_edges": {str(side): np.quantile(np.abs(x.signed[x.ai_pos == side]), [0.2, 0.4, 0.6, 0.8]).tolist() for side in (0, 1)},"dev_images": len(x), "dev_errors": int(y.sum()), "dev_false_negatives": int(((x.ai_pos == 0) & (x.y_ref == 1)).sum()),
                 "dev_false_positives": int(((x.ai_pos == 1) & (x.y_ref == 0)).sum()), "auditors": {}}
        grid = []
        for pct in A["rule_percentile_grid"]:
            k = thresholds(x, key, pct)
            for c in A["c_grid"]:
                grid.append({"percentile": pct, "C": c, "k": k, "cv_auc": cv_auc(design(x, "A2", key, k), y, g, c)})
        best = max(grid, key=lambda r: r["cv_auc"]); entry["rule_selection_grid"] = grid
        entry["rule"] = {"percentile": best["percentile"], "count_thresholds_per_million_fov": best["k"], "lesions": DECISIONS[key]["rule"]}
        for kind in ["A0", "A1", "A1_full", "A2", "A3"]:
            if kind == "A2":
                c, k = best["C"], best["k"]; cvv = best["cv_auc"]
            else:
                k = None; scores = {c: cv_auc(design(x, kind, key), y, g, c) for c in A["c_grid"]}; c = max(scores, key=scores.get); cvv = scores[c]
            mdl = model(c).fit(design(x, kind, key, k), y)
            lr = mdl[-1]; sc = mdl[0]
            entry["auditors"][kind] = {"C": c, "dev_cv_auc": cvv, "coef": lr.coef_.ravel().tolist(), "intercept": float(lr.intercept_[0]),
                                       "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist()}
        lock["decisions"][key] = entry
    RUN.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=1))
    (RUN / "auditor_definitions_lock_hash.json").write_text(json.dumps({"auditor_definitions_locked.json": sha(LOCK)}, indent=1))
    print(json.dumps({"decision_thresholds": thr, "youden": yinfo}))
    print(json.dumps({k: {"rule": v["rule"], **{a: round(v["auditors"][a]["dev_cv_auc"], 4) for a in v["auditors"]}} for k, v in lock["decisions"].items()}, indent=1))


def predict(entry, kind, x, key, k=None):
    a = entry["auditors"][kind]
    z = (design(x, kind, key, k if k is not None else entry["rule"]["count_thresholds_per_million_fov"]) - np.asarray(a["scaler_mean"])) / np.asarray(a["scaler_scale"])
    return 1 / (1 + np.exp(-(z @ np.asarray(a["coef"]) + a["intercept"])))


def boot_index(groups, n, seed):
    rng = np.random.default_rng(seed); u, inv = np.unique(groups, return_inverse=True)
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]
        yield w


def wauc(y, s, w):
    if w is None:
        return roc_auc_score(y, s)
    keep = w > 0
    return roc_auc_score(y[keep], s[keep], sample_weight=w[keep])


def paired(y, sa, sb, groups, n, seed=0):
    """AUROC(a) - AUROC(b): point, percentile CI, two-sided bootstrap p."""
    pt = roc_auc_score(y, sa) - roc_auc_score(y, sb); bs = []
    for w in boot_index(groups, n, seed):
        if y[w > 0].min() == y[w > 0].max():
            continue
        bs.append(wauc(y, sa, w) - wauc(y, sb, w))
    bs = np.asarray(bs)
    return {"delta": pt, "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5)),
            "p_two_sided": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))), "replicates": len(bs)}


def budget_rows(x, s, name):
    out = []; n = len(x); E = int(x.err.sum())
    for b in A["review_budgets"]:
        k = int(round(b * n)); top = np.argsort(-s, kind="stable")[:k]; w = int(x.err.iloc[top].sum())
        out.append({"auditor": name, "budget": b, "flagged": k, "errors_captured": w, "errors_total": E, "precision": w / k,
                    "error_enrichment": (w / k) / (E / n), "random_null_p": float(stats.hypergeom.sf(w - 1, n, E, k)),
                    "ai_accuracy_in_flagged": 1 - w / k, "role": "decision_changing" if w / k > 0.5 else "re_review_flag",
                    "false_negatives_captured": int(((x.ai_pos == 0) & (x.err == 1)).iloc[top].sum()),
                    "false_positives_captured": int(((x.ai_pos == 1) & (x.err == 1)).iloc[top].sum())})
    return out


def mh_or(x, flag):
    num = den = 0.0
    for _, g in x.groupby("ai_pos"):
        a = ((g.err == 1) & flag[g.index]).sum(); b = ((g.err == 0) & flag[g.index]).sum()
        c = ((g.err == 1) & ~flag[g.index]).sum(); dd = ((g.err == 0) & ~flag[g.index]).sum(); t = len(g)
        num += a * dd / t; den += b * c / t
    return float(num / den) if den else float("nan")


def confidence_stratum(x, edges):
    st = np.empty(len(x), int)
    for side in (0, 1):
        m = (x.ai_pos == side).to_numpy()
        st[m] = side * 5 + np.searchsorted(np.asarray(edges[str(side)]), np.abs(x.signed.to_numpy()[m]))
    return st


def mh_correct_or(correct, agree, strata, w=None):
    """Mantel-Haenszel OR of AI correctness, rule agrees vs disagrees, within AI-confidence strata."""
    w = np.ones(len(correct)) if w is None else w; num = den = 0.0
    for s in np.unique(strata):
        m = (strata == s) & (w > 0); t = w[m].sum()
        if t == 0:
            continue
        c, a, ww = correct[m], agree[m], w[m]
        A_ = ww[(c == 1) & a].sum(); B_ = ww[(c == 0) & a].sum(); C_ = ww[(c == 1) & ~a].sum(); D_ = ww[(c == 0) & ~a].sum()
        num += A_ * D_ / t; den += B_ * C_ / t
    return num / den if den else float("nan")


def aurc(err, risk, w=None):
    """Area under the risk-coverage curve: accept cases from lowest predicted error; lower is better."""
    w = np.ones(len(err)) if w is None else w; o = np.argsort(risk, kind="stable"); e, ww = err[o] * w[o], w[o]
    keep = ww > 0; cw = np.cumsum(ww[keep]); ce = np.cumsum(e[keep])
    return float(np.sum((ce / cw) * ww[keep]) / cw[-1])


def coverage_at(err, risk, target):
    o = np.argsort(risk, kind="stable"); r = np.cumsum(err[o]) / np.arange(1, len(err) + 1); ok = np.nonzero(r <= target)[0]
    return float((ok.max() + 1) / len(err)) if len(ok) else 0.0


def confidence_analysis(x, entry, key, s, B, seed):
    """H-C on one decision (confirmation half)."""
    pos, m = rule_terms(x, key, entry["rule"]["count_thresholds_per_million_fov"])
    agree = pos == x.ai_pos.to_numpy(); correct = 1 - x.err.to_numpy(); err = x.err.to_numpy(); g = x.patient_id.to_numpy()
    st = confidence_stratum(x, entry["confidence_quintile_edges"])
    rows = []
    for k in np.unique(st):
        mk = st == k
        rows.append({"decision": key, "ai_side": "positive" if k >= 5 else "negative", "confidence_quintile": int(k % 5), "images": int(mk.sum()),
                     "agree_images": int((mk & agree).sum()), "ai_accuracy_agree": float(correct[mk & agree].mean()) if (mk & agree).any() else np.nan,
                     "disagree_images": int((mk & ~agree).sum()), "ai_accuracy_disagree": float(correct[mk & ~agree].mean()) if (mk & ~agree).any() else np.nan})
    pt = mh_correct_or(correct, agree, st); bo, ba = [], []
    for w in boot_index(g, B, seed):
        bo.append(mh_correct_or(correct, agree, st, w)); ba.append(aurc(err, s["A2"], w) - aurc(err, s["A0"], w))
    bo = np.asarray(bo); bo = bo[np.isfinite(bo)]; ba = np.asarray(ba)
    res = {"mh_or_correct_agree_vs_disagree": float(pt), "ci_low": float(np.percentile(bo, 2.5)), "ci_high": float(np.percentile(bo, 97.5)),
           "p_two_sided": float(min(1.0, 2 * min((np.log(bo) <= 0).mean(), (np.log(bo) >= 0).mean()))),
           "agree_fraction": float(agree.mean()), "ai_accuracy_agree": float(correct[agree].mean()), "ai_accuracy_disagree": float(correct[~agree].mean()),
           "aurc": {a: aurc(err, v) for a, v in s.items()},
           "delta_aurc_A2_A0": {"delta": aurc(err, s["A2"]) - aurc(err, s["A0"]), "ci_low": float(np.percentile(ba, 2.5)), "ci_high": float(np.percentile(ba, 97.5)),
                                "p_two_sided": float(min(1.0, 2 * min((ba <= 0).mean(), (ba >= 0).mean())))},
           "coverage_at_risk": {str(t): {a: coverage_at(err, v, t) for a, v in s.items()} for t in HC.get("selective_risk_targets", [])}}
    return res, rows


def noisy(d, sd, sigma, rng):
    out = d.copy()
    for t in LES:
        for col in [CNT[t], AREA[t]]:
            z = logf(out[col] * (1e4 if col == AREA[t] else 1)) + rng.normal(0, sigma * sd[col], len(out))
            out[col] = np.expm1(np.maximum(z, 0)) / (1e4 if col == AREA[t] else 1)
    return out


def refit(xdev, kind, key, c, k=None):
    return model(c).fit(design(xdev, kind, key, k), xdev.err.to_numpy())


def confirm():
    lock_hash = json.loads((RUN / "auditor_definitions_lock_hash.json").read_text())["auditor_definitions_locked.json"]
    assert sha(LOCK) == lock_hash, "auditor lock changed"
    L = json.loads(LOCK.read_text()); d, cut = load(); thr = L.get("decision_thresholds") or decision_thresholds(d[d.role == "development"], cut)[0]
    for f, k in [(ROW / "brset_split_manifest.csv", "split_manifest_sha256"), (ROW / "brset_ai_predictions.csv", "ai_predictions_sha256"), (FEAT, "lesion_features_sha256")]:
        assert sha(f) == L[k], f"{f.name} changed after the lock"
    B = int(A["bootstrap"]); summary = {"lock_sha256": lock_hash}; metric_rows, budget_all, conf_rows = [], [], []
    devall, conall = d[d.role == "development"], d[d.role == "confirmation"]

    # AI performance itself (protocol 9)
    perf = {}
    for key in DECISIONS:
        for role, part in [("development", devall), ("confirmation", conall)]:
            x = add_decision(part, thr, key)
            perf[f"{key}|{role}"] = {"images": len(x), "reference_positive": int(x.y_ref.sum()), "ai_positive": int(x.ai_pos.sum()),
                                     "sensitivity": float(x.ai_pos[x.y_ref == 1].mean()), "specificity": float(1 - x.ai_pos[x.y_ref == 0].mean()),
                                     "auroc_expected_grade": float(roc_auc_score(x.y_ref, x.expected_grade)), "errors": int(x.err.sum()),
                                     "false_negatives": int(((x.ai_pos == 0) & (x.y_ref == 1)).sum()), "false_positives": int(((x.ai_pos == 1) & (x.y_ref == 0)).sum())}
    summary["ai_performance"] = perf

    # main and secondary auditor comparisons on the confirmation half
    for key, entry in L["decisions"].items():
        x = add_decision(conall, thr, key).reset_index(drop=True); y = x.err.to_numpy(); g = x.patient_id.to_numpy()
        s = {kind: predict(entry, kind, x, key) for kind in entry["auditors"]}
        for kind, v in s.items():
            metric_rows.append({"decision": key, "auditor": kind, "auroc": roc_auc_score(y, v),
                                "auroc_false_negative_side": roc_auc_score(y[x.ai_pos == 0], v[x.ai_pos == 0]) if y[x.ai_pos == 0].std() > 0 else np.nan,
                                "auroc_false_positive_side": roc_auc_score(y[x.ai_pos == 1], v[x.ai_pos == 1]) if y[x.ai_pos == 1].std() > 0 else np.nan})
            budget_all += [{"decision": key, **r} for r in budget_rows(x, v, kind)]
        comps = {"A2-A0": ("A2", "A0"), "A1-A0": ("A1", "A0"), "A2-A1": ("A2", "A1"), "A1_full-A0": ("A1_full", "A0"), "A3-A0": ("A3", "A0")}
        summary.setdefault("paired", {})[key] = {c: paired(y, s[a], s[b], g, B, seed=i) for i, (c, (a, b)) in enumerate(comps.items())}
        pos, m = rule_terms(x, key, entry["rule"]["count_thresholds_per_million_fov"])
        flag = pd.Series(pos != x.ai_pos.to_numpy())
        summary.setdefault("direction_corrected_or_rule_disagreement", {})[key] = mh_or(x, flag)
        if HC and "confidence_quintile_edges" in entry:
            res, rows = confidence_analysis(x, entry, key, s, B, seed=31)
            summary.setdefault("hc_confidence", {})[key] = res; conf_rows.extend(rows)
        if key == PRIMARY:
            xp, sp, posp, mp = x, s, pos, m
    pd.DataFrame(metric_rows).to_csv(RUN / "confirm_metrics.csv", index=False)
    pd.DataFrame(budget_all).to_csv(RUN / "review_budget.csv", index=False)
    if conf_rows:
        pd.DataFrame(conf_rows).to_csv(RUN / "confidence_strata.csv", index=False)
    sec = {k: summary["paired"][k]["A2-A0"]["p_two_sided"] for k in DECISIONS if k != PRIMARY}
    order = sorted(sec, key=sec.get); q, run_min = {}, 1.0
    for rank in range(len(order), 0, -1):  # Benjamini-Hochberg step-up
        k = order[rank - 1]; run_min = min(run_min, sec[k] * len(order) / rank); q[k] = run_min
    summary["secondary_bh_q_A2_minus_A0"] = q

    # P2: noise dose-response (primary), refit on noisy development, evaluate on noisy confirmation
    E = L["decisions"][PRIMARY]; pct = E["rule"]["percentile"]
    xdev = add_decision(devall, thr, PRIMARY).reset_index(drop=True)
    sd = {}
    for t in LES:
        for col in [CNT[t], AREA[t]]:
            sd[col] = float(np.std(logf(xdev[xdev.DR_ICDR == 0][col] * (1e4 if col == AREA[t] else 1))))
    yc, gc = xp.err.to_numpy(), xp.patient_id.to_numpy(); a0c = sp["A0"]
    curves = []; stored = []
    for sigma in A["noise_sigma_grid"]:
        for rep in range(int(A["noise_repeats"])):
            rng = np.random.default_rng(1000 * rep + int(sigma * 100))
            nd, nc = noisy(xdev, sd, sigma, rng), noisy(xp, sd, sigma, rng)
            k = thresholds(nd, PRIMARY, pct)
            s2 = refit(nd, "A2", PRIMARY, E["auditors"]["A2"]["C"], k).predict_proba(design(nc, "A2", PRIMARY, k))[:, 1]
            s1 = refit(nd, "A1", PRIMARY, E["auditors"]["A1"]["C"]).predict_proba(design(nc, "A1", PRIMARY))[:, 1]
            rpos, _ = rule_terms(nc, PRIMARY, k)
            phi = np.corrcoef((rpos != nc.y_ref.to_numpy()).astype(float), yc)[0, 1]
            curves.append({"sigma": sigma, "rep": rep, "auroc_A0": roc_auc_score(yc, a0c), "auroc_A1": roc_auc_score(yc, s1), "auroc_A2": roc_auc_score(yc, s2),
                           "delta_A2_A0": roc_auc_score(yc, s2) - roc_auc_score(yc, a0c), "delta_A1_A0": roc_auc_score(yc, s1) - roc_auc_score(yc, a0c),
                           "phi_rule_error_vs_ai_error": phi})
            stored.append((sigma, s2))
    cv = pd.DataFrame(curves)
    sig = np.array([s for s, _ in stored]); slope = np.polyfit(sig, cv.delta_A2_A0.to_numpy(), 1)[0]; bs = []
    for w in boot_index(gc, int(A["slope_bootstrap"]), 7):
        base = wauc(yc, a0c, w); dl = [wauc(yc, s2, w) - base for _, s2 in stored]
        bs.append(np.polyfit(sig, dl, 1)[0])
    summary["p2_slope_delta_A2_A0_per_sigma"] = {"slope": float(slope), "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5))}
    agg = cv.groupby("sigma").agg(delta_A2_A0=("delta_A2_A0", "mean"), delta_A2_A0_sd=("delta_A2_A0", "std"), delta_A1_A0=("delta_A1_A0", "mean"),
                                  auroc_A0=("auroc_A0", "mean"), auroc_A1=("auroc_A1", "mean"), auroc_A2=("auroc_A2", "mean"),
                                  phi_rule_error_vs_ai_error=("phi_rule_error_vs_ai_error", "mean")).reset_index()
    agg.insert(0, "disease", "diabetic_retinopathy"); agg.to_csv(RUN / "noise_dose_response.csv", index=False)
    cv.to_csv(RUN / "noise_dose_response_replicates.csv", index=False)
    summary["p3_spearman_phi_vs_gain_over_sigma"] = float(stats.spearmanr(agg.phi_rule_error_vs_ai_error, agg.delta_A2_A0)[0])

    # natural measurement-error strata and camera transport
    qrows = []
    for col, vals in [("quality", ["Adequate", "Inadequate"]), ("focus", [1, 2]), ("camera", sorted(xp.camera.unique()))]:
        for v in vals:
            msk = (xp[col] == v).to_numpy()
            if yc[msk].sum() < 5 or yc[msk].sum() == msk.sum():
                qrows.append({"stratum": col, "value": v, "images": int(msk.sum()), "errors": int(yc[msk].sum()), "note": "too few errors"}); continue
            r = paired(yc[msk], sp["A2"][msk], sp["A0"][msk], gc[msk], B, seed=11)
            qrows.append({"stratum": col, "value": v, "images": int(msk.sum()), "errors": int(yc[msk].sum()), "auroc_A0": roc_auc_score(yc[msk], sp["A0"][msk]),
                          "auroc_A2": roc_auc_score(yc[msk], sp["A2"][msk]), "seed_dice_hemorrhage_median": float(xp.hemorrhage_seed_dice[msk].median()), **r})
    pd.DataFrame(qrows).to_csv(RUN / "quality_strata.csv", index=False)
    trows = []
    for src, dst in [(c, o) for c in sorted(xp.camera.unique()) for o in sorted(xp.camera.unique()) if c != o]:
        xd = xdev[xdev.camera == src].reset_index(drop=True); xt = xp[xp.camera == dst].reset_index(drop=True)
        k = thresholds(xd, PRIMARY, pct)
        ss = {kind: refit(xd, kind, PRIMARY, E["auditors"][kind]["C"], k if kind == "A2" else None).predict_proba(design(xt, kind, PRIMARY, k if kind == "A2" else None))[:, 1] for kind in ["A0", "A1", "A2"]}
        yt, gt = xt.err.to_numpy(), xt.patient_id.to_numpy()
        trows.append({"develop_camera": src, "confirm_camera": dst, "images": len(xt), "errors": int(yt.sum()), "k": json.dumps(k),
                      **{f"auroc_{a}": roc_auc_score(yt, v) for a, v in ss.items()},
                      **{f"A2_A1_{kk}": vv for kk, vv in paired(yt, ss["A2"], ss["A1"], gt, B, seed=21).items()},
                      **{f"A2_A0_{kk}": vv for kk, vv in paired(yt, ss["A2"], ss["A0"], gt, B, seed=22).items()}})
    pd.DataFrame(trows).to_csv(RUN / "camera_transport.csv", index=False)

    # P4: distance to the rule cut-off
    am = np.abs(mp); qbin = pd.qcut(pd.Series(am).rank(method="first"), 5, labels=False).to_numpy()
    p4 = pd.DataFrame({"quintile": range(5), "images": [int((qbin == i).sum()) for i in range(5)], "ai_errors": [int(yc[qbin == i].sum()) for i in range(5)],
                       "ai_error_rate": [float(yc[qbin == i].mean()) for i in range(5)], "abs_margin_median": [float(np.median(am[qbin == i])) for i in range(5)]})
    n_i, e_i, tt = p4.images.to_numpy(), p4.ai_errors.to_numpy(), np.arange(5)
    pbar = e_i.sum() / n_i.sum(); tbar = (n_i * tt).sum() / n_i.sum()
    zstat = (e_i * (tt - tbar)).sum() / np.sqrt(pbar * (1 - pbar) * (n_i * (tt - tbar) ** 2).sum())
    p4.to_csv(RUN / "cutoff_distance_trend.csv", index=False)
    summary["p4_cochran_armitage"] = {"z": float(zstat), "p_two_sided": float(2 * stats.norm.sf(abs(zstat))), "direction": "decreasing" if zstat < 0 else "increasing"}
    summary["p3_phi_rule_error_vs_ai_error_sigma0"] = float(cv[cv.sigma == 0].phi_rule_error_vs_ai_error.mean())

    # ICDR vs SDRG disagreement ("rule-ambiguous")
    amb = ((xp.DR_ICDR >= 2) != (xp.DR_SDRG >= 2)).to_numpy()
    summary["scale_disagreement"] = {"images": int(amb.sum()), "ai_error_rate_ambiguous": float(yc[amb].mean()) if amb.any() else None,
                                     "ai_error_rate_agreeing": float(yc[~amb].mean())}

    pm = summary["paired"][PRIMARY]; sl = summary["p2_slope_delta_A2_A0_per_sigma"]
    tr = [r for r in trows]
    rule_ok = pm["A2-A1"]["delta"] >= -float(A["noninferiority_margin"]) and all(r["A2_A1_ci_low"] > 0 for r in tr)
    if pm["A2-A0"]["ci_low"] > 0 and sl["ci_high"] < 0:
        verdict = "H_SUPPORTED_DR"
    elif pm["A2-A0"]["ci_low"] <= 0 <= pm["A2-A0"]["ci_high"] and sl["ci_high"] < 0:
        verdict = "UNRESOLVED_MEASUREMENT_LIMIT"
    elif pm["A2-A0"]["ci_low"] <= 0 <= pm["A2-A0"]["ci_high"] and sl["ci_low"] <= 0 <= sl["ci_high"]:
        verdict = "H_NOT_SUPPORTED"
    else:
        verdict = "OTHER_SEE_NUMBERS"
    summary["verdict"] = {"primary": verdict, "rule_effect_supported": bool(rule_ok)}
    if "hc_confidence" in summary:
        h = summary["hc_confidence"][PRIMARY]; ok_or = h["ci_low"] > 1; ok_aurc = h["delta_aurc_A2_A0"]["ci_high"] < 0
        summary["verdict"]["confidence_hypothesis"] = "HC_SUPPORTED" if ok_or and ok_aurc else ("HC_ASSOCIATION_ONLY" if ok_or else "HC_NOT_SUPPORTED")
    (RUN / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({"verdict": summary["verdict"], "hc": summary.get("hc_confidence", {}).get(PRIMARY), "primary": pm, "p2": sl, "p4": summary["p4_cochran_armitage"]}, indent=1, default=float))


def reason_rows(x, support, err, label, g=None, B=0, seed=0):
    """R1 validity and R2 harm for one reason source, per AI side and overall."""
    out = []
    for side, m in [("ai_positive", x.ai_pos.to_numpy() == 1), ("ai_negative", x.ai_pos.to_numpy() == 0), ("all", np.ones(len(x), bool))]:
        sp, e = support[m], err[m]; c = 1 - e
        r = {"reason": label, "ai_side": side, "images": int(m.sum()), "support_images": int(sp.sum()), "oppose_images": int((~sp).sum()),
             "ai_accuracy_support": float(c[sp].mean()) if sp.any() else np.nan, "ai_accuracy_oppose": float(c[~sp].mean()) if (~sp).any() else np.nan,
             "false_reassurance": float(sp[e == 1].mean()) if (e == 1).any() else np.nan,
             "false_alarm": float((~sp)[e == 0].mean()) if (e == 0).any() else np.nan, "support_rate": float(sp.mean())}
        r["validity_difference"] = r["ai_accuracy_support"] - r["ai_accuracy_oppose"]
        if B and sp.any() and (~sp).any():
            bs = []
            for w in boot_index(g[m], B, seed):
                ws, wo = w * sp, w * ~sp
                if ws.sum() and wo.sum():
                    bs.append((ws * c).sum() / ws.sum() - (wo * c).sum() / wo.sum())
            r["ci_low"], r["ci_high"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            r["p_two_sided"] = float(min(1.0, 2 * min((np.asarray(bs) <= 0).mean(), (np.asarray(bs) >= 0).mean())))
        out.append(r)
    return out


def reasons():
    """Amendment 2 (exploratory H-R): agreeing/disagreeing clinical features as reasons for or against the AI decision."""
    lock_hash = json.loads((RUN / "auditor_definitions_lock_hash.json").read_text())["auditor_definitions_locked.json"]
    assert sha(LOCK) == lock_hash, "auditor lock changed"
    L = json.loads(LOCK.read_text()); d, cut = load(); thr = L["decision_thresholds"]; B = int(A["bootstrap"])
    devall, conall = d[d.role == "development"], d[d.role == "confirmation"]
    val, strength, summary = [], [], {"amendment": "60_clinical_reason_hypothesis_amendment_v01_ko.md", "exploratory": True, "lock_sha256": lock_hash}
    for key, entry in L["decisions"].items():
        k = entry["rule"]["count_thresholds_per_million_fov"]
        x = add_decision(conall, thr, key).reset_index(drop=True); xd = add_decision(devall, thr, key).reset_index(drop=True)
        err = x.err.to_numpy(); g = x.patient_id.to_numpy(); ai = x.ai_pos.to_numpy()
        pos, m = rule_terms(x, key, k); sup = pos == ai
        val += [{"decision": key, **r} for r in reason_rows(x, sup, err, "quantified_rule", g, B, 41)]
        reader = (x[["hemorrhage", "macular_edema"]].to_numpy(float).max(1) > 0).astype(int)
        val += [{"decision": key, **r} for r in reason_rows(x, reader == ai, err, "reader_findings_circular", g, B, 42)]
        _, md = rule_terms(xd, key, k); edges = np.quantile(np.abs(md), [1 / 3, 2 / 3]); tert = np.searchsorted(edges, np.abs(m))
        for side, sm in [("ai_positive", ai == 1), ("ai_negative", ai == 0)]:
            for s_lab, s_m in [("support", sup), ("oppose", ~sup)]:
                for t_ in range(3):
                    mm = sm & s_m & (tert == t_)
                    strength.append({"decision": key, "ai_side": side, "reason": s_lab, "strength_tertile": t_, "images": int(mm.sum()),
                                     "ai_accuracy": float((1 - err[mm]).mean()) if mm.any() else np.nan})
        # which lesion carries a supporting reason for AI-positive errors (false reassurance composition)
        fr = (err == 1) & sup & (ai == 1)
        summary.setdefault("false_reassurance_composition", {})[key] = {
            "ai_positive_errors_with_support": int(fr.sum()), "reference_grade": x[DECISIONS[key]["ref"]][fr].value_counts().sort_index().to_dict(),
            **{f"{t}_above_threshold": int((x[CNT[t]].to_numpy()[fr] > k[t]).sum()) for t in DECISIONS[key]["rule"]}}
    pd.DataFrame(val).to_csv(RUN / "reason_validity.csv", index=False)
    pd.DataFrame(strength).to_csv(RUN / "reason_strength.csv", index=False)

    # R3: measurement noise vs reason validity (primary decision)
    E = L["decisions"][PRIMARY]; pct = E["rule"]["percentile"]
    xdev = add_decision(devall, thr, PRIMARY).reset_index(drop=True); xp = add_decision(conall, thr, PRIMARY).reset_index(drop=True)
    sd = {}
    for t in LES:
        for col in [CNT[t], AREA[t]]:
            sd[col] = float(np.std(logf(xdev[xdev.DR_ICDR == 0][col] * (1e4 if col == AREA[t] else 1))))
    rows = []
    for sigma in A["noise_sigma_grid"]:
        for rep in range(int(A["noise_repeats"])):
            rng = np.random.default_rng(1000 * rep + int(sigma * 100))
            nd, nc = noisy(xdev, sd, sigma, rng), noisy(xp, sd, sigma, rng)
            kk = thresholds(nd, PRIMARY, pct); pos, _ = rule_terms(nc, PRIMARY, kk)
            for r in reason_rows(nc, pos == nc.ai_pos.to_numpy(), nc.err.to_numpy(), "quantified_rule"):
                rows.append({"sigma": sigma, "rep": rep, **r})
    nz = pd.DataFrame(rows); nz.to_csv(RUN / "reason_noise_replicates.csv", index=False)
    agg = nz.groupby(["ai_side", "sigma"])[["validity_difference", "false_reassurance", "false_alarm", "support_rate"]].mean().reset_index()
    agg.to_csv(RUN / "reason_noise.csv", index=False)
    cen = [r for r in val if r["decision"] == PRIMARY and r["reason"] == "quantified_rule" and r["ai_side"] == "ai_positive"][0]
    curve = agg[agg.ai_side == "ai_positive"].sort_values("sigma").validity_difference.to_numpy()
    summary["central"] = cen
    summary["verdict"] = {"valid_reason": bool(cen.get("ci_low", -1) > 0),
                          "measurement_dependent": bool(np.all(np.diff(curve) <= 0)), "noise_validity_curve_ai_positive": curve.tolist()}
    (RUN / "reason_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


def explanation_metrics(x, xd_margin, entry, key, B, seed):
    """Amendment 3: H-E (lesion absence explains low AI confidence) and R5 (beyond AI confidence), AI-positive side."""
    from sklearn.linear_model import LinearRegression
    k = entry["rule"]["count_thresholds_per_million_fov"]
    pos, m = rule_terms(x, key, k); ai = x.ai_pos.to_numpy(); err = x.err.to_numpy(); g = x.patient_id.to_numpy()
    edges = np.quantile(np.abs(xd_margin), [1 / 3, 2 / 3]); tert = np.searchsorted(edges, np.abs(m))
    q = confidence_stratum(x, entry["confidence_quintile_edges"]); P = ai == 1
    strong = P & (pos == 0) & (tert == 2); low = P & (q <= 6); high = P & (q >= 8)
    rows = []
    for i in range(5):
        s = P & (q == 5 + i)
        rows.append({"decision": key, "ai_confidence_quintile": i + 1, "images": int(s.sum()), "ai_accuracy": float(1 - err[s].mean()),
                     "below_threshold_rate": float((pos[s] == 0).mean()), "strong_oppose_rate": float(strong[s].mean()),
                     **{f"{t}_count_median": float(np.median(x[CNT[t]].to_numpy()[s])) for t in LES}})
    acc_q = np.array([1 - err[P & (q == 5 + i)].mean() for i in range(5)])

    def r5(w):
        ws = w * strong; obs = (ws * (1 - err)).sum() / ws.sum()
        accw = np.array([(w * (P & (q == 5 + i)) * (1 - err)).sum() / max((w * (P & (q == 5 + i))).sum(), 1e-9) for i in range(5)])
        exp_ = sum(accw[i] * (ws * (q == 5 + i)).sum() for i in range(5)) / ws.sum()
        return obs, exp_

    if strong.sum() == 0:  # e.g. a presence rule: every opposing image sits at distance 0, so "strong" is undefined
        r5 = lambda w: (np.nan, np.nan)
    obs, exp_ = r5(np.ones(len(x))); sp = stats.spearmanr(x.expected_grade[P], m[P])[0]
    bs_r5, bs_sp = [], []
    for w in boot_index(g, B, seed):
        if strong.sum() and (w * strong).sum() == 0:
            continue
        o, e_ = r5(w)
        if np.isfinite(o):
            bs_r5.append(o - e_)
        idx = np.repeat(np.nonzero(P)[0], w[P].astype(int)); bs_sp.append(stats.spearmanr(x.expected_grade.to_numpy()[idx], m[idx])[0])
    n_i = np.array([r["images"] for r in rows]); e_i = np.array([r["strong_oppose_rate"] for r in rows]) * n_i; tt = np.arange(5)
    pbar = e_i.sum() / n_i.sum(); tbar = (n_i * tt).sum() / n_i.sum()
    z = (e_i * (tt - tbar)).sum() / np.sqrt(pbar * (1 - pbar) * (n_i * (tt - tbar) ** 2).sum())
    feats = np.column_stack([logf(x[CNT[t]]) for t in LES] + [logf(x[AREA[t]] * 1e4) for t in LES]); yv = x.expected_grade.to_numpy()

    def cv_r2(mask):
        pred = np.zeros(mask.sum()); Xm, ym, gm = feats[mask], yv[mask], g[mask]
        for tr, te in GroupKFold(5).split(Xm, ym, gm):
            pred[te] = LinearRegression().fit(Xm[tr], ym[tr]).predict(Xm[te])
        return float(1 - np.var(ym - pred) / np.var(ym))

    ex, un = low & (pos == 0), low & (pos == 1)
    res = {"R5_strong_oppose": {"images": int(strong.sum()), "observed_ai_accuracy": float(obs), "expected_from_ai_confidence": float(exp_),
                                "difference": float(obs - exp_), "ci_low": float(np.percentile(bs_r5, 2.5)) if bs_r5 else np.nan,
                                "ci_high": float(np.percentile(bs_r5, 97.5)) if bs_r5 else np.nan},
           "R5b_confident_strong_oppose": {"images": int((strong & high).sum()), "ai_correct": int(((1 - err) * (strong & high)).sum())},
           "E1_spearman_ai_grade_vs_rule_margin": {"rho": float(sp), "ci_low": float(np.percentile(bs_sp, 2.5)), "ci_high": float(np.percentile(bs_sp, 97.5))},
           "E2_low_confidence_coverage": {"low_confidence_images": int(low.sum()), "explained_below_threshold": int(ex.sum()),
                                          "coverage": float(ex.sum() / low.sum()), "ai_accuracy_explained": float(1 - err[ex].mean())},
           "E3_strong_oppose_trend": {"z": float(z), "p_two_sided": float(2 * stats.norm.sf(abs(z)))},
           "E4_low_confidence_ai_accuracy": {"explained": float(1 - err[ex].mean()), "lesions_present": float(1 - err[un].mean()) if un.any() else None},
           "E5_cv_r2_ai_grade_from_lesions": {"ai_positive": cv_r2(P), "all_images": cv_r2(np.ones(len(x), bool))},
           "misleading_explanation": {"images": int(un.sum()), "ai_accuracy": float(1 - err[un].mean()) if un.any() else None,
                                      "reference_grade": x[DECISIONS[key]["ref"]][un].value_counts().sort_index().to_dict()}}
    res["verdict"] = {"beyond_ai_confidence": bool(res["R5_strong_oppose"]["ci_high"] < 0) if strong.sum() else None,
                      "H_E_supported": bool(res["E1_spearman_ai_grade_vs_rule_margin"]["ci_low"] > 0 and res["E2_low_confidence_coverage"]["coverage"] > 0.5
                                            and z < 0 and res["E3_strong_oppose_trend"]["p_two_sided"] < 0.05)}
    return res, rows


def false_negative_side(x, md, entry, key, B, seed):
    """Amendment 3 addendum: AI-negative side. Do measured lesions give a reason to doubt the AI's 'no (referable) DR'?"""
    k = entry["rule"]["count_thresholds_per_million_fov"]
    pos, m = rule_terms(x, key, k); ai = x.ai_pos.to_numpy(); err = x.err.to_numpy(); g = x.patient_id.to_numpy()
    edges = np.quantile(np.abs(md), [1 / 3, 2 / 3]); tert = np.searchsorted(edges, np.abs(m))
    q = confidence_stratum(x, entry["confidence_quintile_edges"]); N = ai == 0
    opp = N & (pos == 1); strong = opp & (tert == 2); fn = N & (err == 1)

    def obs_exp(w):
        wo = w * opp; obs = (wo * err).sum() / wo.sum()
        rate = np.array([(w * (N & (q == i)) * err).sum() / max((w * (N & (q == i))).sum(), 1e-9) for i in range(5)])
        return obs, sum(rate[i] * (wo * (q == i)).sum() for i in range(5)) / wo.sum()

    if opp.sum() == 0:
        obs_exp = lambda w: (np.nan, np.nan)
    o, e_ = obs_exp(np.ones(len(x))); bs = [np.subtract(*obs_exp(w)) for w in boot_index(g, B, seed) if (w * opp).sum() > 0] or [np.nan]
    return {"ai_negative_images": int(N.sum()), "false_negatives": int(fn.sum()),
            "lesions_present": {"images": int(opp.sum()), "fn_rate": float(err[opp].mean()), "fn_rate_expected_from_ai_confidence": float(e_),
                                "difference": float(o - e_), "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5)),
                                "fn_caught": int((fn & opp).sum())},
            "lesions_absent_fn_rate": float(err[N & (pos == 0)].mean()),
            "strong_presence": {"images": int(strong.sum()), "fn_rate": float(err[strong].mean()) if strong.any() else None, "fn_caught": int((fn & strong).sum())},
            "fn_reference_grade": x[DECISIONS[key]["ref"]][fn].value_counts().sort_index().to_dict(),
            "fn_in_least_confident_quintile": int((fn & (q == 0)).sum()),
            "fn_expected_grade_mean": float(x.expected_grade[fn].mean()), "decision_threshold": float(x.expected_grade.iloc[0] - x.signed.iloc[0]),
            "fn_macular_edema_flag": float(x.macular_edema[fn].mean()), "true_positive_macular_edema_flag": float(x.macular_edema[(ai == 1) & (err == 0)].mean()),
            "median_counts": {"false_negative": {t: float(x[CNT[t]][fn].median()) for t in DECISIONS[key]["rule"]},
                              "true_negative": {t: float(x[CNT[t]][N & (err == 0)].median()) for t in DECISIONS[key]["rule"]}}}


def explanations():
    """Amendment 3 (exploratory): H-E and R5 on the confirmation half, with the development half as internal replication."""
    lock_hash = json.loads((RUN / "auditor_definitions_lock_hash.json").read_text())["auditor_definitions_locked.json"]
    assert sha(LOCK) == lock_hash, "auditor lock changed"
    L = json.loads(LOCK.read_text()); d, cut = load(); thr = L["decision_thresholds"]; B = int(A["bootstrap"])
    summary = {"amendment": "60_clinical_reason_and_explanation_hypotheses_amendment_v01_ko.md", "exploratory": True, "lock_sha256": lock_hash}; rows = []
    for key, entry in L["decisions"].items():
        xd = add_decision(d[d.role == "development"], thr, key).reset_index(drop=True)
        _, md = rule_terms(xd, key, entry["rule"]["count_thresholds_per_million_fov"])
        for role in ["confirmation", "development"]:
            x = add_decision(d[d.role == role], thr, key).reset_index(drop=True)
            res, r = explanation_metrics(x, md, entry, key, B, 51)
            summary.setdefault(key, {})[role] = res; rows += [{"half": role, **z} for z in r]
            summary[key][role]["false_negative_side"] = false_negative_side(x, md, entry, key, B, 61)
        xb = add_decision(d, thr, key).reset_index(drop=True)
        summary[key]["both_halves_false_negative_side"] = false_negative_side(xb, md, entry, key, B, 62)
        if key == PRIMARY:
            fnr = xb[(xb.ai_pos == 0) & (xb.err == 1)]
            fnr[["image_id", "patient_id", "role", "image_path", "camera", "DR_ICDR", "DR_SDRG", "quality", "expected_grade"] + [CNT[t] for t in LES]].to_csv(
                ROW / "referable_false_negatives.csv", index=False)  # row-level, outside the repository
    pd.DataFrame(rows).to_csv(RUN / "explanation_by_confidence.csv", index=False)
    (RUN / "explanation_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary[PRIMARY], indent=1, default=float))


if __name__ == "__main__":
    {"develop": develop, "confirm": confirm, "reasons": reasons, "explanations": explanations}[sys.argv[1]]()
