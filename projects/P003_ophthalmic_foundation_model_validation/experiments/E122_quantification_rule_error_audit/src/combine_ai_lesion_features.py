"""E122 amendment 5: AI referable call combined with automatic lesion features, chosen for accuracy (primary) and
balanced accuracy (key secondary). Mirrors mammography-xai P001 E123 amendment 2; reader findings are not used
(circular with the reference grade), so the 'follow the reader' rules do not exist here.

select   : development half only; patient-grouped 5-fold OOF scores, thresholds tuned per metric, best rule per metric
           -> combination_selection.json.
evaluate : confirmation half; every rule, selected vs AI with a patient bootstrap, agreement and changed calls.

Amendment 6: features.clinical_label_file adds pre-specified non-image clinical-record features; features.lesions may be empty.

Usage: combine_ai_lesion_features.py select|evaluate [config]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EXP = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(EXP / (sys.argv[2] if len(sys.argv) > 2 else "configs/brset_feature_combination_locked.yaml")))
_argv = sys.argv; sys.argv = [_argv[0], "load", CFG["base_config"]]; sys.path.insert(0, str(EXP / "src"))
import analyze_brset_rule_error_audit as E  # noqa: E402  (v03 loader: split, AI outputs, enhanced lesion features)
sys.argv = _argv
OUT = EXP / "artifacts/runs" / CFG["run_id"]; CANDS = CFG["candidates"]; EPS = 1e-6
METRICS = {"accuracy": "primary", "balanced_accuracy": "key_secondary"}


def clinical(d):
    """Amendment 6: pre-specified non-image clinical-record features (missing values filled with development medians)."""
    lab = pd.read_csv(E.PROJECT / CFG["features"]["clinical_label_file"], low_memory=False)
    x = d[["image_id", "role"]].merge(lab[["image_id", "patient_age", "patient_sex", "diabetes", "diabetes_time_y", "insulin", "comorbidities"]], on="image_id", how="left")
    age = pd.to_numeric(x.patient_age, errors="coerce"); dur = pd.to_numeric(x.diabetes_time_y, errors="coerce"); dev = (x.role == "development").to_numpy()
    com = x.comorbidities.astype(str).str.lower(); cm = x.comorbidities.isna()
    out = np.column_stack([age.fillna(age[dev].median()), age.isna(), (x.patient_sex == 2), (x.diabetes.astype(str).str.lower() == "yes"),
                           dur.fillna(dur[dev].median()), dur.isna(), (x.insulin == "yes"), (x.insulin == "no"),
                           com.str.contains("hypertension") & ~cm, com.str.contains("diabetes") & ~cm, (com.str.contains("diabetes1") | com.str.contains("type 1")) & ~cm, cm]).astype(float)
    return out


def data():
    d, _ = E.load(); d = d.copy(); d["y"] = (d.DR_ICDR >= 2).astype(int)
    L = CFG["features"].get("lesions", [])
    cols = [np.log1p(d[E.CNT[t]].to_numpy(float)) for t in L] + [np.log1p(d[E.AREA[t]].to_numpy(float) * 1e4) for t in L]
    X = np.column_stack(cols) if cols else np.zeros((len(d), 0))
    if CFG["features"].get("clinical_label_file"):
        X = np.hstack([X, clinical(d)])
    d[[f"f{i}" for i in range(X.shape[1])]] = X
    return d


def F(d):
    return d[[c for c in d.columns if c.startswith("f") and c[1:].isdigit()]].to_numpy(float)


def fit_scores(tr, te):
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    xa, xe = tr.expected_grade.to_numpy()[:, None], te.expected_grade.to_numpy()[:, None]
    f = mk().fit(F(tr), tr.y); k3 = mk().fit(np.hstack([xa, F(tr)]), tr.y); cal = LogisticRegression(C=1e6, max_iter=2000).fit(xa, tr.y)
    return {"F": f.predict_proba(F(te))[:, 1], "K3": k3.predict_proba(np.hstack([xe, F(te)]))[:, 1], "AIc": cal.predict_proba(xe)[:, 1]}


def oof(dev):
    out = {k: np.full(len(dev), np.nan) for k in ("F", "K3", "AIc")}
    for tr, te in GroupKFold(5).split(dev, dev.y, dev.patient_id):
        s = fit_scores(dev.iloc[tr], dev.iloc[te])
        for k in out:
            out[k][te] = s[k]
    return out


def score(y, c, metric):
    if metric == "accuracy":
        return float((c == y).mean())
    return float((c[y == 1].mean() + 1 - c[y == 0].mean()) / 2)


def best_threshold(y, s, metric):
    o = np.argsort(-s); ys, ss = y[o], s[o]; tp = np.cumsum(ys); n1 = y.sum(); n0 = len(y) - n1; k = np.arange(1, len(y) + 1); fp = k - tp
    val = (tp + (n0 - fp)) / len(y) if metric == "accuracy" else (tp / n1 + (n0 - fp) / n0) / 2
    val = np.where(np.r_[ss[1:] != ss[:-1], True], val, -1); i = int(np.argmax(val))
    base = score(y, np.zeros(len(y), int), metric)
    return (float(ss[i]), float(val[i])) if val[i] >= base else (float(np.inf), base)


def calls(rule, s, th):
    ai = (s["AI"] >= th["K0"]).astype(int); fc = (s["F"] >= th["K1"]).astype(int)
    if rule == "K0": return ai
    if rule == "K1": return fc
    if rule == "K3": return (s["K3"] >= th["K3"]).astype(int)
    if rule == "K4": return ((s["AIc"] + s["F"]) / 2 >= th["K4"]).astype(int)
    if rule == "K5":
        c = ai.copy(); c[(ai == 0) & (s["F"] >= th["K5_up"])] = 1; c[(ai == 1) & (s["F"] <= th["K5_down"])] = 0; return c
    if rule == "K7": return np.where(ai == fc, ai, (s["K3"] >= th["K3"]).astype(int))
    raise KeyError(rule)


def tune(y, s, metric):
    th = {k: best_threshold(y, v, metric)[0] for k, v in (("K0", s["AI"]), ("K1", s["F"]), ("K3", s["K3"]), ("K4", (s["AIc"] + s["F"]) / 2))}
    ai = (s["AI"] >= th["K0"]).astype(int); lo, hi = CFG["override_grid_percentiles"]; grid = np.percentile(s["F"], np.arange(lo, hi + 1)); best = (-1, np.inf, -np.inf)
    for up in np.r_[grid, np.inf]:
        cu = ai.copy(); cu[(ai == 0) & (s["F"] >= up)] = 1
        for dn in np.r_[-np.inf, grid]:
            c = cu.copy(); c[(ai == 1) & (s["F"] <= dn)] = 0; v = score(y, c, metric)
            if v > best[0] + 1e-12: best = (v, up, dn)
    th["K5_up"], th["K5_down"] = float(best[1]), float(best[2]); return th


def select():
    d = data(); dev = d[d.role == "development"].reset_index(drop=True); OUT.mkdir(parents=True, exist_ok=True)
    s = {"AI": dev.expected_grade.to_numpy(), **oof(dev)}; y = dev.y.to_numpy(); sel, rows = {}, []
    for metric in METRICS:
        th = tune(y, s, metric); v = {r: score(y, calls(r, s, th), metric) for r in ["K0"] + CANDS}
        best = max(CANDS, key=lambda r: (round(v[r], 10), -CANDS.index(r)))
        sel[metric] = {"selected": best, "thresholds": th, "development_oof": v}; rows += [{"metric": metric, "rule": r, "development_oof": x} for r, x in v.items()]
    (OUT / "combination_selection.json").write_text(json.dumps({"config": CFG, "selection": sel}, indent=1, default=float))
    print(pd.DataFrame(rows).round(4).to_string()); print({m: v["selected"] for m, v in sel.items()})


def evaluate():
    d = data(); dev, con = d[d.role == "development"].reset_index(drop=True), d[d.role == "confirmation"].reset_index(drop=True)
    sel = json.loads((OUT / "combination_selection.json").read_text())["selection"]
    s = {"AI": con.expected_grade.to_numpy(), **fit_scores(dev, con)}; y = con.y.to_numpy(); res, summ = [], {}
    rng = np.random.default_rng(CFG["seed"]); pats = con.patient_id.unique(); g = con.groupby("patient_id").indices
    idx = [np.concatenate([g[p] for p in rng.choice(pats, len(pats))]) for _ in range(CFG["bootstrap"])]
    for metric, role in METRICS.items():
        th = sel[metric]["thresholds"]; C = {r: calls(r, s, th) for r in ["K0"] + CANDS}; C["SEL"] = C[sel[metric]["selected"]]
        for r, c in C.items():
            b = [score(y[i], c[i], metric) - score(y[i], C["K0"][i], metric) for i in idx]
            res.append({"metric": metric, "rule": r, "value": score(y, c, metric), "accuracy": score(y, c, "accuracy"),
                        "balanced_accuracy": score(y, c, "balanced_accuracy"), "sensitivity": float(c[y == 1].mean()), "specificity": float(1 - c[y == 0].mean()),
                        "delta_vs_ai": score(y, c, metric) - score(y, C["K0"], metric), "ci_low": float(np.percentile(b, 2.5)), "ci_high": float(np.percentile(b, 97.5))})
        ai, fc, fin = C["K0"], (s["F"] >= th["K1"]).astype(int), C["SEL"]; agree = ai == fc; ch = ai != fin
        r0 = [x for x in res if x["metric"] == metric and x["rule"] == "SEL"][0]
        summ[metric] = {"role": role, "selected": sel[metric]["selected"], "delta": r0["delta_vs_ai"], "ci": [r0["ci_low"], r0["ci_high"]], "supported": bool(r0["ci_low"] > 0),
                        "agreement_share": float(agree.mean()), "ai_accuracy_when_agree": float((ai == y)[agree].mean()), "ai_accuracy_when_disagree": float((ai == y)[~agree].mean()),
                        "f_accuracy_when_disagree": float((fc == y)[~agree].mean()), "changed_calls": int(ch.sum()), "changed_correctly": int((ch & (fin == y)).sum()),
                        "changed_to_positive": int((ch & (fin == 1)).sum()), "changed_to_negative": int((ch & (fin == 0)).sum())}
    R = pd.DataFrame(res); R.to_csv(OUT / "confirmation_results.csv", index=False); (OUT / "confirmation_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(R.round(4).to_string()); print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    {"select": select, "evaluate": evaluate}[sys.argv[1]]()
