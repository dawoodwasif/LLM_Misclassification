"""RQ4: training-time (REFUTES-weighted CE) vs post-hoc calibration vs decision-time abstention.

  python experiments/rq4_compare.py --ce runs/ce --wce runs/wce_1.25 runs/wce_1.5 runs/wce_2.0 --out results/rq4

Systems compared (all evaluated on the same test split):
  CE                 standard cross-entropy model
  CE+TS / CE+VS / CE+Dir   post-hoc temperature / vector / Dirichlet scaling fitted on the validation split
  WCE(lambda*)       REFUTES-weighted CE, lambda chosen on validation (lowest REFUTES error subject to
                     overall val accuracy >= CE val accuracy - 1 point)
Each system is reported with no abstention and with abstention at 90% coverage under every
available policy. HC-wrong counts wrong predictions with the system's own MSP >= 0.9.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fever_common import CLASS_NAMES, REFUTES_ID, ece, fit_dirichlet, fit_temperature, fit_vector_scaling, nll  # noqa
from stats import abstain, bootstrap_ci, risk_coverage  # noqa: E402


def load(run):
    v = torch.load(os.path.join(run, "val_logits.pt"))
    t = torch.load(os.path.join(run, "test_logits.pt"))
    df = pd.read_csv(os.path.join(run, "test_scores.csv"))
    meta = json.load(open(os.path.join(run, "meta.json")))
    return v, t, df, meta


def per_class_err(pred, y):
    return {CLASS_NAMES[c] + "_err": float((pred[y == c] != c).mean()) for c in (0, 1, 2)}


def policy_scores(logits, extra):
    p = F.softmax(logits, -1)
    top2 = torch.topk(p, 2, -1).values
    s = {"MSP": (1 - p.max(-1).values).numpy(),
         "Margin": (-(top2[:, 0] - top2[:, 1])).numpy(),
         "Entropy": (-(p * p.clamp_min(1e-12).log()).sum(-1)).numpy(),
         "Energy": (-torch.logsumexp(logits, -1)).numpy()}
    s.update(extra)
    return s


def evaluate_system(name, logits, y, extra, cov, rows, curves, B):
    p = F.softmax(logits, -1)
    pred = p.argmax(-1).numpy()
    yy = y.numpy()
    err = (pred != yy).astype(float)
    msp = p.max(-1).values.numpy()
    hc = (err > 0) & (msp >= 0.9)
    base = dict(system=name, policy="none", coverage=1.0, accepted_err=err.mean(),
                dErr=0.0, HC_wrong=int(hc.sum()), ECE=ece(msp, 1 - err), NLL=nll(logits, y),
                acc=1 - err.mean(), **per_class_err(pred, yy))
    lo, hi, _ = bootstrap_ci(lambda e: e.mean(), err, B=B)
    base.update(accepted_err_lo=lo, accepted_err_hi=hi)
    rows.append(base)
    for pol, r in policy_scores(logits, extra).items():
        keep = abstain(r, cov)
        acc_err = err[keep].mean()
        # bootstrap the paired improvement dErr = base_err - accepted_err (re-ranking within each resample)
        def d_fn(e, rr):
            k = abstain(rr, cov)
            return e.mean() - e[k].mean()
        dlo, dhi, _ = bootstrap_ci(d_fn, err, r, B=B)
        rows.append(dict(system=name, policy=pol, coverage=keep.mean(), accepted_err=acc_err,
                         dErr=err.mean() - acc_err, dErr_lo=dlo, dErr_hi=dhi,
                         HC_wrong=int((hc & keep).sum()),
                         rejected_err_rate=err[~keep].mean(),
                         REFUTES_err_accepted=float(err[keep & (yy == REFUTES_ID)].mean())))
        c, rc = risk_coverage(err, r)
        curves[f"{name}|{pol}"] = rc.tolist()
    curves["coverage_grid"] = c.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ce", required=True)
    ap.add_argument("--wce", nargs="+", default=[])
    ap.add_argument("--cov", type=float, default=0.9)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    v, t, df, meta = load(a.ce)
    yv, yt = v["y"], t["y"]
    extra = {}
    for pol, col in [("GraN-Pred", "risk_gran_pred"), ("MCD-Var", "risk_mcd_var"), ("MCD-MI", "risk_mcd_mi")]:
        if col in df:
            extra[pol] = df[col].values
    rows, curves, sel = [], {}, {}
    evaluate_system("CE", t["logits"], yt, extra, a.cov, rows, curves, a.B)
    cal_params = {}
    for tag, fitter in [("CE+TS", fit_temperature), ("CE+VS", fit_vector_scaling), ("CE+Dir", fit_dirichlet)]:
        f, par = fitter(v["logits"], yv)
        cal_params[tag] = par
        zt = f(t["logits"]).detach()
        # GraN-Pred / MCD come from the unchanged CE network, so they are reused as-is
        evaluate_system(tag, zt, yt, extra, a.cov, rows, curves, a.B)

    # ---- choose lambda on validation ----
    ce_val_acc = float((v["logits"].argmax(-1) == yv).float().mean())
    cands = []
    for run in a.wce:
        vv, tt, dd, mm = load(run)
        pv = vv["logits"].argmax(-1)
        cands.append(dict(run=run, lam=mm["refutes_weight"],
                          val_acc=float((pv == vv["y"]).float().mean()),
                          val_REFUTES_err=float((pv[vv["y"] == REFUTES_ID] != REFUTES_ID).float().mean()),
                          test_acc=mm["test_acc"]))
    for c in cands:
        tt = torch.load(os.path.join(c["run"], "test_logits.pt"))
        dd = pd.read_csv(os.path.join(c["run"], "test_scores.csv"))
        ex = {"GraN-Pred": dd["risk_gran_pred"].values}
        evaluate_system(f"WCE(lambda={c['lam']})", tt["logits"], tt["y"], ex, a.cov, rows, curves, a.B)
    ok = [c for c in cands if c["val_acc"] >= ce_val_acc - 0.01]
    best = min(ok or cands, key=lambda c: c["val_REFUTES_err"]) if cands else None

    # ---- matched post-hoc control: add a bias to the CE model's REFUTES logit, tuned on validation so
    # that the validation REFUTES error equals that of each WCE model (isolates loss shaping from a
    # simple decision-threshold shift, Referee 2) ----
    def ref_err(z, y, bias):
        zz = z.clone(); zz[:, REFUTES_ID] += bias
        p = zz.argmax(-1)
        return float((p[y == REFUTES_ID] != REFUTES_ID).float().mean())
    grid = np.linspace(-3, 3, 601)
    for c in cands:
        errs = np.array([ref_err(v["logits"], yv, g) for g in grid])
        g = float(grid[np.argmin(np.abs(errs - c["val_REFUTES_err"]))])
        c["matched_bias"] = g
        zt = t["logits"].clone(); zt[:, REFUTES_ID] += g
        evaluate_system(f"CE+bias(match lambda={c['lam']})", zt, yt, extra, a.cov, rows, curves, a.B)
    sel = dict(ce_val_acc=ce_val_acc, candidates=cands, selected=best, calibration_params=cal_params)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "rq4_all.csv"), index=False)
    json.dump(sel, open(os.path.join(a.out, "rq4_selection.json"), "w"), indent=1)
    json.dump(curves, open(os.path.join(a.out, "rq4_risk_coverage.json"), "w"))
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))
    print(json.dumps(sel, indent=1, default=str))


if __name__ == "__main__":
    main()
