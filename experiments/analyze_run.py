"""RQ1/RQ2 diagnostics for one scored run (output of train_and_score.py).

  python experiments/analyze_run.py --run runs/ce --out results/ce

Writes:
  rq1_indicators.csv        AUROC [DeLong 95% CI], FRR@95 [bootstrap 95% CI], AURC
  rq1_delong_tests.csv      paired DeLong tests for every ranking claim in the paper
  rq2_breakdown.csv         per-class / per-MSP-bin AUROC (Supplementary Table S16 layout; former Table 13)
  table13_rates.json        both readings of the overconfidence statistics + band rates
  mechanism_checks.json     Energy orientation, temperature-scaling rank invariance, GraN decomposition
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats as sps
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fever_common import fit_temperature  # noqa: E402
from stats import auroc, bootstrap_ci, delong, delong_ci, frr_at_95, aurc  # noqa: E402

INDICATORS = [  # (paper short name, column) -- every column is oriented risk-up
    ("MSP", "risk_msp"), ("MSP+TS", "risk_msp_ts"), ("Entropy", "risk_entropy"),
    ("Margin", "risk_margin"), ("Energy", "risk_energy"), ("MCD-Var", "risk_mcd_var"),
    ("MCD-MI", "risk_mcd_mi"), ("GraN-Pred", "risk_gran_pred"), ("GraN-Gold", "risk_gran_gold"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(os.path.join(a.run, "test_scores.csv"))
    v = torch.load(os.path.join(a.run, "val_logits.pt"))
    t = torch.load(os.path.join(a.run, "test_logits.pt"))
    ts, info = fit_temperature(v["logits"], v["y"])          # T fitted on held-out validation split
    p_ts = F.softmax(ts(t["logits"]), -1).detach()
    df["msp_ts"] = p_ts.max(-1).values.numpy()
    df["risk_msp_ts"] = 1 - df["msp_ts"]
    err = (1 - df["correct"].values).astype(bool)
    inds = [(n, c) for n, c in INDICATORS if c in df.columns]

    # ---------------- RQ1 table with uncertainty ----------------
    rows = []
    for name, col in inds:
        r = df[col].values.astype(float)
        a_, lo, hi = delong_ci(err, r)
        flo, fhi, _ = bootstrap_ci(frr_at_95, err, r, B=a.B)
        rows.append(dict(indicator=name, AUROC=a_, AUROC_lo=lo, AUROC_hi=hi,
                         FRR95=frr_at_95(err, r), FRR95_lo=flo, FRR95_hi=fhi, AURC=aurc(err, r)))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "rq1_indicators.csv"), index=False)

    # ---------------- paired DeLong tests for the paper's ranking claims ----------------
    have = dict(inds)
    pairs = [("MSP+TS", "MSP"), ("Entropy", "MSP"), ("Margin", "MSP"), ("MCD-MI", "MSP"),
             ("MCD-Var", "MSP"), ("GraN-Pred", "MSP"), ("GraN-Pred", "Entropy"),
             ("GraN-Pred", "MCD-MI"), ("GraN-Gold", "GraN-Pred"), ("Energy", "MSP")]
    tests = []
    for x, y in pairs:
        if x in have and y in have:
            ax, ay, d, se, z, p = delong(err, df[have[x]].values, df[have[y]].values)
            tests.append(dict(a=x, b=y, AUROC_a=ax, AUROC_b=ay, diff=d, se=se, z=z, p=p))
    pd.DataFrame(tests).to_csv(os.path.join(a.out, "rq1_delong_tests.csv"), index=False)

    # ---------------- RQ2 breakdown (Supplementary Table S16 layout; former Table 13) ----------------
    bins = [(0, .5), (.5, .7), (.7, .9), (.9, 1.0001)]
    br = []
    for name, col in inds:
        row = {"indicator": name}
        for cls in ["SUPPORTS", "REFUTES", "NEI"]:
            m = (df["true_name"] == cls).values
            row[f"AUROC_{cls}"] = auroc(err[m], df[col].values[m])
        for lo, hi in bins:
            m = ((df["msp"] >= lo) & (df["msp"] < hi)).values
            row[f"AUROC_msp[{lo},{min(hi, 1)})"] = auroc(err[m], df[col].values[m])
        br.append(row)
    pd.DataFrame(br).to_csv(os.path.join(a.out, "rq2_breakdown.csv"), index=False)

    # ---------------- Table 13 rates: both readings ----------------
    msp, mts = df["msp"].values, df["msp_ts"].values

    def cond(mask_given, mask_event):
        return float(mask_event[mask_given].mean()) if mask_given.any() else float("nan")

    rates = {"n_test": int(len(df)), "n_errors": int(err.sum()), "error_rate": float(err.mean()), "T": info["T"]}
    for tag, s in [("raw", msp), ("ts", mts)]:
        for th in (0.7, 0.9):
            rates[f"{tag}_P(MSP>={th}|wrong)"] = cond(err, s >= th)        # share of errors that are confident
            rates[f"{tag}_P(wrong|MSP>={th})"] = cond(s >= th, err)        # error rate among confident preds
            rates[f"{tag}_count_wrong_MSP>={th}"] = int((err & (s >= th)).sum())
        rates[f"{tag}_P(0.7<=MSP<0.9|wrong)"] = cond(err, (s >= .7) & (s < .9))
        rates[f"{tag}_P(wrong|0.7<=MSP<0.9)"] = cond((s >= .7) & (s < .9), err)
    for cls in ["SUPPORTS", "REFUTES", "NEI"]:
        m = (df["true_name"] == cls).values
        rates[f"error_rate_true_{cls}"] = float(err[m].mean())
        rates[f"share_of_errors_true_{cls}"] = float((err & m).sum() / err.sum())
    rates["kendall_tau(MSP,MSP_TS)"] = float(sps.kendalltau(msp, mts).statistic)
    with open(os.path.join(a.out, "table13_rates.json"), "w") as f:
        json.dump(rates, f, indent=1)

    # ---------------- mechanism checks ----------------
    mech = {}
    lse = df["logsumexp"].values
    mech["AUROC(energy=-logsumexp, high=risk)"] = auroc(err, -lse)
    mech["AUROC(logsumexp, high=risk) [= 1 - above]"] = auroc(err, lse)
    mech["AUROC(-max_logit)"] = auroc(err, -df["max_logit"].values)
    mech["spearman(logsumexp, MSP)"] = float(sps.spearmanr(lse, msp).statistic)
    mech["spearman(logsumexp, MSP) | wrong"] = float(sps.spearmanr(lse[err], msp[err]).statistic)
    mech["mean_logsumexp_correct"] = float(lse[~err].mean())
    mech["mean_logsumexp_wrong"] = float(lse[err].mean())
    if "risk_gran_gold" in df:
        mech["AUROC(GraN-Gold)"] = auroc(err, df["risk_gran_gold"].values)
        mech["AUROC(||p - e_gold|| logit-space only)"] = auroc(err, df["gran_gold_logit_only"].values)
        mech["AUROC(1 - p_gold)"] = auroc(err, 1 - df["p_gold"].values)
        mech["spearman(GraN-Gold, 1-p_gold)"] = float(sps.spearmanr(df["risk_gran_gold"], 1 - df["p_gold"]).statistic)
    mech["AUROC(GraN-Pred)"] = auroc(err, df["risk_gran_pred"].values)
    mech["AUROC(||p - e_pred|| logit-space only)"] = auroc(err, df["gran_pred_logit_only"].values)
    mech["spearman(GraN-Pred, MSP-risk)"] = float(sps.spearmanr(df["risk_gran_pred"], df["risk_msp"]).statistic)
    jac = df["risk_gran_pred"].values / np.maximum(df["gran_pred_logit_only"].values, 1e-12)
    mech["AUROC(GraN-Pred / logit-space norm)  [Jacobian factor alone]"] = auroc(err, jac)
    with open(os.path.join(a.out, "mechanism_checks.json"), "w") as f:
        json.dump(mech, f, indent=1)

    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(tests).round(4).to_string(index=False))
    print(json.dumps(rates, indent=1))
    print(json.dumps(mech, indent=1))


if __name__ == "__main__":
    main()
