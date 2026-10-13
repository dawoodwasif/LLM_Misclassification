"""Emit the LaTeX tables used in the revision directly from result files (no hand-copied numbers).

  python experiments/make_tables.py --ce_res results/ce --rq4 results/rq4 --cost results/cost --out results/tables.tex
"""
import argparse
import json
import os

import pandas as pd


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def pval(p):
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ce_res", required=True)
    ap.add_argument("--rq4", required=True)
    ap.add_argument("--cost", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = []
    meta_ce = json.load(open(os.path.join(a.rq4, "rq4_selection.json")))

    # ---------- RQ1 indicators with CIs + DeLong tests ----------
    ind = pd.read_csv(os.path.join(a.ce_res, "rq1_indicators.csv"))
    rates = json.load(open(os.path.join(a.ce_res, "table13_rates.json")))
    out.append("% ---- tab:fever_delong ----")
    out.append(r"\begin{tabular}{lccc}\toprule")
    out.append(r"Indicator & AUROC [95\% CI] & FRR@95 [95\% CI] & AURC \\ \midrule")
    for _, r in ind.iterrows():
        out.append(f"{r.indicator} & {f3(r.AUROC)} [{f3(r.AUROC_lo)}, {f3(r.AUROC_hi)}] & "
                   f"{f3(r.FRR95)} [{f3(r.FRR95_lo)}, {f3(r.FRR95_hi)}] & {f3(r.AURC)} \\\\")
    out.append(r"\bottomrule\end{tabular}")
    dl = pd.read_csv(os.path.join(a.ce_res, "rq1_delong_tests.csv"))
    out.append(r"\begin{tabular}{lccc}\toprule")
    out.append(r"Comparison & $\Delta$AUROC & SE & $p$ (DeLong) \\ \midrule")
    for _, r in dl.iterrows():
        out.append(f"{r.a} vs.\\ {r.b} & {r['diff']:+.3f} & {r.se:.3f} & {pval(r.p)} \\\\")
    out.append(r"\bottomrule\end{tabular}")
    out.append(f"% n_test={rates['n_test']} n_errors={rates['n_errors']} error_rate={rates['error_rate']:.3f} T={rates['T']:.3f}")

    # ---------- mechanism checks ----------
    mech = json.load(open(os.path.join(a.ce_res, "mechanism_checks.json")))
    out.append("% ---- tab:fever_mechanism ----")
    out.append(r"\begin{tabular}{lc}\toprule Quantity & Value \\ \midrule")
    for k, v in mech.items():
        out.append(f"{k.replace('_', ' ').replace('|', '$|$')} & {v:.3f} \\\\")
    out.append(r"\bottomrule\end{tabular}")
    out.append("% table13 rates: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rates.items()}))

    # ---------- RQ4 ----------
    r4 = pd.read_csv(os.path.join(a.rq4, "rq4_all.csv"))
    sel = meta_ce["selected"]
    keep_sys = ["CE", "CE+TS", "CE+VS", "CE+Dir"] + ([f"WCE(lambda={sel['lam']})", f"CE+bias(match lambda={sel['lam']})"] if sel else [])
    out.append("% ---- tab:rq4_training (no abstention) ----")
    out.append(r"\begin{tabular}{lcccccc}\toprule")
    out.append(r"System & Error & \textsc{SUP} err & \textsc{NEI} err & \textsc{REF} err & ECE & HC-wrong \\ \midrule")
    for sname in keep_sys:
        r = r4[(r4.system == sname) & (r4.policy == "none")].iloc[0]
        out.append(f"{sname} & {r.accepted_err:.3f} [{r.accepted_err_lo:.3f}, {r.accepted_err_hi:.3f}] & "
                   f"{r.SUPPORTS_err:.3f} & {r.NEI_err:.3f} & {r.REFUTES_err:.3f} & {r.ECE:.3f} & {int(r.HC_wrong)} \\\\")
    out.append(r"\bottomrule\end{tabular}")
    out.append("% ---- tab:rq4_policies (90% coverage) ----")
    out.append(r"\begin{tabular}{llccccc}\toprule")
    out.append(r"System & Policy & Cov. & Acc.\ err. & $\Delta$Err [95\% CI] & HC-wrong & \textsc{REF} err.\ (acc.) \\ \midrule")
    for sname in keep_sys:
        sub = r4[(r4.system == sname) & (r4.policy != "none")]
        for _, r in sub.iterrows():
            out.append(f"{sname} & {r.policy} & {r.coverage:.3f} & {r.accepted_err:.3f} & {r.dErr:+.3f} "
                       f"[{r.dErr_lo:+.3f}, {r.dErr_hi:+.3f}] & {int(r.HC_wrong)} & {r.REFUTES_err_accepted:.3f} \\\\")
    out.append(r"\bottomrule\end{tabular}")
    out.append("% lambda selection: " + json.dumps(meta_ce["candidates"]))

    # ---------- cost ----------
    if a.cost:
        c = json.load(open(os.path.join(a.cost, "cost.json")))
        out.append("% ---- tab:fever_cost ----")
        out.append(r"\begin{tabular}{lcccc}\toprule")
        out.append(r"Indicator(s) & Batch & ms / instance & $\times$ forward & Peak extra mem.\ (MB) \\ \midrule")
        for r in c:
            out.append(f"{r['method']} & {r['batch_size']} & {r['ms_per_instance']:.1f} & "
                       f"{r['latency_x_forward']:.1f} & {r['peak_extra_mem_MB']:.0f} \\\\")
        out.append(r"\bottomrule\end{tabular}")
        out.append(f"% device={c[0]['device']} threads={c[0]['threads']}")
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
