"""Aggregate per-seed results into mean, standard deviation and a t-based 95% CI.

Each input directory is the output of ``analyze_run.py`` (contains ``rq1_indicators.csv``) or of
``rq4_compare.py`` (contains ``rq4_all.csv``); both kinds may be passed together.

Example:
  python experiments/aggregate_seeds.py \
      --analyze results_paper/ce_s1 results_paper/ce_s2 results_paper/ce_s3 \
      --rq4 results_paper/rq4_s1 results_paper/rq4_s2 results_paper/rq4_s3 \
      --out results_paper/seed_summary
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import seed_summary  # noqa: E402


def summarize(frames, keys, metrics):
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for k, g in df.groupby(keys, sort=False):
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row["n_seeds"] = len(g)
        for m in metrics:
            if m in g:
                mean, sd, hw = seed_summary(g[m].dropna().values)
                row[f"{m}_mean"], row[f"{m}_std"], row[f"{m}_ci95"] = mean, sd, hw
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyze", nargs="*", default=[], help="analyze_run.py output directories, one per seed")
    ap.add_argument("--rq4", nargs="*", default=[], help="rq4_compare.py output directories, one per seed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.analyze:
        frames = [pd.read_csv(os.path.join(d, "rq1_indicators.csv")) for d in a.analyze]
        s = summarize(frames, ["indicator"], ["AUROC", "FRR95", "AURC"])
        s.to_csv(os.path.join(a.out, "rq1_indicators_seeds.csv"), index=False)
        print(s.round(4).to_string(index=False))
    if a.rq4:
        frames = []
        for d in a.rq4:
            f = pd.read_csv(os.path.join(d, "rq4_all.csv"))
            # system names embed the selected lambda; keep them as-is so only matching systems are pooled
            frames.append(f)
        s = summarize(frames, ["system", "policy"], ["accepted_err", "dErr", "HC_wrong", "ECE", "REFUTES_err", "NEI_err", "SUPPORTS_err"])
        s.to_csv(os.path.join(a.out, "rq4_seeds.csv"), index=False)
        print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
