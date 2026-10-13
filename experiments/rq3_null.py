"""Null models for the RQ3 uncertainty-vs-explanation analysis on FEVER.

1. Top-k overlap null. If two rankings over a pool of m items are unrelated, the number of shared
   items between their top-k lists is Hypergeometric(m, k, k), so the expected overlap fraction is
   k/m. For the token-level analysis (top-5 Integrated-Gradients tokens vs. top-5 input-gradient
   tokens of one claim), m is the input length in tokens. The script compares an observed
   histogram of overlaps with this null (chi-square goodness of fit and a Monte-Carlo test on the
   mean). With per-instance scores (--scores), the null is instead estimated by shuffling the
   explanation scores within each group (a random-attribution baseline), which also handles ties.

2. Spearman null. Under independence, Spearman's rho is approximately N(0, 1/(n-1)); the script
   reports the 95% band, a Bonferroni band over 40 pairs, and the p-value of a given |rho|.
   With per-instance scores it also reports permutation p-values with a max-|rho| family-wise null.

Reproduce the reported FEVER numbers (overlap histogram over 50 claims, median input 59 tokens,
6,000 claims for the correlations):
  python experiments/rq3_null.py --hist 6 23 18 3 0 --k 5 --m 28 59 --n_spearman 6000 1583 --rho_max 0.022

Per-instance input (CSV with columns slice, err, uq_*, xai_*; 'slice' defines the groups):
  python experiments/rq3_null.py --scores rq3_scores.csv --k 5 --perm 2000
"""
import argparse
import json
import os
from math import comb

import numpy as np
from scipy import stats as sps


def hyper_pmf(m, k):
    return np.array([comb(k, j) * comb(m - k, k - j) / comb(m, k) for j in range(k + 1)])


def overlap_null_from_hist(hist, k, m, n_sim=200000, seed=0):
    """hist: counts of slices with overlap 0,1/k,...,(k-1)/k and the last bin = '>= (k-1)/k' merged as given."""
    hist = np.asarray(hist, float)
    S = hist.sum()
    pmf = hyper_pmf(m, k)
    # merge the tail to match the paper's histogram bins (0, .2, .4, .6, >=.8 for k=5)
    nb = len(hist)
    exp = np.concatenate([pmf[:nb - 1], [pmf[nb - 1:].sum()]]) * S
    obs_mean = (hist[:nb - 1] * np.arange(nb - 1) / k).sum() / S + hist[-1] * ((nb - 1) / k) / S
    # Monte Carlo null distribution of the mean overlap over S slices
    rng = np.random.default_rng(seed)
    sims = rng.hypergeometric(k, m - k, k, size=(n_sim, int(S))).mean(1) / k
    p_low = float((sims <= obs_mean).mean())
    # chi-square on bins with expected >= 1 (pool the sparse tail)
    keep = exp >= 1
    o = np.append(hist[keep], hist[~keep].sum()) if (~keep).any() else hist
    e = np.append(exp[keep], exp[~keep].sum()) if (~keep).any() else exp
    if e[-1] < 1e-9:
        o, e = o[:-1], e[:-1]
    chi = sps.chisquare(o, e * o.sum() / e.sum())
    return dict(k=k, m=m, null_mean_overlap=k / m, observed_mean_overlap=float(obs_mean),
                null_expected_counts=exp.round(2).tolist(), observed_counts=hist.tolist(),
                p_mean_overlap_lower_than_chance=p_low,
                p_mean_overlap_higher_than_chance=float((sims >= obs_mean).mean()),
                chi2=float(chi.statistic), chi2_df=len(o) - 1, chi2_p=float(chi.pvalue))


def implied_m(obs_mean, k):
    return k / obs_mean


def spearman_band(n, alpha=0.05):
    return float(sps.norm.ppf(1 - alpha / 2) / np.sqrt(n - 1))


def from_scores(path, k, only_errors, perm, seed=0):
    import pandas as pd
    df = pd.read_csv(path)
    if only_errors:
        df = df[df["err"] == 1]
    uq = [c for c in df.columns if c.startswith("uq_")]
    xa = [c for c in df.columns if c.startswith("xai_")]
    rng = np.random.default_rng(seed)
    out = {"n": int(len(df)), "pairs": []}
    # ---- Spearman with permutation p-values and a max-|rho| family-wise null ----
    R = {(u, x): sps.spearmanr(df[u], df[x]).statistic for u in uq for x in xa}
    ranks = {c: sps.rankdata(df[c]) for c in uq + xa}
    maxnull = []
    for _ in range(perm):
        pi = rng.permutation(len(df))
        maxnull.append(max(abs(np.corrcoef(ranks[u], ranks[x][pi])[0, 1]) for u in uq for x in xa))
    maxnull = np.array(maxnull)
    for (u, x), r in R.items():
        out["pairs"].append(dict(uq=u, xai=x, rho=float(r),
                                 p_familywise=float((maxnull >= abs(r)).mean())))
    out["max_abs_rho_null_95"] = float(np.quantile(maxnull, 0.95))
    # ---- top-k overlap per slice: observed vs random-attribution (within-slice shuffle) ----
    if "slice" in df:
        res = {}
        for u in uq:
            for x in xa:
                obs, null = [], []
                for _, g in df.groupby("slice"):
                    if len(g) < k:
                        continue
                    tu = set(g[u].nlargest(k).index)
                    obs.append(len(tu & set(g[x].nlargest(k).index)) / k)
                    for _ in range(max(1, perm // 50)):
                        sh = g[x].sample(frac=1, random_state=int(rng.integers(1e9))).values
                        tx = set(g.index[np.argsort(-sh)[:k]])
                        null.append(len(tu & tx) / k)
                res[f"{u}|{x}"] = dict(obs_mean=float(np.mean(obs)), null_mean=float(np.mean(null)),
                                       p_higher=float(sps.mannwhitneyu(obs, null, alternative="greater").pvalue),
                                       p_lower=float(sps.mannwhitneyu(obs, null, alternative="less").pvalue))
        out["topk_overlap"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", type=float, nargs="*", help="observed counts at overlap 0, 1/k, ..., with the last bin = (k-1)/k or more")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--m", type=int, nargs="*", default=[], help="pool size(s) for the hypergeometric null (e.g., input length in tokens)")
    ap.add_argument("--n_spearman", type=int, nargs="*", default=[])
    ap.add_argument("--rho_max", type=float, default=None)
    ap.add_argument("--scores", default=None)
    ap.add_argument("--only_errors", action="store_true")
    ap.add_argument("--perm", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    if a.hist:
        res["implied_m_if_chance"] = implied_m(
            ((np.array(a.hist[:-1]) * np.arange(len(a.hist) - 1) / a.k).sum() + a.hist[-1] * (len(a.hist) - 1) / a.k) / sum(a.hist), a.k)
        res["overlap_null"] = [overlap_null_from_hist(a.hist, a.k, m) for m in a.m]
    for n in a.n_spearman:
        b = spearman_band(n)
        res[f"spearman_null_95_band_n={n}"] = b
        # Bonferroni over 8 x 5 = 40 pairs
        res[f"spearman_null_bonferroni40_band_n={n}"] = float(sps.norm.ppf(1 - 0.025 / 40) / np.sqrt(n - 1))
        if a.rho_max is not None:
            res[f"max_observed_|rho|_within_band_n={n}"] = bool(a.rho_max <= b)
            res[f"p_two_sided_for_|rho|={a.rho_max}_n={n}"] = float(2 * sps.norm.sf(a.rho_max * np.sqrt(n - 1)))
    if a.scores:
        res["from_scores"] = from_scores(a.scores, a.k, a.only_errors, a.perm)
    print(json.dumps(res, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
