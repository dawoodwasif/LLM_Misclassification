"""Evaluation statistics used in the revision.

AUROC / FRR@95 conventions match eval_aggregates.py: positive class = misclassified,
scores oriented so that higher = riskier; FRR@95 = fraction of *correct* predictions
rejected at the threshold that catches 95% of errors (reported as FPR@95TPR in the repo).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def auroc(err: np.ndarray, risk: np.ndarray) -> float:
    err = np.asarray(err).astype(bool)
    r = sps.rankdata(risk)
    n1, n0 = err.sum(), (~err).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[err].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def frr_at_95(err: np.ndarray, risk: np.ndarray, target: float = 0.95) -> float:
    err = np.asarray(err).astype(bool)
    o = np.argsort(-risk, kind="stable")
    tp = np.cumsum(err[o]) / max(err.sum(), 1)
    fp = np.cumsum(~err[o]) / max((~err).sum(), 1)
    ok = tp >= target
    return float(fp[ok].min()) if ok.any() else float("nan")


# ---------------- DeLong (fast, Sun & Xu 2014) ----------------
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(err: np.ndarray, risk_a: np.ndarray, risk_b: np.ndarray):
    """Paired DeLong test for AUROC(a) vs AUROC(b) on the same instances.
    Returns (auc_a, auc_b, diff, se_diff, z, two-sided p)."""
    err = np.asarray(err).astype(bool)
    preds = np.vstack([risk_a, risk_b])
    pos, neg = preds[:, err], preds[:, ~err]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(p) for p in pos])
    ty = np.array([_midrank(q) for q in neg])
    tz = np.array([_midrank(np.concatenate([p, q])) for p, q in zip(pos, neg)])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    d = aucs[0] - aucs[1]
    se = np.sqrt(max(S[0, 0] + S[1, 1] - 2 * S[0, 1], 1e-18))
    z = d / se
    return float(aucs[0]), float(aucs[1]), float(d), float(se), float(z), float(2 * sps.norm.sf(abs(z)))


def delong_ci(err, risk, alpha=0.05):
    a, _, _, _, _, _ = delong(err, risk, risk)
    err = np.asarray(err).astype(bool)
    pos, neg = risk[err], risk[~err]
    m, n = len(pos), len(neg)
    tx, ty = _midrank(pos), _midrank(neg)
    tz = _midrank(np.concatenate([pos, neg]))
    v01 = (tz[:m] - tx) / n
    v10 = 1 - (tz[m:] - ty) / m
    se = np.sqrt(np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n)
    q = sps.norm.ppf(1 - alpha / 2)
    return a, a - q * se, a + q * se


# ---------------- bootstrap ----------------
def bootstrap_ci(fn, *arrays, B: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of fn(*arrays) resampling instances (rows)."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        v = fn(*[x[i] for x in arrays])
        if np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)), float(vals.std(ddof=1))


def seed_summary(values):
    """mean, std (ddof=1), and t-based 95% CI half-width over training/poisoning seeds."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    k = len(v)
    if k == 0:
        return float("nan"), float("nan"), float("nan")
    sd = v.std(ddof=1) if k > 1 else 0.0
    hw = sps.t.ppf(0.975, k - 1) * sd / np.sqrt(k) if k > 1 else float("nan")
    return float(v.mean()), float(sd), float(hw)


# ---------------- selective prediction ----------------
def abstain(risk: np.ndarray, coverage: float):
    """Boolean mask of ACCEPTED instances: keep the `coverage` fraction with the LOWEST risk."""
    n = len(risk)
    keep = int(round(coverage * n))
    o = np.argsort(risk, kind="stable")
    m = np.zeros(n, bool)
    m[o[:keep]] = True
    return m


def risk_coverage(err: np.ndarray, risk: np.ndarray, grid=None):
    grid = np.linspace(0.05, 1.0, 96) if grid is None else grid
    return grid, np.array([err[abstain(risk, c)].mean() for c in grid])


def aurc(err, risk):
    c, r = risk_coverage(np.asarray(err).astype(float), risk, np.linspace(0.01, 1, 100))
    return float(np.trapezoid(r, c))
