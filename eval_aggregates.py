# eval_aggregates.py
"""
Reads fever_eval_scores.csv produced by run_fever_bert.py and computes aggregated
metrics for error-flagging signals (uncertainty / confidence indicators).

Windows PowerShell:
  (fever) PS> python eval_aggregates.py --csv runs\fever_bert\fever_eval_scores.csv
Optional:
  (fever) PS> python eval_aggregates.py --csv runs\fever_bert\fever_eval_scores.csv --out_dir runs\fever_bert
  (fever) PS> python eval_aggregates.py --csv runs\fever_bert\fever_eval_scores.csv --do_ensemble

It prints:
- Dataset summary + accuracy
- For each indicator: AUROC, AUPRC (for error=1), FPR@95TPR, Best-F1 threshold
- Precision@K / Recall@K for top-risk K% (K in {1,2,5,10})
- Selective prediction: accuracy at several coverages (keep lowest-risk fraction)
- (Optional) a logistic-regression ensemble over all indicators (simple 70/30 split)

No sklearn needed. No internet needed.
"""

import argparse
import math
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def safe_auc_rank(y_true: np.ndarray, scores: np.ndarray) -> float:
    """
    AUROC via rank statistic (Mann–Whitney U). y_true in {0,1}, higher score => positive.
    """
    y_true = y_true.astype(np.int32)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")

    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)

    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            avg_rank = (i + 1 + j) / 2.0
            ranks[order[i:j]] = avg_rank
        i = j

    sum_ranks_pos = ranks[y_true == 1].sum()
    n_pos = len(pos)
    n_neg = len(neg)
    U = sum_ranks_pos - n_pos * (n_pos + 1) / 2.0
    auc = U / (n_pos * n_neg)
    return float(auc)


def pr_curve(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precision/Recall curve by sorting scores descending.
    """
    order = np.argsort(-scores)
    y = y_true[order].astype(np.int32)

    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    total_pos = int((y_true == 1).sum())

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(total_pos, 1)
    thresholds = scores[order]
    return precision, recall, thresholds


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """
    AUPRC (Average Precision) computed as sum over recall increments.
    """
    precision, recall, _ = pr_curve(y_true, scores)
    r_prev = 0.0
    ap = 0.0
    for p, r in zip(precision, recall):
        if r > r_prev:
            ap += p * (r - r_prev)
            r_prev = r
    return float(ap)


def roc_curve(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ROC curve by sorting scores descending.
    """
    order = np.argsort(-scores)
    y = y_true[order].astype(np.int32)

    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())

    tpr = tp / max(n_pos, 1)
    fpr = fp / max(n_neg, 1)
    thresholds = scores[order]
    return fpr, tpr, thresholds


def fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    mask = tpr >= target_tpr
    if not np.any(mask):
        return float("nan")
    return float(np.min(fpr[mask]))


def best_f1(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """
    Best F1 over thresholds. Positive predicted when score >= threshold.
    """
    precision, recall, thr = pr_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = int(np.nanargmax(f1)) if len(f1) else 0
    return float(f1[i]), float(thr[i])


def ece_binary(y_true: np.ndarray, conf: np.ndarray, n_bins: int = 15) -> float:
    """
    Expected Calibration Error for correctness vs confidence in [0,1].
    y_true: 1=correct, 0=wrong.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(conf)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == 0:
            m = (conf >= lo) & (conf <= hi)
        else:
            m = (conf > lo) & (conf <= hi)
        if not np.any(m):
            continue
        acc = float(y_true[m].mean())
        avg_conf = float(conf[m].mean())
        ece += (m.sum() / N) * abs(acc - avg_conf)
    return float(ece)


def precision_recall_at_k(y_error: np.ndarray, scores: np.ndarray, k_frac: float) -> Tuple[float, float, int]:
    """
    Flag top k% highest-risk. Returns precision, recall, k_count.
    """
    N = len(scores)
    k = max(1, int(round(k_frac * N)))
    order = np.argsort(-scores)[:k]
    flagged = np.zeros(N, dtype=bool)
    flagged[order] = True
    tp = int((y_error[flagged] == 1).sum())
    fp = int((y_error[flagged] == 0).sum())
    total_pos = int((y_error == 1).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(total_pos, 1)
    return float(prec), float(rec), int(k)


def selective_accuracy(y_correct: np.ndarray, scores_risk: np.ndarray, coverage: float) -> Tuple[float, int]:
    """
    Keep lowest-risk fraction (coverage). Returns accuracy on kept set.
    """
    N = len(scores_risk)
    keep_n = max(1, int(round(coverage * N)))
    keep_idx = np.argsort(scores_risk)[:keep_n]
    acc = float(y_correct[keep_idx].mean())
    return acc, int(keep_n)


def train_logreg(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 2500, l2: float = 1e-3):
    """
    Tiny logistic regression via gradient descent (no sklearn). y in {0,1}.
    """
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        z = X @ w + b
        p = sigmoid(z)
        gw = (X.T @ (p - y)) / n + l2 * w
        gb = float((p - y).mean())
        w -= lr * gw
        b -= lr * gb
    return w, float(b)


@dataclass
class Indicator:
    name: str
    col: str
    higher_is_risk: bool  # True if larger => more likely error


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--do_ensemble", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "correct" not in df.columns:
        raise ValueError("CSV must contain a 'correct' column (1=correct, 0=wrong).")

    y_correct = df["correct"].to_numpy().astype(np.int32)
    y_error = (1 - y_correct).astype(np.int32)

    # confidence proxy for calibration
    ece = float("nan")
    if "msp" in df.columns:
        conf = df["msp"].to_numpy().astype(np.float64)
        ece = ece_binary(y_correct, conf, n_bins=args.bins)

    indicators: List[Indicator] = [
        Indicator("Predictive entropy", "entropy", True),
        Indicator("Negative max softmax probability (1 - MSP)", "msp", False),
        Indicator("Negative probability margin (-(p1-p2))", "margin", False),
        Indicator("Energy score (-logsumexp)", "energy", True),
        Indicator("MC Dropout: mutual information", "mc_mutual_info", True),
        Indicator("MC Dropout: max-prob variance", "mc_var_maxprob", True),
        Indicator("Gradient norm (input-embedding)", "grad_norm", True),
        Indicator("Temperature-scaled negative MSP (1 - MSP_T)", "msp_temp", False),
    ]
    indicators = [ind for ind in indicators if ind.col in df.columns]

    N = len(df)
    acc = float(y_correct.mean())
    n_err = int(y_error.sum())
    n_ok = int(y_correct.sum())

    print("\n=== FEVER eval aggregate report ===")
    print(f"CSV: {args.csv}")
    print(f"N={N} | correct={n_ok} | errors={n_err} | accuracy={acc:.4f} | error_rate={(1-acc):.4f}")
    if not math.isnan(ece):
        print(f"ECE (confidence=msp, bins={args.bins}): {ece:.4f}")

    rows = []
    ks = [0.01, 0.02, 0.05, 0.10]
    covs = [0.50, 0.70, 0.80, 0.90, 0.95]

    for ind in indicators:
        raw = df[ind.col].to_numpy().astype(np.float64)
        m = np.isfinite(raw)
        if m.sum() < 50:
            continue

        raw = raw[m]
        yerr = y_error[m]
        ycor = y_correct[m]

        risk = raw if ind.higher_is_risk else -raw

        auroc = safe_auc_rank(yerr, risk)
        auprc = average_precision(yerr, risk)
        fpr95 = fpr_at_tpr(yerr, risk, 0.95)
        bf1, thr = best_f1(yerr, risk)

        pk, rk = {}, {}
        for k in ks:
            p, r, _ = precision_recall_at_k(yerr, risk, k)
            pk[f"P@{int(k*100)}%"] = p
            rk[f"R@{int(k*100)}%"] = r

        sel = {}
        for c in covs:
            a, _ = selective_accuracy(ycor, risk, coverage=c)
            sel[f"Acc@cov{int(c*100)}%"] = a

        rows.append({
            "indicator": ind.name,
            "col": ind.col,
            "n_used": int(m.sum()),
            "AUROC(error)": auroc,
            "AUPRC(error)": auprc,
            "FPR@95TPR": fpr95,
            "BestF1(error)": bf1,
            "BestF1_thr": thr,
            **pk,
            **rk,
            **sel,
        })

    if not rows:
        print("\nNo indicators could be evaluated (missing columns or too many NaNs).")
        return

    res = pd.DataFrame(rows).sort_values(by="AUROC(error)", ascending=False)

    show_cols = ["indicator", "AUROC(error)", "AUPRC(error)", "FPR@95TPR", "BestF1(error)",
                 "P@1%", "P@2%", "P@5%", "P@10%", "Acc@cov90%"]
    show_cols = [c for c in show_cols if c in res.columns]

    print("\n--- Indicator leaderboard (higher better for AUROC/AUPRC, lower better for FPR@95) ---")
    with pd.option_context("display.max_colwidth", 80, "display.width", 140):
        print(res[show_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if args.do_ensemble:
        feat_cols = []
        tmp = df.copy()
        for ind in indicators:
            v = tmp[ind.col].to_numpy().astype(np.float64)
            if not ind.higher_is_risk:
                v = -v
            tmp[ind.col] = v
            feat_cols.append(ind.col)

        tmp = tmp[feat_cols + ["correct"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(tmp) > 200:
            X = tmp[feat_cols].to_numpy().astype(np.float64)
            y = (1 - tmp["correct"].to_numpy().astype(np.int32))  # error=1

            mu = X.mean(axis=0, keepdims=True)
            sd = X.std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd)
            Xs = (X - mu) / sd

            rng = np.random.default_rng(7)
            idx = np.arange(len(Xs))
            rng.shuffle(idx)
            cut = int(0.7 * len(idx))
            tr, te = idx[:cut], idx[cut:]

            w, b = train_logreg(Xs[tr], y[tr])
            risk = (Xs[te] @ w + b)

            auroc = safe_auc_rank(y[te], risk)
            auprc = average_precision(y[te], risk)
            fpr95 = fpr_at_tpr(y[te], risk, 0.95)
            bf1, _ = best_f1(y[te], risk)

            print("\n--- Simple ensemble (logreg over indicators; 70/30 split inside eval set) ---")
            print(f"AUROC(error)={auroc:.4f} | AUPRC(error)={auprc:.4f} | FPR@95TPR={fpr95:.4f} | BestF1(error)={bf1:.4f}")
        else:
            print("\nEnsemble skipped: not enough complete rows after dropping NaNs.")

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        out_path = os.path.join(args.out_dir, "indicator_aggregates.csv")
        res.to_csv(out_path, index=False)
        print(f"\nSaved summary: {out_path}")


if __name__ == "__main__":
    main()
