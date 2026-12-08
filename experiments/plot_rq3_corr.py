"""Supplementary Fig. S9 (former Fig. 11): Spearman correlation between uncertainty indicators and explanation indicators on FEVER.

Reads a correlation matrix CSV (rows = uncertainty indicators, columns = X1..X5), renames rows to
the paper's short names, drops constant (all-NaN) rows, and groups rows by signal source.

  python experiments/plot_rq3_corr.py --csv results/reported/correlation_matrix.csv \
      --out figs/fever_rq3_uq_xai_corr_v2.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# pipeline column name -> (paper short name, group)
ROWS = {
    "msp": ("MSP", "Output space"), "msp_temp": ("MSP+TS", "Output space"),
    "entropy": ("Entropy", "Output space"), "margin": ("Margin", "Output space"),
    "energy": ("Energy", "Output space"),
    "mc_var_maxprob": ("MCD-Var", "Cross-model"), "mc_mutual_info": ("MCD-MI", "Cross-model"),
    "grad_norm": ("GraN-Gold", "Gradient"),  # the scoring pipeline's grad_norm uses the gold label
    "grad_pred": ("GraN-Pred", "Gradient"),
}
COLS = {
    "X1": "X1\nAttribution\nconcentration", "X2": "X2\nEvidence\nreliance", "X3": "X3\nFaithfulness\ndrop",
    "X4": "X4\nClaim-evidence\nbalance", "X5": "X5\nRationale\nstability",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="correlation matrix (index column = indicator names)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    raw = pd.read_csv(a.csv, index_col=0).dropna(how="all")          # drop constant indicators
    raw = raw[[c for c in COLS if c in raw.columns]]
    order = [k for k in ROWS if k in raw.index]
    df = raw.loc[order]
    df.index = [ROWS[k][0] for k in order]
    df.columns = [COLS[c] for c in df.columns]
    groups = [ROWS[k][1] for k in order]

    M = df.values
    lim = max(0.025, float(np.nanmax(np.abs(M))))
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.6, 0.5 * len(df) + 0.6))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(M[i, j]) > 0.6 * lim else "#1f1f1f")
    ax.set_xticks(range(M.shape[1]), df.columns, fontsize=8.5)
    ax.set_yticks(range(M.shape[0]), df.index)
    ax.xaxis.tick_top()
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, M.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, M.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    for i in range(1, len(groups)):
        if groups[i] != groups[i - 1]:
            ax.axhline(i - 0.5, color="#444", lw=1.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Spearman ρ (uncertainty indicator vs. explanation signal)", fontsize=8)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(a.out, dpi=300, bbox_inches="tight")
    print("saved", a.out)


if __name__ == "__main__":
    main()
