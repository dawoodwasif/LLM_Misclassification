"""Fig. 10(c): risk--coverage curves (accepted error vs coverage) from rq4_risk_coverage.json."""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--rc", required=True)
ap.add_argument("--wce", default="WCE(lambda=1.25)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
d = json.load(open(a.rc))
c = np.array(d["coverage_grid"])
series = [("CE|MSP", "MSP", "#2a6fbb", "-"), ("CE|Entropy", "Entropy", "#e08a00", "--"),
          ("CE|GraN-Pred", "GraN-Pred", "#1b9e77", "-"), ("CE|MCD-MI", "MCD-MI", "#7b4fb3", ":"),
          ("CE+VS|MSP", "VS + MSP", "#c43c5a", "-."), (f"{a.wce}|GraN-Pred", "WCE + GraN-Pred", "#555555", (0, (5, 1, 1, 1)))]
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(3.4, 3.0))
base = d["CE|MSP"][-1]
ax.axhline(base, color="#999", lw=1, zorder=0)
ax.text(0.505, base + 0.002, f"no abstention ({base:.3f})", fontsize=8, color="#666")
for key, lab, col, ls in series:
    if key in d:
        ax.plot(c, d[key], color=col, ls=ls, lw=2, label=lab)
ax.axvline(0.9, color="#bbb", lw=1, ls=":")
ax.set_xlim(0.5, 1.0)
ax.set_xlabel("Coverage (fraction of claims answered)")
ax.set_ylabel("Accepted error rate")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#eee")
ax.legend(fontsize=7, frameon=False, loc="lower right", handlelength=2.2)
fig.tight_layout()
fig.savefig(a.out, dpi=300, bbox_inches="tight")
print("saved", a.out)
