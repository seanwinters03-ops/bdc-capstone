"""
Step 17 (v2) - Figures for the loan-level part of the paper.

  v2_fig_loan_roc.png      out-of-sample ROC curves of the loan models
  v2_fig_peer_gap.png      how far a BDC's mark on a shared loan sits from
                           other BDCs' marks on the SAME loan
  v2_fig_loan_events.png   loan stress events per quarter
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import config
import plotstyle as ps
from plotstyle import plt


def main():
    O = pd.read_csv(config.OUT / "v2_loan_oos.csv.gz")
    names = {"y_mk90": "L2: marked below 90% of cost next quarter", "y_pik": "L1: starts paying PIK next quarter"}
    show = ["mark only", "logit base", "logit with peers", "boost with peers"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, t in zip(axes, ["y_mk90", "y_pik"]):
        for m in show:
            g = O[(O["target"] == t) & (O["model"] == m)]
            fpr, tpr, _ = roc_curve(g["y"], g["p"])
            ax.plot(fpr, tpr, lw=1.5, label=m)
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
        ax.set_title(names[t], fontsize=9)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(config.OUT / "v2_fig_loan_roc.png", dpi=200)

    L = pd.read_csv(config.PROC / "loan_model_panel.csv.gz", usecols=["period", "gap_peer", "y_pik", "y_mk90"],
                    parse_dates=["period"])
    gp = L["gap_peer"].dropna().clip(-0.3, 0.3)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(100 * gp, bins=np.arange(-30, 31, 1), color="#1f3b73")
    ax.set_yscale("log")
    ax.set_xlabel("Own mark minus median mark of other BDCs on the same loan (points of cost)")
    ax.set_ylabel("Loan-quarters (log scale)")
    ax.set_title(f"Same loan, different marks: {(gp.abs() > 0.05).mean():.0%} of shared loans differ by > 5 points")
    fig.tight_layout(); fig.savefig(config.OUT / "v2_fig_peer_gap.png", dpi=200)

    ev = L.groupby("period")[["y_pik", "y_mk90"]].sum().iloc[:-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(ev)); w = 0.4
    ax.bar(x - w / 2, ev["y_mk90"], w, label="Drops below 90% of cost", color="#1f3b73")
    ax.bar(x + w / 2, ev["y_pik"], w, label="Switches to PIK", color="#c0504d")
    ax.set_xticks(x); ax.set_xticklabels([p.strftime("%y Q") + str(p.quarter) for p in ev.index], rotation=45, fontsize=7)
    ax.set_ylabel("Loans (next quarter)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Loan-level stress events by quarter")
    fig.tight_layout(); fig.savefig(config.OUT / "v2_fig_loan_events.png", dpi=200)


if __name__ == "__main__":
    main()
