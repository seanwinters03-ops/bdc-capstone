"""
Step 6 - Out-of-sample classification results, with honest uncertainty.

Metrics (all computed on the pooled out-of-sample predictions, 10 test quarters):
  ROC-AUC   probability that a random stressed BDC gets a higher risk score than
            a random non-stressed one (0.5 = coin flip, 1 = perfect ranking)
  AP        average precision = area under the precision-recall curve; its
            "no skill" level equals the event rate (~11%), so it is the
            stricter metric for rare events
  Brier     mean squared error of the predicted probabilities (lower = better)
  Prec@20%  share of the BDCs flagged (top 20% risk each quarter) that really
            had the event; Rec@20% = share of all events that were flagged

Uncertainty: stress events cluster in a few weak BDCs, so rows are NOT
independent. We bootstrap by resampling whole BDCs (cluster bootstrap).

Outputs: outputs/table_*.csv and outputs/fig_*.png
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

import config
import plotstyle as ps
from plotstyle import plt

N_BOOT = 2000
TARGET_NAMES = {"y_nav": "A: NAV/share drop > 5%", "y_mkt": "B: trails BIZD by > 10 pp"}
PRIMARY = "Random forest (all features)"


def top_k(g, k=config.TOP_K_FRACTION):
    picks = [gg.nlargest(max(1, int(round(k * len(gg)))), "prob") for _, gg in g.groupby("date")]
    t = pd.concat(picks)
    return t["y"].mean(), t["y"].sum() / max(g["y"].sum(), 1)


def safe_auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def cluster_boot(g_by_model, models, rng):
    """Resample BDCs with replacement; return AUC/AP per draw per model."""
    tickers = g_by_model[models[0]]["ticker"].unique()
    idx = {m: g_by_model[m].groupby("ticker").indices for m in models}
    res = {m: {"auc": [], "ap": []} for m in models}
    for _ in range(N_BOOT):
        draw = rng.choice(tickers, size=len(tickers), replace=True)
        for m in models:
            g = g_by_model[m]
            rows = np.concatenate([idx[m][t] for t in draw])
            y, s = g["y"].values[rows], g["prob"].values[rows]
            res[m]["auc"].append(safe_auc(y, s))
            res[m]["ap"].append(average_precision_score(y, s) if y.sum() > 0 else np.nan)
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in res.items()}


def main():
    preds = pd.read_csv(config.OUT / "oos_predictions.csv", parse_dates=["date"])
    rng = np.random.default_rng(config.RANDOM_SEED)
    metric_rows, diff_rows, quarter_rows = [], [], []
    boots = {}
    for target, gt in preds.groupby("target"):
        models = list(gt["model"].unique())
        g_by_model = {m: gt[gt["model"] == m].sort_values(["date", "ticker"]).reset_index(drop=True)
                      for m in models}
        bt = cluster_boot(g_by_model, models, rng)
        boots[target] = bt
        for m in models:
            g = g_by_model[m]
            p20, r20 = top_k(g)
            metric_rows.append({
                "target": target, "model": m,
                "AUC": safe_auc(g["y"], g["prob"]),
                "AUC_lo": np.nanpercentile(bt[m]["auc"], 2.5), "AUC_hi": np.nanpercentile(bt[m]["auc"], 97.5),
                "AP": average_precision_score(g["y"], g["prob"]),
                "AP_lo": np.nanpercentile(bt[m]["ap"], 2.5), "AP_hi": np.nanpercentile(bt[m]["ap"], 97.5),
                "Brier": brier_score_loss(g["y"], g["prob"]),
                "Prec@20%": p20, "Rec@20%": r20, "events": int(g["y"].sum()), "rows": len(g)})
            for d, gq in g.groupby("date"):
                quarter_rows.append({"target": target, "model": m, "date": d,
                                     "AUC": safe_auc(gq["y"], gq["prob"]), "events": int(gq["y"].sum())})
        # paired comparisons (same bootstrap draws -> paired differences)
        pairs = [(PRIMARY, b) for b in models if b != PRIMARY]
        pairs += [("Logit-L2 (all features)", "Logit-L2 (no loan data)"),
                  ("Gradient boosting (all features)", "Gradient boosting (no loan data)")]
        for a, b in pairs:
            for k, label in (("auc", "AUC"), ("ap", "AP")):
                d = bt[a][k] - bt[b][k]
                pt = (safe_auc(g_by_model[a]["y"], g_by_model[a]["prob"]) -
                      safe_auc(g_by_model[b]["y"], g_by_model[b]["prob"])) if k == "auc" else \
                     (average_precision_score(g_by_model[a]["y"], g_by_model[a]["prob"]) -
                      average_precision_score(g_by_model[b]["y"], g_by_model[b]["prob"]))
                diff_rows.append({"target": target, "model": a, "vs": b, "metric": label, "diff": pt,
                                  "lo": np.nanpercentile(d, 2.5), "hi": np.nanpercentile(d, 97.5),
                                  "share_draws_positive": np.nanmean(d > 0)})

    met = pd.DataFrame(metric_rows)
    met.round(4).to_csv(config.OUT / "table_classification.csv", index=False)
    diffs = pd.DataFrame(diff_rows)
    diffs.round(4).to_csv(config.OUT / "table_paired_differences.csv", index=False)
    q = pd.DataFrame(quarter_rows)
    q.round(4).to_csv(config.OUT / "table_auc_by_quarter.csv", index=False)
    pd.set_option("display.width", 220)
    print(met.round(3).sort_values(["target", "AUC"]).to_string(index=False))
    print(diffs.round(3).to_string(index=False))

    # ---------------- Figure: ROC curves
    show = [(PRIMARY, ps.BLUE, "-"), ("Random forest (no loan data)", ps.AQUA, "--"),
            ("Logit-L2 (all features)", ps.VIOLET, "-"),
            ("Price-to-NAV discount", ps.ORANGE, "-"), ("Persistence (last NAV change)", ps.GREY, "-")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, target in zip(axes, ["y_nav", "y_mkt"]):
        gt = preds[preds["target"] == target]
        for m, col, ls in show:
            g = gt[gt["model"] == m]
            fpr, tpr, _ = roc_curve(g["y"], g["prob"])
            auc = safe_auc(g["y"], g["prob"])
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{m} (AUC {auc:.2f})")
        ax.plot([0, 1], [0, 1], color=ps.LIGHTGREY, lw=1)
        ax.set_title(f"Target {TARGET_NAMES[target]}")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Out-of-sample ROC curves, 10 test quarters (May 2024 - Aug 2026)", fontsize=10)
    fig.tight_layout()
    fig.savefig(config.OUT / "fig_roc.png")

    # ---------------- Figure: AUC per test quarter (stability over time)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, target in zip(axes, ["y_nav", "y_mkt"]):
        gq = q[q["target"] == target]
        for m, col, ls in [(PRIMARY, ps.BLUE, "-"), ("Price-to-NAV discount", ps.ORANGE, "-"),
                           ("Persistence (last NAV change)", ps.GREY, "-")]:
            s = gq[gq["model"] == m]
            ax.plot(s["date"], s["AUC"], color=col, ls=ls, marker="o", ms=4, lw=1.6, label=m)
        ax.axhline(0.5, color=ps.LIGHTGREY, lw=1)
        ax.set_title(f"Target {TARGET_NAMES[target]}")
        ax.set_ylabel("ROC-AUC in that quarter")
        ax.tick_params(axis="x", rotation=45)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(config.OUT / "fig_auc_by_quarter.png")


if __name__ == "__main__":
    main()
