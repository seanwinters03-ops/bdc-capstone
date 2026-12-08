"""
Step 9 - What drives the predictions, and a placebo test for leakage.

(a) PLACEBO TEST: shuffle the outcome labels across BDCs WITHIN each date and
    rerun the full walk-forward. If the pipeline had any leakage (future
    information sneaking into features), the model could still "predict" the
    shuffled labels. A clean pipeline should score AUC close to 0.5.
(b) INTERPRETATION: SHAP values for the random forest fitted on all labelled
    data (for explanation only - the reported performance is out-of-sample).
    SHAP splits each prediction into contributions from each feature.
(c) Descriptive table: feature averages for event vs non-event BDC-quarters.

Outputs: outputs/table_placebo.csv, outputs/table_feature_importance.csv,
         outputs/fig_shap.png, outputs/table_descriptives.csv, outputs/fig_events.png
"""
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

import config
import plotstyle as ps
import s05_models as M
from plotstyle import plt

LABELS = {
    "nav_chg_1q": "NAV/share change, last quarter", "nav_chg_4q": "NAV/share change, last year",
    "nii_yield": "Net investment income / NAV", "leverage": "Liabilities / net assets",
    "log_size": "Size (log net assets)", "late_filer": "Latest quarter not yet filed",
    "p_nav": "Price-to-NAV premium/discount", "ret_3m": "Stock return, 3m",
    "exret_3m": "Return vs BIZD, 3m", "ret_12m": "Stock return, 12m", "vol_3m": "Volatility, 3m",
    "hyg_3m": "High-yield ETF return, 3m", "bizd_3m": "BIZD return, 3m", "vix": "VIX",
    "tbill": "3m T-bill yield", "tbill_chg_1y": "T-bill change, 1y",
    "below80": "Loans marked < 80% of cost", "below90": "Loans marked < 90% of cost",
    "port_mark": "Portfolio fair value / cost", "mark_disp": "Dispersion of loan marks",
    "pik_share": "Loans paying PIK", "top10_conc": "Top-10 concentration",
    "d_below80": "Change in loans < 80%", "d_below90": "Change in loans < 90%",
    "d_port_mark": "Change in fair value / cost", "log_npos": "Number of positions (log)",
}
NAMES = {"y_nav": "A: NAV drop > 5%", "y_mkt": "B: trails BIZD > 10 pp"}


def placebo(panel):
    rng = np.random.default_rng(config.RANDOM_SEED)
    rows = []
    specs = {k: v for k, v in M.model_specs().items() if k == "Random forest (all features)"}
    for target in ("y_nav", "y_mkt"):
        for rep in range(3):
            p = panel.dropna(subset=[target]).copy()
            p[target] = p.groupby("date")[target].transform(lambda s: rng.permutation(s.values))
            pr = M.walk_forward(p, target, specs, verbose=False)
            rows.append({"target": target, "replication": rep + 1,
                         "AUC_shuffled_labels": roc_auc_score(pr["y"], pr["prob"])})
    return pd.DataFrame(rows)


def main():
    panel = pd.read_csv(config.PROC / "panel.csv", parse_dates=["date", "next_date", "nav_fwd_filed"])

    # ---------- (c) descriptives
    desc = []
    for target in ("y_nav", "y_mkt"):
        d = panel.dropna(subset=[target]).groupby(target)[M.ALL].mean().T
        d.columns = [f"{target}=0", f"{target}=1"]
        desc.append(d)
    desc = pd.concat(desc, axis=1)
    desc["missing_share"] = panel[M.ALL].isna().mean()
    desc.index = [LABELS[i] for i in desc.index]
    desc.round(4).to_csv(config.OUT / "table_descriptives.csv")

    # events over time
    ev = panel.groupby("date")[["y_nav", "y_mkt"]].sum()
    fig, ax = plt.subplots(figsize=(8, 3))
    x = np.arange(len(ev))
    ax.bar(x - 0.2, ev["y_nav"], width=0.38, color=ps.BLUE, label="A: NAV/share drop > 5%")
    ax.bar(x + 0.2, ev["y_mkt"], width=0.38, color=ps.ORANGE, label="B: trails BIZD by > 10 pp")
    ax.set_xticks(x, [d.strftime("%b %y") for d in ev.index], rotation=45)
    ax.axvline(config.MIN_TRAIN_QUARTERS - 0.5, color=ps.INK2, ls="--", lw=1)
    ax.text(config.MIN_TRAIN_QUARTERS - 0.4, ev.values.max(), "out-of-sample test period ->",
            fontsize=7, color=ps.INK2, va="top")
    ax.set_ylabel("Stress events (BDCs)")
    ax.set_title("Stress events by decision date (outcome measured over the following quarter)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(config.OUT / "fig_events.png")

    # ---------- (b) SHAP on a forest fitted to all labelled rows
    imp_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, target in zip(axes, ("y_nav", "y_mkt")):
        d = panel.dropna(subset=[target])
        model = M.forest(min_leaf=10, max_feat=0.33).fit(d[M.ALL], d[target].astype(int))
        imputer, rf = model.steps[0][1], model.steps[1][1]
        X = imputer.transform(d[M.ALL])
        names = list(imputer.get_feature_names_out(M.ALL))
        sv = shap.TreeExplainer(rf).shap_values(X)
        sv = sv[:, :, 1] if np.ndim(sv) == 3 else sv[1]
        mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=names)
        # direction: correlation of a feature's value with its SHAP contribution
        direction = pd.Series([np.corrcoef(X[:, i], sv[:, i])[0, 1] if X[:, i].std() > 0 else 0
                               for i in range(len(names))], index=names)
        for n in names:
            imp_rows.append({"target": target, "feature": n, "label": LABELS.get(n, n),
                             "mean_abs_shap": mean_abs[n], "direction": np.sign(direction[n]),
                             "group": "loan" if n in M.LOAN else ("fund" if n in M.FUND else "market")})
        top = mean_abs.sort_values().tail(12)
        cols = [ps.BLUE if n in M.LOAN else (ps.AQUA if n in M.FUND else ps.ORANGE) for n in top.index]
        ax.barh([LABELS.get(n, n) + (" (+)" if direction[n] > 0 else " (-)") for n in top.index],
                top.values, color=cols, height=0.6)
        ax.set_title(f"Target {NAMES[target]}")
        ax.set_xlabel("Mean |SHAP| (impact on predicted probability)")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=ps.BLUE, label="loan-level"), Patch(color=ps.AQUA, label="fund-level"),
                            Patch(color=ps.ORANGE, label="market")], fontsize=7, loc="lower right")
    fig.suptitle("What drives the random forest: top 12 features ((+) = higher value raises risk)", fontsize=10)
    fig.tight_layout()
    fig.savefig(config.OUT / "fig_shap.png")
    imp = pd.DataFrame(imp_rows)
    imp.round(5).to_csv(config.OUT / "table_feature_importance.csv", index=False)
    print(imp.groupby(["target", "group"])["mean_abs_shap"].sum().round(4))
    print(imp.sort_values("mean_abs_shap", ascending=False).groupby("target").head(8).round(4).to_string())

    # ---------- (a) placebo
    pl = placebo(panel)
    pl.round(4).to_csv(config.OUT / "table_placebo.csv", index=False)
    print(pl)


if __name__ == "__main__":
    main()
