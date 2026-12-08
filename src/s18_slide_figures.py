"""
Step 18 (v2) - Figures for the presentation, drawn in the style of the course
lecture slides (serif font, light panel, thin lines). Uses only saved results.

  slides/fig_peer_gap.png       same loan, different values across funds
  slides/fig_roc_markdown.png   ROC curves of the loan models (markdown target)
  slides/fig_rates.png          markdown rate next quarter by situation
  slides/fig_fund_auc.png       fund outcomes: AUC with 95% intervals
  slides/fig_cumret.png         growth of 1 for four strategies
  slides/fig_text.png           FinBERT tone and non-accrual rate, 2019-2026
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import config
from s07_backtest import run, target_weights

OUT = config.OUT.parent / "slides"
OUT.mkdir(exist_ok=True)
NAVY, STEEL, TAN, GREY, RED = "#1F2660", "#4A6FA5", "#C8A26B", "#8C8C8C", "#9E2A2B"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "legend.fontsize": 11,
    "axes.facecolor": "#F7F6F1", "axes.edgecolor": "#BBBBBB", "axes.grid": True,
    "grid.color": "#E3E1DA", "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 220, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def main():
    # 1. peer gap histogram
    L = pd.read_csv(config.PROC / "loan_model_panel.csv.gz", usecols=["gap_peer", "y_mk90", "mark", "peer_any_below90"])
    gp = 100 * L["gap_peer"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(gp[gp.abs() < 30], bins=np.arange(-30, 31, 1), color=STEEL, edgecolor="white", linewidth=0.3)
    ax.set_yscale("log")
    ax.set_xlabel("Own value minus other funds' value of the same loan (points)")
    ax.set_ylabel("Loan-quarters (log scale)")
    ax.axvspan(-5, 5, color=TAN, alpha=0.18, lw=0)
    ax.text(7, ax.get_ylim()[1] * 0.3, f"{(gp.abs() <= 5).mean():.0%} within\n5 points", ha="left", color="#5A4A2A")
    ax.text(-29, ax.get_ylim()[1] * 0.15, f"{(gp.abs() > 5).mean():.0%} differ\nby more", ha="left", color=NAVY)
    save(fig, "fig_peer_gap.png")

    # 2. ROC curves, markdown target
    O = pd.read_csv(config.OUT / "v2_loan_oos.csv.gz")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for m, lab, c in [("mark only", "current value only", GREY), ("logit with peers", "logistic regression", TAN),
                      ("boost with peers", "gradient boosting", NAVY)]:
        g = O[(O["target"] == "y_mk90") & (O["model"] == m)]
        f, t, _ = roc_curve(g["y"], g["p"])
        ax.plot(f, t, color=c, lw=2.2 if c == NAVY else 1.8, label=f"{lab}: AUC {roc_auc_score(g['y'], g['p']):.2f}")
    ax.plot([0, 1], [0, 1], ls=":", color="#999999", lw=1, label="coin flip: AUC 0.50")
    ax.set_xlabel("false alarm rate"); ax.set_ylabel("share of markdowns caught")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC")
    save(fig, "fig_roc_markdown.png")

    # 3. markdown rate next quarter by situation
    g = O[(O["target"] == "y_mk90") & (O["model"] == "boost base")].copy()
    g["rk"] = g.groupby("decision")["p"].rank(pct=True, ascending=False)
    flagged = g.loc[g["rk"] <= 0.05, "y"].mean()
    base = g["y"].mean()
    M = L.dropna(subset=["y_mk90"])
    M = M[M["mark"] >= 0.9]
    yes = M.loc[M["peer_any_below90"] == 1, "y_mk90"].mean()
    no = M.loc[M["peer_any_below90"] == 0, "y_mk90"].mean()
    labs = ["Average loan", "5% flagged by the model", "No other fund has cut it", "Another fund already cut it"]
    vals = [100 * base, 100 * flagged, 100 * no, 100 * yes]
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(4)[::-1]
    ax.barh(y, vals, color=[GREY, NAVY, GREY, RED], height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.4, yi, f"{v:.1f}%", va="center")
    ax.set_yticks(y); ax.set_yticklabels(labs)
    ax.set_xlabel("Loans marked down next quarter (%)")
    ax.set_xlim(0, max(vals) * 1.2); ax.grid(axis="y", visible=False)
    save(fig, "fig_rates.png")
    pd.DataFrame({"label": labs, "pct": vals}).to_csv(OUT / "fig_rates.csv", index=False)

    # 4. fund outcomes: AUC with intervals
    F = pd.read_csv(config.OUT / "v2_table_fund_models.csv")
    rows = [("Score: roll_mk90", "Loan risk added up"), ("Random forest (v1 features)", "Fund model (NAV, prices)"),
            ("Random forest (v1 + peer)", "Fund model + other funds' views")]
    tg = [("y_nav", "Value (NAV) falls > 5%"), ("y_mkt", "Share trails index > 10 pts"), ("y_disc", "Discount widens > 5 pts")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.26
    for i, (m, lab) in enumerate(rows):
        sub = F[F["model"] == m].set_index("target")
        v = [sub.loc[t, "auc"] for t, _ in tg]
        lo = [sub.loc[t, "auc"] - sub.loc[t, "auc_lo"] for t, _ in tg]
        hi = [sub.loc[t, "auc_hi"] - sub.loc[t, "auc"] for t, _ in tg]
        ax.bar(np.arange(3) + (i - 1) * w, v, w, yerr=[lo, hi], capsize=3, color=[GREY, NAVY, STEEL][i], label=lab,
               error_kw={"elinewidth": 1, "ecolor": "#444444"})
    ax.axhline(0.5, ls=":", color="#777777", lw=1); ax.text(-0.45, 0.505, "coin flip", ha="left", va="bottom", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in tg])
    ax.set_ylim(0.3, 1.0); ax.set_ylabel("AUC (95% interval)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=10)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_fund_auc.png")

    # 5. cumulative returns
    P = pd.read_csv(config.PROC / "panel_v2.csv", parse_dates=["date", "next_date"])
    fund = pd.read_csv(config.OUT / "v2_fund_oos.csv", parse_dates=["date"])
    dates = sorted(fund["date"].unique())
    adj = pd.read_csv(config.RAW / "prices_adjclose.csv", index_col=0, parse_dates=True)
    adj = adj.reindex(adj[config.BENCHMARK_ETF].dropna().index)
    tb = pd.read_csv(config.RAW / "fred_DGS3MO.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    tb = pd.to_numeric(tb, errors="coerce").reindex(adj.index).ffill() / 100 / 252
    nd = P.groupby("date")["next_date"].first()
    T = P[P["date"].isin(dates)]
    sc = {d: g.set_index("ticker")["roll_mk90"].fillna(g["roll_mk90"].median()) for d, g in T.groupby("date")}
    paths = {}
    for name, rule in [("Hold all BDCs", "equal_weight"), ("Skip the 20% riskiest", "avoid"),
                       ("Buy safest 20%, bet against riskiest 20%", "long_short")]:
        sched = [(d, nd[d], target_weights(sc[d] + 1e-12 * np.arange(len(sc[d])), rule, config.TOP_K_FRACTION)) for d in dates]
        r, _, _ = run(adj, tb, sched, config.TRANSACTION_COST_BPS)
        paths[name] = (1 + r).cumprod()
    first, last = min(p.index[0] for p in paths.values()), max(p.index[-1] for p in paths.values())
    paths["BDC index fund (BIZD)"] = (1 + adj.loc[first:last, config.BENCHMARK_ETF].pct_change().dropna()).cumprod()
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for (name, s), c in zip(paths.items(), [GREY, STEEL, NAVY, TAN]):
        ax.plot(s.index, s.values, color=c, lw=2.2 if c == NAVY else 1.7, label=name)
    ax.axhline(1, color="#777777", lw=0.8, ls=":")
    ax.set_ylabel("Value of 1 dollar invested (after costs)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=10)
    fig.autofmt_xdate()
    save(fig, "fig_cumret.png")
    pd.DataFrame({k: v.iloc[-1] for k, v in paths.items()}, index=["final_value"]).T.to_csv(OUT / "fig_cumret.csv")

    # 6. text timeline
    X = pd.read_csv(config.PROC / "text_features.csv", parse_dates=["period"])
    tl = X.assign(q=X["period"].dt.to_period("Q").dt.end_time.dt.normalize()).groupby("q")[["finbert_neg", "nonaccrual_cost"]].median()
    fig, ax = plt.subplots(figsize=(7.4, 4))
    ax.plot(tl.index, tl["finbert_neg"], color=NAVY, label="Negative tone of reports (FinBERT)")
    ax.set_ylabel("Negative tone")
    ax2 = ax.twinx(); ax2.grid(False)
    ax2.plot(tl.index, 100 * tl["nonaccrual_cost"], color=RED, label="Loans not paying interest, % (non-accrual)")
    ax2.set_ylabel("Non-accrual rate (%)"); ax2.spines["right"].set_visible(True)
    ax.axvspan(pd.Timestamp("2020-02-15"), pd.Timestamp("2020-12-31"), color=TAN, alpha=0.18, lw=0)
    ax.text(pd.Timestamp("2020-07-15"), ax.get_ylim()[0] + 0.003, "COVID", ha="center", va="bottom", color="#5A4A2A")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False, fontsize=10)
    save(fig, "fig_text.png")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
