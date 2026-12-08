"""
Step 7 - Does the early warning make money (or save it)? A trading test.

STRATEGY (decided in advance, see docs/analysis_plan.md)
  On each test date, rank BDCs by predicted probability of market stress
  (target B). Hold an equal-weight portfolio of all BDCs EXCEPT the riskiest
  20% ("avoid" strategy). Compare with:
    * equal-weight portfolio of all BDCs (the natural benchmark), and
    * the BIZD ETF (buy and hold).
  Also shown: the same "avoid" rule driven by each simple baseline, and a
  long-short diagnostic (long the safest 20%, short the riskiest 20%).

MECHANICS
  * trades at the close of the decision date; weights then drift with prices
    (buy-and-hold) until the next decision date;
  * daily total-return prices (dividends reinvested);
  * transaction cost = cost_bps x one-way turnover, charged on every rebalance
    (including the initial purchase); no shorting fee assumed for long-short;
  * Sharpe ratio uses daily returns in excess of the 3-month T-bill.

Outputs: outputs/table_backtest*.csv, outputs/fig_backtest.png
"""
import numpy as np
import pandas as pd

import config
import plotstyle as ps
from plotstyle import plt

PRIMARY = "Random forest (all features)"


def load():
    adj = pd.read_csv(config.RAW / "prices_adjclose.csv", index_col=0, parse_dates=True)
    adj = adj.reindex(adj[config.BENCHMARK_ETF].dropna().index)
    tb = pd.read_csv(config.RAW / "fred_DGS3MO.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    tb = pd.to_numeric(tb, errors="coerce").reindex(adj.index).ffill() / 100 / 252
    panel = pd.read_csv(config.PROC / "panel.csv", parse_dates=["date", "next_date"])
    preds = pd.read_csv(config.OUT / "oos_predictions.csv", parse_dates=["date"])
    return adj, tb, panel, preds


def target_weights(scores, rule, k):
    """scores: Series ticker -> predicted risk. Returns Series ticker -> weight."""
    n = len(scores)
    n_flag = max(1, int(round(k * n)))
    ranked = scores.sort_values(ascending=False)
    risky, safe = ranked.index[:n_flag], ranked.index[-n_flag:]
    if rule == "equal_weight":
        return pd.Series(1 / n, index=scores.index)
    if rule == "avoid":
        keep = ranked.index[n_flag:]
        return pd.Series(1 / len(keep), index=keep)
    if rule == "long_short":
        return pd.concat([pd.Series(1 / n_flag, index=safe), pd.Series(-1 / n_flag, index=risky)])
    raise ValueError(rule)


def run(adj, tb, schedule, cost_bps):
    """schedule: list of (date, next_date, weights). Returns daily net returns,
    turnover per rebalance and total cost drag."""
    daily = []
    held = pd.Series(dtype=float)       # current (drifted) weights
    turnovers = []
    for d, d_next, w in schedule:
        w_old = held.reindex(w.index.union(held.index)).fillna(0)
        w_new = w.reindex(w_old.index).fillna(0)
        turnover = (w_new - w_old).abs().sum()
        turnovers.append(turnover)
        cost = turnover * cost_bps / 1e4
        px = adj.loc[d:d_next, w.index]
        rel = px / px.iloc[0]                       # growth of each position since d
        gross_exposure = w.abs().sum()
        value = (rel * w).sum(axis=1)               # buy-and-hold portfolio value path
        if (w < 0).any():                            # long-short: P&L relative to capital = 1
            path = 1 + (value - value.iloc[0])
        else:
            path = value / value.iloc[0]
        r = path.pct_change().iloc[1:]
        r.iloc[0] -= cost                            # cost paid at the rebalance
        daily.append(r)
        held = (rel.iloc[-1] * w)
        held = held / (held.abs().sum() / gross_exposure)
    rets = pd.concat(daily)
    return rets, np.mean(turnovers), np.sum(turnovers) * cost_bps / 1e4


def stats(rets, tb):
    ex = rets - tb.reindex(rets.index)
    nav = (1 + rets).cumprod()
    years = len(rets) / 252
    return {"ann_return": nav.iloc[-1] ** (1 / years) - 1,
            "ann_vol": rets.std() * np.sqrt(252),
            "sharpe": ex.mean() / ex.std() * np.sqrt(252),
            "max_drawdown": (nav / nav.cummax() - 1).min(),
            "total_return": nav.iloc[-1] - 1}


def schedule_for(preds, panel, target, model, rule, k):
    sched = []
    p = preds[(preds["target"] == target) & (preds["model"] == model)]
    for d, g in p.groupby("date"):
        nd = panel.loc[panel["date"] == d, "next_date"].iloc[0]
        scores = g.set_index("ticker")["prob"]
        # tiny deterministic tie-breaker so equal scores do not depend on row order
        scores = scores + 1e-12 * np.arange(len(scores))
        sched.append((d, nd, target_weights(scores, rule, k)))
    return sched


def backtest_table(adj, tb, panel, preds, target="y_mkt", k=config.TOP_K_FRACTION,
                   cost_bps=config.TRANSACTION_COST_BPS, dates=None):
    if dates is not None:
        preds = preds[preds["date"].isin(dates)]
    models = [PRIMARY, "Random forest (no loan data)", "Logit-L2 (all features)",
              "Gradient boosting (all features)", "Simple logit (4 vars)",
              "Price-to-NAV discount", "Persistence (last NAV change)", "Momentum (3m excess return)"]
    rows, paths = [], {}
    sched = schedule_for(preds, panel, target, PRIMARY, "equal_weight", k)
    r, to, drag = run(adj, tb, sched, cost_bps)
    rows.append({"strategy": "Equal weight, all BDCs", **stats(r, tb), "turnover": to, "cost_drag": drag})
    paths["Equal weight, all BDCs"] = r
    for m in models:
        sched = schedule_for(preds, panel, target, m, "avoid", k)
        r, to, drag = run(adj, tb, sched, cost_bps)
        name = f"Avoid riskiest {int(k*100)}%: {m}"
        rows.append({"strategy": name, **stats(r, tb), "turnover": to, "cost_drag": drag})
        paths[name] = r
    sched = schedule_for(preds, panel, target, PRIMARY, "long_short", k)
    r, to, drag = run(adj, tb, sched, cost_bps)
    rows.append({"strategy": f"Long safest / short riskiest {int(k*100)}%: {PRIMARY}", **stats(r, tb),
                 "turnover": to, "cost_drag": drag})
    paths["Long-short"] = r
    # BIZD buy and hold over the same window (no rebalancing, no extra cost)
    first, last = sched[0][0], sched[-1][1]
    b = adj.loc[first:last, config.BENCHMARK_ETF].pct_change().dropna()
    rows.append({"strategy": "BIZD ETF (buy and hold)", **stats(b, tb), "turnover": 0.0, "cost_drag": 0.0})
    paths["BIZD"] = b
    return pd.DataFrame(rows), paths


def main():
    adj, tb, panel, preds = load()
    table, paths = backtest_table(adj, tb, panel, preds)
    table.round(4).to_csv(config.OUT / "table_backtest.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))

    # difference vs equal weight: is the gain statistically distinguishable?
    ew = paths["Equal weight, all BDCs"]
    av = paths[f"Avoid riskiest 20%: {PRIMARY}"]
    diff = (av - ew).dropna()
    # block bootstrap of the daily return difference (blocks of 21 days)
    rng = np.random.default_rng(config.RANDOM_SEED)
    blocks = [diff.values[i:i + 21] for i in range(0, len(diff), 21)]
    boot = [np.mean(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])) * 252
            for _ in range(2000)]
    out = {"ann_mean_diff": diff.mean() * 252, "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
           "share_positive": np.mean(np.array(boot) > 0)}
    pd.DataFrame([out]).round(4).to_csv(config.OUT / "table_backtest_diff_bootstrap.csv", index=False)
    print("Avoid(RF) minus equal weight, annualised:", {k: round(v, 4) for k, v in out.items()})

    # figure: cumulative value
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, col, label in [("Equal weight, all BDCs", ps.GREY, "Equal weight, all BDCs"),
                             (f"Avoid riskiest 20%: {PRIMARY}", ps.BLUE, "Avoid riskiest 20% (random forest)"),
                             ("Avoid riskiest 20%: Price-to-NAV discount", ps.ORANGE, "Avoid riskiest 20% (price-to-NAV)"),
                             ("BIZD", ps.AQUA, "BIZD ETF")]:
        nav = (1 + paths[name]).cumprod()
        ax.plot(nav.index, nav.values, color=col, lw=1.6, label=label)
    for d in sorted(preds["date"].unique()):
        ax.axvline(d, color=ps.LIGHTGREY, lw=0.6, zorder=0)
    ax.set_ylabel("Growth of 1 (net of 20 bp costs)")
    ax.set_title("Out-of-sample trading test, May 2024 - Nov 2026 (vertical lines = rebalance dates)")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(config.OUT / "fig_backtest.png")


if __name__ == "__main__":
    main()
