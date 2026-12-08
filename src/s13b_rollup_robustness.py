"""
Step 13b (v2) - Robustness of the loan roll-up trading result.

The long-short on the loan roll-up markdown score looked strong in step 13, so
we stress it: higher costs (40 and 80 bp), a 1% a year shorting fee, flagging
10% or 30% instead of 20%, two halves of the test period, and the same rule
driven by the v1 random forest for comparison.

Output: outputs/v2_table_rollup_robustness.csv
"""
import numpy as np
import pandas as pd

import config
from s07_backtest import run, stats, target_weights


def main():
    P = pd.read_csv(config.PROC / "panel_v2.csv", parse_dates=["date", "next_date"])
    fund = pd.read_csv(config.OUT / "v2_fund_oos.csv", parse_dates=["date"])
    test_dates = sorted(fund["date"].unique())
    adj = pd.read_csv(config.RAW / "prices_adjclose.csv", index_col=0, parse_dates=True)
    adj = adj.reindex(adj[config.BENCHMARK_ETF].dropna().index)
    tb = pd.read_csv(config.RAW / "fred_DGS3MO.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    tb = pd.to_numeric(tb, errors="coerce").reindex(adj.index).ffill() / 100 / 252
    nd = P.groupby("date")["next_date"].first()

    def scores(source):
        if source == "roll_mk90":
            T = P[P["date"].isin(test_dates)]
            return {d: g.set_index("ticker")["roll_mk90"].fillna(g["roll_mk90"].median()) for d, g in T.groupby("date")}
        g = fund[(fund["model"] == "Random forest (v1 features)") & (fund["target"] == "y_mkt")]
        return {d: x.set_index("ticker")["prob"] for d, x in g.groupby("date")}

    rows = []
    halves = {"full": test_dates, "first half": test_dates[:len(test_dates) // 2],
              "second half": test_dates[len(test_dates) // 2:]}
    for source in ["roll_mk90", "rf_v1"]:
        sc = scores(source)
        for rule in ["long_short", "avoid"]:
            for k in [0.1, 0.2, 0.3]:
                for cost in [20, 40, 80]:
                    for hname, hd in halves.items():
                        if (k != 0.2 and (cost != 20 or hname != "full")) or (cost != 20 and hname != "full"):
                            continue
                        sched = [(d, nd[d], target_weights(sc[d] + 1e-12 * np.arange(len(sc[d])), rule, k))
                                 for d in hd]
                        r, to, drag = run(adj, tb, sched, cost)
                        if rule == "long_short":
                            r_fee = r - 0.01 / 252 * 1.0      # 1%/yr fee on the short side (gross short = 1)
                        s = stats(r, tb)
                        row = {"signal": source, "rule": rule, "flag_frac": k, "cost_bps": cost, "period": hname,
                               **{kk: s[kk] for kk in ["ann_return", "sharpe", "max_drawdown"]},
                               "avg_turnover": to, "total_cost": drag}
                        if rule == "long_short":
                            row["ann_return_with_1pct_borrow"] = stats(r_fee, tb)["ann_return"]
                        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(config.OUT / "v2_table_rollup_robustness.csv", index=False)
    print(R.round(3).to_string())


if __name__ == "__main__":
    main()
