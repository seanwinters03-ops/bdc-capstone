"""
Step 4 - Build the modelling panel: one row per BDC per decision date.

TIMELINE OF ONE ROW (this is the heart of the no-look-ahead design)
-------------------------------------------------------------------
  quarter end Q          decision date d_t = Q + 50 days          d_{t+1}
  ----|-----------------------------|-------------------------------|---->
      |  10-Qs filed (most by ~Q+45)| features use ONLY filings     |
      |                             | with filed date < d_t and     |
      |                             | prices up to the day BEFORE d_t|
      |                             |                               |
      |                             |<--- holding period / target --->|

  * Target A (accounting stress): the NEXT NAV per share the BDC reports
    (quarter after the latest one known at d_t) is more than 5% below the
    latest known NAV per share.
  * Target B (market stress): the BDC's total return from the close of d_t to
    the close of d_{t+1} trails the BIZD ETF by more than 10 percentage points.

Output: data/processed/panel.csv
"""
import numpy as np
import pandas as pd

import config


def trading_day_on_or_after(dates_index, d):
    pos = dates_index.searchsorted(d)
    return dates_index[pos] if pos < len(dates_index) else pd.NaT


def load_prices():
    adj = pd.read_csv(config.RAW / "prices_adjclose.csv", index_col=0, parse_dates=True)
    raw = pd.read_csv(config.RAW / "prices_close.csv", index_col=0, parse_dates=True)
    idx = adj[config.BENCHMARK_ETF].dropna().index      # trading calendar
    return adj.reindex(idx), raw.reindex(idx)


def decision_dates(calendar):
    qends = pd.date_range(config.FIRST_QUARTER_END, "2026-09-30", freq="QE")
    dd = [trading_day_on_or_after(calendar, q + pd.Timedelta(days=config.REBALANCE_LAG_DAYS)) for q in qends]
    out = pd.DataFrame({"qend": qends, "date": dd}).dropna()
    out["next_date"] = out["date"].shift(-1)
    # a decision needs a known next date (to measure the outcome)
    out = out[out["qend"] <= config.LAST_QUARTER_END].dropna()
    return out.reset_index(drop=True)


def main():
    adj, raw = load_prices()
    cal = adj.index
    dates = decision_dates(cal)
    print("decision dates:", [d.date().isoformat() for d in dates["date"]])

    fund = pd.read_csv(config.PROC / "fund_quarterly.csv", parse_dates=["period", "nav_filed"])
    fund = fund.sort_values(["ticker", "period"])
    loans = pd.read_csv(config.PROC / "loan_features.csv", parse_dates=["period", "filed"])
    loans = loans.sort_values(["ticker", "period"])
    # quarter-on-quarter changes in loan-book health (consecutive filings only)
    for c in ["below80", "below90", "port_mark"]:
        prev = loans.groupby("ticker")[c].shift(1)
        gap = (loans["period"] - loans.groupby("ticker")["period"].shift(1)).dt.days
        loans["d_" + c] = np.where(gap.between(80, 100), loans[c] - prev, np.nan)

    tbill = pd.read_csv(config.RAW / "fred_DGS3MO.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    tbill = pd.to_numeric(tbill, errors="coerce").dropna()

    rets = adj.pct_change(fill_method=None)
    rows = []
    for _, dr in dates.iterrows():
        d, d_next, qend = dr["date"], dr["next_date"], dr["qend"]
        prev_day = cal[cal.get_loc(d) - 1]                 # last close BEFORE the decision
        win63 = cal[(cal <= prev_day)][-63:]               # ~3 months of trading days
        win252 = cal[(cal <= prev_day)][-252:]

        # ---- market-wide variables (identical for all BDCs on this date)
        hyg_3m = adj.loc[win63[-1], "HYG"] / adj.loc[win63[0], "HYG"] - 1
        bizd_3m = adj.loc[win63[-1], config.BENCHMARK_ETF] / adj.loc[win63[0], config.BENCHMARK_ETF] - 1
        vix = adj.loc[prev_day, "^VIX"]
        tb = tbill[:prev_day].iloc[-1]
        tb_1y = tb - tbill[:prev_day - pd.Timedelta(days=365)].iloc[-1]
        bizd_fwd = adj.loc[d_next, config.BENCHMARK_ETF] / adj.loc[d, config.BENCHMARK_ETF] - 1

        for ticker in config.UNIVERSE:
            if ticker not in adj or pd.isna(adj.loc[d, ticker]) or pd.isna(adj.loc[prev_day, ticker]):
                continue                                    # not listed (or no price) on this date
            f = fund[(fund["ticker"] == ticker)]
            known = f[f["nav_filed"] < d]                   # STRICTLY before the decision date
            if known.empty:
                continue
            cur = known.iloc[-1]                            # latest quarter the market could see
            if (d - cur["period"]).days > 200:
                continue                                    # information too stale to be useful
            r = {"ticker": ticker, "date": d, "next_date": d_next, "qend": qend,
                 "info_period": cur["period"], "info_filed": cur["nav_filed"]}

            # ---------- fund-level features
            def nav_at(months_back):
                target = cur["period"] - pd.DateOffset(months=months_back)
                m = known[(known["period"] - target).abs().dt.days <= 15]
                return m["nav_ps"].iloc[-1] if len(m) else np.nan
            r["nav_chg_1q"] = cur["nav_ps"] / nav_at(3) - 1
            r["nav_chg_4q"] = cur["nav_ps"] / nav_at(12) - 1
            r["nii_yield"] = 4 * cur["nii"] / cur["net_assets"] if cur["net_assets"] > 0 else np.nan
            r["pik_income_share"] = (cur["pik_income"] / cur["total_inv_income"]
                                     if cur["total_inv_income"] > 0 else np.nan)
            r["leverage"] = cur["liabilities"] / cur["net_assets"] if cur["net_assets"] > 0 else np.nan
            r["log_size"] = np.log(cur["net_assets"]) if cur["net_assets"] > 0 else np.nan
            # late filer: the just-ended quarter is still not reported at d_t
            r["late_filer"] = float(cur["period"] < qend - pd.Timedelta(days=20))

            # ---------- loan-level features (from the same, already public, filing)
            lk = loans[(loans["ticker"] == ticker) & (loans["filed"] < d)]
            lk = lk[lk["period"] == cur["period"]]
            for c in ["below80", "below90", "port_mark", "mark_disp", "pik_share", "top10_conc",
                      "d_below80", "d_below90", "d_port_mark"]:
                r[c] = lk[c].iloc[-1] if len(lk) else np.nan
            r["log_npos"] = np.log(lk["n_pos"].iloc[-1]) if len(lk) and lk["n_pos"].iloc[-1] > 0 else np.nan

            # ---------- market features (prices up to the day before d_t)
            px_raw = raw.loc[prev_day, ticker]
            r["p_nav"] = px_raw / cur["nav_ps"] - 1                      # premium(+)/discount(-)
            s = adj[ticker]
            r["ret_3m"] = s[win63[-1]] / s[win63[0]] - 1
            r["exret_3m"] = r["ret_3m"] - bizd_3m
            r["ret_12m"] = s[win252[-1]] / s[win252[0]] - 1 if s[win252[0]] > 0 else np.nan
            r["vol_3m"] = rets.loc[win63, ticker].std() * np.sqrt(252)
            r["hyg_3m"], r["bizd_3m"], r["vix"], r["tbill"], r["tbill_chg_1y"] = hyg_3m, bizd_3m, vix, tb, tb_1y

            # ---------- outcomes (FUTURE information - used only as labels)
            nxt = f[(f["period"] > cur["period"])]
            nxt = nxt[(nxt["period"] - cur["period"]).dt.days.between(80, 100)]
            r["nav_fwd"] = nxt["nav_ps"].iloc[0] / cur["nav_ps"] - 1 if len(nxt) else np.nan
            r["nav_fwd_filed"] = nxt["nav_filed"].iloc[0] if len(nxt) else pd.NaT
            r["ret_fwd"] = adj.loc[d_next, ticker] / adj.loc[d, ticker] - 1
            r["bizd_fwd"] = bizd_fwd
            r["exret_fwd"] = r["ret_fwd"] - bizd_fwd
            rows.append(r)

    p = pd.DataFrame(rows)
    p["y_nav"] = np.where(p["nav_fwd"].notna(), (p["nav_fwd"] < config.NAV_DROP_THRESHOLD).astype(float), np.nan)
    p["y_mkt"] = np.where(p["exret_fwd"].notna(), (p["exret_fwd"] < config.UNDERPERF_THRESHOLD).astype(float), np.nan)
    p.to_csv(config.PROC / "panel.csv", index=False)

    print(f"panel: {len(p)} BDC-quarters, {p['ticker'].nunique()} BDCs, {p['date'].nunique()} decision dates")
    print(f"target A (NAV drop >5%):  {int(p['y_nav'].sum())} events / {p['y_nav'].notna().sum()} rows")
    print(f"target B (trail BIZD>10pp): {int(p['y_mkt'].sum())} events / {p['y_mkt'].notna().sum()} rows")
    print(p.groupby("date")[["y_nav", "y_mkt"]].agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
