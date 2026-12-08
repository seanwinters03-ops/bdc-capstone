"""
Step 16 (v2) - Does filing TEXT warn of stress, over a longer window that
includes the 2020 COVID shock (2019-2026)?

Panel: one row per listed BDC per decision date (quarter end + 50 days), using
the text of the latest 10-Q/10-K filed BEFORE the decision date.
Targets (fixed in docs/analysis_plan_v2.md):
  T1 y_na     the non-accrual rate at cost (read from the NEXT filing's text)
              rises by more than 0.5 percentage points
  T2 y_mkt2   the stock trails BIZD by more than 10 pp until the next decision date
Models (walk-forward as v1, first test date = 9th decision date, early 2021):
  market only (logit) vs market + text (logit, gradient boosting), and
  one-variable text baselines.

Prices before mid-2021 are downloaded here with yfinance and frozen in
data/raw/prices_long_adjclose.csv (BDCs that delisted are missing from Yahoo).

Outputs: data/processed/text_panel.csv, outputs/v2_table_text_models.csv,
         outputs/v2_fig_text_timeline.png
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
import plotstyle as ps
from plotstyle import plt
from s05_models import boosting, logit, walk_forward

warnings.filterwarnings("ignore")
TEXT = ["is_10k", "finbert_neg", "finbert_share_neg", "nonaccrual_cost", "d_nonaccrual", "d_finbert",
        "kw_nonaccrual", "kw_amend", "kw_waiver", "kw_covenant", "kw_restruct", "kw_watch", "kw_pik", "kw_default"]
MKT = ["ret_3m", "exret_3m", "vol_3m", "hyg_3m", "vix"]


def long_prices():
    f = config.RAW / "prices_long_adjclose.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True)
    import yfinance as yf
    tick = list(config.UNIVERSE) + [config.BENCHMARK_ETF, "HYG", "^VIX"]
    px = yf.download(tick, start="2018-09-01", end="2026-11-01", auto_adjust=True, progress=False)["Close"]
    px.to_csv(f)
    return px


def main():
    T = pd.read_csv(config.PROC / "text_features.csv", parse_dates=["period", "filed"])
    T = T.sort_values(["ticker", "period"]).drop_duplicates(["ticker", "period"])
    T["is_10k"] = T["form"].str.startswith("10-K").astype(float)
    g = T.groupby("ticker")
    gap = (T["period"] - g["period"].shift(1)).dt.days.between(80, 100)
    T["d_nonaccrual"] = np.where(gap, T["nonaccrual_cost"] - g["nonaccrual_cost"].shift(1), np.nan)
    T["d_finbert"] = np.where(gap, T["finbert_neg"] - g["finbert_neg"].shift(1), np.nan)
    gap_n = (g["period"].shift(-1) - T["period"]).dt.days.between(80, 100)
    T["na_next"] = np.where(gap_n, g["nonaccrual_cost"].shift(-1), np.nan)

    px = long_prices()
    cal = px[config.BENCHMARK_ETF].dropna().index
    qends = pd.date_range("2019-03-31", "2026-06-30", freq="QE")
    dd = [cal[cal.searchsorted(q + pd.Timedelta(days=config.REBALANCE_LAG_DAYS))] for q in qends]
    rows = []
    for i, (q, d) in enumerate(zip(qends, dd)):
        d_next = dd[i + 1] if i + 1 < len(dd) else pd.NaT
        prev = cal[cal < d]
        w = prev[-63:]
        bz3 = px.loc[w[-1], config.BENCHMARK_ETF] / px.loc[w[0], config.BENCHMARK_ETF] - 1
        hyg = px.loc[w[-1], "HYG"] / px.loc[w[0], "HYG"] - 1
        vix = px.loc[prev[-1], "^VIX"]
        for tk in config.UNIVERSE:
            known = T[(T["ticker"] == tk) & (T["filed"] < d)]
            if known.empty or tk not in px or pd.isna(px.loc[prev[-1], tk]):
                continue
            cur = known.iloc[-1]
            if (d - cur["period"]).days > 200:
                continue
            r = {"ticker": tk, "date": d, "next_date": d_next, "info_period": cur["period"]}
            for c in TEXT:
                r[c] = cur[c]
            s = px[tk]
            r["ret_3m"] = s[w[-1]] / s[w[0]] - 1
            r["exret_3m"] = r["ret_3m"] - bz3
            r["vol_3m"] = s.pct_change().loc[w].std() * np.sqrt(252)
            r["hyg_3m"], r["vix"] = hyg, vix
            if pd.notna(d_next) and pd.notna(s.get(d_next)) and pd.notna(s.get(d)):
                r["exret_fwd"] = (s[d_next] / s[d] - 1) - (px.loc[d_next, config.BENCHMARK_ETF] / px.loc[d, config.BENCHMARK_ETF] - 1)
            r["na_chg_fwd"] = cur["na_next"] - cur["nonaccrual_cost"]
            rows.append(r)
    P = pd.DataFrame(rows)
    P["y_mkt2"] = np.where(P["exret_fwd"].notna(), (P["exret_fwd"] < -0.10).astype(float), np.nan)
    P["y_na"] = np.where(P["na_chg_fwd"].notna(), (P["na_chg_fwd"] > 0.005).astype(float), np.nan)
    P.to_csv(config.PROC / "text_panel.csv", index=False)
    print(f"text panel: {len(P)} rows, {P['ticker'].nunique()} BDCs, {P['date'].nunique()} dates; "
          f"T1 events {int(P['y_na'].sum())}/{int(P['y_na'].notna().sum())}, "
          f"T2 events {int(P['y_mkt2'].sum())}/{int(P['y_mkt2'].notna().sum())}")

    specs = {
        "Base rate": (None, None),
        "FinBERT tone only": (["finbert_neg"], [logit(1e6)]),
        "Non-accrual level only": (["nonaccrual_cost"], [logit(1e6)]),
        "Logit (market only)": (MKT, [logit(C) for C in (0.01, 0.1, 1.0)]),
        "Logit (market + text)": (MKT + TEXT, [logit(C) for C in (0.01, 0.1, 1.0)]),
        "Gradient boosting (market + text)": (MKT + TEXT, [boosting(dp, lr) for dp in (2, 3) for lr in (0.03, 0.1)]),
    }
    old = config.MIN_TRAIN_QUARTERS
    config.MIN_TRAIN_QUARTERS = 8
    preds = pd.concat([walk_forward(P, t, specs, verbose=False) for t in ["y_na", "y_mkt2"]], ignore_index=True)
    config.MIN_TRAIN_QUARTERS = old
    preds.to_csv(config.OUT / "v2_text_oos.csv", index=False)
    rng = np.random.default_rng(config.RANDOM_SEED)
    rows = []
    for (t, m), gg in preds.groupby(["target", "model"]):
        y, s = gg["y"].values, gg["prob"].values
        idx = gg.groupby("ticker").indices; tk = list(idx)
        boots = []
        for _ in range(1000):
            r = np.concatenate([idx[k] for k in rng.choice(tk, len(tk))])
            if len(np.unique(y[r])) == 2:
                boots.append(roc_auc_score(y[r], s[r]))
        rows.append({"target": t, "model": m, "n": len(gg), "events": int(y.sum()),
                     "test_from": gg["date"].min().date(), "auc": roc_auc_score(y, s),
                     "auc_lo": np.percentile(boots, 2.5), "auc_hi": np.percentile(boots, 97.5),
                     "ap": average_precision_score(y, s), "base_rate": y.mean()})
    R = pd.DataFrame(rows)
    R.to_csv(config.OUT / "v2_table_text_models.csv", index=False)
    print(R.round(3).to_string())

    # paired test: does adding text to the market-only logit raise AUC? (BDC-cluster bootstrap)
    D = []
    for t, gg in preds.groupby("target"):
        w = gg.pivot_table(index=["ticker", "date"], columns="model", values="prob").reset_index()
        w = w.merge(gg.drop_duplicates(["ticker", "date"])[["ticker", "date", "y"]], on=["ticker", "date"])
        a, b = "Logit (market + text)", "Logit (market only)"
        y = w["y"].values
        diff = roc_auc_score(y, w[a]) - roc_auc_score(y, w[b])
        idx = w.groupby("ticker").indices; tk = list(idx); bs = []
        for _ in range(1000):
            r = np.concatenate([idx[k] for k in rng.choice(tk, len(tk))])
            if len(np.unique(y[r])) == 2:
                bs.append(roc_auc_score(y[r], w[a].values[r]) - roc_auc_score(y[r], w[b].values[r]))
        D.append({"target": t, "auc_gain_text": diff, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    D = pd.DataFrame(D)
    D.to_csv(config.OUT / "v2_table_text_gain.csv", index=False)
    print(D.round(3).to_string())

    # timeline: average FinBERT tone and non-accrual rate across listed BDCs
    tl = T.assign(q=T["period"].dt.to_period("Q").dt.end_time.dt.normalize()).groupby("q")[["finbert_neg", "nonaccrual_cost"]].median()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(tl.index, tl["finbert_neg"], color="#1f3b73", lw=1.8, label="FinBERT negative tone (median BDC)")
    ax.set_ylabel("Tone: P(neg) - P(pos)")
    ax2 = ax.twinx()
    ax2.plot(tl.index, 100 * tl["nonaccrual_cost"], color="#c0504d", lw=1.8, label="Non-accrual rate at cost, % (median BDC)")
    ax2.set_ylabel("Non-accrual rate (%)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title("What BDC filings say, 2019-2026")
    fig.tight_layout(); fig.savefig(config.OUT / "v2_fig_text_timeline.png", dpi=200)


if __name__ == "__main__":
    main()
