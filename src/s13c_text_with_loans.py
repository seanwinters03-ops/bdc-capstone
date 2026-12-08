"""
Step 13c (v2) - Filing text ALONGSIDE the loan and fund features (2024-2026).

Step 16 tests text on its own over 2019-2026; this step adds the same text
features to the fund-level models of step 13 (same panel, same 10 test dates,
same walk-forward), so the question is: once loan roll-up, fund and market data
are known, does the latest 10-Q/10-K text add anything?

This comparison was added after the analysis plan (docs/analysis_plan_v2.md) was
fixed, so it is reported as an additional check, whatever the result.

Text features of a row = the latest 10-Q/10-K of that BDC filed BEFORE the
decision date (and for a quarter at most 200 days old).

Outputs: outputs/v2_table_text_fund.csv       AUC of every spec (BDC-cluster bootstrap)
         outputs/v2_table_text_fund_gain.csv  paired AUC gain from adding text
         outputs/v2_text_fund_oos.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from s05_models import ALL, forest, logit, walk_forward

warnings.filterwarnings("ignore")
TEXTF = ["is_10k", "finbert_neg", "finbert_share_neg", "d_finbert", "nonaccrual_cost", "d_nonaccrual",
         "kw_nonaccrual", "kw_amend", "kw_waiver", "kw_covenant", "kw_restruct", "kw_watch", "kw_pik", "kw_default"]
ROLL = ["roll_mk90", "roll_pik"]
PEERGAP = ["bdc_gap_peer", "bdc_hidden90", "bdc_peer_cov"]
TARGETS = ["y_nav", "y_mkt", "y_disc"]


def text_features():
    T = pd.read_csv(config.PROC / "text_features.csv", parse_dates=["period", "filed"])
    T = T.sort_values(["ticker", "period"]).drop_duplicates(["ticker", "period"])
    T["is_10k"] = T["form"].str.startswith("10-K").astype(float)
    g = T.groupby("ticker")
    gap = (T["period"] - g["period"].shift(1)).dt.days.between(80, 100)
    T["d_nonaccrual"] = np.where(gap, T["nonaccrual_cost"] - g["nonaccrual_cost"].shift(1), np.nan)
    T["d_finbert"] = np.where(gap, T["finbert_neg"] - g["finbert_neg"].shift(1), np.nan)
    return T


def attach_text(P, T):
    out = []
    for (tk, d), _ in P.groupby(["ticker", "date"]):
        k = T[(T["ticker"] == tk) & (T["filed"] < d)]
        if k.empty or (d - k.iloc[-1]["period"]).days > 200:
            continue
        r = k.iloc[-1]
        out.append({"ticker": tk, "date": d, "text_period": r["period"], **{c: r[c] for c in TEXTF}})
    return P.merge(pd.DataFrame(out), on=["ticker", "date"], how="left")


def cluster_boot(g, rng, cols=None, n=1000):
    """AUC (or paired AUC difference between two prob columns) with a BDC-cluster bootstrap."""
    y = g["y"].values
    idx = g.groupby("ticker").indices
    tk = list(idx)
    f = (lambda r: roc_auc_score(y[r], g["prob"].values[r])) if cols is None else \
        (lambda r: roc_auc_score(y[r], g[cols[0]].values[r]) - roc_auc_score(y[r], g[cols[1]].values[r]))
    bs = []
    for _ in range(n):
        r = np.concatenate([idx[k] for k in rng.choice(tk, len(tk))])
        if len(np.unique(y[r])) == 2:
            bs.append(f(r))
    return f(np.arange(len(y))), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    P = pd.read_csv(config.PROC / "panel_v2.csv", parse_dates=["date", "next_date", "nav_fwd_filed", "info_period"])
    P = attach_text(P, text_features())
    print(f"text attached to {P['finbert_neg'].notna().mean():.0%} of {len(P)} BDC-quarters")

    rf = [forest(l, f) for l in (5, 20) for f in (0.33, "sqrt")]
    lg = [logit(C) for C in (0.01, 0.1, 1.0)]
    specs = {
        "Text only (logit)": (TEXTF, lg),
        "Loan roll-up (logit)": (ROLL, lg),
        "Loan roll-up + text (logit)": (ROLL + TEXTF, lg),
        "Logit-L2 (v1 + peer)": (ALL + PEERGAP, lg),
        "Logit-L2 (v1 + peer + text)": (ALL + PEERGAP + TEXTF, lg),
        "Random forest (v1 + peer)": (ALL + PEERGAP, rf),
        "Random forest (v1 + peer + text)": (ALL + PEERGAP + TEXTF, rf),
    }
    preds = pd.concat([walk_forward(P, t, specs, verbose=False) for t in TARGETS], ignore_index=True)
    preds.to_csv(config.OUT / "v2_text_fund_oos.csv", index=False)

    rng = np.random.default_rng(config.RANDOM_SEED)
    rows = []
    for (t, m), g in preds.groupby(["target", "model"]):
        a, lo, hi = cluster_boot(g.reset_index(drop=True), rng)
        rows.append({"target": t, "model": m, "n": len(g), "events": int(g["y"].sum()), "auc": a,
                     "auc_lo": lo, "auc_hi": hi, "ap": average_precision_score(g["y"], g["prob"]),
                     "base_rate": g["y"].mean()})
    R = pd.DataFrame(rows)
    R.to_csv(config.OUT / "v2_table_text_fund.csv", index=False)
    print(R.round(3).to_string())

    pairs = [("Loan roll-up + text (logit)", "Loan roll-up (logit)"),
             ("Logit-L2 (v1 + peer + text)", "Logit-L2 (v1 + peer)"),
             ("Random forest (v1 + peer + text)", "Random forest (v1 + peer)")]
    gains = []
    for t in TARGETS:
        w = preds[preds["target"] == t].pivot_table(index=["ticker", "date"], columns="model", values="prob")
        y = preds[preds["target"] == t].drop_duplicates(["ticker", "date"]).set_index(["ticker", "date"])["y"]
        w = w.join(y).reset_index()
        for a, b in pairs:
            d, lo, hi = cluster_boot(w, rng, cols=(a, b))
            gains.append({"target": t, "with_text": a, "without_text": b, "auc_gain": d, "lo": lo, "hi": hi})
    G = pd.DataFrame(gains)
    G.to_csv(config.OUT / "v2_table_text_fund_gain.csv", index=False)
    print(G.round(3).to_string())


if __name__ == "__main__":
    main()
