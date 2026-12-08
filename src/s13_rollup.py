"""
Step 13 (v2) - From loans back to funds: does hidden loan-level stress predict
BDC outcomes, and can an investor use it?

1. Loan risk scores for EVERY loan of each test quarter (not only loans that
   can be followed into the next quarter, which would use future information),
   from the loan model "boosting with peers" trained walk-forward.
   roll_mk90 / roll_pik = cost-weighted average loan risk per BDC filing.
2. Peer-comparison features for every BDC filing (all quarters):
     bdc_gap_peer   cost-weighted average of (own mark - peers' median mark),
                    over loans that other BDCs also hold. > 0 = this BDC marks
                    shared loans HIGHER than other lenders (possible smoothing)
     bdc_hidden90   share of cost in loans this BDC still marks >= 90% while at
                    least one other BDC already marks the same loan < 90%
     bdc_peer_cov   share of cost in loans that other BDCs also hold
3. Fund targets: A (NAV drop > 5%), B (trail BIZD > 10 pp) from v1 and new
   C: price-to-NAV discount widens by more than 5 percentage points by the next
   decision date. Walk-forward exactly as v1, v1 features vs v1 + peer features.
4. Trading test as v1 (avoid riskiest 20%, 20 bp), and simple sorts on the
   hidden-stress measures.

Outputs: outputs/v2_*.csv, outputs/v2_fig_*.png
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score

import config
import plotstyle as ps
from plotstyle import plt
from s05_models import ALL, boosting, forest, logit, walk_forward
from s07_backtest import run, stats, target_weights
from s12_loan_models import BASE, PEER, add_macro

warnings.filterwarnings("ignore")
PEERGAP = ["bdc_gap_peer", "bdc_hidden90", "bdc_peer_cov"]
DISC_THRESHOLD = -0.05


def loan_scores(L):
    """Walk-forward 'boost with peers' scores for all loans of each test quarter."""
    dates = sorted(L["decision"].unique())
    rows = []
    for target in ["y_mk90", "y_pik"]:
        feats = BASE + PEER + (["pik"] if target == "y_mk90" else [])
        lab = L[L[target].notna()]
        for td in dates[6:]:
            tr = lab[lab["filed_next"] < td]
            te = L[L["decision"] == td]
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                               min_samples_leaf=100, l2_regularization=1.0,
                                               random_state=config.RANDOM_SEED).fit(tr[feats], tr[target])
            p = m.predict_proba(te[feats])[:, 1]
            if target == "y_pik":
                p = np.where(te["pik"].astype(bool), np.nan, p)    # onset risk only for non-PIK loans
            rows.append(pd.DataFrame({"cik": te["cik"].values, "period": te["period"].values,
                                      "cost": te["cost"].values, "target": target, "p": p}))
        print("scored", target, flush=True)
    S = pd.concat(rows)
    S = S.dropna(subset=["p"])
    S["pc"] = S["p"] * S["cost"]
    g = S.groupby(["cik", "period", "target"]).agg(pc=("pc", "sum"), c=("cost", "sum")).reset_index()
    g["roll"] = g["pc"] / g["c"]
    return g.pivot_table(index=["cik", "period"], columns="target", values="roll").rename(
        columns={"y_mk90": "roll_mk90", "y_pik": "roll_pik"}).reset_index()


def peer_features(L):
    def f(d):
        w = d["cost"]
        sh = d["has_peer"] == 1
        out = {"bdc_peer_cov": w[sh].sum() / w.sum()}
        out["bdc_gap_peer"] = np.average(d.loc[sh, "gap_peer"], weights=w[sh]) if sh.any() else np.nan
        hidden = sh & (d["mark"] >= 0.9) & (d["peer_any_below90"] == 1)
        out["bdc_hidden90"] = w[hidden].sum() / w.sum()
        return pd.Series(out)
    return L.groupby(["cik", "period"]).apply(f, include_groups=False).reset_index()


def load_loans():
    L = pd.read_csv(config.PROC / "loan_model_panel.csv.gz",
                    parse_dates=["period", "filed", "decision", "filed_next"], low_memory=False)
    for fam in ["first_lien", "second_lien", "unitranche", "subordinated"]:
        L["fam_" + fam] = (L["family"] == fam).astype(float)
    L["listed"] = L["listed"].astype(float)
    L["pik_rate"] = L["pik_rate"].fillna(0)
    L["pik"] = L["pik"].astype(float)
    return add_macro(L)


def main():
    cache = config.PROC / "bdc_peer_rollup.csv"
    if cache.exists():                       # loan scoring takes ~10 minutes; reuse if done
        feats_cached = pd.read_csv(cache, parse_dates=["period"])
        pf, rs = feats_cached.drop(columns=["roll_mk90", "roll_pik"]), feats_cached[["cik", "period", "roll_mk90", "roll_pik"]]
    else:
        L = load_loans()
        pf = peer_features(L)
        rs = loan_scores(L)
        pf.merge(rs, on=["cik", "period"], how="left").to_csv(cache, index=False)
    t2c = config.UNIVERSE
    panel = pd.read_csv(config.PROC / "panel.csv", parse_dates=["date", "next_date", "nav_fwd_filed",
                                                                "info_period"])
    panel["cik"] = panel["ticker"].map(t2c)
    feats = pf.merge(rs, on=["cik", "period"], how="left").rename(columns={"period": "info_period"})
    P = panel.merge(feats, on=["cik", "info_period"], how="left")
    # target C: discount widens by > 5 pp by the next decision date
    P = P.sort_values(["ticker", "date"])
    nxt = P[["ticker", "date", "p_nav"]].rename(columns={"date": "next_date", "p_nav": "p_nav_next"})
    P = P.merge(nxt, on=["ticker", "next_date"], how="left")
    P["disc_chg_fwd"] = P["p_nav_next"] - P["p_nav"]
    P["y_disc"] = np.where(P["disc_chg_fwd"].notna(), (P["disc_chg_fwd"] < DISC_THRESHOLD).astype(float), np.nan)
    P.to_csv(config.PROC / "panel_v2.csv", index=False)
    print("panel_v2:", len(P), "rows; peer features present:", P["bdc_gap_peer"].notna().mean().round(3),
          "; target C events:", int(P["y_disc"].sum()), "/", int(P["y_disc"].notna().sum()))

    # ---------------- walk-forward fund models ----------------
    specs = {
        "Base rate": (None, None),
        "Peer gap only": (["bdc_gap_peer"], [logit(1e6)]),
        "Hidden stress only": (["bdc_hidden90"], [logit(1e6)]),
        "Random forest (v1 features)": (ALL, [forest(l, f) for l in (5, 20) for f in (0.33, "sqrt")]),
        "Random forest (v1 + peer)": (ALL + PEERGAP, [forest(l, f) for l in (5, 20) for f in (0.33, "sqrt")]),
        "Logit-L2 (v1 features)": (ALL, [logit(C) for C in (0.01, 0.1, 1.0)]),
        "Logit-L2 (v1 + peer)": (ALL + PEERGAP, [logit(C) for C in (0.01, 0.1, 1.0)]),
        "Gradient boosting (v1 + peer)": (ALL + PEERGAP, [make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), boosting(d, lr))
                                                           for d in (2, 3) for lr in (0.03, 0.1)]),
    }
    preds = pd.concat([walk_forward(P, t, specs, verbose=False) for t in ["y_nav", "y_mkt", "y_disc"]],
                      ignore_index=True)
    preds.to_csv(config.OUT / "v2_fund_oos.csv", index=False)

    # standalone loan-roll-up scores on the same test rows (no fitting at fund level)
    test = P[P["date"].isin(preds["date"].unique())]
    for col in ["roll_mk90", "roll_pik", "bdc_hidden90", "bdc_gap_peer"]:
        for t in ["y_nav", "y_mkt", "y_disc"]:
            d = test.dropna(subset=[t])
            preds = pd.concat([preds, pd.DataFrame({"ticker": d["ticker"], "date": d["date"], "target": t,
                                                     "model": f"Score: {col}", "prob": d[col].fillna(d[col].median()),
                                                     "y": d[t]})], ignore_index=True)
    rng = np.random.default_rng(config.RANDOM_SEED)
    rows = []
    for (t, m), g in preds.groupby(["target", "model"]):
        y, s = g["y"].values, g["prob"].values
        tick = g["ticker"].unique(); idx = g.groupby("ticker").indices
        aucs = []
        for _ in range(1000):
            r = np.concatenate([idx[k] for k in rng.choice(tick, len(tick))])
            if len(np.unique(y[r])) == 2:
                aucs.append(roc_auc_score(y[r], s[r]))
        rows.append({"target": t, "model": m, "n": len(g), "events": int(y.sum()),
                     "auc": roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan,
                     "auc_lo": np.percentile(aucs, 2.5), "auc_hi": np.percentile(aucs, 97.5),
                     "ap": average_precision_score(y, s), "base_rate": y.mean()})
    T = pd.DataFrame(rows)
    T.to_csv(config.OUT / "v2_table_fund_models.csv", index=False)
    print(T.round(3).to_string())

    # ---------------- trading test ----------------
    adj = pd.read_csv(config.RAW / "prices_adjclose.csv", index_col=0, parse_dates=True)
    adj = adj.reindex(adj[config.BENCHMARK_ETF].dropna().index)
    tb = pd.read_csv(config.RAW / "fred_DGS3MO.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    tb = pd.to_numeric(tb, errors="coerce").reindex(adj.index).ffill() / 100 / 252
    nd = P.groupby("date")["next_date"].first()

    def schedule(target, model, rule, k=config.TOP_K_FRACTION):
        p = preds[(preds["target"] == target) & (preds["model"] == model)]
        out = []
        for d, g in p.groupby("date"):
            sc = g.set_index("ticker")["prob"] + 1e-12 * np.arange(len(g))
            out.append((d, nd[d], target_weights(sc, rule, k)))
        return out

    res, paths = [], {}
    strategies = [("Equal weight (all BDCs)", "y_mkt", "Random forest (v1 features)", "equal_weight"),
                  ("Avoid: RF v1 features (target B)", "y_mkt", "Random forest (v1 features)", "avoid"),
                  ("Avoid: RF v1 + peer (target B)", "y_mkt", "Random forest (v1 + peer)", "avoid"),
                  ("Avoid: RF v1 + peer (target C)", "y_disc", "Random forest (v1 + peer)", "avoid"),
                  ("Avoid: loan roll-up markdown risk", "y_mkt", "Score: roll_mk90", "avoid"),
                  ("Avoid: hidden stress", "y_mkt", "Score: bdc_hidden90", "avoid"),
                  ("Avoid: marks above peers", "y_mkt", "Score: bdc_gap_peer", "avoid"),
                  ("Long-short: loan roll-up markdown risk", "y_mkt", "Score: roll_mk90", "long_short"),
                  ("Long-short: hidden stress", "y_mkt", "Score: bdc_hidden90", "long_short")]
    for name, t, m, rule in strategies:
        r, to, drag = run(adj, tb, schedule(t, m, rule), config.TRANSACTION_COST_BPS)
        s = stats(r, tb); s.update({"strategy": name, "avg_turnover": to, "cost_drag": drag})
        res.append(s); paths[name] = (1 + r).cumprod()
    first = min(p.index[0] for p in paths.values()); last = max(p.index[-1] for p in paths.values())
    bz = adj.loc[first:last, config.BENCHMARK_ETF].pct_change().dropna()
    s = stats(bz, tb); s.update({"strategy": "BIZD ETF", "avg_turnover": 0, "cost_drag": 0})
    res.append(s); paths["BIZD ETF"] = (1 + bz).cumprod()
    B = pd.DataFrame(res)[["strategy", "ann_return", "ann_vol", "sharpe", "max_drawdown", "total_return",
                           "avg_turnover", "cost_drag"]]
    B.to_csv(config.OUT / "v2_table_backtest.csv", index=False)
    print(B.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name in ["Equal weight (all BDCs)", "Avoid: RF v1 + peer (target B)", "Avoid: loan roll-up markdown risk",
                 "Avoid: hidden stress", "BIZD ETF"]:
        ax.plot(paths[name].index, paths[name].values, label=name, lw=1.6)
    ax.set_ylabel("Growth of 1 (net of costs)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Trading test with loan-level signals (out of sample)")
    fig.tight_layout(); fig.savefig(config.OUT / "v2_fig_backtest.png", dpi=200)


if __name__ == "__main__":
    main()
