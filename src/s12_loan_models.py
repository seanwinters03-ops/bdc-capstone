"""
Step 12 (v2) - Loan-level early-warning models, walk-forward.

For each test quarter (from the 7th quarter on) we train on loan-quarters whose
outcome (the next filing) was PUBLIC before the test decision date, then predict
every loan in the test quarter. Two targets (y_pik, y_mk90), two model types
(logistic regression, gradient boosting), each WITH and WITHOUT the peer
features (how other BDCs mark the same loan). Baselines: own mark only, and own
mark + its recent change.

Outputs: outputs/v2_loan_oos.csv.gz (predictions), outputs/v2_table_loan_models.csv,
         outputs/v2_table_loan_peer_gain.csv (clustered bootstrap of the peer gain)
         outputs/v2_table_loan_vs_mark.csv (clustered bootstrap: each model vs the current mark)
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from s05_models import Winsorizer

warnings.filterwarnings("ignore")

LOAN = ["mark", "d_mark_1q", "d_mark_2q", "pik_rate", "yrs_to_mat", "size_share", "age_q",
        "fam_first_lien", "fam_second_lien", "fam_unitranche", "fam_subordinated", "listed"]
BDC = ["bdc_below90", "bdc_pik_share", "bdc_log_size"]
MACRO = ["hyg_3m", "vix", "tbill"]
PEER = ["has_peer", "n_peers", "gap_peer", "gap_peer_max", "peer_min", "peer_any_below90",
        "peer_any_pik", "d_peer_med"]
BASE = LOAN + BDC + MACRO
FULL = BASE + PEER
TOP_FRAC = 0.05          # precision among the 5% riskiest loans
SUF = os.environ.get("MATCH", "")   # "_m2" = better cross-BDC matching (step 11b), robustness run


def add_macro(L):
    px = pd.read_csv(config.RAW / "prices_adjclose.csv", index_col=0, parse_dates=True)
    tb = pd.read_csv(config.RAW / "fred_DGS3MO.csv", index_col=0, parse_dates=True).iloc[:, 0]
    tb = pd.to_numeric(tb, errors="coerce").dropna()
    rows = []
    for d in sorted(L["decision"].unique()):
        d = pd.Timestamp(d)
        hist = px[px.index < d]
        h = hist["HYG"].dropna()
        rows.append({"decision": d, "hyg_3m": h.iloc[-1] / h.iloc[-64] - 1,
                     "vix": hist["^VIX"].dropna().iloc[-1], "tbill": tb[tb.index < d].iloc[-1]})
    return L.merge(pd.DataFrame(rows), on="decision", how="left")


def models():
    lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), Winsorizer(),
                       StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                        min_samples_leaf=100, l2_regularization=1.0,
                                        random_state=config.RANDOM_SEED)
    return {"logit": lr, "boost": gb}


def simple_logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


def top_precision(y, p, frac=TOP_FRAC):
    k = max(1, int(round(frac * len(p))))
    idx = np.argsort(-p)[:k]
    return y[idx].mean()


def main():
    L = pd.read_csv(config.PROC / f"loan_model_panel{SUF}.csv.gz", parse_dates=["period", "filed", "decision",
                                                                      "filed_next"], low_memory=False)
    for f in ["first_lien", "second_lien", "unitranche", "subordinated"]:
        L["fam_" + f] = (L["family"] == f).astype(float)
    L["listed"] = L["listed"].astype(float)
    L["pik_rate"] = L["pik_rate"].fillna(0)
    L = add_macro(L)

    dates = sorted(L["decision"].unique())
    test_dates = dates[6:]
    out = []
    reuse = (config.OUT / f"v2_loan_oos{SUF}.csv.gz").exists() and os.environ.get("REUSE") == "1"
    for target in ([] if reuse else ["y_pik", "y_mk90"]):
        D = L[L[target].notna()]
        feats_base = BASE + (["pik"] if target == "y_mk90" else [])
        D = D.assign(pik=D["pik"].astype(float))
        specs = {"mark only": ["mark"], "mark + change": ["mark", "d_mark_1q", "d_mark_2q"]}
        for td in test_dates:
            tr = D[D["filed_next"] < td]                     # labels public before the test date
            te = D[D["decision"] == td]
            if te.empty or tr[target].sum() < 20:
                continue
            res = te[["rid", "cik", "borrower", "decision", "has_peer", "cost", "listed", target]].copy()
            for name, cols in specs.items():
                m = simple_logit().fit(tr[cols], tr[target])
                res[name] = m.predict_proba(te[cols])[:, 1]
            for mname, m in models().items():
                for fs_name, cols in [("base", feats_base), ("with peers", feats_base + PEER)]:
                    mm = m.fit(tr[cols], tr[target])
                    res[f"{mname} {fs_name}"] = mm.predict_proba(te[cols])[:, 1]
            res = res.melt(id_vars=["rid", "cik", "borrower", "decision", "has_peer", "cost", "listed", target],
                           var_name="model", value_name="p").rename(columns={target: "y"})
            res["target"] = target
            out.append(res)
            print(target, pd.Timestamp(td).date(), f"train {len(tr):,} ({int(tr[target].sum())} ev)",
                  f"test {len(te):,} ({int(te[target].sum())} ev)", flush=True)
    if reuse:   # REUSE=1 skips refitting and re-evaluates saved predictions
        O = pd.read_csv(config.OUT / f"v2_loan_oos{SUF}.csv.gz", parse_dates=["decision"])
    else:
        O = pd.concat(out, ignore_index=True)
        O.to_csv(config.OUT / f"v2_loan_oos{SUF}.csv.gz", index=False, compression="gzip")

    rows = []
    for (t, m), g in O.groupby(["target", "model"]):
        for subset, gg in [("all loans", g), ("loans with peers", g[g["has_peer"] == 1])]:
            y, p = gg["y"].values, gg["p"].values
            rows.append({"target": t, "model": m, "subset": subset, "n": len(gg), "events": int(y.sum()),
                         "auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                         "base_rate": y.mean(), "prec_top5": top_precision(y, p)})
    T = pd.DataFrame(rows)
    T.to_csv(config.OUT / f"v2_table_loan_models{SUF}.csv", index=False)
    print(T.round(3).to_string())

    # clustered bootstrap (by borrower) of the gain from peer features
    rng = np.random.default_rng(config.RANDOM_SEED)
    gains = []
    for t in ["y_pik", "y_mk90"]:
        for mname in ["logit", "boost"]:
            for subset in ["all loans", "loans with peers"]:
                a = O[(O["target"] == t) & (O["model"] == f"{mname} base")]
                b = O[(O["target"] == t) & (O["model"] == f"{mname} with peers")]
                M = a.merge(b[["rid", "decision", "p"]], on=["rid", "decision"], suffixes=("_a", "_b"))
                if subset != "all loans":
                    M = M[M["has_peer"] == 1]
                M["cl"] = M["borrower"].where(M["borrower"].fillna("") != "", M["rid"].astype(str))
                groups = M.groupby("cl").indices
                keys = list(groups)
                d0 = roc_auc_score(M["y"], M["p_b"]) - roc_auc_score(M["y"], M["p_a"])
                pr0 = average_precision_score(M["y"], M["p_b"]) - average_precision_score(M["y"], M["p_a"])
                ds, prs = [], []
                for _ in range(500):
                    idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
                    s = M.iloc[idx]
                    if s["y"].nunique() < 2:
                        continue
                    ds.append(roc_auc_score(s["y"], s["p_b"]) - roc_auc_score(s["y"], s["p_a"]))
                    prs.append(average_precision_score(s["y"], s["p_b"]) - average_precision_score(s["y"], s["p_a"]))
                gains.append({"target": t, "model": mname, "subset": subset, "auc_gain": d0,
                              "auc_ci_lo": np.percentile(ds, 2.5), "auc_ci_hi": np.percentile(ds, 97.5),
                              "pr_gain": pr0, "pr_ci_lo": np.percentile(prs, 2.5), "pr_ci_hi": np.percentile(prs, 97.5)})
    G = pd.DataFrame(gains)
    G.to_csv(config.OUT / f"v2_table_loan_peer_gain{SUF}.csv", index=False)
    print(G.round(4).to_string())

    # clustered bootstrap (by borrower): each model against the "mark only" benchmark, all test loans
    rng = np.random.default_rng(config.RANDOM_SEED + 1)
    vs = []
    for t in ["y_mk90", "y_pik"]:
        W = O[O["target"] == t].pivot_table(index=["rid", "decision"], columns="model", values="p")
        info = O[O["target"] == t].drop_duplicates(["rid", "decision"]).set_index(["rid", "decision"]).loc[W.index]
        y = info["y"].values
        cl = info["borrower"].where(info["borrower"].fillna("") != "", info.index.get_level_values(0).astype(str))
        groups = pd.Series(np.arange(len(y))).groupby(cl.values).indices
        keys = list(groups)
        draws = [np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), len(keys))]) for _ in range(500)]
        b = W["mark only"].values
        for m in [c for c in W.columns if c != "mark only"]:
            a = W[m].values
            d0 = roc_auc_score(y, a) - roc_auc_score(y, b)
            p0 = average_precision_score(y, a) - average_precision_score(y, b)
            ds = [roc_auc_score(y[r], a[r]) - roc_auc_score(y[r], b[r]) for r in draws]
            ps = [average_precision_score(y[r], a[r]) - average_precision_score(y[r], b[r]) for r in draws]
            vs.append({"target": t, "model": m, "benchmark": "mark only", "auc_gain": d0,
                       "auc_ci_lo": np.percentile(ds, 2.5), "auc_ci_hi": np.percentile(ds, 97.5),
                       "ap_gain": p0, "ap_ci_lo": np.percentile(ps, 2.5), "ap_ci_hi": np.percentile(ps, 97.5)})
    V = pd.DataFrame(vs)
    V.to_csv(config.OUT / f"v2_table_loan_vs_mark{SUF}.csv", index=False)
    print(V.round(4).to_string())


if __name__ == "__main__":
    main()
