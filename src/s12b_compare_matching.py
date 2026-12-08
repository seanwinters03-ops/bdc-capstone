"""
Step 12b (v2, robustness) - Old matching (step 11) vs better matching (step 11b).

Same loans, same targets, same test quarters: only the peer features differ.
For each target and model "with peers" we compare the out-of-sample AUC and
average precision of the two versions, with a borrower-cluster bootstrap
(500 draws) of the difference. Also reports how many loans gain a peer, and
whether the newly matched pairs agree as often as the old ones (a check for
false matches: wrong matches would disagree more).

Output: outputs/v2_table_matching_compare.csv, outputs/v2_table_matching_stats.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config


def main():
    old = pd.read_csv(config.OUT / "v2_loan_oos.csv.gz")
    new = pd.read_csv(config.OUT / "v2_loan_oos_m2.csv.gz")
    rng = np.random.default_rng(config.RANDOM_SEED + 2)
    rows = []
    for t in ["y_mk90", "y_pik"]:
        for m in ["mark only", "logit base", "boost base", "logit with peers", "boost with peers"]:
            a = old[(old["target"] == t) & (old["model"] == m)]
            b = new[(new["target"] == t) & (new["model"] == m)]
            M = a.merge(b[["rid", "decision", "p", "has_peer"]], on=["rid", "decision"], suffixes=("_old", "_new"))
            for subset in ["all loans", "loans with a peer (new matching)"]:
                S = M if subset == "all loans" else M[M["has_peer_new"] == 1]
                y = S["y"].values
                cl = S["borrower"].where(S["borrower"].fillna("") != "", S["rid"].astype(str)).values
                groups = pd.Series(np.arange(len(y))).groupby(cl).indices
                keys = list(groups)
                po, pn = S["p_old"].values, S["p_new"].values
                d0 = roc_auc_score(y, pn) - roc_auc_score(y, po)
                a0 = average_precision_score(y, pn) - average_precision_score(y, po)
                ds, aps = [], []
                if m.endswith("with peers"):
                    for _ in range(500):
                        r = np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), len(keys))])
                        if len(np.unique(y[r])) < 2:
                            continue
                        ds.append(roc_auc_score(y[r], pn[r]) - roc_auc_score(y[r], po[r]))
                        aps.append(average_precision_score(y[r], pn[r]) - average_precision_score(y[r], po[r]))
                rows.append({"target": t, "model": m, "subset": subset, "n": len(S), "events": int(y.sum()),
                             "auc_old": roc_auc_score(y, po), "auc_new": roc_auc_score(y, pn), "auc_diff": d0,
                             "auc_lo": np.percentile(ds, 2.5) if ds else np.nan,
                             "auc_hi": np.percentile(ds, 97.5) if ds else np.nan,
                             "ap_old": average_precision_score(y, po), "ap_new": average_precision_score(y, pn),
                             "ap_diff": a0, "ap_lo": np.percentile(aps, 2.5) if aps else np.nan,
                             "ap_hi": np.percentile(aps, 97.5) if aps else np.nan})
    C = pd.DataFrame(rows)
    C.to_csv(config.OUT / "v2_table_matching_compare.csv", index=False)
    print(C.round(3).to_string())

    # matching statistics
    cols = ["rid", "qn", "borrower", "has_peer", "n_peers", "gap_peer", "peer_any_below90", "y_mk90", "mark"]
    Lo = pd.read_csv(config.PROC / "loan_model_panel.csv.gz", usecols=cols)
    Ln = pd.read_csv(config.PROC / "loan_model_panel_m2.csv.gz", usecols=cols + ["borrower_m2"])
    st = []
    for nm, X, bcol in [("old matching", Lo, "borrower"), ("better matching", Ln, "borrower_m2")]:
        Mk = X[X["y_mk90"].notna()]
        yes = Mk["peer_any_below90"] == 1
        st.append({"version": nm, "loan_quarters": len(X), "share_with_peer": X["has_peer"].mean(),
                   "median_peers": X.loc[X["has_peer"] == 1, "n_peers"].median(),
                   "shared_borrowers_per_qtr": X[X["has_peer"] == 1].groupby("qn")[bcol].nunique().median(),
                   "agree_within_5pts": (X["gap_peer"].dropna().abs() <= .05).mean(),
                   "md_rate_peer_cut": Mk.loc[yes, "y_mk90"].mean(), "md_rate_no_peer_cut": Mk.loc[~yes, "y_mk90"].mean(),
                   "n_peer_cut": int(yes.sum())})
    newly = Ln["has_peer"].eq(1) & Lo.set_index("rid").loc[Ln["rid"], "has_peer"].values.__eq__(0)
    g = Ln.loc[newly, "gap_peer"].dropna()
    st.append({"version": "only the newly matched loans", "loan_quarters": int(newly.sum()),
               "agree_within_5pts": (g.abs() <= .05).mean()})
    S = pd.DataFrame(st)
    S.to_csv(config.OUT / "v2_table_matching_stats.csv", index=False)
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
