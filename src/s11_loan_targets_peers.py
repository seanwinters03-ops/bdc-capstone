"""
Step 11 (v2) - Follow each loan into the next quarter (targets) and find the
SAME loan at OTHER BDCs (peer marks).

WHAT THIS DOES (plain language)
-------------------------------
* Same loan next quarter: same BDC + same loan key (step 10). That gives the
  two targets:
    y_pik   - the loan pays no PIK now and pays PIK next quarter
              (only where the BDC tags PIK in both filings, so a BDC that
              simply starts tagging PIK does not create fake events)
    y_mk90  - the loan is marked at 90%-150% of cost now and below 90% next quarter
* Same loan at other BDCs: same borrower name + same loan type, and the same
  maturity month when both filings show one. Only peer filings that were
  PUBLIC before our decision date (quarter end + 50 days) are used.
  Key feature: gap_peer = own mark - median peer mark. A positive gap means
  this BDC values the loan higher than other lenders do (possible smoothing).

Output: data/processed/loan_model_panel.csv.gz
"""
import numpy as np
import pandas as pd

import config


def main():
    L = pd.read_csv(config.PROC / "loan_panel.csv.gz", parse_dates=["period", "filed"], low_memory=False)
    L = L[L["is_debt"] & (L["cost"] > 0)].copy()
    L["mark"] = L["mark"].clip(0, 2)
    L["borrower"] = L["borrower"].fillna("")
    L["maturity"] = L["maturity"].fillna("")
    L["qn"] = L["period"].dt.year * 4 + L["period"].dt.quarter
    L["decision"] = L["period"] + pd.Timedelta(days=config.REBALANCE_LAG_DAYS)
    L = L.reset_index(drop=True)
    L["rid"] = L.index

    # ---------------- same loan, other quarters (same BDC) -----------------
    base = L[["cik", "key", "qn", "mark", "pik", "filing_pik_tagged", "filed"]]
    nxt = base.rename(columns={"mark": "mark_next", "pik": "pik_next",
                               "filing_pik_tagged": "tag_next", "filed": "filed_next"})
    nxt = nxt.assign(qn=nxt["qn"] - 1)
    L = L.merge(nxt, on=["cik", "key", "qn"], how="left")
    for lag in (1, 2):
        prv = base[["cik", "key", "qn", "mark"]].rename(columns={"mark": f"mark_l{lag}"})
        L = L.merge(prv.assign(qn=prv["qn"] + lag), on=["cik", "key", "qn"], how="left")
    L["d_mark_1q"] = L["mark"] - L["mark_l1"]
    L["d_mark_2q"] = L["mark"] - L["mark_l2"]
    L["age_q"] = L.groupby(["cik", "key"])["qn"].rank(method="first") - 1   # quarters seen before
    # years to maturity
    mat = pd.to_datetime(L["maturity"].where(L["maturity"] != "") + "-15", errors="coerce")
    L["yrs_to_mat"] = (mat - L["period"]).dt.days / 365.25

    # ---------------- targets ------------------------------------------------
    linked = L["mark_next"].notna()
    L["y_pik"] = np.where(linked & ~L["pik"].astype(bool) & L["filing_pik_tagged"].astype(bool)
                          & L["tag_next"].fillna(False).astype(bool),
                          L["pik_next"].fillna(False).astype(float), np.nan)
    L["y_mk90"] = np.where(linked & L["mark"].between(0.90, 1.50),
                           (L["mark_next"] < 0.90).astype(float), np.nan)

    # ---------------- peers: same loan at other BDCs ---------------------------
    P = L.loc[L["borrower"] != "", ["rid", "cik", "qn", "borrower", "family", "maturity",
                                     "mark", "pik", "filed", "decision"]]
    pairs = P.merge(P, on=["qn", "borrower", "family"], suffixes=("", "_p"))
    pairs = pairs[pairs["cik"] != pairs["cik_p"]]
    same_mat = (pairs["maturity"] == "") | (pairs["maturity_p"] == "") | (pairs["maturity"] == pairs["maturity_p"])
    pairs = pairs[same_mat & (pairs["filed_p"] < pairs["decision"])]      # point in time
    # one value per peer BDC (a peer can hold two pieces of the same loan)
    per_peer = pairs.groupby(["rid", "cik_p"]).agg(m=("mark_p", "median"), pk=("pik_p", "max")).reset_index()
    st = per_peer.groupby("rid").agg(n_peers=("cik_p", "nunique"), peer_med=("m", "median"),
                                     peer_min=("m", "min"), peer_max=("m", "max"),
                                     peer_any_pik=("pk", "max"))
    st["peer_any_below90"] = per_peer.assign(b=per_peer["m"] < 0.90).groupby("rid")["b"].max()
    L = L.merge(st, left_on="rid", right_index=True, how="left")
    L["n_peers"] = L["n_peers"].fillna(0)
    L["has_peer"] = (L["n_peers"] > 0).astype(float)
    L["gap_peer"] = L["mark"] - L["peer_med"]
    L["gap_peer_max"] = L["mark"] - L["peer_min"]          # distance to the most pessimistic lender
    # change in the peers' view since last quarter (same loan, same BDC)
    prev_peer = L[["cik", "key", "qn", "peer_med"]].rename(columns={"peer_med": "peer_med_l1"})
    L = L.merge(prev_peer.assign(qn=prev_peer["qn"] + 1), on=["cik", "key", "qn"], how="left")
    L["d_peer_med"] = L["peer_med"] - L["peer_med_l1"]
    for c in ["peer_any_pik", "peer_any_below90"]:
        L[c] = L[c].astype(float)

    # ---------------- BDC-level context (same filing) --------------------------
    g = L.groupby("adsh")
    L["bdc_below90"] = g.apply(lambda d: d.loc[d["mark"] < 0.9, "cost"].sum() / d["cost"].sum(),
                               include_groups=False).reindex(L["adsh"]).values
    L["bdc_pik_share"] = g.apply(lambda d: d.loc[d["pik"].astype(bool), "cost"].sum() / d["cost"].sum(),
                                 include_groups=False).reindex(L["adsh"]).values
    L["bdc_log_size"] = np.log(L["bdc_cost"])

    L.to_csv(config.PROC / "loan_model_panel.csv.gz", index=False, compression="gzip")

    print(f"debt loan-quarters: {len(L):,}; linked to next quarter: {linked.mean():.1%}")
    print(f"with >=1 peer BDC holding the same loan: {L['has_peer'].mean():.1%} "
          f"(median peers when present: {L.loc[L['has_peer'] == 1, 'n_peers'].median():.0f})")
    gp = L["gap_peer"].dropna()
    print("own mark - peer median: pctiles",
          gp.quantile([.05, .25, .5, .75, .95]).round(3).to_dict(), "| |gap|>5pts:", f"{(gp.abs() > .05).mean():.1%}")
    for y in ["y_pik", "y_mk90"]:
        s = L[y].dropna()
        print(f"{y}: {int(s.sum()):,} events / {len(s):,} rows ({s.mean():.2%})")
    print(L.groupby("period")[["y_pik", "y_mk90"]].agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
