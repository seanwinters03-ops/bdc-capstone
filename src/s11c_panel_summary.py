"""
Step 11c (v2) - Small summary tables of the loan panel, for the manuscript,
the Limitations slide and the Colab walkthrough notebook (which can then show
them without the 100 MB loan panel).

Outputs: outputs/v2_table_panel_summary.csv  (size, linking breakdown, peers, events)
         outputs/v2_example_isagenix.csv     (every Isagenix position, all quarters, worked example)
"""
import numpy as np
import pandas as pd

import config


def main():
    L = pd.read_csv(config.PROC / "loan_model_panel.csv.gz", low_memory=False,
                    usecols=["cik", "name", "period", "qn", "desc", "key", "borrower", "family", "maturity", "mark",
                             "mark_next", "cost", "has_peer", "n_peers", "gap_peer", "peer_med", "y_mk90", "y_pik",
                             "listed", "decision"])
    L["borrower"] = L["borrower"].fillna("")
    linked = L["mark_next"].notna()
    last = L["qn"] >= L["cik"].map(L.groupby("cik")["qn"].max())
    held = set(zip(L["cik"], L["qn"], L["borrower"]))
    still = pd.Series([(c, q + 1, b) in held for c, q, b in zip(L["cik"], L["qn"], L["borrower"])], index=L.index)
    lost = ~linked & ~last
    rows = [
        ("loan-quarters (debt positions)", len(L)),
        ("BDCs", L["cik"].nunique()),
        ("quarter ends", f"{L['period'].min()[:10]} to {L['period'].max()[:10]}"),
        ("share at listed BDCs", L["listed"].astype(bool).mean()),
        ("followed to the next quarter (labelled)", linked.mean()),
        ("not followed: last quarter of the BDC, no next filing yet", (~linked & last).mean()),
        ("not followed: borrower still in next filing, description changed", (lost & still).mean()),
        ("not followed: borrower gone from next filing (repaid, sold, written off)", (lost & ~still).mean()),
        ("already below 90% of cost: followed loans", (L.loc[linked, "mark"] < 0.9).mean()),
        ("already below 90% of cost: lost loans (next filing exists)", (L.loc[lost, "mark"] < 0.9).mean()),
        ("descriptions with a maturity month", (L["maturity"].fillna("") != "").mean()),
        ("loan-quarters with at least one other holder", L["has_peer"].mean()),
        ("median number of other holders (when any)", L.loc[L["has_peer"] == 1, "n_peers"].median()),
        ("shared borrowers per quarter (median)", L[L["has_peer"] == 1].groupby("qn")["borrower"].nunique().median()),
        ("shared loans valued within 5 points of peers", (L["gap_peer"].dropna().abs() <= 0.05).mean()),
        ("markdown target: rows", int(L["y_mk90"].notna().sum())),
        ("markdown target: events", int(L["y_mk90"].sum())),
        ("PIK target: rows", int(L["y_pik"].notna().sum())),
        ("PIK target: events", int(L["y_pik"].sum())),
    ]
    S = pd.DataFrame(rows, columns=["measure", "value"])
    S.to_csv(config.OUT / "v2_table_panel_summary.csv", index=False)
    print(S.to_string())

    E = L[L["desc"].str.contains("isagenix", case=False, na=False)].copy()
    E = E[["cik", "name", "period", "desc", "borrower", "family", "maturity", "mark", "mark_next", "n_peers", "peer_med",
           "gap_peer", "decision"]].sort_values(["period", "name"])
    E.to_csv(config.OUT / "v2_example_isagenix.csv", index=False)
    print(E.groupby("period")["mark"].describe()[["count", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
