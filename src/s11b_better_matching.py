"""
Step 11b (v2, robustness) - BETTER MATCHING of the same loan across BDCs.

WHY
---
Step 11 matches loans across BDCs on the cleaned borrower name. Some BDCs put
category and industry words BEFORE the borrower's name, e.g. Crescent:
  "Investments United States Debt Investments Food & Staples Retailing
   Isagenix International, LLC ..."
which cleans to "united states debt investments food staples retailing
isagenix international" and never matches "isagenix international".

RULE (fixed before looking at any model result)
-----------------------------------------------
For each quarter, the dictionary of names = all cleaned borrower names in that
quarter that are SHORT (at most 5 words). A longer name is replaced by the
LONGEST dictionary name it ENDS with, after dropping trailing words such as
"investment type" (the category, country and industry words in front of the
name are dropped), if
  * that name has at least 2 words, or 1 word of at least 7 letters that at
    least 2 BDCs use as their full borrower name, and
  * the name is not made only of generic category/industry words and has no
    word such as "non", "affiliated", "investments", "issuer", "portfolio".
Everything else in step 11 is unchanged: same loan type, same maturity month
when both give one, peer filings public before the decision date. Loans that
are followed into the next quarter, and so the targets and the test sample,
do not change: only the peer features do.

Outputs: data/processed/loan_model_panel_m2.csv.gz
         outputs/v2_match_audit.csv (every name that was changed, for review)
"""
import re

import numpy as np
import pandas as pd

import config

MAX_SHORT = 5
# words that describe the category, country or industry, never a borrower on their own
GENERIC = set("""
non control controlled affiliate affiliated affiliates investment investments investmenttype issuer fund funds credit
portfolio debt secured senior first second lien loan loans term type asset assets united states kingdom canada
company companies services service software health care healthcare technology technologies hardware equipment
electronic electronics consumer industrials industrial financial financials finance insurance retailing retail food
staples media real estate management development professional commercial business supplies capital goods markets
products energy utilities chemicals materials transportation telecommunications communication communications
diversified it internet pharmaceuticals biotechnology life sciences providers equipment construction engineering
building machinery trading distributors automobile components household personal leisure hotels restaurants
entertainment aerospace defense containers packaging paper forest textiles apparel luxury goods education environmental
and of the other bank banks custody wholesale tools specialty green space new durables infrastructure electrical telecommunication cargo
freight logistics air marine road rail
""".split())
TRAIL = re.compile(r"\s+(investment ?type|investmenttype|asset type|type of investment)\b.*$")
BAD = re.compile(r"\b(non|ncna|affiliat\w*|investments?|investmenttype|inv|issuer|portfolio|type|securities|debt)\b")


def is_name(n, n_users):
    toks = n.split()
    if BAD.search(n) or all(t in GENERIC for t in toks):
        return False
    return len(toks) >= 2 or (len(n) >= 7 and n_users >= 2)


def better_names(L):
    """Return a Series of improved borrower names (same index as L): a long name
    is replaced by the longest short name of the same quarter found inside it."""
    out = L["borrower"].copy()
    nw = L["borrower"].str.split().str.len().fillna(0)
    for qn, g in L.groupby("qn"):
        short = g.loc[(nw[g.index] >= 1) & (nw[g.index] <= MAX_SHORT), ["borrower", "cik"]]
        users = short.groupby("borrower")["cik"].nunique()
        ok = {n for n, k in users.items() if is_name(n, k)}
        cache = {}
        for i in g.index[nw[g.index] > MAX_SHORT]:
            b = L.at[i, "borrower"]
            if b not in cache:
                core = TRAIL.sub("", b)                              # drop "... investment type" etc.
                toks, best = core.split(), None
                for n in range(min(MAX_SHORT, len(toks)), 0, -1):  # longest name the text ENDS with
                    c = " ".join(toks[-n:])
                    if c in ok:
                        best = c
                        break
                cache[b] = best
            if cache[b]:
                out.at[i] = cache[b]
    return out


def peer_features(L, name_col):
    P = L.loc[L[name_col] != "", ["rid", "cik", "qn", name_col, "family", "maturity", "mark", "pik", "filed",
                                  "decision"]].rename(columns={name_col: "bname"})
    pairs = P.merge(P, on=["qn", "bname", "family"], suffixes=("", "_p"))
    pairs = pairs[pairs["cik"] != pairs["cik_p"]]
    same_mat = (pairs["maturity"] == "") | (pairs["maturity_p"] == "") | (pairs["maturity"] == pairs["maturity_p"])
    pairs = pairs[same_mat & (pairs["filed_p"] < pairs["decision"])]
    per_peer = pairs.groupby(["rid", "cik_p"]).agg(m=("mark_p", "median"), pk=("pik_p", "max")).reset_index()
    st = per_peer.groupby("rid").agg(n_peers=("cik_p", "nunique"), peer_med=("m", "median"),
                                     peer_min=("m", "min"), peer_max=("m", "max"), peer_any_pik=("pk", "max"))
    st["peer_any_below90"] = per_peer.assign(b=per_peer["m"] < 0.90).groupby("rid")["b"].max()
    D = L.drop(columns=["n_peers", "peer_med", "peer_min", "peer_max", "peer_any_pik", "peer_any_below90",
                        "has_peer", "gap_peer", "gap_peer_max", "peer_med_l1", "d_peer_med"])
    D = D.merge(st, left_on="rid", right_index=True, how="left")
    D["n_peers"] = D["n_peers"].fillna(0)
    D["has_peer"] = (D["n_peers"] > 0).astype(float)
    D["gap_peer"] = D["mark"] - D["peer_med"]
    D["gap_peer_max"] = D["mark"] - D["peer_min"]
    prev = D[["cik", "key", "qn", "peer_med"]].rename(columns={"peer_med": "peer_med_l1"})
    D = D.merge(prev.assign(qn=prev["qn"] + 1), on=["cik", "key", "qn"], how="left")
    D["d_peer_med"] = D["peer_med"] - D["peer_med_l1"]
    for c in ["peer_any_pik", "peer_any_below90"]:
        D[c] = D[c].astype(float)
    return D


def main():
    L = pd.read_csv(config.PROC / "loan_model_panel.csv.gz", parse_dates=["period", "filed", "decision", "filed_next"],
                    low_memory=False)
    L["borrower"] = L["borrower"].fillna("")
    L["maturity"] = L["maturity"].fillna("")
    L["borrower_m2"] = better_names(L)
    changed = L["borrower_m2"] != L["borrower"]
    audit = L.loc[changed, ["name", "period", "desc", "borrower", "borrower_m2"]]
    audit.to_csv(config.OUT / "v2_match_audit.csv", index=False)
    D = peer_features(L, "borrower_m2")
    D.to_csv(config.PROC / "loan_model_panel_m2.csv.gz", index=False, compression="gzip")

    print(f"loan-quarters: {len(L):,}; names changed: {changed.mean():.1%} ({changed.sum():,})")
    print(f"with >=1 peer: old {L['has_peer'].mean():.1%} -> new {D['has_peer'].mean():.1%}")
    for nm, X in [("old", L), ("new", D)]:
        print(nm, "shared borrowers per quarter:",
              int(X[X["has_peer"] == 1].groupby("qn")["borrower_m2" if nm == "new" else "borrower"].nunique().median()))
    M = D[D["y_mk90"].notna()]
    print("markdown next qtr | another fund already <90%:",
          f"{M.loc[M['peer_any_below90'] == 1, 'y_mk90'].mean():.1%} vs no: {M.loc[M['peer_any_below90'] != 1, 'y_mk90'].mean():.1%}",
          f"(n with flag {int((M['peer_any_below90'] == 1).sum()):,})")
    gp = D["gap_peer"].dropna()
    print(f"|gap| <= 5 pts: {(gp.abs() <= .05).mean():.1%}")


if __name__ == "__main__":
    main()
