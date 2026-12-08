"""
Step 10 (v2) - Build the LOAN-QUARTER panel: one row per debt position per BDC
per quarter, for ALL BDCs in the SEC BDC Data Sets (listed and non-traded).

WHAT THIS DOES (plain language)
-------------------------------
1. For every filing, keep only real positions (subtotals removed with the same
   rules as step 3).
2. Read from each loan's description: the borrower's name, the type of loan
   (first lien, second lien, ...), the maturity date, and whether it pays PIK.
3. Give each loan a "key" (its description with interest rates removed) so the
   SAME loan can be found again in the same BDC's next filing.

Output: data/processed/loan_panel.csv.gz
"""
import re

import numpy as np
import pandas as pd

import config
from s03_loan_features import NAME_AXES, leaf_positions

QUARTER_ENDS = ("0331", "0630", "0930", "1231")

FAMILIES = [  # (family, regex) - first match wins
    ("second_lien", r"second lien|2nd lien|junior secured|last out"),
    ("unitranche", r"unitranche"),
    ("first_lien", r"first lien|1st lien|senior secured|first out|secured debt|senior loan|term loan|revolv|delayed draw"),
    ("subordinated", r"subordinated|mezzanine|unsecured|senior notes?|notes? due|bond"),
]
EQUITY = r"common|preferred|warrant|equity|units\b|membership|lp interest|llc interest|shares|class [a-z]\b|partnership interest"
DEBT_WORDS = r"lien|secured|unitranche|term loan|revolv|delayed draw|subordinated|mezzanine|notes?\b|loan|debt|bond"

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def loan_key(text):
    """Description with everything that changes every quarter removed
    (interest rates, percentages, stray numbers), so the same loan matches
    across quarters within one BDC."""
    s = str(text)
    s = re.sub(r"\(\d{10}-\d{2}-\d{6}\)", "", s)     # filing-specific XBRL namespaces
    s = re.sub(r"\(us-gaap/\d{4}\)", "", s)
    s = re.sub(r"\d+(\.\d+)?\s*%", "", s)
    s = re.sub(r"(coupon|interest rate|rate|cash|pik|all-in|total)[^,;]*?\d[\d.]*", "", s, flags=re.I)
    s = re.sub(r"\b\d+(\.\d+)?\b(?!/)", "", s)
    return re.sub(r"[^a-z0-9/]+", " ", s.lower()).strip()


def borrower(text):
    """Borrower name = start of the description, before the instrument words."""
    s = str(text)
    s = re.sub(r"^(investments? in )?(non-?controlled|controlled|affiliated|non-?affiliated)[^A-Z]*", "", s, flags=re.I)
    s = re.sub(r"^(debt investments|first lien secured debt|second lien secured debt|equity investments|"
               r"senior secured loans?|first lien debt|investments?)\s+", "", s, flags=re.I)
    s = re.split(r",|\(|\b(?:first lien|1st lien|second lien|2nd lien|senior secured|unitranche|term loan|"
                 r"revolv|delayed draw|subordinated|preferred|common|warrant|equity|notes?)\b", s, maxsplit=1,
                 flags=re.I)[0]
    s = re.sub(r"\b(inc|llc|l\.?p|corp|corporation|co|ltd|holdings?|parent|buyer|bidco|topco|midco|"
               r"intermediate|acquisition|the|dba|d/b/a)\b\.?", " ", s, flags=re.I)
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s if len(s) >= 4 else ""


def maturity_ym(text):
    """Maturity as 'YYYY-MM' from 'Maturity 11/8/2029', '11/2029', '11/08/29',
    'Nov 2029' or '2029-11-08'. Takes the LAST date in the text (acquisition
    dates usually come first)."""
    s = str(text)
    found = []
    for m in re.finditer(r"\b(\d{1,2})/(?:\d{1,2}/)?(\d{4}|\d{2})\b", s):
        mo, yr = int(m.group(1)), int(m.group(2))
        yr = yr + 2000 if yr < 100 else yr
        if 1 <= mo <= 12 and 2015 <= yr <= 2045:
            found.append((m.start(), f"{yr}-{mo:02d}"))
    for m in re.finditer(r"\b(20\d\d)-(\d\d)-\d\d\b", s):
        found.append((m.start(), f"{m.group(1)}-{m.group(2)}"))
    for m in re.finditer(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(?:\d{1,2},\s*)?(20\d\d)\b",
                         s, flags=re.I):
        found.append((m.start(), f"{m.group(2)}-{MONTHS[m.group(1).lower()]:02d}"))
    return max(found)[1] if found else ""


def family(text):
    t = str(text).lower()
    for fam, rx in FAMILIES:
        if re.search(rx, t):
            return fam
    return "other_debt"


def leaves_for_filing(g, total):
    """Same selection logic as step 3. With a balance-sheet total (listed BDCs)
    keep the variant that reconciles best; without one, the first workable one."""
    first = None
    for axis in NAME_AXES:
        sub = g[g["segments"].str.contains(axis + "(", regex=False)]
        if len(sub) < 5:
            continue
        best = None
        for drop_jv in (True, False):
            for broad in (False, True):
                lv = leaf_positions(sub, drop_jv, broad)
                if len(lv) < 5:
                    continue
                if first is None:
                    first = lv
                if total and total > 0:
                    c = lv["fv"].sum() / total
                    if 0.70 <= c <= 1.30 and (best is None or abs(c - 1) < abs(best[1] - 1)):
                        best = (lv, c)
        if best is not None:
            return best[0], best[1]
    return first, np.nan


def main():
    h = pd.read_csv(config.PROC / "holdings_positions.csv.gz",
                    dtype={"cik": int, "period": str, "filed": str}, low_memory=False)
    h = h[h["period"].str[4:].isin(QUARTER_ENDS)]
    h = h[h["period"].between(config.FIRST_QUARTER_END.replace("-", ""), "20260630")]
    h["identifier"] = h["identifier"].fillna("")
    # use the identifier text when present, otherwise the issuer member name
    issuer_txt = h["issuer_axis"].fillna("").str.replace(r"Member\(.*$", "", regex=True)
    issuer_txt = issuer_txt.str.replace(r"(?<=[a-z])(?=[A-Z])", " ", regex=True)
    h["desc"] = np.where(h["identifier"] != "", h["identifier"], issuer_txt)

    # only the FIRST filing per BDC and quarter (what the market saw first)
    first = h.groupby(["cik", "period"])["filed"].transform("min")
    h = h[h["filed"] == first]
    first_adsh = h.groupby(["cik", "period"])["adsh"].transform("min")
    h = h[h["adsh"] == first_adsh]

    fund = pd.read_csv(config.PROC / "fund_quarterly.csv", parse_dates=["period"])
    cik2t = {v: k for k, v in config.UNIVERSE.items()}
    fund["key"] = fund["ticker"] + fund["period"].dt.strftime("%Y%m%d")
    total_inv = fund.set_index("key")["inv_fv"].fillna(fund.set_index("key")["assets"])

    out = []
    for (adsh, cik, period, filed, name), g in h.groupby(["adsh", "cik", "period", "filed", "name"]):
        total = total_inv.get(cik2t.get(cik, "") + period, np.nan)
        lv, cov = leaves_for_filing(g, total)
        if lv is None:
            continue
        lv = lv.assign(coverage=cov, listed=cik in cik2t, ticker=cik2t.get(cik, ""))
        out.append(lv[["adsh", "cik", "name", "ticker", "listed", "period", "filed", "desc",
                       "segments", "cost", "fv", "principal", "pik_rate", "coverage"]])
    L = pd.concat(out, ignore_index=True)
    L["period"] = pd.to_datetime(L["period"])
    L["filed"] = pd.to_datetime(L["filed"])

    d = L["desc"].astype(str)
    is_equity = d.str.contains(EQUITY, case=False, regex=True) & ~d.str.contains(r"lien|secured|loan|note", case=False)
    L["is_debt"] = d.str.contains(DEBT_WORDS, case=False, regex=True) & ~is_equity
    L["family"] = d.map(family)
    L["borrower"] = d.map(borrower)
    L["maturity"] = d.map(maturity_ym)
    L["key"] = [loan_key(x if x else s) for x, s in zip(L["desc"], L["segments"])]
    L["mark"] = L["fv"] / L["cost"]
    L["pik"] = (L["pik_rate"].fillna(0) > 0) | d.str.contains(r"\bPIK\b", case=True)
    # does this filing tag PIK at all? (needed for a fair PIK-onset target)
    L["filing_pik_tagged"] = L.groupby("adsh")["pik"].transform("any")
    # BDC portfolio size and loan's share of it
    L["bdc_cost"] = L.groupby("adsh")["cost"].transform("sum")
    L["size_share"] = L["cost"] / L["bdc_cost"]
    # if the same key appears twice in one filing (e.g. two draws of one loan), add them up
    agg = {"cost": "sum", "fv": "sum", "principal": "sum", "pik_rate": "max", "pik": "max",
           "is_debt": "max", "size_share": "sum"}
    keep_first = ["name", "ticker", "listed", "filed", "desc", "family", "borrower", "maturity",
                  "coverage", "filing_pik_tagged", "bdc_cost", "adsh"]
    L = (L.groupby(["cik", "period", "key"], as_index=False)
          .agg({**agg, **{c: "first" for c in keep_first}}))
    L["mark"] = L["fv"] / L["cost"]
    L.to_csv(config.PROC / "loan_panel.csv.gz", index=False, compression="gzip")

    D = L[L["is_debt"]]
    print(f"all positions: {len(L):,}  debt positions: {len(D):,}  BDCs: {L['cik'].nunique()}  "
          f"listed BDCs: {L.loc[L['listed'], 'cik'].nunique()}")
    print("debt positions per quarter:\n", D.groupby("period").size().to_string())
    print("share with borrower name:", round((D["borrower"] != "").mean(), 3),
          " with maturity:", round((D["maturity"] != "").mean(), 3))
    print(D["family"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
