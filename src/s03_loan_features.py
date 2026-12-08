"""
Step 3 - Turn loan-level holdings into one row of "loan-book health" features
per BDC filing.

THE PROBLEM: BDCs do not tag their loan lists in the same way. Most (84% of
filings) use one standard XBRL axis ("InvestmentIdentifierAxis") with one row
per loan, but some use issuer-name or other axes and also report SUBTOTALS
(e.g. all loans to one company, or all first-lien loans) next to the loans.

OUR RULE (simple and checkable):
  1. keep rows that have both fair value and cost, cost > 0;
  2. drop rows that are clearly aggregates (fair-value-hierarchy tables etc.);
  3. drop any row whose set of tags is a strict SUBSET of another row's set in
     the same filing - that row is a subtotal of more detailed rows - and
     subtotal lines written inside the loan list ("Total ...", or a heading
     such as "Debt Investments Automotive" that prefixes the loans below it);
  4. Rules 2-3 come in a few variants (see leaf_positions); for each filing
     we keep the variant whose positions reconcile best with the total below.
  5. CHECK: the fair values of the remaining rows must add up to 70%-130% of
     the BDC's total investments reported on its balance sheet. Filings that
     fail the check get missing loan features (we do not guess).

FEATURES (all cost-weighted, i.e. "what share of the money lent"):
  below80     share of portfolio cost in positions marked below 80% of cost
              (our stand-in for non-accruals, which are not tagged)
  below90     same with a 90% threshold (early stress)
  port_mark   total fair value / total cost (overall unrealised gain/loss)
  mark_disp   cost-weighted standard deviation of position marks (dispersion)
  pik_share   share of cost in positions paying some interest in kind (PIK)
  n_pos       number of positions; top10_conc = cost share of 10 largest

Output: data/processed/loan_features.csv  (one row per filing, with `filed`)
"""
import numpy as np
import pandas as pd

import config

AGG_AXES = ("FairValueByFairValueHierarchyLevelAxis", "FairValueByAssetClassAxis",
            "FairValueByMeasurementFrequencyAxis", "FairValueByMeasurementBasisAxis",
            "MeasurementInputTypeAxis", "ValuationApproachAndTechniqueAxis",
            "RangeAxis", "StatementScenarioAxis", "CashAndCashEquivalentsAxis",
            "SubsequentEventTypeAxis", "ConcentrationRiskTypeAxis",
            "ConcentrationRiskBenchmarkAxis")


# Axes that identify an individual position, in priority order. (Industry or
# debt-type axes are NOT used: their rows are category subtotals that can add
# up to the right total while hiding the loan-level detail.)
NAME_AXES = ("InvestmentIdentifierAxis", "InvestmentIssuerNameAxis", "PortfolioCompaniesAxis",
             "OwnershipAxis", "ScheduleOfEquityMethodInvestmentEquityMethodInvesteeNameAxis",
             "DebtInstrumentAxis")


def member_set(segments):
    """'AxisA(...)=X(...);AxisB(...)=Y;' -> frozenset{('AxisA','X'),('AxisB','Y')}"""
    parts = [p for p in str(segments).split(";") if "=" in p]
    out = set()
    for p in parts:
        axis, member = p.split("=", 1)
        out.add((axis.split("(")[0], member))
    return frozenset(out)


# Words that only describe CATEGORIES. A line made only of these words
# ("first lien secured debt", "investments and cash equivalents") is a heading
# or subtotal, not a loan.
GENERIC_WORDS = set("""investments investment in of and the debt equity first second lien
secured senior subordinated unsecured controlled control non affiliated affiliate
affiliates portfolio companies company securities cash equivalents total other
preferred common stock warrants warrant notes note loans loan before after fund
funds money market united states us u s government treasury bills structured
products term revolver revolving delayed draw unitranche net assets fair value
at cost value bonds bond""".split())


def normalise_ids(identifier):
    """Lower-case loan descriptions and strip '% of net assets' figures,
    dashes and punctuation, so headings and duplicates can be recognised."""
    x = identifier.fillna("").str.lower()
    x = x.str.replace(r"\(\)$", "", regex=True)
    x = x.str.replace(r"\(?-?\s*\d+(\.\d+)?\s*%\)?", " ", regex=True)   # "(57.90%)", "- 216.4%"
    x = x.str.replace(r"[^a-z0-9]+", " ", regex=True)
    return x.str.strip()


def leaf_positions(g, drop_jv=True, broad_total=False):
    """Apply rules 1-3 to one filing's rows."""
    g = g[(g["fv"].notna()) & (g["cost"].notna()) & (g["cost"] > 0)]
    g = g[~g["segments"].str.contains("|".join(AGG_AXES))]
    # rows describing the holdings of a joint venture / unconsolidated
    # subsidiary are that vehicle's loans, not the BDC's own positions
    # (some BDCs, however, tag ALL their own loans with a legal-entity axis,
    #  so the caller retries with drop_jv=False if the coverage check fails)
    if drop_jv:
        g = g[~g["segments"].str.contains("InvestmentCompanyNonconsolidatedSubsidiaryAxis|LegalEntityAxis")]
    if g.empty:
        return g
    sets = g["segments"].map(member_set).tolist()
    # inverted index: tag-member pair -> rows containing it
    postings = {}
    for i, st in enumerate(sets):
        for pair in st:
            postings.setdefault(pair, set()).add(i)
    keep = np.ones(len(sets), dtype=bool)
    for i, st in enumerate(sets):
        # rows that contain every pair of row i (always includes i itself)
        cands = set.intersection(*(postings[p] for p in st)) if st else set()
        if any(len(sets[j]) > len(st) for j in cands):
            keep[i] = False      # row i is a subtotal of a more detailed row
    g = g[keep]
    # Some BDCs put SUBTOTALS inside the identifier list itself, with names
    # like "Debt Investments Automotive" (prefix of each loan line below it)
    # or "Total Investments". Drop "total" lines (narrow rule, or - variant -
    # any line containing the word) and identifiers that are the beginning of
    # another identifier.
    ids = normalise_ids(g["identifier"])
    # "total ..." / "... total" lines; NOT loans whose text mentions e.g. "total coupon"
    if broad_total:
        is_total = ids.str.contains(r"\btotal\b")
    else:
        is_total = ids.str.match(r"^(?:total|subtotal)\b") | ids.str.contains(r"\b(?:sub)?total$") \
            | ids.str.contains(r"\btotal (?:investments|portfolio|debt|equity)\b")
    uniq = sorted(set(ids[ids != ""]))
    prefixes = {a for a, b in zip(uniq, uniq[1:]) if b.startswith(a + " ")}
    generic = ids.map(lambda t: bool(t) and set(t.split()) <= GENERIC_WORDS)
    g = g.assign(norm_id=ids)[~is_total & ~ids.isin(prefixes) & ~generic]
    # The same loan can be listed twice with slightly different wording
    # (e.g. with and without dashes); identical normalised text + identical
    # fair value and cost = one position.
    g = g.drop_duplicates(subset=["norm_id", "fv", "cost"])
    return g


def filing_features(g):
    w = g["cost"]
    mark = (g["fv"] / g["cost"]).clip(0, 2)
    tot = w.sum()
    f = {
        "n_pos": len(g),
        "pos_fv_total": g["fv"].sum(),
        "below80": w[mark < 0.80].sum() / tot,
        "below90": w[mark < 0.90].sum() / tot,
        "port_mark": g["fv"].sum() / tot,
        "mark_disp": np.sqrt(np.average((mark - np.average(mark, weights=w)) ** 2, weights=w)),
        "top10_conc": w.nlargest(10).sum() / tot,
    }
    pik = g["pik_rate"]
    f["pik_tagged"] = pik.notna().any()
    f["pik_share"] = w[pik.fillna(0) > 0].sum() / tot if f["pik_tagged"] else np.nan
    return pd.Series(f)


def main():
    h = pd.read_csv(config.PROC / "holdings_positions.csv.gz",
                    dtype={"cik": int, "period": str, "filed": str})
    cik2t = {v: k for k, v in config.UNIVERSE.items()}
    h = h[h["cik"].isin(cik2t)]
    h["identifier"] = h["identifier"].fillna("")
    fund = pd.read_csv(config.PROC / "fund_quarterly.csv", parse_dates=["period"])
    fund["key"] = fund["ticker"] + fund["period"].dt.strftime("%Y%m%d")
    total_inv = fund.set_index("key")["inv_fv"].fillna(fund.set_index("key")["assets"])
    rows = []
    for (adsh, cik, period, filed, form), g in h.groupby(["adsh", "cik", "period", "filed", "form"]):
        total = total_inv.get(cik2t[cik] + period, np.nan)
        chosen, leaves, cov = None, None, np.nan
        # try the position-identifying axes in priority order; use the first
        # one whose positions add up to the balance-sheet total (rule 4)
        for axis in NAME_AXES:
            sub = g[g["segments"].str.contains(axis + "(", regex=False)]
            if len(sub) < 5:
                continue
            # try the rule variants; keep the one whose positions reconcile best
            best = None
            for drop_jv in (True, False):
                for broad in (False, True):
                    lv = leaf_positions(sub, drop_jv, broad)
                    if len(lv) < 5:
                        continue
                    c = lv["fv"].sum() / total if total and total > 0 else np.nan
                    if chosen is None:
                        chosen, leaves, cov = axis, lv, c  # remember a fallback
                    if 0.70 <= c <= 1.30 and (best is None or abs(c - 1) < abs(best[1] - 1)):
                        best = (lv, c)
            if best is not None:
                chosen, leaves, cov = axis, best[0], best[1]
                break
        if leaves is None:
            continue
        s = filing_features(leaves)
        s["adsh"], s["ticker"], s["period"], s["filed"], s["form"] = adsh, cik2t[cik], period, filed, form
        s["axis_used"], s["coverage"] = chosen, cov
        rows.append(s)
    lf = pd.DataFrame(rows)
    lf["period"] = pd.to_datetime(lf["period"])
    lf["filed"] = pd.to_datetime(lf["filed"])

    # Point-in-time: if a period was filed twice (original + amendment) keep
    # the ORIGINAL filing (first filed), which is what the market saw first.
    lf = lf.sort_values("filed").drop_duplicates(["ticker", "period"], keep="first")

    # Rule 5: coverage check against balance-sheet total investments
    lf["loan_data_ok"] = lf["coverage"].between(0.70, 1.30)
    feat = ["below80", "below90", "port_mark", "mark_disp", "pik_share", "top10_conc", "n_pos"]
    lf.loc[~lf["loan_data_ok"], feat] = np.nan
    lf = lf.sort_values(["ticker", "period"])
    lf.to_csv(config.PROC / "loan_features.csv", index=False)

    print(f"{len(lf)} filings; coverage check passed for {lf['loan_data_ok'].mean():.1%}")
    print(lf.groupby("ticker")["loan_data_ok"].agg(["sum", "count"]).T.to_string())
    print(lf.groupby("axis_used")["loan_data_ok"].agg(["sum", "count"]))
    print(lf[feat + ["coverage"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
