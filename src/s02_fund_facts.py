"""
Step 2 - Fund-level quarterly numbers from the SEC companyfacts API.

For each BDC and each quarter end we collect NAV per share, total assets,
liabilities, net assets, portfolio fair value and cost, and quarterly income
items (net investment income, total investment income, PIK income).

POINT-IN-TIME RULE: a value reported for a quarter can be revised in later
filings. We keep the FIRST value ever reported, together with the date it was
filed (`filed`). The model may only use it on or after that date.

FROZEN COPY: the companyfacts API is updated as funds file new reports, so a
later download gives a few extra rows. The table used in the paper is shipped
as data/raw/fund_quarterly_frozen.csv and is used by default, so a re-run
reproduces the paper exactly. Set REFRESH_FUNDS = True to rebuild it from a
fresh companyfacts download instead.

Output: data/processed/fund_quarterly.csv
"""
import json
import shutil

import numpy as np
import pandas as pd

import config

REFRESH_FUNDS = False
FROZEN = config.RAW / "fund_quarterly_frozen.csv"

FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT"}

# instant (balance-sheet) items: output name -> list of tags in priority order
INSTANT = {
    "nav_ps": ["NetAssetValuePerShare"],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "net_assets": ["AssetsNet"],      # gaps filled with assets - liabilities below
    "inv_fv": ["InvestmentOwnedAtFairValue"],
    "inv_cost": ["InvestmentOwnedAtCost"],
}
# flow (income-statement) items, converted to single-quarter amounts
FLOW = {
    "nii": ["NetInvestmentIncome", "InvestmentIncomeOperatingAfterExpenseAndTax", "InvestmentIncomeNet"],
    "total_inv_income": ["GrossInvestmentIncomeOperating", "InvestmentIncomeInterestAndDividend"],
    "pik_income": ["InterestIncomeOperatingPaidInKind", "PaidInKindInterest",
                   "InterestAndDividendIncomeOperatingPaidInKind"],
}


def facts_for(j, tag):
    """All 10-Q/10-K observations of one tag as a DataFrame (any unit)."""
    for tax in ("us-gaap", "dei"):
        node = j["facts"].get(tax, {}).get(tag)
        if node:
            rows = []
            for unit, arr in node["units"].items():
                for a in arr:
                    if a.get("form") in FORMS:
                        rows.append({**a, "unit": unit})
            df = pd.DataFrame(rows)
            if len(df):
                df["end"] = pd.to_datetime(df["end"])
                df["filed"] = pd.to_datetime(df["filed"])
                if "start" in df:
                    df["start"] = pd.to_datetime(df["start"])
                return df
    return pd.DataFrame()


def first_reported_instant(j, tags):
    """For each period end: the first value ever filed and its filing date.
    Tags are tried in priority order; a lower-priority tag only fills gaps."""
    out = None
    for tag in tags:
        df = facts_for(j, tag)
        if df.empty:
            continue
        df = df.sort_values(["end", "filed"]).groupby("end").first()[["val", "filed"]]
        out = df if out is None else out.combine_first(df)
    return out


def first_reported_quarterly_flow(j, tags):
    """Single-quarter flow amounts. Uses the 3-month figure when reported;
    for fiscal Q4 (10-K reports only the full year) it computes
    full year minus the 9-month year-to-date figure."""
    out = None
    for tag in tags:
        df = facts_for(j, tag)
        if df.empty or "start" not in df:
            continue
        df = df.dropna(subset=["start"])
        df["days"] = (df["end"] - df["start"]).dt.days
        first = df.sort_values("filed").groupby(["start", "end"]).first().reset_index()
        q = first[first["days"].between(80, 100)].set_index("end")[["val", "filed"]]
        q = q[~q.index.duplicated()]
        # derive Q4 = annual - 9M YTD (same fiscal-year start)
        ann = first[first["days"].between(350, 380)]
        ytd9 = first[first["days"].between(260, 290)]
        der = ann.merge(ytd9, on="start", suffixes=("_a", "_9"))
        der = der[der["end_a"] > der["end_9"]]
        der = pd.DataFrame({"end": der["end_a"], "val": der["val_a"] - der["val_9"],
                            "filed": der[["filed_a", "filed_9"]].max(axis=1)}).set_index("end")
        der = der[~der.index.duplicated()]
        merged = q.combine_first(der)
        out = merged if out is None else out.combine_first(merged)
    return out


def build_one(ticker, cik):
    j = json.load(open(config.RAW / "companyfacts" / f"CIK{cik:010d}.json"))
    cols = {}
    for name, tags in INSTANT.items():
        cols[name] = first_reported_instant(j, tags)
    for name, tags in FLOW.items():
        cols[name] = first_reported_quarterly_flow(j, tags)
    # NAV/share defines which quarter ends exist for this company
    base = cols["nav_ps"]
    if base is None:
        return pd.DataFrame()
    df = pd.DataFrame(index=base.index)
    df["nav_ps"] = base["val"]
    df["nav_filed"] = base["filed"]
    for name, s in cols.items():
        if name == "nav_ps":
            continue
        if s is None:
            df[name] = np.nan
            continue
        s = s.reindex(df.index)
        df[name] = s["val"]
        df[name + "_filed"] = s["filed"]
    # Net assets: we prefer assets minus liabilities from the same filing,
    # because several BDCs tag the "AssetsNet" item with the wrong scale
    # (e.g. 1,000x too large or too small). AssetsNet only fills gaps.
    a_l = df["assets"] - df["liabilities"]
    use = a_l.notna()
    df.loc[use, "net_assets"] = a_l[use]
    df.loc[use, "net_assets_filed"] = df.loc[use, ["assets_filed", "liabilities_filed"]].max(axis=1)
    df.loc[df["net_assets"] <= 0, "net_assets"] = np.nan
    # scale check: implied share count (net assets / NAV per share) more than
    # 20x away from the company's median -> a units error, set to missing
    shares = df["net_assets"] / df["nav_ps"]
    bad = (shares / shares.median()).sub(1).abs().gt(19) | (shares / shares.median()).lt(1 / 20)
    df.loc[bad, "net_assets"] = np.nan
    # keep only genuine quarter ends (month-end dates); drops odd dates such as
    # a NAV quoted "as of" a 10-K cover date
    df = df[df.index.is_month_end]
    df = df.reset_index().rename(columns={"end": "period"})
    df.insert(0, "ticker", ticker)
    df.insert(1, "cik", cik)
    return df


def adjust_for_splits(fund):
    """Put NAV per share on the post-split share basis that Yahoo uses for
    prices, so price-to-NAV and NAV changes are not distorted by a split.
    (1) Splits listed by Yahoo: NAVs first reported BEFORE the split date are
        divided by the split ratio (ratio 0.5 = 1-for-2 reverse split).
    (2) A NAV/share that jumps by a split-like factor (x2, x3, x4, x5, x10 or
        the inverse) in one quarter is treated as an unlisted split (e.g. a
        reverse split done at IPO, before Yahoo has prices); earlier NAVs are
        rescaled. The adjustment never changes a ratio the market saw at the
        time, because prices and NAV are rescaled together."""
    fund = fund.copy()
    fund["split_adjusted"] = False
    splits = pd.read_csv(config.RAW / "splits.csv", parse_dates=["date"])
    for _, s in splits.iterrows():
        m = (fund["ticker"] == s["ticker"]) & (fund["nav_filed"] < s["date"])
        fund.loc[m, "nav_ps"] = fund.loc[m, "nav_ps"] / s["ratio"]
        fund.loc[m, "split_adjusted"] = True
    for t, g in fund.groupby("ticker"):
        g = g.sort_values("period")
        jump = g["nav_ps"] / g["nav_ps"].shift(1)
        for idx, j in jump.items():
            for k in (2, 3, 4, 5, 10):
                for factor in (k, 1 / k):
                    if pd.notna(j) and abs(j / factor - 1) < 0.08:
                        earlier = (fund["ticker"] == t) & (fund["period"] < fund.loc[idx, "period"])
                        fund.loc[earlier, "nav_ps"] *= factor
                        fund.loc[earlier, "split_adjusted"] = True
                        print(f"  inferred split for {t} before {fund.loc[idx, 'period'].date()}: x{factor:.3g}")
    return fund


def main():
    if FROZEN.exists() and not REFRESH_FUNDS:
        shutil.copyfile(FROZEN, config.PROC / "fund_quarterly.csv")
        print("using the frozen fund table of the paper:", FROZEN.name)
        return
    frames = [build_one(t, c) for t, c in config.UNIVERSE.items()]
    fund = pd.concat(frames, ignore_index=True)
    fund = adjust_for_splits(fund)
    fund = fund[fund["period"] >= "2021-06-30"].sort_values(["ticker", "period"])
    fund.to_csv(config.PROC / "fund_quarterly.csv", index=False)
    print(fund.groupby("ticker").size().describe())
    print("share of non-missing values:\n", fund.notna().mean().round(2).to_string())


if __name__ == "__main__":
    main()
