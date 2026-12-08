"""
Step 1 - Parse loan-level holdings from the SEC "BDC Data Sets".

WHAT THIS DOES (plain language)
-------------------------------
Every quarter each BDC files a 10-Q or 10-K that lists every loan it owns
("schedule of investments"), with the loan's COST (what the BDC paid) and its
FAIR VALUE (what the BDC says it is worth today). Since late 2022 the SEC
publishes these numbers in machine-readable form, one zip file per quarter
(2022q4 ... 2025q4) or month (2026_01 ...).

For every filing we keep only the CURRENT-period position rows and save:
    adsh (filing id), cik (company id), filed (date the filing became public),
    period (quarter end), identifier (loan description), fair value, cost,
    principal, PIK rate.

The FILED date is what makes the study point-in-time: a number can only be
used by the model after the date the market could actually read it.

Output: data/processed/holdings_positions.csv.gz
"""
import io
import re
import sys
import zipfile

import pandas as pd

import config

RAW, OUT = config.RAW, config.PROC

# XBRL tags we need at the position (loan) level
POS_TAGS = {
    "InvestmentOwnedAtFairValue": "fv",
    "InvestmentOwnedAtCost": "cost",
    "InvestmentOwnedBalancePrincipalAmount": "principal",
    "InvestmentInterestRatePaidInKind": "pik_rate",
}
NUM_COLS = ["adsh", "tag", "version", "ddate", "qtrs", "uom", "segments",
            "dimn", "value", "footnote", "footlen"]


def read_tsv_lines(raw_bytes, ncols, keep=None):
    """Robust TSV reader: a few SEC rows contain stray tab characters inside
    free text, which breaks pandas. We split manually and, when a row has too
    many fields, glue the extra pieces back into the 'segments' text field.
    Rows that still cannot be repaired are counted and dropped."""
    text = raw_bytes.decode("latin1")
    lines = text.split("\n")
    header = lines[0].rstrip("\r").split("\t")
    rows, bad = [], 0
    for ln in lines[1:]:
        if not ln or (keep is not None and not keep(ln)):
            continue
        f = ln.rstrip("\r").split("\t")
        if len(f) == ncols:
            rows.append(f)
        elif len(f) > ncols and ncols == 11:
            # segments is field 6; the last 4 fields are dimn, value, footnote, footlen
            fixed = f[:6] + ["\t".join(f[6:len(f) - 4])] + f[-4:]
            rows.append(fixed)
        else:
            bad += 1
    return pd.DataFrame(rows, columns=header), bad


def read_sub(zf):
    """Submission table: one row per filing, with the public filing date."""
    name = [n for n in zf.namelist() if n.endswith("sub.tsv")][0]
    sub = pd.read_csv(io.BytesIO(zf.read(name)), sep="\t", dtype=str,
                      encoding="latin1", quoting=3, usecols=["adsh", "cik", "name", "form", "period", "filed", "fy", "fp"])
    return sub


def parse_zip(path):
    with zipfile.ZipFile(path) as zf:
        sub = read_sub(zf)
        # only periodic reports (10-Q, 10-K and their amendments)
        sub = sub[sub["form"].isin(["10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT"])]
        name = [n for n in zf.namelist() if n.endswith("num.tsv")][0]
        # pre-filter raw lines cheaply (saves memory): position rows of the tags we need
        keep = lambda ln: ln.split("\t", 2)[1] in POS_TAGS
        num, bad = read_tsv_lines(zf.read(name), 11, keep)
    num = num[num["tag"].isin(POS_TAGS)]
    num = num[num["adsh"].isin(sub["adsh"])]
    # keep only rows with at least one dimension (aggregate totals have none).
    # Which dimensional rows are individual positions is decided in step 2,
    # because BDCs use different XBRL axes to identify a loan.
    num = num[num["segments"].fillna("").str.len() > 0]
    num = num.merge(sub, on="adsh", how="inner")
    # keep CURRENT-period balances only (ddate == report period; qtrs 0 = point in time)
    num = num[(num["ddate"] == num["period"]) & (num["qtrs"] == "0")]
    # loan identifier text = the InvestmentIdentifierAxis member
    num["identifier"] = num["segments"].str.extract(r"InvestmentIdentifierAxis[^=]*=([^;]*)", expand=False)
    num["issuer_axis"] = num["segments"].str.extract(r"InvestmentIssuerNameAxis[^=]*=([^;]*)", expand=False)
    num["identifier"] = num["identifier"].fillna("")
    num["value"] = pd.to_numeric(num["value"], errors="coerce")
    num["field"] = num["tag"].map(POS_TAGS)
    # one row per filing x position (segments string identifies the position)
    wide = (num.pivot_table(index=["adsh", "cik", "name", "form", "period", "filed", "segments",
                                   "identifier"],
                            columns="field", values="value", aggfunc="first")
              .reset_index())
    issuer = num.groupby(["adsh", "segments"])["issuer_axis"].first().reset_index()
    wide = wide.merge(issuer, on=["adsh", "segments"], how="left")
    wide["source_zip"] = path.name
    return wide, bad


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    zips = sorted(RAW.glob("*_bdc.zip"))
    if not zips:
        sys.exit("No BDC zip files in data/raw. Run s00_download.py first.")
    frames = []
    for z in zips:
        w, bad = parse_zip(z)
        print(f"{z.name}: {w['adsh'].nunique():4d} filings, {len(w):7d} position rows, {bad} unparseable lines dropped")
        frames.append(w)
    allpos = pd.concat(frames, ignore_index=True)
    # The same filing can appear in two consecutive monthly/quarterly files; keep it once.
    allpos = allpos.drop_duplicates(subset=["adsh", "segments"])
    for c in ["fv", "cost", "principal", "pik_rate"]:
        if c not in allpos:
            allpos[c] = float("nan")
    allpos.to_csv(OUT / "holdings_positions.csv.gz", index=False, compression="gzip")
    print("saved", len(allpos), "rows")


if __name__ == "__main__":
    main()
