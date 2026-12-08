"""
Step 0 - Download every raw input from free public sources.

Sources (all free, no API keys):
  1. SEC "BDC Data Sets" zip files (loan-level schedules of investments),
     https://www.sec.gov/data-research/sec-markets-data/bdc-data-sets
  2. SEC "companyfacts" API (fund-level numbers: NAV/share, assets, income,
     each with the date the filing became public), https://data.sec.gov
  3. Yahoo Finance via the yfinance package (daily dividend-adjusted prices
     for each BDC, the BIZD ETF, the HYG high-yield bond ETF and the VIX)
  4. FRED (3-month Treasury bill yield)

Downloaded files go to data/raw/. Files already present are not downloaded
again, so the step can be re-run safely. A frozen copy of the prices used in
the paper is shipped in data/raw/prices_adjclose.csv because Yahoo can revise
history; set REFRESH_PRICES = True to download fresh prices instead.
The fund-level table built from companyfacts is frozen the same way
(data/raw/fund_quarterly_frozen.csv, see s02_fund_facts.py).
"""
import re
import time

import pandas as pd
import requests

import config

REFRESH_PRICES = False
HEADERS = {"User-Agent": config.SEC_USER_AGENT}
BDC_PAGE = "https://www.sec.gov/data-research/sec-markets-data/bdc-data-sets"
# Only files published up to this month are used, so a later re-run sees the
# same data as the paper (the SEC adds new monthly files over time).
LAST_BDC_FILE = "2026_10_bdc.zip"


def get(url, **kw):
    """HTTP GET with polite retries (SEC allows max 10 requests/second)."""
    for attempt in range(5):
        r = requests.get(url, headers=HEADERS, timeout=120, **kw)
        if r.status_code == 200:
            time.sleep(0.15)
            return r
        time.sleep(2 ** attempt)
    r.raise_for_status()


def download_bdc_datasets():
    html = get(BDC_PAGE).text
    links = sorted(set(re.findall(r'href="([^"]+_bdc\.zip)"', html)))
    order = lambda u: u.split("/")[-1].replace("q", "_q")
    for link in links:
        name = link.split("/")[-1]
        if order(name) > order(LAST_BDC_FILE):
            continue
        dest = config.RAW / name
        if dest.exists():
            continue
        print("downloading", name)
        dest.write_bytes(get("https://www.sec.gov" + link).content)


def download_companyfacts():
    import s02_fund_facts
    if s02_fund_facts.FROZEN.exists() and not s02_fund_facts.REFRESH_FUNDS:
        print("companyfacts: frozen fund table shipped, no download needed")
        return
    folder = config.RAW / "companyfacts"
    folder.mkdir(exist_ok=True)
    for ticker, cik in config.UNIVERSE.items():
        dest = folder / f"CIK{cik:010d}.json"
        if dest.exists():
            continue
        print("companyfacts", ticker)
        dest.write_bytes(get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json").content)


def download_prices():
    """Two price files:
    prices_adjclose.csv - dividend-adjusted close (total return; used for returns)
    prices_close.csv    - actual traded close (used for price-to-NAV, because
                          the adjusted series is scaled down for past dividends)"""
    dest_adj, dest_raw = config.RAW / "prices_adjclose.csv", config.RAW / "prices_close.csv"
    if dest_adj.exists() and dest_raw.exists() and not REFRESH_PRICES:
        return
    import yfinance as yf
    tickers = [t for t in config.UNIVERSE] + [config.BENCHMARK_ETF, "HYG", "^VIX"]
    px = yf.download(tickers, start="2021-06-01", end="2026-11-21",
                     auto_adjust=False, progress=False)
    px["Adj Close"].to_csv(dest_adj)
    px["Close"].to_csv(dest_raw)
    missing = [t for t in tickers if px["Adj Close"][t].notna().sum() == 0]
    print("no Yahoo prices for:", missing)


def download_splits():
    """Stock splits (mostly reverse splits) - needed to put NAV per share on the
    same share basis as Yahoo's split-adjusted prices."""
    dest = config.RAW / "splits.csv"
    if dest.exists() and not REFRESH_PRICES:
        return
    import yfinance as yf
    rows = []
    for t in config.UNIVERSE:
        if t in config.DELISTED:
            continue
        for d, v in yf.Ticker(t).splits.items():
            if d.year >= 2021:
                rows.append((t, d.date(), v))
    pd.DataFrame(rows, columns=["ticker", "date", "ratio"]).to_csv(dest, index=False)


def download_fred():
    for sid in config.FRED_SERIES:
        dest = config.RAW / f"fred_{sid}.csv"
        if dest.exists():
            continue
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2021-01-01&coed=2026-11-20"
        dest.write_bytes(requests.get(url, timeout=60).content)


if __name__ == "__main__":
    download_bdc_datasets()
    download_companyfacts()
    download_prices()
    download_splits()
    download_fred()
    print("raw data ready in", config.RAW)
