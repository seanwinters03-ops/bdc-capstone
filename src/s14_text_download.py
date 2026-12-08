"""
Step 14 (v2) - Download the TEXT of every 10-Q and 10-K filed by the listed BDCs
for quarter ends 2019-03-31 to 2026-06-30 (free, from SEC EDGAR).

The text goes back before the structured loan data (late 2022), so it covers
the 2020 COVID shock. Each document is stripped of HTML and saved as a
compressed text file in data/raw/text/<ticker>_<period>_<form>.txt.gz

Run time: about 20-30 minutes (the SEC allows ~10 requests per second; we use fewer).
"""
import gzip
import html
import re
import time

import pandas as pd
import requests

import config

H = {"User-Agent": config.SEC_USER_AGENT}
OUT = config.RAW / "text"
OUT.mkdir(parents=True, exist_ok=True)


def get(url, tries=4):
    for i in range(tries):
        try:
            r = requests.get(url, headers=H, timeout=60)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    return None


def filings(cik):
    j = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    blocks = [j["filings"]["recent"]]
    for f in j["filings"].get("files", []):
        r = get("https://data.sec.gov/submissions/" + f["name"])
        if r is not None:
            blocks.append(r.json())
    rows = []
    for b in blocks:
        rows += [dict(zip(b.keys(), v)) for v in zip(*b.values())]
    df = pd.DataFrame(rows)
    df = df[df["form"].isin(["10-Q", "10-K"])]
    return df


def to_text(raw):
    t = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    t = re.sub(r"(?s)<ix:header>.*?</ix:header>", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", html.unescape(t)).strip()


def main():
    log = []
    for ticker, cik in config.UNIVERSE.items():
        try:
            df = filings(cik)
        except Exception as e:      # noqa: BLE001
            print(ticker, "submissions failed", e)
            continue
        df = df[(df["reportDate"] >= "2019-03-31") & (df["reportDate"] <= "2026-06-30")]
        df = df.sort_values("filingDate").drop_duplicates("reportDate", keep="first")   # original filing
        for _, r in df.iterrows():
            fn = OUT / f"{ticker}_{r['reportDate']}_{r['form']}.txt.gz"
            log.append({"ticker": ticker, "period": r["reportDate"], "form": r["form"],
                        "filed": r["filingDate"], "file": fn.name})
            if fn.exists():
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{r['accessionNumber'].replace('-', '')}/{r['primaryDocument']}"
            resp = get(url)
            time.sleep(0.15)
            if resp is None:
                print("failed", url)
                continue
            with gzip.open(fn, "wt", encoding="utf-8") as f:
                f.write(to_text(resp.text))
        print(ticker, len(df), "filings", flush=True)
    pd.DataFrame(log).to_csv(config.RAW / "text_index.csv", index=False)


if __name__ == "__main__":
    main()
