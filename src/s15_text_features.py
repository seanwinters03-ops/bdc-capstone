"""
Step 15 (v2) - Turn each 10-Q / 10-K text into numbers.

For every filing (one per BDC per quarter, 2019-2026):
  nonaccrual_cost   non-accrual rate at amortized cost, read from sentences like
                    "investments on non-accrual status represented 2.3% and 0.9%
                    of total investments at amortized cost and fair value"
                    (0 when the filing says no loans are on non-accrual)
  kw_*              how often stress words appear, per 10,000 words:
                    non-accrual, amendment, waiver, covenant, restructur*,
                    watch list, PIK / payment-in-kind, default
  finbert_neg       FinBERT (a BERT language model trained on financial text,
                    ProsusAI/finbert) average P(negative) - P(positive) over up
                    to 60 sentences that talk about credit quality

Output: data/processed/text_features.csv
Run time: ~30-60 minutes on a laptop CPU (FinBERT is the slow part).
"""
import gzip
import re

import numpy as np
import pandas as pd

import config

KEYWORDS = {
    "kw_nonaccrual": r"non-?accrual",
    "kw_amend": r"\bamend(?:ment|ed)s?\b",
    "kw_waiver": r"\bwaiv(?:er|ed)s?\b",
    "kw_covenant": r"\bcovenants?\b",
    "kw_restruct": r"\brestructur\w*",
    "kw_watch": r"watch ?list",
    "kw_pik": r"\bPIK\b|payment[- ]in[- ]kind|paid[- ]in[- ]kind",
    "kw_default": r"\bdefault(?:s|ed)?\b",
}
CREDIT_SENT = re.compile(r"non-?accrual|credit quality|underperform|watch ?list|restructur|amendment|"
                         r"\bPIK\b|payment-in-kind|default|portfolio compan(?:y|ies).{0,40}(?:perform|stress|challeng)|"
                         r"internal (?:risk )?rating|grade [1-5]", re.I)
PCT = re.compile(r"(\d{1,2}(?:\.\d+)?)\s?%")


SENT_SPLIT = re.compile(r"(?<=[a-z0-9\)%])\s*\.\s+(?=[A-Z])")


def nonaccrual_rate(t, period=None):
    """Non-accrual rate at (amortized) cost for the report date, read sentence by
    sentence. First pass: sentences that name the report date ('As of June 30,
    2019'), so comparatives and older history are skipped; second pass: any."""
    sents = [s for s in SENT_SPLIT.split(t) if re.search(r"non-?accrual", s, re.I) and len(s) < 800]
    date_txt = None
    if period is not None:
        p = pd.Timestamp(period)
        date_txt = re.compile(p.strftime("%B") + r"\s+" + str(p.day) + r"\s*,\s*" + str(p.year))
    for strict in ([True, False] if date_txt is not None else [False]):
        for s in sents:
            if strict and not date_txt.search(s):
                continue
            sl = s.lower()
            if re.search(r"\bjv\b|joint venture|senior loan fund|\bslf\b|lending program|subsidiar", sl):
                continue                       # statements about a joint venture, not the BDC itself
            if re.search(r"\b(?:we|the company|the fund)\b (?:had|have|has|did not have) (?:no|zero|any) "
                         r"(?:investments|loans|debt investments|portfolio companies|positions)[^.]{0,40}non-?accrual"
                         r"|there (?:were|are) no (?:investments|loans|debt investments|portfolio companies)[^.]{0,40}non-?accrual",
                         sl):
                return 0.0
            if "cost" in sl and ("total" in sl or "portfolio" in sl or "investments" in sl):
                pos = re.search(r"non-?accrual", s, re.I).start()
                pc = PCT.findall(s[max(0, pos - 120):])     # numbers near the words, not a table before them
                if pc and float(pc[0]) <= 40:
                    return float(pc[0]) / 100
    return np.nan


def mdna_start(t, form):
    """Start of Management's Discussion and Analysis (Item 2 of a 10-Q, Item 7 of a
    10-K). The first match is usually the table of contents, so take the second.
    Without this, 10-K risk-factor boilerplate dominates and every Q4 looks gloomy."""
    item = "7" if str(form).startswith("10-K") else "2"
    hits = [m.start() for m in re.finditer(r"item\s*" + item + r"\.?\s*management.s discussion", t, re.I)]
    return hits[1] if len(hits) >= 2 else (hits[0] if hits else 0)


def sentences(t, n=60):
    out = []
    for s in re.split(r"(?<=[a-z0-9\)])\.\s+(?=[A-Z])", t):
        if 60 < len(s) < 600 and CREDIT_SENT.search(s) and not re.search(r"\d{3},\d{3}.*\d{3},\d{3}", s):
            out.append(s)
        if len(out) >= n:
            break
    return out


def main():
    from transformers import pipeline
    clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True,
                   max_length=128, device=-1)
    idx = pd.read_csv(config.RAW / "text_index.csv")
    rows = []
    for i, r in idx.iterrows():
        fn = config.RAW / "text" / r["file"]
        if not fn.exists():
            continue
        t = gzip.open(fn, "rt", encoding="utf-8").read()
        words = max(len(t.split()), 1)
        f = {"ticker": r["ticker"], "period": r["period"], "form": r["form"], "filed": r["filed"],
             "n_words": words, "nonaccrual_cost": nonaccrual_rate(t, r["period"])}
        for k, rx in KEYWORDS.items():
            f[k] = len(re.findall(rx, t, flags=re.I)) / words * 1e4
        sents = sentences(t[mdna_start(t, r["form"]):])
        if sents:
            scores = clf(sents, batch_size=16)
            neg = [{d["label"]: d["score"] for d in s} for s in scores]
            f["finbert_neg"] = float(np.mean([d["negative"] - d["positive"] for d in neg]))
            f["finbert_share_neg"] = float(np.mean([d["negative"] > 0.5 for d in neg]))
        f["n_sent"] = len(sents)
        rows.append(f)
        if i % 10 == 0:
            print(i, "/", len(idx), flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(config.PROC / "text_features.csv", index=False)
    print(T.describe().round(3).to_string())
    print("non-accrual rate found in", T["nonaccrual_cost"].notna().mean().round(3), "of filings")


if __name__ == "__main__":
    main()
