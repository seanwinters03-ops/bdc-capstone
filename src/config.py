"""
Central settings for the whole project. Every other script imports from here,
so a reader can see all key choices in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"            # tables and figures used in the paper
for _p in (RAW, PROC, OUT):
    _p.mkdir(parents=True, exist_ok=True)

# The SEC asks automated clients to identify themselves in the User-Agent.
# Give your e-mail in the SEC_CONTACT_EMAIL environment variable (the Colab
# notebook has a box for it), or write it here, before running the download step.
import os as _os
SEC_USER_AGENT = "BDC capstone research (academic use) " + (_os.environ.get("SEC_CONTACT_EMAIL") or "research@example.com")

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Universe: listed, credit-focused Business Development Companies (BDCs).
# ticker -> SEC CIK. Tickers are the PRIMARY common-stock ticker.
# Rule: every exchange-listed BDC that files loan-level XBRL data, EXCEPT
# equity/venture-equity vehicles (GAIN, RAND, EQS, SuRo/NSLR, RVII), NewtekOne
# (stopped being a BDC in Jan 2023) and AFCG (became a BDC only in 2026).
# BDCs that DELISTED during the sample (merged into peers) are kept so that the
# sample is not limited to survivors (see DELISTED below).
# ---------------------------------------------------------------------------
UNIVERSE = {
    "ARCC": 1287750, "BBDC": 1379785, "BCIC": 1372807, "BCSF": 1655050,
    "BXSL": 1736035, "CCAP": 1633336, "CGBD": 1544206, "CION": 1534254,
    "CSWC": 17313, "FDUS": 1513363, "FSK": 1422183, "GBDC": 1476765,
    "GECC": 1675033, "GLAD": 1143513, "GSBD": 1572694, "HTGC": 1280784,
    "HRZN": 1487428, "ICMB": 1578348, "KBDC": 1747172, "LIEN": 1843162,
    "MAIN": 1396440, "MFIC": 1278752, "MSDL": 1782524, "MSIF": 1535778,
    "NCDL": 1737924, "NMFC": 1496099, "OBDC": 1655888, "OCSL": 1414932,
    "OFS": 1487918, "OTF": 1747777, "OXSQ": 1259429, "PFX": 1490349,
    "PNNT": 1383414, "PFLT": 1504619, "PSBD": 1794776, "PSEC": 1287032,
    "RWAY": 1653384, "SAR": 1377936, "SCM": 1551901, "SLRC": 1418076,
    "TCPC": 1370755, "TPVG": 1580345, "TRIN": 1786108, "TSLX": 1508655,
    "WHF": 1552198,
    # delisted during the sample (all absorbed by peers through mergers)
    "BKCC": 1326003, "MRCC": 1512931, "LRFC": 1571329, "OBDE": 1807427,
}
DELISTED = {"BKCC", "MRCC", "LRFC", "OBDE"}

BENCHMARK_ETF = "BIZD"   # VanEck BDC Income ETF, the standard BDC index proxy

# FRED macro series (all public, no key needed through the CSV endpoint)
# (The ICE high-yield spread on FRED only goes back 3 years, so credit-market
#  stress is measured with the HYG ETF and the VIX from Yahoo instead.)
FRED_SERIES = {
    "DGS3MO": "tbill_3m",          # 3-month Treasury yield (%), proxy for floating base rate
}

# ---------------------------------------------------------------------------
# Timing of the study (all point-in-time)
# ---------------------------------------------------------------------------
# Decision ("rebalance") dates: 50 calendar days after each quarter end.
# By then nearly every 10-Q has been filed (deadline 40-45 days, so 50 days covers all 10-Qs). Q4 10-Ks can
# come later (deadline 60-90 days); any filing NOT yet public on the decision
# date is simply not used - the model sees the last filing it could have seen.
REBALANCE_LAG_DAYS = 50
FIRST_QUARTER_END = "2022-09-30"   # first quarter with loan-level XBRL data
LAST_QUARTER_END = "2026-06-30"    # last decision date whose next-quarter outcome is known

# ---------------------------------------------------------------------------
# Targets (two, weighted equally, modelled separately) - fixed BEFORE modelling
# ---------------------------------------------------------------------------
NAV_DROP_THRESHOLD = -0.05     # target A: next reported NAV/share falls by more than 5%
UNDERPERF_THRESHOLD = -0.10    # target B: stock trails BIZD by more than 10 pp over next holding period

# Loan-mark thresholds for the "marked well below cost" features
MARK_THRESHOLDS = (0.80, 0.90)

# Backtest settings
TRANSACTION_COST_BPS = 20      # one-way cost per unit of turnover (robustness: 10 and 40)
TOP_K_FRACTION = 0.20          # flag the riskiest 20% of BDCs each quarter
MIN_TRAIN_QUARTERS = 6         # walk-forward: first test quarter needs 6 quarters of history
