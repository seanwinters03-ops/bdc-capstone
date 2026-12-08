# Analysis plan (fixed before any model was trained)

Written 2026-11-23, after the data panel was built and checked, and **before** any
model was fitted or any out-of-sample result was looked at. Any deviation from
this plan is reported in the paper as a deviation.

## Question
Can loan-level fair-value marks in BDC filings, combined with standard fund and
market data, give an early warning of (A) a NAV/share drop of more than 5% in the
next reported quarter and (B) the stock trailing the BIZD ETF by more than 10
percentage points over the next quarter, better than simple baselines?

## Sample
Listed credit BDCs, 16 quarterly decision dates (Nov 2022 to Aug 2026), each
50 days after a calendar quarter end. Features use only filings with a filing
date strictly before the decision date and prices up to the previous close.

## Validation
Expanding-window walk-forward. First test date = 7th decision date (May 2024),
so 10 test quarters. A training row is used only if its label was publicly
known before the test date (target A: next NAV filing date < test date;
target B: next decision date <= test date). Hyper-parameters are tuned inside
each training window with an inner walk-forward (the last 3 training dates as
validation folds), maximising average precision. Small grids only.

## Models
- Baselines: base rate (no skill); persistence (last quarter's NAV change);
  price-to-NAV discount; 3-month excess return (momentum); a 4-variable logistic
  regression (NAV change, price-to-NAV, leverage, NII yield).
- ML: L2 logistic regression (all features), random forest, gradient boosting.
- Each ML model is run with and without the loan-level features (ablation).
- **Primary model, declared in advance: random forest with all features.**

## Metrics
- Classification (pooled out-of-sample): ROC-AUC, average precision (PR-AUC),
  Brier score, precision and recall in the top 20% of predicted risk.
  Uncertainty: bootstrap over BDCs (clusters), 2,000 draws.
- Economic (target B model and baselines): each test date, an equal-weight
  portfolio of all BDCs that **avoids the 20% with the highest predicted risk**,
  versus the equal-weight portfolio of all BDCs and BIZD. Daily returns,
  buy-and-hold between rebalances, 20 bp one-way cost on turnover.
  Report annualised return, volatility, Sharpe ratio (excess of T-bill),
  maximum drawdown, turnover, and cost drag. Diagnostic: long safest 20% /
  short riskiest 20%.

## Robustness (all reported, whichever way they go)
1. Two sub-periods of the test window (first 5 vs last 5 test dates).
2. Transaction costs 10 and 40 bp.
3. Flag 10% and 30% instead of 20%.
4. Alternative target thresholds: NAV drop > 3%; underperformance > 5 pp.
5. Strategy driven by the target-A (NAV) model instead of the target-B model.

## Integrity rules
No change to thresholds, features, sample or test window after seeing test
results. If the ML model does not beat the baselines, the paper says so.
