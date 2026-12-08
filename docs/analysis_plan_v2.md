# Analysis plan, version 2: loan level (fixed before any v2 model was trained)

Written 2026-11-29, before any loan-level or text
model was fitted. Version 1 (fund level, `analysis_plan.md`) and its results stay
as they are; v2 adds the analyses below. Deviations are reported as deviations.

## Question
Do loan-level signals in BDC schedules of investments, including how OTHER BDCs
mark the same loan, warn one quarter ahead that a loan will (L1) start paying
interest in kind (PIK) or (L2) be marked below 90% of cost? And does this hidden
loan-level stress, added up per BDC, predict fund-level outcomes (NAV drops,
widening price-to-NAV discounts, stock underperformance) beyond v1 features?
Text extension: does language in 10-Q filings (FinBERT sentiment, stress
keywords) and the non-accrual rate extracted from that text add warning power,
over a longer window (2019-2026) that includes the 2020 shock?

## Data
- Loans: every debt position in every 10-Q/10-K in the SEC BDC Data Sets
  (quarter ends 2022-09-30 to 2026-06-30), all BDCs (listed and non-traded),
  subtotals removed with the v1 rules (s03). Only the first filing per BDC and
  quarter (no restatements).
- Same loan next quarter: same BDC and same cleaned loan description (rates and
  percentages removed). Loans that cannot be linked or that leave the book get
  no label (reported as a limitation; exits are mostly repayments).
- Same loan at other BDCs ("peers"): same cleaned borrower name, same instrument
  family (first lien, second lien, unitranche, subordinated, other debt) and
  same maturity year-month; only peer filings public before the decision date.

## Timing
Decision date for quarter Q = Q end + 50 days (as v1). Features use filings
filed before that date. Labels use the BDC's next-quarter filing.

## Targets (fixed now)
- L1 PIK onset: loan pays no PIK in Q and pays some PIK in Q+1. Only BDC-quarter
  pairs where the BDC tags PIK on at least one loan in both quarters (so a BDC
  that starts tagging PIK does not create fake onsets).
- L2 Markdown: loan marked at 90% of cost or more in Q (and at most 150%),
  below 90% in Q+1.
- Fund level (listed BDCs, v1 panel): v1 targets A (NAV/share drop > 5%) and
  B (trail BIZD by > 10 pp), plus C: price-to-NAV discount widens by more than
  5 percentage points by the next decision date.
- Text: T1 next-quarter rise in the text-extracted non-accrual rate (at cost) of
  more than 0.5 percentage points; T2 = target B over 2019-2026.

## Features
Loan: own mark (FV/cost), change in mark over 1 and 2 quarters, PIK rate,
instrument family, years to maturity, loan size (share of BDC portfolio), loan
age (quarters in book). Peer: number of peers, own mark minus peer median mark,
peer minimum mark, change in peer median mark, any peer marks it below 90%,
any peer receives PIK on it. BDC: v1 loan-book features (below90, pik_share,
port_mark). Macro: HYG 3-month return, VIX, 3-month T-bill.

## Validation
Expanding-window walk-forward by decision date, as v1: first test date = 7th
decision date; a training row is used only if its label was public before the
test date. Models: logistic regression and gradient boosting (sklearn
HistGradientBoosting, fixed small settings, no tuning on test data). Each run
with and without the peer features (the key ablation). Baselines: own mark only;
own mark + mark change.
Metrics: ROC-AUC, PR-AUC, precision in the top 5% riskiest loans. Uncertainty:
bootstrap clustered by borrower (2,000 draws).

## Roll-up and strategy
Per BDC and decision date: cost-weighted mean predicted risk of its loans (L1 and
L2) and cost-weighted mean "own minus peer" gap (positive = marks above peers,
possible smoothing). Added to the v1 random forest for targets A, B, C and to a
logistic regression; compared with v1 features alone, same walk-forward. Trading
test as v1 (avoid riskiest 20%, 20 bp costs), using the model with roll-up
features. Also report a simple sort: BDCs whose marks sit furthest above peers.

## Text
10-Q and 10-K text from EDGAR for the listed BDCs, quarter ends 2019-03-31 to
2026-06-30. Features: FinBERT (ProsusAI/finbert) average negative-minus-positive
score on sentences about credit quality; counts per 10,000 words of: non-accrual,
amendment, waiver, covenant, restructur*, watch list, PIK; non-accrual rate at
cost extracted by pattern matching. Text features are dated by filing date.
Earnings-call transcripts: only as an illustration (licensed source, not
reproducible); not in the main models.

## Integrity
No change to targets, thresholds, features or test window after seeing test
results. Negative results are reported.
