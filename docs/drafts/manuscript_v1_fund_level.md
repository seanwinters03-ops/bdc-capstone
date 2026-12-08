# Reading the Marks: A Machine-Learning Early Warning System for Private-Credit Stress in Listed BDCs

Sean · AI for Finance capstone (Type A, free application) · Prof. Josep Gisbert · December 2026

## Abstract

Private credit has grown into a market of roughly two trillion dollars whose loans are valued by the lenders themselves, quarterly and with a lag. Listed Business Development Companies (BDCs) are the only part of it with public prices and loan-by-loan disclosure. This paper asks whether machine learning, fed with strictly point-in-time SEC data, can warn one quarter ahead that a BDC will (A) cut its net asset value (NAV) per share by more than 5% or (B) trail the BIZD BDC index ETF by more than 10 percentage points. I parse 181,427 loan-level fair-value and cost observations from the SEC BDC Data Sets and combine them with fund-level filings and prices for 45 listed BDCs over 16 quarterly decision dates (November 2022 to August 2026; 671 BDC-quarters). Models are trained in an expanding walk-forward with purged labels and nested tuning, and judged on 10 out-of-sample quarters. A random forest ranks NAV-drop risk with an out-of-sample ROC-AUC of 0.89 (95% cluster-bootstrap interval 0.82 to 0.93), against 0.77 for a four-variable logistic regression and 0.69 for the price-to-NAV discount. For market underperformance the gain is smaller (AUC 0.76 against 0.68) and not present in every sub-period. Loan-level marks are informative on their own but add no measurable value once NAV history is in the model. A long-only rule that avoids the riskiest 20% of BDCs beat the equal-weight BDC portfolio by 3.8% a year net of costs (interval 0.6% to 7.6%), but did not beat the cap-weighted BIZD ETF.

## 1. Introduction and business problem

Private credit, direct loans from non-bank funds to mid-sized companies, has become a core allocation for pension funds, insurers and, through BDCs and interval funds, retail savers. Its defining feature is also its main risk: loans rarely trade, so their value is an estimate made by the lender each quarter. In 2025 and 2026 the market's worries about this "mark-to-model" problem became front-page news, as rising payment-in-kind (PIK) interest, a handful of large defaults and widening discounts on listed BDCs raised the question of whether reported values lag reality.

Listed BDCs are the window into this market. They are closed-end vehicles that must report the cost and fair value of every loan they hold, and since late 2022 the SEC publishes these schedules in machine-readable form. They also trade daily, so the market's view (the share price) can be compared with the manager's view (the NAV).

**Financial objective.** I build an early-warning score that, on a fixed date each quarter and using only information public on that date, ranks listed BDCs by the probability of stress over the next quarter. Stress is defined in two ways, fixed before modelling and weighted equally: **(A) accounting stress**, the next reported NAV per share is more than 5% below the latest one; and **(B) market stress**, the stock's total return over the next quarter trails BIZD by more than 10 percentage points. The users are a credit analyst or allocator who wants to know which BDCs to review or avoid, and a risk manager who wants a watch list.

**Success metrics.** Ranking quality out of sample (ROC-AUC and average precision, AP, whose no-skill level equals the event rate of about 11%); precision and recall among the 20% of BDCs flagged each quarter; and the economic value of acting on the flags (return, Sharpe ratio, maximum drawdown, turnover and transaction costs of a portfolio that avoids flagged BDCs).

**Why machine learning, and against what.** The classical tools are a single ratio such as the price-to-NAV discount, simple persistence ("last quarter's losers lose again") and a small logistic regression, in the spirit of Altman-style scoring. These are the benchmarks the ML models must beat. ML is justified only if stress depends on interactions and thresholds that a linear score misses, for example that a high share of loans marked below cost matters more for a small, highly levered BDC whose NAV has already started to fall. Tree ensembles capture such interactions without hand-specifying them; regularised logistic regression tests whether a richer but linear model is enough.

**Contribution.** The closest work, Askhat (2026), asks whether BDC fair-value marks lag traded credit stress, using regressions. Gianfelice (2026) documents dispersion in how different BDCs mark the same loan. To my knowledge this is the first study to (i) build loan-level health measures from the SEC BDC Data Sets, (ii) use them in an out-of-sample ML early-warning model with strict filing-date timing, and (iii) test whether the warnings have economic value after costs.

## 2. Data and methodology

### 2.1 Sources and universe

All data are free and downloaded by script (the repository README lists every URL).

- **Loan-level holdings**: SEC BDC Data Sets, 23 quarterly and monthly files from 2022Q4 to October 2026. Each row is one XBRL fact: a position's fair value, cost, principal or PIK rate, with the filing's accession number and filing date.
- **Fund-level facts**: SEC companyfacts API (NAV per share, assets, liabilities, net investment income, total investment income).
- **Prices**: daily dividend-adjusted and raw closes for each BDC, BIZD, the HYG high-yield ETF and the VIX from Yahoo Finance; the 3-month Treasury bill from FRED.

The universe is every exchange-listed BDC that files loan-level data, excluding five equity or venture-equity vehicles, NewtekOne (which stopped being a BDC in January 2023) and one BDC converted in 2026. This gives 45 BDCs. Four further BDCs that delisted during the sample (BlackRock Capital Investment, Monroe Capital, Logan Ridge and Blue Owl Capital Corp III, all absorbed in mergers) are in the raw data but have no Yahoo price history, so they drop out of the panel; this survivorship issue is discussed in Section 4.

### 2.2 Point-in-time design (look-ahead bias)

Timing is the single most important design choice. Decision dates are set 50 calendar days after each quarter end (the 10-Q deadline is 40 to 45 days), giving 16 dates from 21 November 2022 to 19 August 2026. On each date:

1. Only SEC values whose **filing date is strictly before the decision date** are used, and for each quarter the **first reported** value is kept, so later restatements cannot leak backwards.
2. Prices are taken up to the **previous close**; the portfolio trades at the decision-date close.
3. A filing not yet public on the decision date is simply not used. This matters mainly in February, when many 10-Ks are still outstanding; a "latest quarter not yet filed" flag records it.
4. Labels are future information and are only ever used as targets.

### 2.3 From raw XBRL to loan-book health

BDCs tag their schedules of investments inconsistently. Most filings list one row per loan, but some interleave subtotals (for example "Debt Investments Automotive" or "Total Investments"), duplicate joint-venture schedules, or identify loans with other XBRL axes. I select individual positions with explicit rules (drop subtotal rows, headings, joint-venture holdings and duplicate descriptions) and then **reconcile**: the fair values of the selected positions must add up to 70% to 130% of the total investments on the balance sheet. 578 of 715 filings (81%) pass, with a median coverage of 99.7%. Filings that fail get missing loan features rather than guessed ones; three BDCs (PennantPark Investment, PennantPark Floating Rate and WhiteHorse) never reconcile and four more reconcile in fewer than a third of quarters.

Non-accrual status is almost never tagged, so the main loan-level proxy is the **share of portfolio cost in positions marked below 80% of cost** (and below 90% for early stress). Other features are the overall fair value to cost ratio, the cost-weighted dispersion of marks, the share of loans paying PIK, top-10 concentration, the number of positions, and quarter-on-quarter changes. As a sanity check, in the third quarter of 2025 the "below 80%" share ranges from 0.1% at Chicago Atlantic and 1% at Blackstone Secured Lending to 39% at OFS Capital and 42% at Oxford Square, matching the market's ranking of these names.

### 2.4 Features, targets and data issues

Twenty-six features fall into three groups (Table 1): fund-level (NAV change over one quarter and one year, NII yield, leverage, size, late filing), market (price-to-NAV, 3- and 12-month returns, return relative to BIZD, volatility, plus market-wide HYG and BIZD returns, VIX and the T-bill rate and its change) and the ten loan-level measures.

**Table 1. Selected features: averages before stress events and otherwise (all 671 BDC-quarters).**

| Feature | No NAV drop | NAV drop (A) | No underperf. | Underperf. (B) | Missing |
|---|---|---|---|---|---|
| NAV/share change, last year | -2.7% | -14.3% | -3.4% | -9.5% | 1% |
| Price-to-NAV premium/discount | -6.5% | -21.1% | -7.1% | -18.2% | 0% |
| Liabilities / net assets | 1.23 | 1.40 | 1.24 | 1.36 | 1% |
| Stock return, 12 months | 5.5% | -10.4% | 4.3% | -2.2% | 4% |
| Loans marked below 80% of cost | 7.8% | 18.1% | 8.3% | 14.8% | 25% |
| Loans marked below 90% of cost | 12.2% | 25.6% | 12.8% | 21.5% | 25% |
| Portfolio fair value / cost | 0.986 | 0.949 | 0.984 | 0.967 | 25% |
| Loans paying PIK interest | 16.0% | 18.5% | 16.0% | 18.6% | 34% |
| Latest quarter not yet filed | 22% | 32% | 21% | 44% | 0% |

*All 26 features are in outputs/table_descriptives.csv.*

**Data cleaning.** Several issues required care and are documented in the code: (i) some BDCs tag net assets with the wrong scale (1,000 times too large or small), so net assets are computed as assets minus liabilities and implied share counts are checked; (ii) reverse stock splits (Gladstone Capital in 2024, Oaktree Specialty Lending in 2023, MSC Income at listing) would distort price-to-NAV, so NAV per share is put on Yahoo's split-adjusted basis; (iii) total-return prices are used for returns but raw prices for price-to-NAV, because dividend adjustment scales past prices down.

**Missing data.** Loan features are missing for 25% of rows. Missing values are imputed with the training-sample median and a "was missing" indicator is added, both learned on training data only; gradient boosting handles missing values natively.

**Non-stationarity.** Raw levels such as NAV per share differ across BDCs and drift over time, so features are ratios and changes (returns, NAV changes, shares of portfolio). Stress also clusters in time (Figure 1): 2026 saw a wave of BDC underperformance. Expanding-window training lets the models learn from each new regime, and Section 3.3 tests stability across sub-periods.

The final panel has 671 BDC-quarters, with 75 NAV-drop events (11.2%) and 71 underperformance events (10.6%). The two targets overlap in only 25 cases (correlation 0.27): accounting and market stress are related but distinct.

![Figure 1. Stress events by decision date.](../outputs/fig_events.png)

### 2.5 Models and validation

**Baselines.** (1) Base rate (no skill); (2) persistence, last quarter's NAV change; (3) the price-to-NAV discount; (4) 3-month return relative to BIZD (momentum); (5) a four-variable logistic regression (NAV change, price-to-NAV, leverage, NII yield). Each single-variable baseline is a one-variable logistic regression, so all models output probabilities.

**ML models.** L2-regularised logistic regression on all features (with training-sample winsorising and standardisation), random forest (500 trees) and histogram gradient boosting. Each is run **with and without the loan-level features**, an ablation that directly tests the paper's central hypothesis. The random forest with all features was declared the primary model in an analysis plan written before any model was trained (`docs/analysis_plan.md`).

**Walk-forward validation.** Standing on each test date from May 2024 to August 2026 (10 dates), models are trained on all earlier rows **whose outcome was already public** on that date (a NAV outcome becomes public when the next 10-Q is filed; a market outcome at the next decision date). This purging rule prevents a subtle leak, training on labels the investor could not yet see. Hyper-parameters (regularisation strength; forest leaf size and feature fraction; boosting depth and learning rate) are chosen by a nested walk-forward over the last three training dates, maximising AP. Grids are deliberately small (3 to 4 candidates) given about 200 to 600 training rows.

**Uncertainty.** Stress concentrates in a few weak BDCs, so rows are not independent. Confidence intervals come from a cluster bootstrap that resamples whole BDCs (2,000 draws); model comparisons use paired draws.

## 3. Empirical results

### 3.1 Out-of-sample classification

Table 2 reports the pooled out-of-sample results (438 rows and 50 events for target A; 441 rows and 55 events for target B).

**Table 2. Out-of-sample ranking performance, 10 test quarters (95% BDC-cluster bootstrap intervals).**

| Model | A: AUC | A: AP | A: Prec@20% | B: AUC | B: AP | B: Prec@20% |
|---|---|---|---|---|---|---|
| Base rate | 0.47 | 0.11 | 0.07 | 0.58 | 0.17 | 0.14 |
| Persistence (last NAV change) | 0.62 | 0.24 | 0.25 | 0.68 | 0.25 | 0.27 |
| Price-to-NAV discount | 0.69 | 0.28 | 0.30 | 0.64 | 0.25 | 0.21 |
| Momentum (3m vs BIZD) | 0.62 | 0.26 | 0.25 | 0.57 | 0.17 | 0.19 |
| Simple logit (4 variables) | 0.77 | 0.29 | 0.32 | 0.68 | 0.23 | 0.23 |
| Logit-L2, all features | 0.84 | 0.38 | 0.38 | 0.71 | 0.32 | 0.32 |
| Logit-L2, no loan data | 0.82 | 0.30 | 0.40 | 0.69 | 0.27 | 0.32 |
| Gradient boosting, all features | 0.81 | 0.34 | 0.36 | 0.73 | 0.29 | 0.27 |
| Gradient boosting, no loan data | 0.81 | 0.32 | 0.36 | 0.70 | 0.25 | 0.28 |
| **Random forest, all features (primary)** | **0.89** [0.82, 0.93] | **0.42** [0.28, 0.55] | **0.41** | **0.76** [0.68, 0.82] | **0.29** [0.21, 0.38] | **0.32** |
| Random forest, no loan data | 0.88 [0.81, 0.93] | 0.44 [0.28, 0.59] | 0.43 | 0.76 [0.68, 0.82] | 0.30 [0.22, 0.38] | 0.34 |

*AP = average precision; no-skill AP equals the event rate (11% for A, 12% in the B test sample). Prec@20% = share of flagged BDCs (top 20% each quarter) that had the event. The base rate scores above 0.5 AUC for B because event rates differ across quarters.*

Three findings stand out.

**First, ML clearly beats the simple benchmarks for accounting stress.** The primary random forest flags 20% of BDCs each quarter and catches 72% of the NAV drops that follow, with 41% of flags correct, four times the base rate. Its AUC exceeds the four-variable logit by 0.12 (paired interval 0.05 to 0.20), the price-to-NAV discount by 0.19 (0.08 to 0.34) and persistence by 0.26 (0.17 to 0.39); its probabilities are also the best calibrated (Brier score 0.080 against 0.098 for the simple logit).

**Second, for market stress the advantage is smaller.** The forest's AUC of 0.76 beats the simple logit by 0.08 (0.00 to 0.16) and the price-to-NAV discount by 0.11 (0.02 to 0.19), but its edge over persistence (0.07, interval −0.01 to 0.16) and its AP gains are not statistically distinguishable from zero. Predicting which BDC stocks will underperform is harder than predicting which NAVs will fall, as one would expect if prices already reflect much public information.

**Third, the loan-level marks do not add measurable predictive value once fund-level history is included.** Removing the ten loan features changes the forest's AUC by −0.002 for A (interval −0.012 to 0.027) and +0.002 for B. In linear and boosting models the loan features raise AP by 0.03 to 0.08, but these intervals include zero (gradient boosting on target B is borderline). This is the paper's main negative result and it is reported as found.

![Figure 2. Out-of-sample ROC curves.](../outputs/fig_roc.png)

### 3.2 Economic value: a trading test

Each test date, the strategy holds an equal-weight portfolio of all BDCs except the 20% with the highest predicted market-stress probability, trades at the close, holds until the next date (buy-and-hold) and pays 20 basis points per unit of one-way turnover. Table 3 covers 20 May 2024 to 19 November 2026, a period in which BDCs as a group lost money.

**Table 3. Trading test, daily returns net of costs (annualised).**

| Strategy | Return | Volatility | Sharpe | Max drawdown | Turnover per rebalance |
|---|---|---|---|---|---|
| Equal weight, all BDCs | −8.1% | 16.4% | −0.70 | −26.4% | 0.16 |
| **Avoid riskiest 20%: random forest** | **−4.6%** | 16.9% | **−0.45** | **−21.0%** | 0.23 |
| Avoid riskiest 20%: random forest, no loan data | −3.6% | 16.8% | −0.39 | −21.0% | 0.27 |
| Avoid riskiest 20%: Logit-L2 | −4.4% | 16.7% | −0.45 | −21.7% | 0.30 |
| Avoid riskiest 20%: simple logit | −6.5% | 16.8% | −0.57 | −24.5% | 0.35 |
| Avoid riskiest 20%: persistence | −5.4% | 16.8% | −0.50 | −24.1% | 0.36 |
| Avoid riskiest 20%: price-to-NAV discount | −7.7% | 16.5% | −0.66 | −25.0% | 0.40 |
| Avoid riskiest 20%: momentum | −7.3% | 16.4% | −0.64 | −26.4% | 0.45 |
| Long safest 20% / short riskiest 20% (diagnostic) | +23.9% | 12.0% | 1.49 | −8.4% | 1.44 |
| BIZD ETF, buy and hold | −2.6% | 18.0% | −0.29 | −22.6% | 0 |

Avoiding the model's flagged names improved the equal-weight portfolio by 3.8% a year (block-bootstrap interval 0.6% to 7.6%), cut the maximum drawdown by about five points and cost only 0.5% in total trading costs over the period. The ML rules beat every simple-rule version of the same strategy. Two honest qualifications apply. The strategy still **lost money and trailed BIZD**, whose cap weighting tilts it towards large BDCs that held up better; the fair comparison for an equal-weight rule is the equal-weight portfolio. And the strong long-short result assumes that the riskiest, often small and distressed BDCs can be shorted at no borrowing fee, which is unrealistic; it shows that the ranking separates winners from losers, not that the trade is implementable.

![Figure 3. Cumulative value of the trading test.](../outputs/fig_backtest.png)

### 3.3 Robustness

All checks were specified in the analysis plan and are reported in full in outputs/table_robust_classification.csv and outputs/table_robust_backtest.csv.

- **Sub-periods.** For target A the forest beats the simple logit in both halves of the test window (AUC 0.85 against 0.73, then 0.89 against 0.81). For target B it does **not** beat persistence in the first half (0.75 against 0.79), but does in the 2025-26 stress period (0.75 against 0.61). The avoid strategy beat equal weight in both halves (+4.5% against +2.0% a year, then −13.0% against −17.2%).
- **Costs.** At 10 and 40 basis points the avoid strategy returns −4.6% and −4.8%; costs are not what drives the result.
- **Share flagged.** Avoiding 10% or 30% instead of 20% gives −6.7% and −2.0% against −8.1% for equal weight.
- **Thresholds.** With a 3% NAV-drop threshold the forest (AUC 0.81) beats the simple logit (0.78) but ties the L2 logit (0.82); with a 5-point underperformance threshold all models are weaker (forest 0.66, price-to-NAV 0.62). The ranking of models is stable; the size of the edge is not.
- **Signal source.** Driving the trading rule with the NAV-drop model instead gives −5.2%, still better than equal weight.
- **Placebo.** Shuffling the labels across BDCs within each date and rerunning the whole walk-forward three times gives AUCs of 0.45 to 0.54 for target A and 0.51 to 0.58 for target B. For B this matches the 0.58 of the no-skill base rate, which already exploits the fact that event rates differ across quarters. A pipeline that leaked future information would score far higher on shuffled labels.

![Figure 4. AUC per test quarter.](../outputs/fig_auc_by_quarter.png)

### 3.4 What the model has learned

SHAP values for a forest fitted on all labelled data (Figure 5) show that the strongest single signal for both targets is the **NAV change over the past year**, followed by size and, for market stress, last quarter's NAV change and the interest-rate level. Loan-level features matter in the expected direction (more loans marked below 80% or 90% of cost, more dispersed marks, higher concentration raise risk) and account for about a quarter of total SHAP importance. The descriptive statistics explain the ablation result: before a NAV drop, 18% of a BDC's portfolio is marked below 80% of cost, against 8% otherwise, but these are the same BDCs whose NAV has already been falling. In plain terms, by the time loan marks deteriorate, the deterioration is already visible in the NAV the BDC reports, so the marks confirm rather than anticipate.

![Figure 5. SHAP feature importance.](../outputs/fig_shap.png)

## 4. Conclusion and implementation risks

Using only information public on each decision date, a random forest ranks BDCs by next-quarter NAV-drop risk far better than the price-to-NAV discount, persistence or a small logistic regression, and acting on its market-stress flags would have reduced losses relative to an equal-weight BDC portfolio during the 2025-26 downturn. The hypothesis that loan-by-loan marks hold information beyond fund-level data is **not supported**: the marks are informative but redundant once the NAV trend is known. For an analyst, the practical conclusion is that a non-linear combination of NAV momentum, size, leverage and market signals is a useful watch list, while parsing loan-level XBRL adds cost without adding forecasting power at quarterly frequency.

**Implementation risks and limitations.**

- **Small sample and overfitting.** Ten test quarters, about 50 events per target and strong clustering in a few BDCs make every estimate noisy; intervals are wide and the market-stress edge is not robust in every sub-period. Nested tuning, small grids and a pre-registered plan limit but cannot remove the risk of overfitting.
- **Short history.** Machine-readable BDC schedules exist only from late 2022, so the models have never seen a full credit cycle or a 2008-style crisis.
- **Survivorship.** Four of 49 BDCs that merged away are excluded for lack of free price data. Merged BDCs were often weak, so the sign of the bias is unclear (fewer easy events to flag, but also fewer misses); with four names it is likely small.
- **Data quality.** Inconsistent XBRL tagging leaves loan features missing for 25% of rows and for three BDCs entirely; better tagging could change the ablation result. "Marked below 80% of cost" is only a proxy for non-accruals.
- **Market impact and shorting.** Several BDCs are small and illiquid; the long-short result ignores borrowing costs and availability.
- **Computational cost** is trivial (the full pipeline runs in about 35 minutes on a laptop), so the binding constraints are data, not compute.
- **Regulatory and model-risk considerations.** A model used for investment decisions would fall under model-risk governance (in the US, SR 11-7-style validation; in the EU, MiFID II suitability for client portfolios). Its output should inform analyst review, not replace it, and it raises no inside-information issue because all inputs are public filings.

## Acknowledgement of generative AI use

I used Claude (Anthropic), a generative AI assistant, to help write and document the Python code, to draft and edit the text of this manuscript, and to prepare my presentation notes. I chose the topic, the targets and the research design, reviewed the code and every result, and I am responsible for the content. All numbers in the paper are produced by the code in the accompanying repository.

## References

- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *Journal of Finance*, 23(4), 589-609.
- Askhat (2026). Do public BDC fair-value marks lag traded credit-market stress? SSRN working paper, doi:10.2139/ssrn.7057498.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
- Ellis (2026). Narrative disclosure and private credit risk. *Risks*, 14(8), 177.
- Gianfelice (2026). Private credit mark dispersion (dataset). Harvard Dataverse, doi:10.7910/DVN/KM6JUO.
- Kallenos, T., & Nishiotis, G. P. (2019). Private equity for retail investors: BDCs. *Journal of Banking & Finance*.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Matvos, G., Piskorski, T., & Seru, A. (2026). Private credit, balance sheets and financial stability. NBER working paper.
- Ping (2026). Level 3 fair value uncertainty and market valuation. SSRN working paper, doi:10.2139/ssrn.7349440.
- U.S. Securities and Exchange Commission. BDC Data Sets; Financial Statement and Notes data; companyfacts API.
