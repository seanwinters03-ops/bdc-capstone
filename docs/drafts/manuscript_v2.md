# Hidden Stress in Private Credit: Loan-Level Early Warnings from BDC Filings

Sean · AI for Finance capstone (Type A, free application) · Prof. Josep Gisbert · December 2026

## Abstract

Private-credit loans are valued by their lenders, so stress can stay hidden. Business Development Companies (BDCs) disclose the cost and fair value of every loan, machine-readable since late 2022. I turn these schedules into a panel of 255,858 loan-quarters from 188 BDCs, follow each loan from one quarter to the next, and match loans that several BDCs hold in common. Machine-learning models trained walk-forward, with strict filing-date timing, predict which loans will be marked below 90% of cost next quarter (out-of-sample ROC-AUC 0.88 for gradient boosting against 0.83 for the loan's current mark alone) and, less well, which loans will start paying interest in kind (PIK; AUC 0.71). How *other* lenders mark the same loan is a strong signal on its own: when another BDC already marks a loan below 90% of cost, the holder follows within a quarter five times more often. It significantly improves a linear PIK model (AUC +0.08 on shared loans) but adds nothing to the tree model. Added up per BDC, loan-level risk predicts fund NAV drops (AUC 0.75) and stock underperformance (0.71) with no fund or market data at all, though not beyond a fund-level model. Filing text, read with FinBERT back to 2019, tracks the 2020 shock but adds no out-of-sample warning. A long-short portfolio sorted on loan-level risk earned 17% a year after costs (Sharpe 1.1), but a long-only rule did not beat the BDC index.

## 1. Introduction and business problem

Private credit, direct lending by non-bank funds to mid-sized companies, has grown to about two trillion dollars. Its loans rarely trade, so each quarter the lender values them itself. In 2025 and 2026 rising payment-in-kind (PIK) interest, large defaults and widening discounts on listed BDCs made "are the marks too high?" a front-page question. It is hard to study: structured loan data exist only from late 2022, and managers may smooth reported net asset values (NAV) to delay losses.

**First**, this project models stress at the level of the individual loan, where thousands of observations a quarter replace about 45 listed funds. **Second**, it compares one manager's mark with other managers' marks on the identical loan. **Third**, it predicts hard credit events: a loan switching to PIK, or being marked down below 90% of cost. **Fourth**, it reads the text of 10-Q and 10-K filings from 2019, including the 2020 shock, with a finance language model (FinBERT).

**Financial objective and users.** A credit analyst or allocator wants a quarterly watch list of loans, and through them BDCs, likely to show stress next quarter, using only public information. Success is measured by out-of-sample ranking (ROC-AUC; average precision, AP, whose no-skill level is the event rate), precision among the riskiest loans, and the economic value of trading BDC shares on the signal (return, Sharpe ratio, drawdown, turnover, costs).

**Benchmarks and why ML.** The natural benchmark for a loan is its own current mark: loans already marked low are more likely to fall further. For a fund: the price-to-NAV discount, last quarter's NAV change and an earlier fund-level random forest. ML helps if stress depends on interactions, for example a small markdown mattering more when other lenders have already cut the loan.

**Contribution.** Askhat (2026) asks whether BDC marks lag traded credit stress; Gianfelice (2026) documents that BDCs mark the same loan differently. To my knowledge, this study is the first to use cross-lender mark differences as a *predictive* feature in an out-of-sample loan-level early-warning model, tested on fund outcomes and a trading rule.

## 2. Data and methodology

### 2.1 Sources

All data are free and downloaded by script: the SEC BDC Data Sets (loan-level XBRL facts, October 2022 onward), the SEC companyfacts API (fund NAV, income, leverage), EDGAR 10-Q/10-K documents (text, 2019 to 2026), Yahoo Finance (daily prices for BDCs, the BIZD BDC ETF, the HYG high-yield ETF, the VIX) and FRED (3-month T-bill).

### 2.2 The loan panel

Each filing's schedule of investments is reduced to individual positions with explicit rules (subtotal, heading and joint-venture rows dropped; for listed BDCs the positions must reconcile with balance-sheet investments). From each loan's description I extract the borrower name, the instrument type (first lien, second lien, unitranche, subordinated, other debt), the maturity month and whether it pays PIK. Only the **first** filing for each BDC and quarter is kept. The result is 255,858 debt positions from 188 BDCs (38% of them at listed BDCs), quarter ends September 2022 to June 2026.

**Following a loan.** Loans have no identifier, so a loan is followed to the next quarter by its description with interest rates and other changing numbers removed. 63% of loan-quarters link to the next quarter. Of the other 37%, 12 points fall in the last quarter (no next filing yet), 16 points are borrowers still in the BDC's next filing under a changed description (refinanced, restructured or reworded) and 9 points are borrowers that left the portfolio. Unlinked loans get no label (Section 4).

**Matching the same loan across BDCs.** A loan at another BDC is the "same loan" if it has the same cleaned borrower name and instrument type, and the same maturity month whenever both descriptions give one. 39% of loan-quarters have at least one other holder (median two); about 1,300 borrowers per quarter are shared. Only peer filings public **before** the decision date are used. The key feature is the **peer gap**: own mark minus the median mark of the other holders. 91% of shared loans are marked within 5 points of their peers, but 9% differ by more (Figure 1).

![Figure 1. How far a BDC's mark on a shared loan sits from other BDCs' marks on the same loan.](../outputs/v2_fig_peer_gap.png)

### 2.3 Targets, features and timing

Targets were fixed in an analysis plan before any model was trained (`docs/analysis_plan_v2.md`):

- **L1 PIK onset**: a loan paying no PIK this quarter pays PIK next quarter (only where the BDC tags PIK in both filings). 1,770 events in 129,777 loan-quarters (1.4%).
- **L2 Markdown**: a loan marked between 90% and 150% of cost is marked below 90% next quarter. 3,132 events in 148,008 (2.1%).

Non-accrual status is not tagged loan by loan (250 of 409,685 descriptions), so it is measured at fund level from the filing text (Section 2.5).

Features: the loan's mark (fair value / cost) and its change over one and two quarters, PIK rate, instrument type, years to maturity, size within the portfolio, quarters held; BDC-level share of loans below 90% and paying PIK, and size; market conditions (HYG 3-month return, VIX, T-bill); and the **peer features** (number of other holders, peer gap, gap to the lowest peer mark, lowest peer mark, any peer below 90%, any peer receiving PIK, change in the peer median).

**Point-in-time.** The decision date for each quarter is 50 days after quarter end, when nearly all 10-Qs are public. A feature is used only if its filing date precedes the decision date.

### 2.4 Models and validation

Logistic regression and histogram gradient boosting, each **with and without the peer features**: this ablation is the test of the cross-lender idea. Benchmarks: the loan's mark alone, and mark plus its recent change. Validation is an expanding walk-forward over nine test quarters (May 2024 to May 2026); a training row is used only if its next-quarter filing was public before the test date (purging). Uncertainty comes from a bootstrap that resamples **borrowers**, because the same borrower appears at several BDCs and in several quarters.

**Missing data, non-stationarity and tuning.** Missing values are common (no maturity in 54% of descriptions, no peer for 61% of loans). Boosting handles them natively; the logistic model uses the training median plus a missing flag, with winsorising and scaling also fitted on training data only. Features are ratios (marks relative to cost, changes, shares), not levels, and the models are refit every quarter on an expanding window, so they adapt as event rates move with the credit cycle. Hyperparameters were fixed in the analysis plan; as a check, they are also chosen inside each training window by time-series validation on its latest quarter (12 boosting settings, 5 penalties).

**From loans to funds.** For each listed BDC and decision date, the cost-weighted average predicted markdown and PIK risk of all its loans (not only linkable ones, which would use future information) gives two **roll-up scores**. Peer measures are also aggregated: the average peer gap, and the share of the book still marked at 90% or more while another lender marks it below 90% ("hidden stress"). These are tested against three fund outcomes for the next quarter: (A) NAV per share falls by more than 5%, (B) the stock trails BIZD by more than 10 points, and (C) the price-to-NAV discount widens by more than 5 points. The fund panel and walk-forward are those of the earlier version (671 BDC-quarters, 10 test dates).

### 2.5 Text

Text reaches back to the 2020 shock: I download all 1,402 10-Q and 10-K filings of the listed BDCs for quarter ends from March 2019 to June 2026. Up to 60 credit-quality sentences from each management discussion are scored by FinBERT (Araci, 2019), a BERT model trained on financial text; tone is the average probability of "negative" minus "positive". I also count credit keywords per 10,000 words and read the **non-accrual rate at cost** from the text (found in 53% of filings; checked by hand, e.g. Ares Capital 4.4% in June 2020). Two targets were fixed in the plan: (T1) the non-accrual rate rises by more than 0.5 points by the next filing, and (T2) the stock trails BIZD by more than 10 points. Models compare market features alone with market plus text, walk-forward from May 2021.

## 3. Results

### 3.1 Loan-level early warning

**Table 1. Out-of-sample loan-level results, nine test quarters (May 2024 to May 2026).**

| Model | L2 markdown: AUC | L2: AP | L2: precision, top 5% | L1 PIK onset: AUC | L1: AP | L1: precision, top 5% |
|---|---|---|---|---|---|---|
| Event rate (no skill) | 0.50 | 0.021 | 0.021 | 0.50 | 0.012 | 0.012 |
| Current mark only | 0.83 | 0.23 | 0.22 | 0.64 | 0.028 | 0.054 |
| Mark + recent change | 0.83 | 0.23 | 0.22 | 0.63 | 0.028 | 0.055 |
| Logistic, no peers | 0.84 | 0.23 | 0.22 | 0.63 | 0.029 | 0.045 |
| Logistic, with peers | 0.84 | 0.22 | 0.22 | 0.67 | 0.034 | 0.045 |
| Gradient boosting, no peers | **0.88** | 0.19 | 0.21 | **0.71** | 0.045 | 0.062 |
| Gradient boosting, with peers | **0.88** | 0.19 | 0.20 | **0.71** | 0.044 | 0.058 |

*113,295 test loan-quarters with 2,354 markdowns; 100,487 with 1,236 PIK onsets.*

**Markdowns are predictable; PIK switches much less so.** Gradient boosting ranks markdown risk with an AUC of 0.88, against 0.83 for the current mark alone, a gain of +0.05 (95% borrower-cluster interval +0.04 to +0.06). Its average precision, however, is significantly *lower* than the mark's (−0.04, interval −0.05 to −0.03): among the very riskiest loans the current mark is the better guide. For PIK onset boosting beats the mark on both measures (AUC 0.71 against 0.64, +0.07, interval +0.05 to +0.09; AP +0.017, interval +0.011 to +0.026), and the top 5% of flagged loans contain about five times the base rate of events.

**Stable over time, and not sensitive to tuning.** Boosting beats the current mark for markdowns in all nine test quarters (AUC 0.83 to 0.92, against 0.79 to 0.88), but for PIK only in six of nine. Choosing hyperparameters by time-series validation leaves results unchanged (markdown AUC 0.880 against 0.881; PIK 0.702 against 0.707; neither difference significant), so the fixed settings are not a source of bias.

![Figure 2. Out-of-sample ROC curves of the loan models.](../outputs/v2_fig_loan_roc.png)

### 3.2 Do other lenders' marks reveal hidden stress?

The descriptive evidence is strong. When another BDC already marks a loan below 90% while the holder still marks it at 90% or more, the holder marks it below 90% the next quarter in **9.7%** of cases, against 1.8% otherwise, and the loan starts paying PIK in 5.4% of cases against 1.1%. Loans marked more than 5 points below or above peers are both more likely to be cut (11.6% and 5.5%, against 1.4%): marks converge.

In the models, the gain from peer features depends on the model (Table 2). For a linear model they significantly improve PIK prediction, especially on loans that other BDCs hold (AUC +0.08, interval +0.05 to +0.11). For gradient boosting they add nothing: once a flexible model sees the loan's own mark and its trend, the information in peer marks is already there.

**Robustness: better matching.** Some BDCs put category words before the borrower's name, so the first rule misses their shared loans. A second rule, fixed before seeing model results, replaces such a name by the short name another BDC uses that quarter (5% of names change; loans with another holder rise from 39% to 42%). The results barely move: every AUC change is between +0.001 and +0.009 and none is significant, and the peer signal is unchanged (9.7% against 2.0%). Newly matched loans agree with their peers slightly less often (89% against 91% within 5 points), a sign of some false matches, so the main results keep the first rule.

**Table 2. Gain from adding peer features (AUC change, 95% borrower-cluster bootstrap intervals).**

| Target and model | All test loans | Loans with at least one other holder |
|---|---|---|
| PIK onset, logistic | +0.031 [+0.016, +0.047] | +0.076 [+0.046, +0.109] |
| PIK onset, gradient boosting | +0.004 [−0.011, +0.018] | −0.001 [−0.032, +0.036] |
| Markdown, logistic | +0.002 [−0.000, +0.004] | +0.005 [−0.001, +0.012] |
| Markdown, gradient boosting | −0.001 [−0.004, +0.002] | −0.001 [−0.008, +0.006] |

### 3.3 From loans to funds

**Table 3. Fund outcomes next quarter, 10 test dates (May 2024 to August 2026), AUC with 95% BDC-cluster intervals.**

| Signal | A: NAV drop > 5% | B: trails BIZD > 10 pp | C: discount widens > 5 pp |
|---|---|---|---|
| Event rate in test sample | 11.4% | 12.5% | 34.1% |
| Loan roll-up: markdown risk (no fund or market data) | 0.75 [0.63, 0.86] | 0.71 [0.62, 0.78] | 0.47 |
| Loan roll-up: PIK risk | 0.67 [0.55, 0.79] | 0.57 [0.50, 0.64] | 0.47 |
| Hidden stress (others mark it below 90%) | 0.56 | 0.53 | 0.52 |
| Peer gap (marks above peers) | 0.44 | 0.39 | 0.48 |
| Random forest, fund and market features | 0.88 [0.82, 0.93] | 0.75 [0.68, 0.82] | 0.62 [0.57, 0.68] |
| Random forest, fund, market and peer features | 0.87 [0.82, 0.93] | 0.76 [0.69, 0.82] | 0.62 [0.56, 0.67] |

**First**, the loan roll-up alone, built only from schedules of investments, ranks BDCs by NAV-drop and underperformance risk almost as well as the earlier fund-level model of prices and fund history. **Second**, it adds nothing to that model: funds whose loans deteriorate are the funds whose NAV and price already fall. **Third**, there is **no evidence of profitable "smoothing detection"** at fund level. BDCs whose marks sit above their peers do *not* underperform; if anything those marking *below* peers do worse (AUC 0.39 for target B means the relation runs the other way). Lower marks reflect weaker loans, not more honest managers. No signal predicts discount widening (C) well.

### 3.4 Trading test

Each decision date, BDCs are ranked on a signal; portfolios trade at the close, are held until the next date and pay 20 basis points per unit of turnover (Table 4; 20 May 2024 to 19 November 2026, a period in which BDCs as a group lost money).

**Table 4. Trading test, net of costs. Return, Sharpe annualised; turnover = sum of absolute weight changes per quarterly rebalance; total costs over the whole period at 20 basis points.**

| Strategy | Return | Sharpe | Max drawdown | Turnover per rebalance | Total costs |
|---|---|---|---|---|---|
| Equal weight, all listed BDCs | −8.1% | −0.70 | −26.4% | 16% | 0.3% |
| BIZD ETF | −2.7% | −0.30 | −22.6% | – | – |
| Avoid riskiest 20%, loan roll-up markdown risk | −4.8% | −0.48 | −22.2% | 26% | 0.5% |
| Avoid riskiest 20%, random forest (fund + market) | −5.0% | −0.47 | −21.5% | 24% | 0.5% |
| Avoid 20% with most hidden stress | −7.6% | −0.65 | −26.8% | 29% | 0.6% |
| Long safest 20% / short riskiest 20%, loan roll-up | +17.4% | 1.11 | −8.5% | 125% | 2.5% |
| Long safest 20% / short riskiest 20%, random forest | +22.0% | 1.32 | −9.9% | 156% | 3.1% |

Avoiding the riskiest BDCs improved the equal-weight portfolio by about 3 points a year but did not beat BIZD. The long-short spread on loan risk is large and survives higher costs (13.9% a year at 80 basis points), a 1% a year borrowing fee (16.2%) and flagging 10% or 30% instead of 20% (28.8% and 13.0%). It is, however, concentrated in the second half of the test period (7.4% then 28.0% a year), and shorting small distressed BDCs is often impractical.

![Figure 3. Cumulative value of the trading strategies.](../outputs/v2_fig_backtest.png)

### 3.5 What filing text adds, 2019 to 2026

**Table 5. Filing text, out of sample, May 2021 to May 2026 (AUC, 95% BDC-cluster intervals).**

| Model | T1: non-accrual rate rises > 0.5 pp | T2: trails BIZD > 10 pp |
|---|---|---|
| Test rows (events) | 438 (75) | 856 (78) |
| Base rate | 0.41 | 0.43 |
| FinBERT tone only | 0.46 [0.39, 0.53] | 0.45 [0.38, 0.52] |
| Non-accrual rate only | 0.40 | 0.48 |
| Logit, market only | 0.43 [0.36, 0.49] | 0.44 [0.36, 0.52] |
| Logit, market + text | 0.53 [0.47, 0.61] | 0.52 [0.44, 0.59] |
| Gradient boosting, market + text | 0.48 | 0.49 |

The filings tell the history of the period well (Figure 4): FinBERT tone turns sharply negative in the first half of 2020, and the median non-accrual rate rises from 1.6% to 2.1% in 2020, falls below 1% in 2021 and climbs again from 2024, staying between 1.6% and 2.6% through mid-2026. As a forecast, however, text fails. No model in Table 5 is reliably better than chance for either target. Adding text to the market-only logit does raise AUC significantly (+0.11 for T1, interval +0.01 to +0.21; +0.09 for T2, +0.02 to +0.15), but only from below 0.5 to about 0.5. Values below 0.5 reflect event rates that change over time: models trained on 2020 expected more events than the calm 2021 to 2023 delivered. The text describes stress that the market and the filings' own numbers have already made public.

**Text alongside the loan data.** As an extra check after the analysis plan, the text features were added to the fund models of Section 3.3. On its own, text ranks NAV-drop risk modestly (AUC 0.69, interval 0.55 to 0.80), but it adds nothing once loan or fund data are known: the random forest moves from 0.87 to 0.88 for NAV drops (gain +0.00, interval −0.02 to +0.03) and from 0.76 to 0.75 for underperformance. In the logistic model the extra 14 text features even lower the AUC for underperformance (−0.08, interval −0.16 to −0.01) and discount widening (−0.04), a sign of overfitting.

![Figure 4. FinBERT tone and the non-accrual rate in BDC filings, 2019 to 2026 (median BDC per quarter).](../outputs/v2_fig_text_timeline.png)

## 4. Conclusion and implementation risks

At loan level, machine learning gives a useful quarterly watch list: markdowns below 90% of cost are ranked with an AUC of 0.88, and the riskiest 5% of loans have ten times the base rate of markdowns. How other lenders mark the same loan is the most intuitive red flag: a loan that a peer has already cut is five times more likely to be cut by its holder next quarter. A flexible model already finds this in the loan's own mark history. Added up per BDC, loan risk ranks funds almost as well as NAV and prices: marks and prices tell a consistent story, with no sign of smoothing. Filing text describes the stress of 2020 but does not warn of what comes next.

**Limitations.** (1) Loan-level data start in late 2022, so the test covers nine quarters and no full credit cycle. (2) The 37% of loans that cannot be followed get no label; they are slightly weaker (8.9% already below 90% of cost, against 7.7%), so stress may be under-counted. (3) Name matching can miss loans or join two loans of one borrower; this noise biases the peer effect towards zero, and a better rule leaves the results unchanged. (4) BDCs that merged or delisted are missing from Yahoo prices, a survivorship bias in the fund and trading tests. (5) The long-short result is concentrated in the second half of the test period and requires shorting small, distressed BDCs. (6) FinBERT was trained on news and analyst reports, not on legal filing language, and reads only a sample of sentences.

**Implementation risks.** Under model-risk governance (e.g. U.S. SR 11-7) the model needs documentation, independent validation and drift monitoring, as event rates move with the credit cycle. It should support, not replace, a valuation committee, and the parsing rules must be re-checked as SEC formats change.

## Acknowledgement of generative AI use

I used Claude (Anthropic), a generative AI assistant, to help write and document the Python code, to draft and edit the text of this manuscript, and to prepare my presentation notes. I chose the topic and the research design, reviewed the code and every result, and I am responsible for the content. All numbers in the paper are produced by the code in the accompanying repository.

## References

- Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.
- Askhat (2026). Do public BDC fair-value marks lag traded credit-market stress? SSRN working paper, doi:10.2139/ssrn.7057498.
- Ellis (2026). Narrative disclosure and private credit risk. *Risks*, 14(8), 177.
- Gianfelice (2026). Private credit mark dispersion (dataset). Harvard Dataverse, doi:10.7910/DVN/KM6JUO.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Matvos, G., Piskorski, T., & Seru, A. (2026). Private credit, balance sheets and financial stability. NBER working paper.
- Ping (2026). Level 3 fair value uncertainty and market valuation. SSRN working paper, doi:10.2139/ssrn.7349440.
- U.S. Securities and Exchange Commission. BDC Data Sets; companyfacts API; EDGAR full-text filings.
