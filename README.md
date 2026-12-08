# Hidden stress in private credit: loan-level early warnings from BDC filings

Capstone project, AI for Finance (Prof. Josep Gisbert). Author: Sean Winters.

Version 2 does four things: (1) model stress loan by
loan, (2) compare one BDC's mark with other BDCs' marks on the same loan,
(3) predict hard credit events (a loan switching to PIK, a loan marked below 90%
of cost, a rise in the non-accrual rate, a widening price-to-NAV discount), and
(4) read 10-Q/10-K text from 2019, including the 2020 shock, with FinBERT.
The manuscript is `docs/manuscript.md` (earlier drafts in `docs/drafts/`); the plan fixed before any v2 model was
run is `docs/analysis_plan_v2.md`. Version 1 (fund level, steps s00-s09) is kept
unchanged because v2 reuses its fund panel and benchmark model.

## How to reproduce everything

Option 1 - Google Colab: [open `BDC_capstone_colab.ipynb` in Colab](https://colab.research.google.com/github/seanwinters03-ops/bdc-capstone/blob/main/BDC_capstone_colab.ipynb) and choose Runtime > Run all. The notebook clones this repository itself, explains every step and shows every result. Pick a mode in its first form:

| Mode | What it re-runs | Time on Colab |
|---|---|---|
| `quick` (default) | shows the saved results; re-runs four scripts live and checks they match | ~3 min |
| `core` | rebuilds the loan panel from the parsed SEC holdings in this repo, then re-runs the loan models, fund roll-up, trading test and text models (Tables 1-5), and compares every number with the saved results | ~1 hour |
| `full` | everything from the raw SEC downloads (type your e-mail in the SEC contact box) | ~4-6 hours |

`build_colab_notebook.py` builds the notebook. `BDC_early_warning.ipynb` is the notebook of the first, fund-level version.

Option 2 - locally (Python 3.10+):

```bash
pip install -r requirements.txt
cd src
python run_all.py               # every step below, in order
```

| Step | What it does | Time (CPU) |
|---|---|---|
| s00-s09 | v1: download, fund panel, fund-level models, backtest, checks | ~40 min |
| s10_loan_panel | one row per loan per filing, borrower / instrument / maturity parsed | ~3 min |
| s11_loan_targets_peers | follow loans to next quarter, targets L1/L2, peer features | ~3 min |
| s11c_panel_summary | small summary tables of the loan panel, Isagenix example | ~1 min |
| s12_loan_models | loan-level walk-forward, Tables 1-2, peer ablation | ~40 min |
| s13_rollup | loan scores rolled up per BDC, fund targets A/B/C, Table 3-4 | ~30 min |
| s13b_rollup_robustness | costs, borrow fee, flag share, sub-periods | ~1 min |
| s13c_text_with_loans | text features added to the fund models (run after s15) | ~10 min |
| s14_text_download | 10-Q/10-K documents from EDGAR, 2019-2026 | ~15 min |
| s15_text_features | FinBERT tone, keyword rates, non-accrual rate from text | ~75 min |
| s16_text_models | text panel, targets T1/T2, walk-forward, Table 5 | ~5 min |
| s17_v2_figures | Figures 1, 2 and loan events | ~1 min |
| s11b_better_matching | robustness: better cross-BDC name matching, new peer features | ~1 min |
| s12_loan_models (MATCH=_m2) | loan models rerun with the better matching | ~40 min |
| s12b_compare_matching | first vs better matching, bootstrap of the differences | ~5 min |
| s12c_tuning_and_stability | hyperparameters chosen by time-series validation; AUC per test quarter | ~10 min |
| s18_slide_figures | figures of the presentation (slides/) | ~2 min |

Before downloading, set the environment variable `SEC_CONTACT_EMAIL` to your e-mail (or edit `SEC_USER_AGENT` in `src/config.py`)
(the SEC asks automated clients to identify themselves). FinBERT
(`ProsusAI/finbert`) is downloaded from Hugging Face on first use.

The repository ships the frozen Yahoo price files used in the paper
(`data/raw/prices_*.csv`, `data/raw/splits.csv`), because Yahoo can revise
history. The fund-level table built from the SEC companyfacts API is frozen
too (`data/raw/fund_quarterly_frozen.csv`), because that API adds rows as funds
file new reports; a clean re-run with these frozen files reproduces every
number in the paper. The SEC BDC Data Set files do not change once published; only files up to
`2026_10_bdc.zip` are used.

## Map from the paper (v2) to the code

| Paper item | Produced by | File in `outputs/` |
|---|---|---|
| Figure 1 peer gap | s17 | v2_fig_peer_gap.png |
| Table 1 loan models | s12 | v2_table_loan_models.csv, v2_loan_oos.csv.gz |
| Figure 2 loan ROC curves | s17 | v2_fig_loan_roc.png |
| Table 2 peer-feature gain | s12 | v2_table_loan_peer_gain.csv |
| Table 3 fund outcomes | s13 | v2_table_fund_models.csv, v2_fund_oos.csv |
| Table 4 trading test | s13 | v2_table_backtest.csv |
| Figure 3 cumulative returns | s13 | v2_fig_backtest.png |
| Trading robustness (Section 3.4) | s13b | v2_table_rollup_robustness.csv |
| Table 5 text models | s16 | v2_table_text_models.csv, v2_table_text_gain.csv, v2_text_oos.csv |
| Text alongside loan data (Section 3.5) | s13c | v2_table_text_fund.csv, v2_table_text_fund_gain.csv |
| Model vs current mark (Section 3.1) | s12 | v2_table_loan_vs_mark.csv |
| Figure 4 text timeline | s16 | v2_fig_text_timeline.png |
| Loan events by quarter (appendix) | s17 | v2_fig_loan_events.png |
| Tuning check and AUC per quarter (Sections 2.4, 3.1) | s12c | v2_table_tuning.csv, v2_table_tuning_choices.csv, v2_table_loan_auc_by_quarter.csv, v2_fig_loan_auc_by_quarter.png |
| Turnover and total costs (Table 4) | s13, s13b | v2_table_backtest.csv, v2_table_rollup_robustness.csv |
| Better matching (Section 3.2, slide A5) | s11b, s12, s12b | v2_table_matching_compare.csv, v2_table_matching_stats.csv, v2_match_audit.csv |

The v1 tables and figures (`table_*.csv`, `fig_*.png`) are those of the v1 paper
(`docs/drafts/manuscript_v1_fund_level.md`).

## Data sources (all free, no keys)

- SEC BDC Data Sets (loan-level schedules of investments, Oct 2022 onward):
  https://www.sec.gov/data-research/sec-markets-data/bdc-data-sets
- SEC companyfacts API (fund-level XBRL facts with filing dates): https://data.sec.gov
- Yahoo Finance via `yfinance` (daily prices, BIZD, HYG, VIX, splits)
- FRED series DGS3MO (3-month T-bill)
- EDGAR 10-Q/10-K primary documents (text, 2019-2026): https://www.sec.gov/cgi-bin/browse-edgar
- FinBERT language model (Araci 2019), `ProsusAI/finbert` on Hugging Face

## Design choices that prevent look-ahead bias

- Every SEC number is used only after its **filing date** (first-reported value,
  later restatements ignored).
- Decision dates are 50 days after each quarter end; features use filings filed
  strictly before that date and prices up to the previous close.
- Walk-forward training uses only rows whose outcome was public before the test
  date (purging).
- Imputation, winsorising and scaling are fitted on training data only.
- A placebo test with shuffled labels gives AUC near 0.5.

- Loan and peer features use only filings filed before the decision date; a
  loan's peers are other BDCs' filings that were already public.
- Text features use the latest 10-Q/10-K filed before the decision date.

See `docs/analysis_plan.md` (v1) and `docs/analysis_plan_v2.md` (v2) for the
plans fixed before any model was run.

## Use of generative AI

Code and drafts were written with the help of Claude (Anthropic); see the
acknowledgement in the manuscript.
