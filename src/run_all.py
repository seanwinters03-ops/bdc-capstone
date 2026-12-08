"""Run the whole pipeline end to end (raw data -> every table and figure)."""
import os
import runpy
import time

STEPS = ["s00_download", "s01_parse_holdings", "s02_fund_facts", "s03_loan_features",
         "s04_build_panel", "s05_models", "s06_evaluate", "s07_backtest",
         "s08_robustness", "s09_interpret_and_checks",
         # v2: loan level, peers, text
         "s10_loan_panel", "s11_loan_targets_peers", "s11c_panel_summary", "s12_loan_models", "s13_rollup",
         "s13b_rollup_robustness", "s14_text_download", "s15_text_features",
         "s16_text_models", "s13c_text_with_loans", "s17_v2_figures",
         # robustness: better matching of the same loan across BDCs
         "s11b_better_matching", "s12_loan_models@_m2", "s12b_compare_matching", "s12c_tuning_and_stability", "s18_slide_figures"]

if __name__ == "__main__":
    for step in STEPS:
        t0 = time.time()
        print(f"\n===== {step} =====")
        mod, _, match = step.partition("@")
        os.environ["MATCH"] = match          # "_m2" = rerun step 12 with the better matching
        runpy.run_module(mod, run_name="__main__")
        print(f"----- {step} done in {time.time() - t0:.0f}s")
