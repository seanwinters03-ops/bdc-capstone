"""
Step 8 - Robustness checks listed in the analysis plan (all reported).

  R1  two halves of the test window (first 5 vs last 5 test dates)
  R2  transaction costs of 10 and 40 bp instead of 20 bp
  R3  flag the riskiest 10% or 30% instead of 20%
  R4  alternative target thresholds (NAV drop > 3%; trail BIZD by > 5 pp),
      re-estimated from scratch with the same walk-forward procedure
  R5  trading rule driven by the NAV-drop (target A) model instead of target B

Outputs: outputs/table_robust_*.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
import s05_models as M
import s07_backtest as B

KEY_MODELS = ["Random forest (all features)", "Random forest (no loan data)", "Logit-L2 (all features)",
              "Simple logit (4 vars)", "Price-to-NAV discount", "Persistence (last NAV change)", "Base rate"]


def cls_metrics(preds, label):
    rows = []
    for (t, m), g in preds.groupby(["target", "model"]):
        if m not in KEY_MODELS:
            continue
        rows.append({"check": label, "target": t, "model": m, "events": int(g["y"].sum()), "rows": len(g),
                     "AUC": roc_auc_score(g["y"], g["prob"]) if g["y"].nunique() == 2 else np.nan,
                     "AP": average_precision_score(g["y"], g["prob"]) if g["y"].sum() else np.nan})
    return rows


def main():
    adj, tb, panel, preds = B.load()
    dates = sorted(preds["date"].unique())
    first, second = dates[:5], dates[5:]

    # ---- R1 sub-periods: classification and trading
    rows = cls_metrics(preds[preds["date"].isin(first)], "R1 first half (May 2024 - May 2025)")
    rows += cls_metrics(preds[preds["date"].isin(second)], "R1 second half (Aug 2025 - Aug 2026)")
    bt_rows = []
    for label, ds in (("R1 first half", first), ("R1 second half", second)):
        t, _ = B.backtest_table(adj, tb, panel, preds, dates=ds)
        bt_rows.append(t.assign(check=label))

    # ---- R2 costs, R3 share flagged
    for c in (10, 40):
        t, _ = B.backtest_table(adj, tb, panel, preds, cost_bps=c)
        bt_rows.append(t.assign(check=f"R2 cost {c} bp"))
    for k in (0.10, 0.30):
        t, _ = B.backtest_table(adj, tb, panel, preds, k=k)
        bt_rows.append(t.assign(check=f"R3 flag {int(k*100)}%"))

    # ---- R5 trading on the NAV-drop model
    t, _ = B.backtest_table(adj, tb, panel, preds, target="y_nav")
    bt_rows.append(t.assign(check="R5 rule uses target-A (NAV) model"))

    # ---- R4 alternative thresholds, re-estimated
    p2 = panel.copy()
    p2["y_nav3"] = np.where(p2["nav_fwd"].notna(), (p2["nav_fwd"] < -0.03).astype(float), np.nan)
    p2["y_mkt5"] = np.where(p2["exret_fwd"].notna(), (p2["exret_fwd"] < -0.05).astype(float), np.nan)
    specs = {k: v for k, v in M.model_specs().items() if k in KEY_MODELS}
    alt = pd.concat([M.walk_forward(p2, "y_nav3", specs, verbose=False),
                     M.walk_forward(p2, "y_mkt5", specs, verbose=False)], ignore_index=True)
    alt.to_csv(config.OUT / "oos_predictions_alt_thresholds.csv", index=False)
    rows += cls_metrics(alt, "R4 alternative thresholds")

    cls = pd.DataFrame(rows)
    cls.round(4).to_csv(config.OUT / "table_robust_classification.csv", index=False)
    bt = pd.concat(bt_rows, ignore_index=True)
    bt.round(4).to_csv(config.OUT / "table_robust_backtest.csv", index=False)
    pd.set_option("display.width", 220)
    print(cls.round(3).to_string(index=False))
    keep = bt["strategy"].str.contains("Equal weight|Random forest \\(all|Price-to-NAV|BIZD|Long")
    print(bt.loc[keep, ["check", "strategy", "ann_return", "sharpe", "max_drawdown", "turnover"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
