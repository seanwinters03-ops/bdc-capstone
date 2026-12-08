"""
Step 5 - Walk-forward (expanding window) training and out-of-sample prediction.

HOW THE VALIDATION WORKS (plain language)
-----------------------------------------
We pretend to stand on each test date in turn (May 2024 ... Aug 2026). On each
test date we train every model ONLY on past rows whose outcome was already
publicly known on that date, then predict the risk of every BDC for the coming
quarter. We then move one quarter forward and repeat (the training window
grows: "expanding window"). The predictions collected this way are genuinely
out-of-sample: no model ever saw the future.

Hyper-parameters (e.g. tree depth) are chosen INSIDE each training window by
a smaller walk-forward on the training data only ("nested" validation).

Output: outputs/oos_predictions.csv  (one row per BDC x test date x model x target)
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------------------
# Feature groups
# ----------------------------------------------------------------------------
FUND = ["nav_chg_1q", "nav_chg_4q", "nii_yield", "leverage", "log_size", "late_filer"]
MARKET = ["p_nav", "ret_3m", "exret_3m", "ret_12m", "vol_3m",
          "hyg_3m", "bizd_3m", "vix", "tbill", "tbill_chg_1y"]
LOAN = ["below80", "below90", "port_mark", "mark_disp", "pik_share", "top10_conc",
        "d_below80", "d_below90", "d_port_mark", "log_npos"]
ALL = FUND + MARKET + LOAN
NO_LOAN = FUND + MARKET
SIMPLE4 = ["nav_chg_1q", "p_nav", "leverage", "nii_yield"]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each feature to its 1st-99th percentile, learned on TRAINING data
    only (limits the influence of extreme values in a small sample)."""
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X, 1, axis=0)
        self.hi_ = np.nanpercentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def logit(C=1.0):
    # median imputation + "was missing" flags, learned on training data only
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), Winsorizer(),
                         StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def forest(min_leaf=10, max_feat=0.33):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         RandomForestClassifier(n_estimators=500, min_samples_leaf=min_leaf,
                                                max_features=max_feat, n_jobs=-1,
                                                random_state=config.RANDOM_SEED))


def boosting(depth=2, lr=0.05):
    # histogram gradient boosting handles missing values natively
    return HistGradientBoostingClassifier(max_depth=depth, learning_rate=lr, max_iter=150,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          random_state=config.RANDOM_SEED)


# model name -> (feature list, list of candidate models = the tuning grid)
def model_specs():
    specs = {
        # --- simple baselines: one-variable logistic regressions ---
        "Base rate": (None, None),
        "Persistence (last NAV change)": (["nav_chg_1q"], [logit(1e6)]),
        "Price-to-NAV discount": (["p_nav"], [logit(1e6)]),
        "Momentum (3m excess return)": (["exret_3m"], [logit(1e6)]),
        "Simple logit (4 vars)": (SIMPLE4, [logit(1e6)]),
    }
    for tag, feats in (("all features", ALL), ("no loan data", NO_LOAN)):
        specs[f"Logit-L2 ({tag})"] = (feats, [logit(C) for C in (0.01, 0.1, 1.0)])
        specs[f"Random forest ({tag})"] = (feats, [forest(l, f) for l in (5, 20) for f in (0.33, "sqrt")])
        specs[f"Gradient boosting ({tag})"] = (feats, [boosting(d, lr) for d in (2, 3) for lr in (0.03, 0.1)])
    return specs


def label_known_date(df, target):
    """Date on which a row's outcome became public (purging rule)."""
    if target.startswith("y_nav"):
        return pd.to_datetime(df["nav_fwd_filed"])
    return pd.to_datetime(df["next_date"])


def fit_predict(cands, feats, train, test, target):
    """Pick the best candidate by inner walk-forward, refit on all training
    rows, predict test rows."""
    X, y = train[feats], train[target].astype(int)
    if len(cands) > 1:
        dates = sorted(train["date"].unique())
        scores = np.zeros(len(cands))
        for v in dates[-3:]:                       # inner validation dates
            known = label_known_date(train, target) < v
            tr, va = train[(train["date"] < v) & known], train[train["date"] == v]
            if va[target].sum() == 0 or tr[target].sum() < 3:
                continue
            for i, m in enumerate(cands):
                mm = clone(m).fit(tr[feats], tr[target].astype(int))
                scores[i] += average_precision_score(va[target], mm.predict_proba(va[feats])[:, 1])
        best = cands[int(np.argmax(scores))]
    else:
        best = cands[0]
    model = clone(best).fit(X, y)
    return model.predict_proba(test[feats])[:, 1], best


def walk_forward(panel, target, specs=None, verbose=True):
    specs = specs or model_specs()
    panel = panel.dropna(subset=[target]).copy()
    dates = sorted(panel["date"].unique())
    test_dates = dates[config.MIN_TRAIN_QUARTERS:]
    out = []
    for t in test_dates:
        known = label_known_date(panel, target) < t
        train = panel[(panel["date"] < t) & known]
        test = panel[panel["date"] == t]
        for name, (feats, cands) in specs.items():
            if feats is None:
                prob = np.full(len(test), train[target].mean())
                chosen = "-"
            else:
                prob, best = fit_predict(cands, feats, train, test, target)
                chosen = str(best.get_params().get("logisticregression__C",
                             best.get_params().get("randomforestclassifier__min_samples_leaf",
                             best.get_params().get("max_depth", ""))))
            out.append(pd.DataFrame({"ticker": test["ticker"].values, "date": t, "target": target,
                                     "model": name, "prob": prob, "y": test[target].values,
                                     "n_train": len(train), "chosen": chosen}))
        if verbose:
            print(f"  {target} {pd.Timestamp(t).date()}: train {len(train)} rows "
                  f"({int(train[target].sum())} events), test {len(test)} ({int(test[target].sum())} events)")
    return pd.concat(out, ignore_index=True)


def main():
    panel = pd.read_csv(config.PROC / "panel.csv", parse_dates=["date", "next_date", "nav_fwd_filed"])
    preds = pd.concat([walk_forward(panel, "y_nav"), walk_forward(panel, "y_mkt")], ignore_index=True)
    preds.to_csv(config.OUT / "oos_predictions.csv", index=False)
    print("saved", len(preds), "predictions")


if __name__ == "__main__":
    main()
