"""
Step 12c (v2, robustness) - Hyperparameter tuning check and stability over time.

1. TUNING. The main models use settings fixed in the analysis plan before any
   model was run. Here the settings are instead CHOSEN by time-series
   validation inside each training window, never using the test quarter:
     for each test date, the most recent training quarter whose outcome is
     already public is held out as a validation quarter; every setting in a
     small grid is trained on the quarters before it (purged the same way) and
     scored on it (AUC); the best setting is refit on the full training window
     and used to predict the test quarter.
   Grids: gradient boosting learning_rate x max_leaf_nodes x min_samples_leaf
   (12 settings); logistic regression strength C (5 settings).
   The tuned predictions are compared with the fixed-setting predictions of
   step 12 on the same loans (borrower-cluster bootstrap, 500 draws).
2. STABILITY. AUC of each main model in each of the 9 test quarters.

Outputs: outputs/v2_table_tuning.csv, v2_table_tuning_choices.csv,
         v2_table_loan_auc_by_quarter.csv, v2_fig_loan_auc_by_quarter.png
"""
import itertools
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from s12_loan_models import BASE, add_macro, models

warnings.filterwarnings("ignore")

GB_GRID = [dict(learning_rate=lr, max_leaf_nodes=nl, min_samples_leaf=ms)
           for lr, nl, ms in itertools.product([0.05, 0.1], [15, 31, 63], [50, 300])]
LR_GRID = [0.01, 0.1, 0.5, 1.0, 10.0]


def gb(**kw):
    p = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0,
             random_state=config.RANDOM_SEED)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


def lr(C):
    m = clone(models()["logit"])
    m.set_params(logisticregression__C=C)
    return m


def load():
    L = pd.read_csv(config.PROC / "loan_model_panel.csv.gz", parse_dates=["period", "filed", "decision", "filed_next"],
                    low_memory=False)
    for f in ["first_lien", "second_lien", "unitranche", "subordinated"]:
        L["fam_" + f] = (L["family"] == f).astype(float)
    L["listed"] = L["listed"].astype(float)
    L["pik_rate"] = L["pik_rate"].fillna(0)
    return add_macro(L)


def tune():
    L = load()
    dates = sorted(L["decision"].unique())
    out, choices = [], []
    for target in ["y_mk90", "y_pik"]:
        D = L[L[target].notna()].copy()
        D["pik"] = D["pik"].astype(float)
        feats = BASE + (["pik"] if target == "y_mk90" else [])
        for td in dates[6:]:
            tr = D[D["filed_next"] < td]
            te = D[D["decision"] == td]
            if te.empty or tr[target].sum() < 20:
                continue
            vdate = tr["decision"].max()                       # latest training quarter = validation quarter
            itr, val = tr[tr["filed_next"] < vdate], tr[tr["decision"] == vdate]
            res = te[["rid", "decision", "borrower", target]].rename(columns={target: "y"}).copy()
            for name, grid, make in [("boost", GB_GRID, lambda g: gb(**g)), ("logit", LR_GRID, lr)]:
                scores = []
                for g in grid:
                    m = make(g).fit(itr[feats], itr[target])
                    scores.append(roc_auc_score(val[target], m.predict_proba(val[feats])[:, 1]))
                best = grid[int(np.argmax(scores))]
                res[f"{name} base tuned"] = make(best).fit(tr[feats], tr[target]).predict_proba(te[feats])[:, 1]
                choices.append({"target": target, "test_date": pd.Timestamp(td).date(), "model": name,
                                "chosen": str(best), "val_auc_best": max(scores), "val_auc_worst": min(scores)})
            res["target"] = target
            out.append(res)
            print(target, pd.Timestamp(td).date(), "validation quarter", pd.Timestamp(vdate).date(),
                  choices[-2]["chosen"], "C =", choices[-1]["chosen"], flush=True)
    T = pd.concat(out, ignore_index=True)
    T.to_csv(config.OUT / "v2_loan_oos_tuned.csv.gz", index=False, compression="gzip")
    pd.DataFrame(choices).to_csv(config.OUT / "v2_table_tuning_choices.csv", index=False)
    return T


def compare(T):
    O = pd.read_csv(config.OUT / "v2_loan_oos.csv.gz", parse_dates=["decision"])
    T["decision"] = pd.to_datetime(T["decision"])
    rng = np.random.default_rng(config.RANDOM_SEED + 3)
    rows = []
    for t in ["y_mk90", "y_pik"]:
        for name in ["boost", "logit"]:
            fx = O[(O["target"] == t) & (O["model"] == f"{name} base")][["rid", "decision", "p", "y", "borrower"]]
            M = fx.merge(T[T["target"] == t][["rid", "decision", f"{name} base tuned"]], on=["rid", "decision"])
            y, a, b = M["y"].values, M[f"{name} base tuned"].values, M["p"].values
            cl = M["borrower"].where(M["borrower"].fillna("") != "", M["rid"].astype(str)).values
            groups = pd.Series(np.arange(len(y))).groupby(cl).indices
            keys = list(groups)
            ds, ps = [], []
            for _ in range(500):
                r = np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), len(keys))])
                ds.append(roc_auc_score(y[r], a[r]) - roc_auc_score(y[r], b[r]))
                ps.append(average_precision_score(y[r], a[r]) - average_precision_score(y[r], b[r]))
            rows.append({"target": t, "model": name, "n": len(y), "auc_fixed": roc_auc_score(y, b),
                         "auc_tuned": roc_auc_score(y, a), "auc_diff": roc_auc_score(y, a) - roc_auc_score(y, b),
                         "auc_lo": np.percentile(ds, 2.5), "auc_hi": np.percentile(ds, 97.5),
                         "ap_fixed": average_precision_score(y, b), "ap_tuned": average_precision_score(y, a),
                         "ap_lo": np.percentile(ps, 2.5), "ap_hi": np.percentile(ps, 97.5)})
    R = pd.DataFrame(rows)
    R.to_csv(config.OUT / "v2_table_tuning.csv", index=False)
    print(R.round(3).to_string())


def stability():
    O = pd.read_csv(config.OUT / "v2_loan_oos.csv.gz", parse_dates=["decision"])
    rows = []
    for (t, m, d), g in O[O["model"].isin(["mark only", "logit base", "boost base", "boost with peers"])].groupby(
            ["target", "model", "decision"]):
        rows.append({"target": t, "model": m, "decision": d.date(), "n": len(g), "events": int(g["y"].sum()),
                     "auc": roc_auc_score(g["y"], g["p"]) if g["y"].nunique() == 2 else np.nan})
    Q = pd.DataFrame(rows)
    Q.to_csv(config.OUT / "v2_table_loan_auc_by_quarter.csv", index=False)
    print(Q.pivot_table(index=["target", "decision"], columns="model", values="auc").round(3).to_string())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (t, lab) in zip(axes, [("y_mk90", "Markdown below 90% of cost"), ("y_pik", "Switch to PIK")]):
        for m, c in [("mark only", "#8C8C8C"), ("logit base", "#C8A26B"), ("boost base", "#1F2660")]:
            s = Q[(Q["target"] == t) & (Q["model"] == m)]
            ax.plot(pd.to_datetime(s["decision"]), s["auc"], marker="o", color=c, label=m)
        ax.axhline(0.5, ls=":", color="#999999")
        ax.set_title(lab); ax.set_ylim(0.4, 1.0); ax.grid(alpha=0.3)
    axes[0].set_ylabel("AUC in the test quarter"); axes[0].legend(loc="lower left")
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(config.OUT / "v2_fig_loan_auc_by_quarter.png", dpi=200)


def main():
    stability()
    compare(tune())


if __name__ == "__main__":
    main()
