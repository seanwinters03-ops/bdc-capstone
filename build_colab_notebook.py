"""Builds BDC_capstone_walkthrough.ipynb: a guided Colab notebook that explains every step of the
project, shows the code that does it, and displays every result of the manuscript."""
import json
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "BDC_capstone_colab.ipynb"
BUNDLE = open(sys.argv[2]).read().strip()      # base64 of the zipped project files
cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})


def code(t, title=None, hide=False):
    meta = {"cellView": "form"} if hide else {}
    src = (f"#@title {title}\n" if title else "") + t.strip("\n")
    cells.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": src})


BUNDLE_CELL = "BUNDLE = (\n" + "\n".join(f'    "{BUNDLE[i:i + 4000]}"' for i in range(0, len(BUNDLE), 4000)) + "\n)\n" + r"""
import base64, io, zipfile, os, subprocess
REPO_URL = "https://github.com/seanwinters03-ops/bdc-capstone"
FROM_GITHUB = os.path.exists("bdc_capstone_repo/.git")
if not os.path.exists("bdc_capstone_repo/src/config.py"):
    FROM_GITHUB = subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, "bdc_capstone_repo"]).returncode == 0
    if not FROM_GITHUB:                       # no internet access to GitHub: use the packed copy
        zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall(".")
print("project files from", "GitHub" if FROM_GITHUB else "the copy packed in this notebook", ":",
      sorted(os.listdir("bdc_capstone_repo")))
"""

# =====================================================================================================
md(r"""
# Hidden Stress in Private Credit
## Loan-level early warnings from BDC filings: a guided walkthrough

AI for Finance, IE Business School, Prof. Josep Gisbert. Capstone project by Sean, December 2026.

Private-credit funds lend to mid-sized companies and value their own loans, because the loans are almost never sold. Losses can therefore stay hidden until a fund chooses to admit them. Business Development Companies (**BDCs**) are the one corner of private credit where every loan is published: each quarter a BDC reports what it paid for every loan and what it thinks the loan is worth today.

This project asks a simple question: **can we see loan trouble coming one quarter ahead, using only public information, and does it help to compare how different lenders value the very same loan?**

This notebook walks through the whole project in the order in which it was built. Each step has three parts:

- **What and why**: what the step does and why it is needed, in plain words.
- **The code**: the actual functions of the repository, run on real examples, so every rule can be checked.
- **The result**: the table or figure that the step produces, followed by a short note on **how to read it**.

Every number in the manuscript (`docs/manuscript.md`) and in the presentation is produced by the scripts in `src/` and appears in this notebook.
""")

md(r"""
### Three ways to run this notebook

Choose the mode in the form of the setup cell (Step 0), then *Runtime > Run all*. Nothing needs to be uploaded or edited.

| Mode | What it does | Time on Colab |
|---|---|---|
| **quick** (default) | shows the results the scripts saved in `outputs/` and explains them; the small examples run live; Step 12 re-runs four scripts and checks they give the same numbers | about 3 minutes |
| **core** | first rebuilds the loan panel from the parsed SEC holdings in the repository and re-runs the loan models, the fund roll-up, the trading test and the text models (Tables 1-5); every table below is then freshly computed, and Step 12 compares all of them with the saved results | about 1 hour |
| **full** | re-runs the whole pipeline from the raw SEC downloads; type an e-mail in the SEC contact box (the SEC asks every automated client for one) | about 4-6 hours |

All modes show the same numbers: the quick mode reads exactly the files that the other modes write.

### Map of the notebook

| Step | Topic | Manuscript |
|---|---|---|
| 0 | Setup | |
| 1 | The data: from SEC filings to one row per loan | Section 2.1-2.2 |
| 2 | Following a loan from one quarter to the next | Section 2.2 |
| 3 | Finding the same loan at other funds | Section 2.2, 3.2 |
| 4 | What we predict, and when: targets and timing | Section 2.3 |
| 5 | Features, models and the walk-forward test | Section 2.3-2.4 |
| 6 | Results for loans | Section 3.1, Table 1, Figure 2 |
| 7 | Do other lenders' values help? | Section 3.2, Table 2 |
| 8 | Robustness: tuning, stability over time, better matching | Section 2.4, 3.1, 3.2 |
| 9 | From loans to funds, and a trading test | Section 3.3-3.4, Tables 3-4 |
| 10 | What the text of the reports adds | Section 3.5, Table 5 |
| 11 | Limitations and conclusion | Section 4 |
| 12 | Live check: re-run part of the pipeline and compare | Reproducibility |
| Annex | How to re-run everything, file map | README |
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 0. Setup

The repository holds the code (`src/`), the saved results (`outputs/`), the frozen market prices (`data/raw/`) and the processed fund panels (`data/processed/`).

**Nothing needs to be uploaded.** The first cell clones the project's GitHub repository (https://github.com/seanwinters03-ops/bdc-capstone) into a folder `bdc_capstone_repo`. If GitHub cannot be reached, it unpacks a copy of the code and saved results packed inside this notebook instead (enough for the quick mode).

**To run:** choose the mode in the form of the second cell, then *Runtime > Run all*.
""")
code(BUNDLE_CELL, title="Get the project files from GitHub (run it, no need to open it)", hide=True)
code(r"""
import os, sys, glob, zipfile, subprocess, time

MODE = "quick"  #@param ["quick", "core", "full"]
SEC_CONTACT_EMAIL = ""  #@param {type:"string"}
# quick: saved results + four scripts re-run live (~3 min); core: rebuild loans and re-run Tables 1-5 (~1 h);
# full: everything from the raw SEC downloads (~4-6 h, needs an e-mail for the SEC contact)
if MODE == "full" and "@" not in SEC_CONTACT_EMAIL:
    raise SystemExit("Full mode downloads from the SEC, which asks for a contact: type an e-mail in SEC_CONTACT_EMAIL.")
os.environ["SEC_CONTACT_EMAIL"] = SEC_CONTACT_EMAIL
if MODE != "quick" and not FROM_GITHUB:
    raise SystemExit("The core and full modes need the GitHub repository; the packed copy only supports the quick mode.")

def find_repo():
    for c in ["bdc_capstone_repo", "/content/bdc_capstone_repo", ".", ".."]:
        if os.path.exists(os.path.join(c, "src", "config.py")):
            return os.path.abspath(c)
    return None

REPO = find_repo()
if REPO is None:
    raise SystemExit("Run the cell above first: it gets the project files.")

os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
print("repository:", REPO)
print("folders:", sorted(d for d in os.listdir(".") if not d.startswith(".")))
""", title="Find the project folder")
code(r"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 200)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
OUT = "outputs/"

def table(file, cols=None, rename=None, query=None, fmt=3):
    # show a saved results table, optionally filtered and with readable column names
    t = pd.read_csv(OUT + file if not file.startswith(("slides/", "data/")) else file)
    if query: t = t.query(query)
    if cols: t = t[cols]
    if rename: t = t.rename(columns=rename)
    display(t.round(fmt).reset_index(drop=True))

def figure(file, width=760):
    display(Image(file if file.startswith(("slides/", "outputs/")) else OUT + file, width=width))

def run(step, env=""):
    # run one script of the pipeline, as in the full mode
    print(f"running {step} ...", flush=True)
    r = subprocess.run(f"cd src && {env} python {step}.py", shell=True, capture_output=True, text=True)
    print(r.stdout[-1500:] if r.returncode == 0 else r.stderr[-3000:])

print("numpy", np.__version__, "| pandas", pd.__version__)
""", title="Libraries and small display helpers")
md(r"""
### Core and full modes: re-run the pipeline

Skipped in the quick mode. Before anything is re-run, a copy of every saved results table is kept in `saved_copy/`, so Step 12 can compare the fresh numbers with the saved ones.

- **core** re-runs, in this order: `s10_loan_panel` (one row per loan, from the parsed SEC holdings in `data/processed/`), `s11_loan_targets_peers`, `s11c_panel_summary`, `s12_loan_models` (Tables 1-2), `s13_rollup` (loan scores re-computed, Tables 3-4), `s13b_rollup_robustness`, `s16_text_models` (Table 5), `s04_build_panel`, `s07_backtest`, `s17_v2_figures` and `s18_slide_figures`.
- **full** re-runs every step of `src/run_all.py`, from the SEC downloads (`s00`) and FinBERT (`s15`, much faster on a Colab GPU) to the last table.
""")
code(r"""
import shutil, runpy
os.makedirs("saved_copy", exist_ok=True)
for f in os.listdir(OUT):
    if f.endswith(".csv"):
        shutil.copy(OUT + f, "saved_copy/" + f)          # the saved results, to compare with in Step 12
CORE = ["s10_loan_panel", "s11_loan_targets_peers", "s11c_panel_summary", "s12_loan_models", "s13_rollup",
        "s13b_rollup_robustness", "s16_text_models", "s04_build_panel", "s07_backtest", "s17_v2_figures", "s18_slide_figures"]
t0 = time.time()
if MODE == "core":
    if os.path.exists("data/processed/bdc_peer_rollup.csv"):
        os.remove("data/processed/bdc_peer_rollup.csv")   # so s13 re-computes the loan scores instead of reusing them
    for s in CORE:
        run(s)
elif MODE == "full":
    subprocess.run("pip install -q -r requirements.txt", shell=True)
    for s in runpy.run_path("src/run_all.py")["STEPS"]:
        mod, _, match = s.partition("@")
        run(mod, env=f"MATCH={match}" if match else "")
else:
    print("Quick mode: using the results saved in outputs/ by a full run.")
if MODE != "quick":
    print(f"re-run finished in {(time.time() - t0) / 60:.0f} minutes")
""", title="Re-run the pipeline (core and full modes only)")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 1. The data: from SEC filings to one row per loan

**What and why.** Since late 2022 the SEC publishes the schedule of investments of every BDC in machine-readable form (the *BDC Data Sets*). Each position comes with its cost, its fair value and a free-text description such as *"Isagenix International, LLC, First Lien Senior Secured Term Loan"*. Step `s10_loan_panel.py` turns every filing into one row per loan and reads four things from the description:

- the **borrower** name (cleaned: lower case, legal words like LLC or Inc. removed),
- the **type of loan** (first lien, second lien, unitranche, subordinated, other),
- the **maturity month**, when the description gives one,
- whether the loan pays **PIK** (payment in kind: interest paid with more debt instead of cash).

The **mark** of a loan is its fair value divided by its cost: 0.95 means the fund thinks the loan is worth 95 cents per dollar it paid.

All data sources are free and need no key: SEC BDC Data Sets, SEC companyfacts API, EDGAR filings, Yahoo Finance prices (a frozen copy is in `data/raw/`) and FRED (3-month T-bill).

The cell below runs the real parsing functions on six real descriptions of the same loan in six funds' reports for June 2024.
""")
code(r"""
from s10_loan_panel import borrower, family, maturity_ym, loan_key

examples = {
    "Barings BDC":       "Isagenix International, LLC, Wholesale, First Lien Senior Secured Term Loan",
    "Main Street":       "Isagenix International, LLC, Secured Debt",
    "MSC Income Fund":   "Isagenix International, LLC, Secured Debt",
    "Capital Southwest": "ISAGENIX INTERNATIONAL, LLC, First Lien",
    "CION":              "Isagenix International, LLC., Senior Secured First Lien Debt, 4/14/2028 Maturity",
    "Crescent Capital":  "Investments United States Debt Investments Food & Staples Retailing Isagenix International, LLC Investment Type Senior Secured First Lien Term Loan",
}
pd.DataFrame([{"fund": f, "borrower (cleaned)": borrower(d), "type of loan": family(d), "maturity": maturity_ym(d) or "-"}
              for f, d in examples.items()])
""")
md(r"""
**How to read it.** Five of the six funds give the same cleaned borrower, *isagenix international*, and the same type, *first lien*: they will be recognised as holders of the same loan. Only CION states a maturity. Crescent writes category and industry words before the name, so the cleaned name is different and the first matching rule misses it. Step 8 shows a better rule that fixes this, and what it changes.
""")
code(r"""
s = pd.read_csv(OUT + "v2_table_panel_summary.csv").set_index("measure")["value"]
def nice(v):
    try:
        x = float(v)
        return f"{100*x:.1f}%" if 0 < x < 1 else f"{x:,.0f}"
    except ValueError:
        return v
display(s.map(nice).to_frame("value"))
""", title="Size of the loan panel")
md(r"""
**How to read it.** The panel has 255,858 loan-quarters from 188 BDCs, both listed and non-traded, for quarter ends from September 2022 to June 2026. The rows on following loans and on peers are explained in the next two steps.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 2. Following a loan from one quarter to the next

**What and why.** To learn whether a loan *will* be marked down, we must find the same loan in the same fund's next report. Loans have **no identifier** in the SEC data, so step `s11_loan_targets_peers.py` gives each loan a **key**: its description with interest rates, percentages and other numbers that change every quarter removed. Same fund + same key in the next quarter = same loan.

The example below is a real BlackRock loan in two consecutive quarters. The coupon changed from 9.64% to 9.57%, but the key is identical.
""")
code(r"""
q4_2023 = "Debt Investments Machinery Service Logic Acquisition Inc. Instrument First Lien Term Loan Ref SOFR(Q) Floor 0.75% Spread 4.26% Total Coupon 9.64% Maturity 10/29/2027"
q1_2024 = "Debt Investments Machinery Service Logic Acquisition Inc. Instrument First Lien Term Loan Ref SOFR(Q) Floor 0.75% Spread 4.26% Total Coupon 9.57% Maturity 10/29/2027"
print("key, Dec 2023:", loan_key(q4_2023))
print("key, Mar 2024:", loan_key(q1_2024))
print("same loan:", loan_key(q4_2023) == loan_key(q1_2024))
""")
code(r"""
parts = {"followed to next quarter (labelled)": "followed to the next quarter (labelled)",
         "latest quarter, no next report yet": "not followed: last quarter of the BDC, no next filing yet",
         "borrower still there, description changed": "not followed: borrower still in next filing, description changed",
         "borrower gone (repaid, sold, written off)": "not followed: borrower gone from next filing (repaid, sold, written off)"}
v = {k: 100 * float(s[m]) for k, m in parts.items()}
fig, ax = plt.subplots(figsize=(9, 1.6))
left = 0
for (k, x), c in zip(v.items(), ["#1F2660", "#8C8C8C", "#4A6FA5", "#C8A26B"]):
    ax.barh(0, x, left=left, color=c, label=f"{k}: {x:.0f}%"); left += x
ax.set_xlim(0, 100); ax.set_yticks([]); ax.set_xlabel("% of all loan-quarters"); ax.grid(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.6), ncol=2, frameon=False, fontsize=9)
plt.show()
print(f"already below 90% of cost: followed loans {100*float(s['already below 90% of cost: followed loans']):.1f}%, "
      f"lost loans {100*float(s['already below 90% of cost: lost loans (next filing exists)']):.1f}%")
""", title="How many loans can be followed? (the 37% without a label)")
md(r"""
**How to read it.** 63% of loan-quarters are found again in the next report; only those can get a label (was the loan marked down or not?). The other 37% are of three kinds: the latest quarter, for which no next report exists yet (12%); loans whose borrower is still in the fund's next report but whose description changed, for example after a refinancing or a rewording (16%); and borrowers that left the portfolio (9%).

**Why it matters.** The lost loans are slightly weaker today (8.9% already below 90% of cost, against 7.7%), so some trouble is missed and the results may, if anything, understate stress. This is the first limitation in Section 4 of the manuscript. The fund-level scores in Step 9 use *all* loans, so they are not affected.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 3. Finding the same loan at other funds

**What and why.** Many loans are shared by several BDCs. If one fund has already cut a loan and another has not, one of them is out of date. A loan held by another BDC is treated as **the same loan** if it has:

1. the same cleaned borrower name,
2. the same type of loan,
3. the same maturity month, when both reports give one (46% of descriptions do).

**No look-ahead.** Another fund's value is used only if its report was public *before* our decision date. The key feature is the **peer gap**: own mark minus the median mark of the other holders. The code below is the matching step of `s11_loan_targets_peers.py`.
""")
code(r"""
import inspect, s11_loan_targets_peers as s11
src = inspect.getsource(s11.main)
start = src.index("# ---------------- peers"); end = src.index("# change in the peer")
print(src[start:end])
""", title="The matching code (from src/s11_loan_targets_peers.py)")
code(r"""
E = pd.read_csv(OUT + "v2_example_isagenix.csv", parse_dates=["period"])
jun = E[E["period"] == "2024-06-30"][["name", "borrower", "family", "maturity", "mark", "n_peers", "peer_med", "gap_peer", "mark_next"]]
display(jun.round(2).reset_index(drop=True))

piv = E.assign(fund=E["name"].str.title().str.slice(0, 22)).pivot_table(index="period", columns="fund", values="mark", aggfunc="median")
ax = (100 * piv).plot(figsize=(9, 3.8), marker="o", ms=3)
ax.axhline(90, ls=":", color="grey"); ax.axvline(pd.Timestamp("2024-06-30"), color="#9E2A2B", lw=1)
ax.set_ylabel("value, % of cost"); ax.set_title("The Isagenix loan in each fund's reports")
ax.legend(fontsize=8, loc="lower left"); plt.show()
""", title="Worked example: the Isagenix loan")
md(r"""
**How to read it.** In June 2024 (red line) Barings valued its Isagenix loan at 125% of cost, while the other funds were between 88% and 98%: a peer gap of +0.29. One quarter later every fund had cut it to about 30% (`mark_next`). Crescent's position (n_peers = 0) is the missed match from Step 1. Values above 100% can reflect a low purchase price, so a high value alone is not a mistake; the point is the disagreement between lenders.
""")
code(r"""
figure("slides/fig_peer_gap.png", 650)
print(f"Shared loans valued within 5 points of the other funds: {100*float(s['shared loans valued within 5 points of peers']):.0f}%;  "
      f"loan-quarters with another holder: {100*float(s['loan-quarters with at least one other holder']):.0f}%;  "
      f"shared borrowers per quarter: {float(s['shared borrowers per quarter (median)']):.0f}")
""", title="How often do lenders disagree? (Figure 1)")
md(r"""
**How to read it.** Each bar counts loan-quarters by how far one fund's value sits from the other funds' value of the same loan, in points of cost; the vertical axis is logarithmic. Lenders usually agree: 91% of shared loans are within 5 points. The interesting 9% disagree by more.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 4. What we predict, and when

**What and why.** Fund value (NAV) and share prices move for many reasons. Harder, more specific credit events are cleaner signs of trouble. Both targets were fixed in an analysis plan before any model was run (`docs/analysis_plan_v2.md`):

| Target | Definition | Events |
|---|---|---|
| **Markdown** | a loan valued between 90% and 150% of cost is valued **below 90%** in the next quarter | 3,132 in 148,008 loan-quarters (2.1%) |
| **PIK onset** | a loan paying no PIK starts paying PIK next quarter (only where the fund tags PIK in both reports, so a fund that merely starts tagging creates no false events) | 1,770 in 129,777 (1.4%) |

Non-accrual (the lender stops counting interest) is a third natural credit event. It is not tagged loan by loan in the SEC data (250 of 409,685 descriptions), so it is measured at fund level from the text of the reports (Step 10).

**Timing (no look-ahead bias).** Reports are due 40 to 45 days after quarter end, so every decision is taken **50 days after the quarter end**, when nearly all reports are public. A number is used only if its report was filed before the decision date. A training example is used only if its *outcome* (the next report) was also public before the test date: this is **purging**, and it stops the model from learning from the future.
""")
code(r"""
dates = pd.to_datetime(["2022-11-19","2023-02-19","2023-05-20","2023-08-19","2023-11-19","2024-02-19","2024-05-20","2024-08-19",
                        "2024-11-19","2025-02-19","2025-05-20","2025-08-19","2025-11-19","2026-02-19","2026-05-20"])
test = dates[6:]
fig, ax = plt.subplots(figsize=(10, 3.2))
for i, td in enumerate(test):
    train = [d for d in dates if d < td - pd.Timedelta(days=80)]      # outcome (next report) public before td
    ax.scatter(train, [i] * len(train), color="#4A6FA5", s=25, marker="s")
    ax.scatter([td], [i], color="#9E2A2B", s=45, marker="s")
ax.set_yticks(range(len(test))); ax.set_yticklabels([d.strftime("%b %Y") for d in test], fontsize=8)
ax.set_ylabel("test quarter"); ax.set_title("Walk-forward: blue = quarters the model learns from, red = the quarter it is tested on")
ax.grid(axis="y", visible=False); plt.show()
""", title="The walk-forward test, drawn")
md(r"""
**How to read it.** Each row is one of the nine test quarters, from May 2024 to May 2026. The model is retrained before each test quarter using only the blue quarters, whose outcomes were already public; the red quarter is never seen during training. The quarter just before the test quarter is left out because its outcome is only known after the test date (purging). This is the time-series form of cross-validation.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 5. Features, models and why machine learning

**Features** (what the model looks at, all known on the decision date):
""")
code(r"""
from s12_loan_models import LOAN, BDC, MACRO, PEER
explain = {
 "mark": "value / cost today", "d_mark_1q": "change of the mark over 1 quarter", "d_mark_2q": "change over 2 quarters",
 "pik_rate": "PIK interest rate", "yrs_to_mat": "years to maturity", "size_share": "size of the loan in the fund",
 "age_q": "quarters the fund has held it", "fam_first_lien": "type: first lien", "fam_second_lien": "type: second lien",
 "fam_unitranche": "type: unitranche", "fam_subordinated": "type: subordinated", "listed": "fund is listed on an exchange",
 "bdc_below90": "share of the fund's loans below 90%", "bdc_pik_share": "share of the fund's loans paying PIK",
 "bdc_log_size": "size of the fund (log)", "hyg_3m": "high-yield bond ETF return, last 3 months", "vix": "VIX fear index",
 "tbill": "3-month T-bill rate", "has_peer": "another fund holds the loan", "n_peers": "number of other holders",
 "gap_peer": "own mark minus median of the other holders", "gap_peer_max": "own mark minus the lowest other mark",
 "peer_min": "lowest mark of the other holders", "peer_any_below90": "another holder already values it below 90%",
 "peer_any_pik": "another holder reports PIK", "d_peer_med": "change of the other holders' median since last quarter"}
rows = [(g, f, explain[f]) for g, fs in [("loan", LOAN), ("fund", BDC), ("market", MACRO), ("other lenders (peers)", PEER)] for f in fs]
pd.DataFrame(rows, columns=["group", "feature", "meaning"])
""", title="The 26 features")
md(r"""
**Missing data.** Many fields are often empty: 54% of descriptions give no maturity, 61% of loans have no other holder, new loans have no history. Gradient boosting handles missing values natively (it learns which way to send them in each tree). For the logistic regression they are filled with the median of the *training* data, plus a 0/1 flag that says the value was missing; winsorising (cutting extreme values) and scaling are also fitted on training data only, so nothing leaks from the test quarter.

**Non-stationarity.** Credit conditions change over time. The features are ratios and changes (marks relative to cost, shares of the fund), not levels that drift; market conditions enter explicitly (bond returns, VIX, rates); and the models are refit every quarter on an expanding window, so they adapt as event rates move. Step 8 checks the results quarter by quarter.

**Models.**

- **Benchmarks**: the loan's current mark alone (a loan already marked low is more likely to fall further), and the mark plus its recent change. These are what an analyst would look at without any model.
- **Logistic regression** (the course's basic model): adds up the features with weights and turns the total into a probability.
- **Gradient boosting** (`HistGradientBoostingClassifier`): many small decision trees, each fixing the mistakes of the ones before. It can capture **interactions**, for example that a small markdown matters more when another lender has already cut the same loan, which a linear model cannot.
- Each model is run **with and without the peer features**: this ablation directly tests whether other lenders' values help.

**Why not deep learning here?** The loan data are a table of numbers, where tree ensembles are the standard and usually beat neural networks. Deep learning is used where it fits: FinBERT for text (Step 10).
""")
code(r"""
from s12_loan_models import models
for name, m in models().items():
    print(name.upper(), "->", m, "\n")
""", title="The exact model settings (from src/s12_loan_models.py)")
md(r"""
**Hyperparameters.** These settings were fixed in the analysis plan before any result was seen, so they could not be tuned on the test data. Step 8 checks that choosing them by time-series validation instead does not change the results.

**Metrics.** **AUC** (take one loan that was marked down and one that was not: the AUC is how often the model gives the first a higher risk score; 0.5 = coin flip, 1 = perfect). **Average precision** focuses on the riskiest loans; its no-skill level is the event rate. **Precision in the top 5%** is the share of the flagged loans that are actually marked down: this is what an analyst with a watch list experiences.

**Uncertainty.** All 95% intervals come from a **bootstrap that resamples whole borrowers** (500 draws), because the same borrower appears at several funds and in several quarters, so loan-quarters are not independent.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 6. Results for loans (manuscript Section 3.1, Table 1)
""")
code(r"""
names = {"mark only": "current mark only (benchmark)", "mark + change": "mark + recent change (benchmark)",
         "logit base": "logistic regression", "logit with peers": "logistic regression + peers",
         "boost base": "gradient boosting", "boost with peers": "gradient boosting + peers"}
T = pd.read_csv(OUT + "v2_table_loan_models.csv").query("subset == 'all loans'")
T = T.assign(model=T["model"].map(names), target=T["target"].map({"y_mk90": "markdown", "y_pik": "PIK onset"}))
display(T.pivot_table(index="model", columns="target", values=["auc", "pr_auc", "prec_top5"]).round(3)
         .rename(columns={"auc": "AUC", "pr_auc": "average precision", "prec_top5": "precision, top 5%"}))
print("base rates: markdown", round(T.query("target=='markdown'")["base_rate"].iloc[0], 4),
      "| PIK onset", round(T.query("target=='PIK onset'")["base_rate"].iloc[0], 4))
""", title="Table 1. Out-of-sample results, nine test quarters (May 2024 to May 2026)")
md(r"""
**How to read it.** Markdowns are predictable: gradient boosting reaches an AUC of 0.88 against 0.83 for the current mark alone. In the 5% of loans it flags each quarter, about 22% are marked down next quarter, against 2% on average: ten times the base rate. PIK switches are much harder (AUC 0.71): a switch to PIK is decided in one negotiation and comes close to a surprise at quarterly frequency.

Careful: an AUC of 0.88 does **not** mean that 88% of flagged loans are marked down. It is about ranking. About 1 in 5 flagged loans is marked down.
""")
code(r"""
figure("slides/fig_roc_markdown.png", 520)
figure("slides/fig_rates.png", 620)
""", title="Figure 2. ROC curves and markdown rates")
md(r"""
**How to read it.** The ROC curve shows, for every possible cut-off, the share of markdowns caught (up) against the share of false alarms (right); the higher the curve, the better, and the diagonal is a coin flip. The bar chart turns this into the analyst's language: an average loan is marked down 2.1% of the time next quarter; a flagged loan 21.8%. If another fund has already cut the loan, the holder follows 9.7% of the time, against 1.8%: the clearest single warning sign.
""")
code(r"""
table("v2_table_loan_vs_mark.csv", cols=["target", "model", "auc_gain", "auc_ci_lo", "auc_ci_hi", "ap_gain", "ap_ci_lo", "ap_ci_hi"],
          query="model in ['boost base', 'logit with peers', 'boost with peers']")
""", title="Is the gain over the current mark statistically significant?")
md(r"""
**How to read it.** Each row compares a model with the current mark alone on the same loans. `auc_gain` is the difference in AUC, and `auc_ci_lo` to `auc_ci_hi` its 95% interval; if the interval does not include zero, the difference is significant. Gradient boosting beats the mark by +0.05 AUC for markdowns (interval +0.04 to +0.06) and +0.07 for PIK. An honest caveat: for markdowns its *average precision* is lower than the mark's (−0.04, interval −0.05 to −0.03). The trees rank the bulk of loans better, but among the very riskiest loans the current mark is already the better guide.
""")
code(r"""
f = OUT + "v2_loan_oos.csv.gz"            # all predictions (30 MB, in the GitHub repository)
if not os.path.exists(f): f = OUT + "v2_loan_oos_2024-08-19.csv.gz"   # the part used here, packed in this notebook
O = pd.read_csv(f, parse_dates=["decision"])
d = O[(O["target"] == "y_mk90") & (O["decision"] == "2024-08-19")].copy()
d["rank_pct"] = d.groupby("model")["p"].rank(pct=True, ascending=False)
ex = d[d["borrower"].fillna("").str.contains("isagenix") & d["model"].isin(["mark only", "boost with peers"])]
names_by_cik = pd.read_csv(OUT + "v2_example_isagenix.csv").drop_duplicates("cik").set_index("cik")["name"]
ex = ex.assign(fund=ex["cik"].map(names_by_cik), model=ex["model"].map({"mark only": "current mark only", "boost with peers": "gradient boosting + peers"}))
display(ex.pivot_table(index="fund", columns="model", values="rank_pct").round(3)
        .join(ex.groupby("fund")["y"].first().rename("marked down next quarter (y)")))
""", title="The Isagenix loan through the model's eyes (decision date 19 Aug 2024)")
md(r"""
**How to read it.** Each number is the loan's position among all loans scored that day: 0.03 means among the riskiest 3%, 0.997 among the safest. Capital Southwest is missing because its loan was already below 90%, so it was not in the prediction sample. Looking only at its own mark, Barings' loan (valued at 125%) looked among the *safest* loans. The model that also sees the other funds' values ranked it among the riskiest few percent. `y = 1`: it was indeed marked down. Not every case works out: the manuscript and the presentation notes also show a false alarm and a missed case.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 7. Do other lenders' values help? (manuscript Section 3.2, Table 2)

The descriptive answer is a clear yes (9.7% against 1.8% above). The model question is sharper: once a model already sees the loan's own mark and its history, do the peer features **add** anything?
""")
code(r"""
table("v2_table_loan_peer_gain.csv", cols=["target", "model", "subset", "auc_gain", "auc_ci_lo", "auc_ci_hi"])
""", title="Table 2. Gain from adding the peer features (AUC change, 95% intervals)")
md(r"""
**How to read it.** For the logistic regression, peers significantly improve PIK prediction, especially on loans that other funds hold (+0.08 AUC, interval +0.05 to +0.11). For gradient boosting they add nothing (intervals around zero): a loan that other lenders cut is usually also slipping in its own value, and the trees already see that trend. So "what other lenders think" is the best *simple* red flag, but a flexible model finds the same information elsewhere.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 8. Robustness: tuning, stability over time, better matching

### 8a. Hyperparameter tuning by time-series validation

**What and why.** The main settings were fixed before any model ran. Here they are instead *chosen* inside each training window: the latest training quarter whose outcome is public serves as a validation quarter, every setting in a small grid (12 for boosting: learning rate × tree size × minimum leaf size; 5 penalty strengths for the logistic model) is trained on the quarters before it and scored there, and the best one is refit and used on the test quarter. The test quarter is never used to choose. Script: `s12c_tuning_and_stability.py`.
""")
code(r"""
table("v2_table_tuning.csv", cols=["target", "model", "auc_fixed", "auc_tuned", "auc_diff", "auc_lo", "auc_hi"])
ch = pd.read_csv(OUT + "v2_table_tuning_choices.csv")
display(ch[ch["model"] == "boost"][["target", "test_date", "chosen", "val_auc_best", "val_auc_worst"]].round(3))
""", title="Fixed settings against tuned settings")
md(r"""
**How to read it.** Tuning does not improve the results: markdown AUC 0.880 tuned against 0.881 fixed, PIK 0.702 against 0.707, and every interval includes zero. The chosen settings change from quarter to quarter, and the spread between the best and worst setting on the validation quarter is small (about 0.01 to 0.03 AUC). The fixed, pre-registered settings are therefore not a source of bias, and the conclusions do not depend on them.

### 8b. Stability over time (non-stationarity)
""")
code(r"""
Q = pd.read_csv(OUT + "v2_table_loan_auc_by_quarter.csv")
display(Q.pivot_table(index=["target", "decision"], columns="model", values="auc").round(3))
figure("v2_fig_loan_auc_by_quarter.png", 820)
""", title="AUC in each of the nine test quarters")
md(r"""
**How to read it.** For markdowns, gradient boosting beats the current mark in **all nine** quarters (AUC 0.83 to 0.92 against 0.79 to 0.88), including the weaker last quarter: the result is not driven by one period. For PIK it beats the mark in only six of nine quarters, which confirms that PIK switches are hard to predict and that this part of the result is less reliable.

### 8c. Better matching of the same loan across funds

**What and why.** Step 1 showed that funds such as Crescent put category words before the borrower's name, so their shared loans are missed. A second rule, fixed before looking at any model result, replaces such a long name by the short name that another fund uses in the same quarter and that ends it, after removing trailing words such as "investment type" (`s11b_better_matching.py`). The models are then re-run with the new peer features and compared with the first version on the same loans (`s12b_compare_matching.py`).
""")
code(r"""
from s11b_better_matching import TRAIL, is_name
long = "united states debt investments food staples retailing isagenix international investment type"
core = TRAIL.sub("", long)
print("after dropping trailing words:", core)
print("candidate 'isagenix international' allowed as a name:", is_name("isagenix international", 5))
print("candidate 'food staples retailing' allowed as a name:", is_name("food staples retailing", 5))
table("v2_table_matching_stats.csv", cols=["version", "share_with_peer", "agree_within_5pts", "md_rate_peer_cut", "md_rate_no_peer_cut", "n_peer_cut"])
table("v2_table_matching_compare.csv", cols=["target", "model", "auc_old", "auc_new", "auc_diff", "auc_lo", "auc_hi", "ap_old", "ap_new"],
      query="subset == 'all loans' and model.str.contains('with peers')", fmt=3)
""", title="The better rule, and what it changes")
md(r"""
**How to read it.** The better rule finds more shared loans (42% instead of 39%), and the warning sign is unchanged (9.7% against 2.0%). The models barely move: every AUC change is a few thousandths and none is clearly above zero. For markdowns, gradient boosting is even slightly worse at the very riskiest loans (average precision 0.192 to 0.185), and the newly matched loans agree with their peers a little less often (89% against 91%), a sign of some false matches. **Conclusion:** the results do not depend on the matching rule. The main results keep the first rule, because the second was designed after seeing the first results, and switching could look like tuning.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 9. From loans to funds, and a trading test (Sections 3.3-3.4)

**What and why.** An investor cannot buy a single private loan, but can buy or sell listed BDC shares. Step `s13_rollup.py` adds up the loan risk of every listed BDC:

1. on each decision date every loan the fund holds gets the gradient-boosting model's probability of a markdown next quarter (all loans, not only those that can be followed, which would use future information);
2. the **fund score** is the average of these probabilities, weighted by what the fund paid for each loan;
3. the score is tested against three fund outcomes next quarter: (A) NAV per share falls by more than 5%, (B) the share trails the BIZD BDC index by more than 10 points, (C) the price-to-NAV discount widens by more than 5 points.
""")
code(r"""
import s13_rollup
src = inspect.getsource(s13_rollup)
i = src.index('    S = pd.concat(rows)'); print(src[i:i + 520])
""", title="The roll-up code: loan probabilities to a fund score")
code(r"""
F = pd.read_csv(OUT + "v2_table_fund_models.csv")
keep = {"Score: roll_mk90": "loan risk added up (no fund or market data)", "Random forest (v1 features)": "fund model: NAV, prices, fund data",
        "Random forest (v1 + peer)": "fund model + other lenders' views", "Score: bdc_hidden90": "hidden stress share",
        "Score: bdc_gap_peer": "marks above peers (smoothing test)", "Base rate": "base rate"}
F = F[F["model"].isin(keep)].assign(model=lambda x: x["model"].map(keep),
      target=lambda x: x["target"].map({"y_nav": "A: NAV falls > 5%", "y_mkt": "B: trails index > 10 pts", "y_disc": "C: discount widens > 5 pts"}))
F["AUC [95%]"] = F.apply(lambda r: f"{r.auc:.2f} [{r.auc_lo:.2f}, {r.auc_hi:.2f}]", axis=1)
display(F.pivot_table(index="model", columns="target", values="AUC [95%]", aggfunc="first"))
figure("slides/fig_fund_auc.png", 620)
""", title="Table 3. Predicting fund outcomes next quarter (45 listed BDCs, 10 test dates)")
md(r"""
**How to read it.** Built only from the schedules of investments, the loan risk score ranks funds by NAV-drop risk with an AUC of 0.75 and by underperformance with 0.71: much better than chance. But it adds nothing to the fund model that already sees NAV and the share price: the funds whose loans deteriorate are the funds whose prices are already falling. There is **no evidence of profitable smoothing detection**: funds valuing loans above their peers do *not* do worse later (AUC below 0.5 means, if anything, the opposite). Nothing predicts discount widening well.
""")
code(r"""
B = pd.read_csv(OUT + "v2_table_backtest.csv")
B = B[B["strategy"].isin(["Equal weight (all BDCs)", "BIZD ETF", "Avoid: loan roll-up markdown risk", "Avoid: RF v1 features (target B)",
                          "Avoid: hidden stress", "Long-short: loan roll-up markdown risk"])]
show = B.assign(**{"return / yr": B.ann_return.map("{:+.1%}".format), "Sharpe": B.sharpe.round(2),
                   "max drawdown": B.max_drawdown.map("{:.1%}".format), "turnover per rebalance": B.avg_turnover.map("{:.0%}".format),
                   "total costs": B.cost_drag.map("{:.1%}".format)})
display(show[["strategy", "return / yr", "Sharpe", "max drawdown", "turnover per rebalance", "total costs"]].reset_index(drop=True))
figure("slides/fig_cumret.png", 640)
""", title="Table 4. Trading test, 20 May 2024 to 19 Nov 2026, after 0.2% trading costs")
md(r"""
**How funds are ranked.** On each decision date the ~45 listed funds are sorted by their fund score. The lowest 20% (about 9 funds) are the **safest**, the highest 20% the **riskiest**. *Avoid* holds all funds except the riskiest, in equal amounts; *long-short* buys the safest and bets against the riskiest in equal amounts. Positions are held until the next decision date, then re-ranked; every trade pays 0.2%.

**How to read it.** All BDCs lost money in this period (equal weight −8.1% a year). Avoiding the riskiest fifth lost about 3 points a year less but did not beat the BIZD index, which holds mostly the largest, safest BDCs. The long-short spread earned +17.4% a year (Sharpe 1.1, maximum drawdown −8.5%), with high turnover (125% of the portfolio per rebalance) and 2.5% of total costs over the period.
""")
code(r"""
R = pd.read_csv(OUT + "v2_table_rollup_robustness.csv").query("signal == 'roll_mk90' and rule == 'long_short'")
display(R[["flag_frac", "cost_bps", "period", "ann_return", "sharpe", "max_drawdown", "ann_return_with_1pct_borrow", "avg_turnover"]].round(3))
""", title="How robust is the 17% a year?")
md(r"""
**How to read it.** The long-short return survives higher costs (13.9% a year at 0.8% per trade), a 1% a year fee for borrowing the shares sold short (16.2%), and flagging 10% or 30% of funds instead of 20%. But it is concentrated in time: 7.4% a year in the first half of the test period, 28.0% in the second. Betting against small, troubled funds is often impossible or expensive in practice, and there is no significance test for it, so it is a **hint** that the ranking carries information, not a proven strategy.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 10. What the text of the reports adds (Section 3.5)

**What and why.** Loan data start in 2022, but text reaches back to the 2020 shock. Steps `s14`-`s16` download all 1,402 quarterly and annual reports (10-Q and 10-K) of the listed BDCs from 2019 to 2026, take up to 60 sentences about credit quality from each management discussion, and score them with **FinBERT**, a deep-learning language model trained on financial text (Araci, 2019). The tone of a report is the average probability of "negative" minus "positive". The **non-accrual rate** is also read from the text (found in 53% of reports). Two targets: (T1) the non-accrual rate rises by more than 0.5 points by the next report; (T2) the share trails BIZD by more than 10 points. Earnings-call transcripts were not used because they are licensed, so nobody could reproduce the work.
""")
code(r"""
figure("slides/fig_text.png", 640)
table("v2_table_text_models.csv", cols=["target", "model", "n", "events", "auc", "auc_lo", "auc_hi"])
table("v2_table_text_gain.csv")
table("v2_table_text_fund_gain.csv")
""", title="Figure 4 and Table 5. Tone over time, and does text predict?")
md(r"""
**How to read it.** The text tells the history well: tone turns sharply negative in 2020 and the non-accrual rate rises in 2020 and again from 2024. As a forecast it fails: no model is reliably better than a coin flip (intervals include 0.5). Adding text to the market-only model raises the AUC significantly, but only from below 0.5 to about 0.5. Added to the 2024-2026 fund models, text changes nothing (random forest +0.00 for NAV drops). The wording describes stress that prices and the reports' own numbers have already made public.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 11. Limitations and conclusion

**What the project shows.**

- At loan level, machine learning gives a useful quarterly **watch list**: the 5% of loans it flags are marked down ten times more often than average, and the gain over the current mark is statistically reliable, stable in all nine test quarters and not sensitive to tuning.
- **What other lenders think** of the same loan is the clearest simple red flag (five times the markdown rate), but a flexible model already finds the same information in the loan's own history.
- At fund level the loan data confirm what prices already show, with no sign of loss smoothing; the long-short result is a hint, not a strategy.
- The **text** of the reports describes the 2020 crisis but does not warn about what comes next.

**Limitations** (Section 4 of the manuscript).

1. Loan data start in late 2022: nine test quarters and no full credit cycle.
2. 37% of loan-quarters cannot be followed to the next quarter and get no label; they are slightly weaker, so stress may be understated.
3. Matching loans by name can miss loans or join two loans of one borrower; this noise weakens the peer effect, and a better rule leaves the results unchanged.
4. BDCs that merged or delisted are missing from the price data (survivorship bias in the fund and trading tests).
5. The trading result is concentrated in the second half of the test period and needs short positions in small, troubled funds.
6. FinBERT was trained on news and analyst reports, not on legal filing language, and reads only a sample of sentences.

**Use in practice.** A model used for investment or valuation decisions falls under model-risk rules (for example SR 11-7 in the US): documentation, independent validation and monitoring for drift. It should flag loans for an analyst; it does not replace the fund's valuation committee.

**Use of generative AI.** Claude (Anthropic) helped write and document the code, draft and edit the manuscript, and prepare the slides and this notebook. The author chose the topic and design, reviewed the code and every result, and is responsible for the content.
""")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Step 12. Live check: re-run part of the pipeline here and compare

**What and why.** In the quick mode, the tables above were read from the files the scripts saved. To show that the code really produces them, this step runs four scripts of the pipeline again, right now, in this Colab session, and compares every number they write with the saved version:

| Script | What it re-computes | Time |
|---|---|---|
| `s16_text_models.py` | the text models, walk-forward over 2019-2026 (Table 5) | about 2 min |
| `s13b_rollup_robustness.py` | the trading test of the fund risk score with its robustness checks, turnover and costs (Section 3.4) | seconds |
| `s04_build_panel.py` + `s07_backtest.py` | the first version's fund panel and its trading test | seconds |

In the **core** and **full** modes the whole pipeline (or its loan, fund, trading and text part) was already re-run at the start, so this step only compares: every results table written in this session against the saved one.

If Colab has different library versions from the ones in `requirements.txt`, tiny differences in the last decimals are possible; the comparison below shows them openly.
""")
code(r"""
QUICK_CHECK = ["v2_table_text_models.csv", "v2_table_text_gain.csv", "v2_table_rollup_robustness.csv", "table_backtest.csv"]
CORE_CHECK = QUICK_CHECK + ["v2_table_loan_models.csv", "v2_table_loan_peer_gain.csv", "v2_table_loan_vs_mark.csv",
                            "v2_table_fund_models.csv", "v2_table_backtest.csv", "v2_table_panel_summary.csv"]
if MODE == "quick":
    CHECK = QUICK_CHECK
    for step in ["s16_text_models", "s13b_rollup_robustness", "s04_build_panel", "s07_backtest"]:
        run(step)
elif MODE == "core":
    CHECK = CORE_CHECK
else:
    CHECK = sorted(f for f in os.listdir("saved_copy") if f.endswith(".csv"))
print("tables to compare:", len(CHECK))
""", title="Re-run four scripts now (quick mode, about 3 minutes)")
code(r"""
rows = []
for f in CHECK:
    a, b = pd.read_csv("saved_copy/" + f, low_memory=False), pd.read_csv(OUT + f, low_memory=False)
    same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
    num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])] if same_shape else []
    txt = [c for c in a.columns if c not in num] if same_shape else []
    diff = float(np.nanmax(np.abs(a[num].values - b[num].values))) if num else 0.0
    text_diff = int((a[txt].astype(str) != b[txt].astype(str)).values.sum()) if txt else 0
    ok = same_shape and text_diff == 0
    rows.append({"table": f, "rows": len(b), "same size": same_shape,
                 "largest difference in any number": diff, "different text cells": text_diff,
                 "result": "identical" if ok and diff < 1e-9 else ("same up to rounding" if ok and diff < 1e-3 else "differs")})
display(pd.DataFrame(rows))
""", title="Compare the fresh results with the saved ones")
md(r"""
**How to read it.** Each row is one results table of the manuscript. *identical* means every number the script just produced equals the saved one, so the tables shown above come straight from this code. In our own clean re-run from an empty folder every table matched exactly. If Colab's library versions differ from `requirements.txt`, the last decimals can differ slightly; any difference is shown here openly.
""")
code(r"""
table("v2_table_text_models.csv", cols=["target", "model", "n", "events", "auc", "auc_lo", "auc_hi"])
table("v2_table_rollup_robustness.csv")
""", title="The fresh results, just re-computed")

# ----------------------------------------------------------------------------------------------------
md(r"""
## Annex. How to re-run everything, and where each result comes from

- **Everything at once:** choose `MODE = "full"` in the setup cell (with an e-mail for the SEC) and run all cells, or run `python src/run_all.py` in a terminal. About 4 hours on a CPU.
- **One step:** for example `run("s12_loan_models")`, or `run("s12_loan_models", env="MATCH=_m2")` for the better-matching version.
- **Dependencies:** `requirements.txt` (pandas, numpy, scikit-learn, matplotlib, requests, yfinance, torch and transformers for FinBERT).
- **Randomness:** every model and bootstrap uses the fixed seed in `src/config.py`, so a re-run gives the same numbers. Yahoo prices are frozen in `data/raw/` because Yahoo revises its history.
""")
code(r"""
print(open("README.md").read()[open("README.md").read().find("| Step |"):][:6000])
""", title="The file map from the README (which script makes which table)")
code(r"""
import ast
for f in sorted(os.listdir("src")):
    if f.endswith(".py"):
        doc = ast.get_docstring(ast.parse(open("src/" + f).read())) or ""
        lines = [l for l in doc.splitlines() if l.strip()]
        print(f"{f:32s} {(lines[0] if lines else '')[:110]}")
""", title="Every script and what it does (first line of its description)")

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "toc_visible": True},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:03d}"
json.dump(nb, open(OUT, "w"), indent=1)
print(len(cells), "cells ->", OUT)
