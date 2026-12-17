# Explainable Credit Default Model

I built a credit default model the way a bank would need one: evaluated properly on imbalanced
data, with a decision threshold set from what each kind of mistake costs, a reason for every
decision, and a check that the model treats groups of customers fairly. A Streamlit dashboard
lets a credit manager move the threshold and see what changes.

![Precision-recall](reports/figures/pr_curves.png)

## The problem

South African lenders make credit decisions all day, and a model that only maximises accuracy
is not good enough for that job.

- **Defaults are the minority.** In this data 22% of customers default, so a model that approves
  everyone is 78% accurate and useless. I report PR-AUC, which starts at the default rate for a
  model with no skill, so improvements are easy to read.
- **Mistakes cost different amounts.** Approving someone who defaults loses most of the
  exposure. Declining someone who would have repaid loses the interest margin and a customer.
  The cut-off should come from those costs, not from 0.5.
- **Customers can ask why.** Section 71 of POPIA restricts decisions made only by automated
  processing and requires that the person can be told the underlying logic and can respond.
  The National Credit Act already expects lenders to give reasons for declining credit. So every
  score needs reasons a person can read.
- **Unfair discrimination is prohibited.** Section 9 of the Constitution lists sex, age and
  marital status among the protected grounds, and the National Credit Act prohibits unfair
  discrimination in granting credit. Leaving those fields out of the model is not enough on its
  own, because other features can stand in for them, so I measure outcomes by group.

## Data

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
(Yeh and Lien, 2009, UCI Machine Learning Repository, CC BY 4.0): 30,000 credit card holders at a
Taiwanese bank. For each customer there are six months (April to September 2005) of repayment
status, statement balances and payments, plus their credit limit, education, sex, age and
marital status, and whether they defaulted the next month. Amounts are New Taiwan dollars.

I could not find a public South African loan-level dataset with this detail. Bureau and bank
data here is protected by the National Credit Act and POPIA, which is how it should be. The
Taiwanese data has the same shape as a local card book (limit, monthly status, balance,
payment), so the method carries over to a South African portfolio unchanged.

Sex, age and marital status are never model inputs. They are kept only for the fairness audit.

## Architecture

```mermaid
flowchart LR
    UCI[(UCI zip)] -->|download.py| RAW[data/raw .xls]
    RAW -->|data.py: clean + validate| CLEAN[data/processed parquet]
    CLEAN -->|split 60/20/20| SPLIT{train / valid / test}
    SPLIT -->|features.py| FEAT[feature matrix<br/>no sensitive attributes]
    FEAT --> LR[Logistic regression baseline]
    FEAT --> GBM[LightGBM<br/>early stopping on valid PR-AUC]
    GBM -->|valid set| THR[evaluation.py<br/>cost-optimal threshold]
    GBM -->|test set| SHAP[explain.py<br/>TreeSHAP reason codes]
    THR --> FAIR[fairness.py<br/>fairlearn MetricFrame]
    SHAP --> ART[(artifacts/)]
    FAIR --> ART
    LR --> ART
    ART -->|report.py| REP[reports/results.md + figures]
    ART -->|read only| APP[Streamlit dashboard<br/>app/]
```

| Folder / module | What it does |
| --- | --- |
| `src/credit_risk/config.py` | Settings from environment variables: folders, seed, error costs |
| `download.py` | Fetches the UCI zip and extracts only the expected spreadsheet |
| `data.py` | Renames and decodes columns, validates the data, makes the stratified split |
| `features.py` | Utilisation, payment ratios, delinquency counts, education dummies |
| `models.py` | Logistic regression baseline and LightGBM with early stopping |
| `evaluation.py` | PR-AUC, decision metrics, cost per customer, threshold search |
| `explain.py` | TreeSHAP values, global importance, per-customer reason codes |
| `fairness.py` | fairlearn MetricFrame per group, parity and equalised odds gaps |
| `train.py` | Runs the whole pipeline and saves artifacts |
| `report.py` | Writes `reports/results.md` and the figures |
| `theme.py` | The one file with every colour and font |
| `app/` | Streamlit dashboard (charts, HTML components, theme) |
| `tests/` | 51 tests on synthetic data; no download needed |

## Method

1. **Split** the 30,000 customers 60/20/20, stratified on default. The validation set is used
   for early stopping and for choosing the threshold. The test set is scored once at the end.
2. **Models.** A standardised logistic regression is the baseline. LightGBM is the challenger,
   with small trees (15 leaves, at least 50 customers per leaf) and early stopping on validation
   PR-AUC. Neither model is re-weighted for class imbalance: re-weighting distorts the
   probabilities, and the threshold already deals with the imbalance where it matters.
3. **Threshold.** For every threshold from 0.02 to 0.98 I count the missed defaults and declined
   good customers on the validation set and price them. By default a missed default costs 5 and
   a declined good customer costs 1 (change `CREDIT_COST_FN` and `CREDIT_COST_FP` in `.env`).
   The cheapest threshold is used. Because that 5:1 ratio is an assumption, the report also
   shows how the threshold moves for ratios from 1:1 to 8:1.
4. **Explanations.** TreeSHAP gives exact contributions for every test customer. The largest
   positive contributions become plain-language reason codes, for example "Repayment status,
   Sep: 2 months late", which is the form a decline letter or a call-centre agent needs.
5. **Fairness.** At the chosen threshold, fairlearn's MetricFrame gives each group's flag rate,
   true positive rate and false positive rate for sex, age band and marital status. I report the
   demographic parity difference and ratio and the equalised odds difference. A flag-rate ratio
   below 0.8 (the four-fifths rule, used here as a screening heuristic, not a legal test) marks
   an attribute for review. Groups with fewer than 100 test customers are shown but kept out of
   the headline gaps.

## Results

All numbers are on the 6,000-customer test set. Full tables: [reports/results.md](reports/results.md).

**Ranking quality.** LightGBM is clearly better than the baseline, and both are far above no
skill.

| Model | PR-AUC | ROC-AUC | Brier |
| --- | --- | --- | --- |
| LightGBM (173 trees) | 0.579 | 0.791 | 0.131 |
| Logistic regression | 0.524 | 0.764 | 0.138 |
| No skill | 0.221 | 0.500 | |

**The threshold matters more than the model.** With a 5:1 cost ratio:

| Threshold rule | Threshold | Precision | Recall | Customers flagged | Cost per customer |
| --- | --- | --- | --- | --- | --- |
| Default 0.5 | 0.50 | 0.70 | 0.37 | 12% | 0.738 |
| Best F1 on validation | 0.25 | 0.50 | 0.62 | 27% | 0.555 |
| Lowest cost on validation | 0.15 | 0.36 | 0.80 | 50% | 0.540 |

Moving from 0.5 to the cost-based threshold cuts the expected cost by 27%. Swapping logistic
regression for LightGBM, each at its own best threshold, cuts it by a further 9% (0.596 to
0.540).

**The cost assumption drives the answer.** At 5:1 the model flags half the book, which no
lender would accept as an approval policy. At 2:1 it flags 21% and catches 54% of defaulters; at
3:1 it flags 27% and catches 62%. In practice I would treat the flagged group as "refer for
review" rather than "decline", and the ratio has to be agreed with the credit and finance
teams before anything goes live.

![Threshold](reports/figures/threshold_costs.png)

**What drives the score.** Recent repayment behaviour dominates: the worst delay in the last six
months and September's repayment status carry about three times the weight of anything else.
Then come the number of late months, recent payment amounts, utilisation and the credit limit.
That matches how credit analysts already think, which makes the model easier to defend.

![SHAP](reports/figures/shap_importance.png)

**Fairness.** At threshold 0.15 no attribute falls below the 0.8 flag-rate ratio, but age comes
closest.

| Attribute | Flag-rate ratio | Flag-rate gap | Equalised odds gap |
| --- | --- | --- | --- |
| Sex | 0.93 | 3.5 pts | 2.6 pts |
| Age band | 0.83 | 9.1 pts | 8.5 pts |
| Marital status | 0.98 | 1.1 pts | 2.4 pts |

Customers aged 30 to 39 are flagged least (46%) and customers 50 and over most (55%). Part of
that follows real differences in default rates (20% against 26%), but good customers over 50 are
also wrongly flagged more often (46% against 37%). Age is not a model input, so that gap comes
through correlated behaviour such as credit limits and balances. It is the first thing I would
take to a model risk committee. The "other" marital status group has only 73 test customers, so
its rates are too noisy to act on.

![Fairness](reports/figures/fairness_rates.png)

A short model card with intended use and limitations is in [docs/model_card.md](docs/model_card.md).

## Tech stack

Python 3.12 managed with uv; pandas and pyarrow; scikit-learn, LightGBM, SHAP and fairlearn;
matplotlib for report figures; Streamlit and Plotly for the dashboard; ruff, mypy (strict) and
pytest. All versions are pinned in `pyproject.toml` and locked in `uv.lock`.

No database, cloud service or credentials are needed. The dataset is public and downloads
without an account.

## Run it locally

You need [uv](https://docs.astral.sh/uv/) and `make`. uv installs Python 3.12 into the project
if you do not have it.

```bash
git clone <this repo> && cd 12-explainable-credit-fraud-model
make setup     # install pinned dependencies into .venv and create .env from .env.example
make test      # 51 tests on synthetic data, about 10 seconds, no download needed
make data      # download the 5.5 MB UCI zip, clean and validate it
make profile   # class balance and default rate per group -> reports/data_profile.md
make train     # train, tune, explain, audit -> artifacts/ and reports/results.md (about 10 s)
make explain   # reason codes for the five highest-risk test customers
make app       # dashboard on http://localhost:8501
make lint      # ruff, format check and mypy
```

`make help` lists every command. Downloaded data (`data/`) and trained models (`artifacts/`) are
git-ignored; the reports and figures are committed so results are readable on GitHub.

**macOS note.** LightGBM needs the OpenMP runtime (`libomp`). If you have Homebrew,
`brew install libomp` fixes it everywhere. Without it, the Makefile points LightGBM at the copy
that ships inside scikit-learn, so use the `make` targets rather than calling `uv run` directly.

## Dashboard

`make app` opens a Streamlit dashboard that reads the saved run (it never retrains). The
threshold slider and the two cost inputs in the sidebar drive every tab:

- **Overview**: PR-AUC for both models against no skill, recall and precision at the current
  threshold, the precision-recall curve with the threshold marked, and the top SHAP drivers.
- **Threshold**: missed defaults, declined good customers and cost per customer as the slider
  moves, with trade-off and cost curves.
- **Explain a customer**: pick any test customer to see their predicted risk, the decision,
  the main reasons pushing risk up, what counts in their favour, and a SHAP contribution chart.
- **Fairness**: flag rate and error rates by sex, age band or marital status, recomputed live
  at the current threshold.

If no model has been trained yet, the dashboard says so and shows the command to run. The
palette (mint, purple, mango) lives in `src/credit_risk/theme.py`; the CSS, Plotly charts,
Streamlit theme flags and report figures all read from that file. Screenshots to capture are
listed in [docs/screenshots/README.md](docs/screenshots/README.md).

## Limitations

- The data is from one Taiwanese bank in 2005, a period that ended in a card debt crisis. The
  model is a demonstration of method, not something to score South African customers with.
- The costs are relative placeholders. A real deployment would price each error from loss given
  default, exposure and margin, per product.
- Fairness is checked, not fixed. The age gap is reported but not mitigated.
- Sex in this dataset is recorded as binary, and race, a central concern for credit fairness in
  South Africa, is not available at all.
- Reason codes come from SHAP on the model's features, so they explain the model, not the
  customer's true circumstances. Correlated features (for example the six monthly statuses) can
  share credit in ways that need care when wording a decline letter.

## Next steps

- Try fairlearn's `ThresholdOptimizer` or per-group review rules to shrink the age gap, and
  report what it costs in PR-AUC and expected cost.
- Calibrate the LightGBM probabilities (isotonic on the validation set) so a score of 0.3 can be
  read as a 30% default chance in pricing and provisioning (IFRS 9).
- Add a stability check (population stability index) between training and new data, as model
  risk teams expect.
- Replace the dataset with a South African portfolio, with the protected attributes that matter
  locally, if I get access to one under a proper data agreement.
