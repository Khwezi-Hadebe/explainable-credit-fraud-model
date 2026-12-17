# Explainable Credit Default Model

A credit default model built the way a bank would need it: evaluated properly on imbalanced
data, with a decision threshold chosen from the cost of each kind of mistake, an explanation
for every decision, and a check that the model treats groups of customers fairly.

> Status: data, model, threshold tuning, SHAP reason codes and the fairness audit are done.
> The dashboard follows in the next milestone.

## The problem

Lenders in South Africa decide every day who gets credit. A model that only optimises accuracy
is not good enough for that job:

- Defaults are the minority class, so accuracy and ROC-AUC flatter a weak model. I use PR-AUC.
- A missed default and a wrongly declined customer do not cost the same, so the cut-off should
  come from those costs, not from 0.5.
- The National Credit Act and POPIA (section 71, automated decision-making) mean a customer can
  ask why they were declined. Each decision needs reasons.
- The Constitution and the National Credit Act prohibit unfair discrimination, so the model must
  be checked across groups such as sex and age.

## Data

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
(Yeh and Lien, 2009, UCI Machine Learning Repository, CC BY 4.0): 30,000 credit card holders at a
Taiwanese bank, six months of repayment status, statement balances and payments (April to
September 2005), and whether they defaulted the following month. 22.1% defaulted, about 3.5
good customers per default.

There is no public South African loan-level dataset with this detail; credit bureau data here is
protected by the National Credit Act and POPIA. The Taiwanese data has the same shape as a local
card book (limit, monthly status, balance, payment), so the method carries over.

Sex, age and marital status are never used as model features. They are kept only for the
fairness audit.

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
```

## Method

1. **Split** stratified 60/20/20. Validation is used for early stopping and for picking the
   threshold; the test set is only scored once.
2. **Models.** Standardised logistic regression as the baseline, LightGBM as the challenger.
   Neither is re-weighted for imbalance; the threshold handles that instead, and the
   probabilities stay meaningful.
3. **Threshold.** For every threshold from 0.02 to 0.98 I compute the expected cost per customer
   on the validation set, with a missed default costing 5 and a wrongly declined good customer
   costing 1 (set in `.env`). The cheapest threshold wins. I also report what happens at 0.5 and
   at the F1-optimal threshold, plus a sensitivity table over cost ratios.
4. **Explanations.** Exact TreeSHAP values for every test customer, turned into plain-language
   reason codes ("Repayment status, Sep = 2 months late") like adverse-action reasons.
5. **Fairness.** At the chosen threshold, per-group flag rate, true positive rate and false
   positive rate for sex, age band and marital status, with demographic parity and equalised
   odds differences. A flag-rate ratio under 0.8 marks a group for review. Groups under 100
   customers are shown but kept out of the headline gaps.

## Tech stack

Python 3.12 managed with uv, pandas, scikit-learn, LightGBM, SHAP, fairlearn, matplotlib, ruff,
mypy and pytest.

## Run it locally

```bash
make setup     # install dependencies into .venv and create .env
make test      # run the tests (synthetic data, no download needed)
make data      # download (5.5 MB), clean and validate the UCI dataset
make profile   # class balance and default rate per group
make train     # train, tune, explain, audit; writes artifacts/ and reports/results.md (~10 s)
make explain   # reason codes for the five highest-risk test customers
```

On macOS, LightGBM needs the OpenMP runtime. If `brew install libomp` has not been done, the
Makefile points LightGBM at the copy that ships inside scikit-learn, so use the `make` targets
rather than calling `uv run` directly.

## Results so far

See [reports/results.md](reports/results.md). On the test set LightGBM reaches PR-AUC 0.579
against 0.524 for logistic regression and 0.221 for no skill.

## Next steps

Planned: an interactive dashboard for threshold tuning, per-customer explanations and the
fairness view.
