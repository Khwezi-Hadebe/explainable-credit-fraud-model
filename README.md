# Explainable Credit Default Model

A credit default model built the way a bank would need it: evaluated properly on imbalanced
data, with a decision threshold chosen from the cost of each kind of mistake, an explanation
for every decision, and a check that the model treats groups of customers fairly.

> Status: data ingestion and validation are done. The model, explanations, fairness audit and
> dashboard follow in the next milestones.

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

`make data` downloads the zip, extracts only the expected spreadsheet, renames columns, decodes
categories and validates the result (no missing values, unique IDs, valid target, ages 18 to
100, repayment codes -2 to 9) before writing `data/processed/credit_default_clean.parquet`.
`make profile` writes [reports/data_profile.md](reports/data_profile.md).

Sex, age and marital status are never used as model features. They are kept only for the
fairness audit.

## Tech stack

Python 3.12 managed with uv, pandas, scikit-learn, LightGBM, SHAP, fairlearn, ruff, mypy and
pytest.

## Run it locally

```bash
make setup     # install dependencies into .venv and create .env
make test      # run the tests (synthetic data, no download needed)
make data      # download (5.5 MB), clean and validate the UCI dataset
make profile   # class balance and default rate per group
```

## Next steps

Planned: train and tune the model, add SHAP reason codes and a fairness audit, then a dashboard.
