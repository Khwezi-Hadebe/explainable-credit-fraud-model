# Explainable Credit Default Model

A credit default model built the way a bank would need it: evaluated properly on imbalanced
data, with a decision threshold chosen from the cost of each kind of mistake, an explanation
for every decision, and a check that the model treats groups of customers fairly.

> Status: project skeleton. Data ingestion, the model, explanations, the fairness audit and the
> dashboard are added in the next milestones.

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

## Tech stack

Python 3.12 managed with uv, scikit-learn, LightGBM, SHAP, fairlearn, ruff, mypy and pytest.

## Run it locally

```bash
make setup   # install dependencies into .venv and create .env
make test    # run the tests
make info    # show configured folders and costs
```

## Next steps

Planned: download and validate the data, train and tune the model, add SHAP reason codes and a
fairness audit, then a dashboard.
