# Model card: credit card default risk (LightGBM)

## Purpose

Estimate the probability that a credit card customer misses next month's payment, so a lender
can refer high-risk accounts for review. Built as a portfolio project to show evaluation,
explanation and fairness practice. It is not approved for real lending decisions.

## Data

- Source: UCI Default of Credit Card Clients (Yeh and Lien, 2009), CC BY 4.0.
- 30,000 customers of one Taiwanese bank, April to September 2005; 22.1% defaulted.
- Split 60/20/20 (train / validation / test), stratified on the target, seed 42.

## Inputs

Credit limit, education (three dummies), six months of repayment status, statement balance and
payment amount, and seven engineered features: latest and average utilisation, worst delay,
number of late months, latest and average payment ratio, and six-month balance trend.

Not used as inputs: sex, age, marital status. They are kept for the fairness audit only.

## Output and decision rule

Probability of default. Customers at or above the threshold are flagged (decline or refer). The
threshold, 0.15, minimises expected cost on the validation set with a missed default costing
5 times a wrongly declined good customer. The threshold should be re-chosen if that ratio
changes; `reports/results.md` shows the threshold for ratios from 1:1 to 8:1.

## Performance (test set, 6,000 customers)

| Metric | LightGBM | Logistic baseline |
| --- | --- | --- |
| PR-AUC (no skill 0.221) | 0.579 | 0.524 |
| ROC-AUC | 0.791 | 0.764 |
| Brier score | 0.131 | 0.138 |
| Recall at threshold | 0.80 | |
| Precision at threshold | 0.36 | |
| Share flagged | 50% | |

## Explanations

Exact TreeSHAP values per customer, in log-odds. The top positive contributions are shown as
reason codes. The base value plus the contributions equals the model's raw score; a test checks
this.

## Fairness (test set, threshold 0.15)

| Attribute | Flag-rate ratio | Equalised odds gap | Review flag (ratio < 0.8) |
| --- | --- | --- | --- |
| Sex | 0.93 | 2.6 pts | No |
| Age band | 0.83 | 8.5 pts | No, but closest |
| Marital status | 0.98 | 2.4 pts | No |

Good customers aged 50 and over are wrongly flagged 46% of the time against 37% for ages 30 to 39.

## Known limitations

- One bank, one country, one period (before Taiwan's 2005 to 2006 card debt crisis peaked).
- Costs are placeholders, not priced from loss given default and margin.
- No probability calibration step; scores rank well but are not guaranteed to be calibrated.
- Race is not in the data; sex is recorded as binary.
- No drift monitoring.

## Owner

Ziyanda Hadebe. Retrain with `make train`; every number above is regenerated in
`reports/results.md`.
