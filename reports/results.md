# Results

Test set: 6,000 customers, never used for training or tuning. Costs: missed default = 5, declined good customer = 1. LightGBM used 173 trees after early stopping.

## Ranking quality (threshold-free)

| model | pr_auc | roc_auc | brier | prevalence |
| --- | --- | --- | --- | --- |
| LightGBM | 0.579 | 0.791 | 0.131 | 0.221 |
| Logistic regression | 0.524 | 0.764 | 0.138 | 0.221 |

## LightGBM decisions on the test set under three threshold rules

| rule | threshold | precision | recall | flag_rate | cost_per_customer |
| --- | --- | --- | --- | --- | --- |
| default_0.5 | 0.500 | 0.696 | 0.365 | 0.116 | 0.738 |
| f1_optimal | 0.250 | 0.503 | 0.620 | 0.273 | 0.555 |
| cost_optimal | 0.150 | 0.356 | 0.802 | 0.498 | 0.540 |

The logistic baseline at its own cost-optimal threshold (0.13) costs 0.596 per customer.

## Sensitivity to the cost assumption

Threshold chosen on validation data for each cost ratio, outcomes on the test set.

| cost_ratio_fn_to_fp | threshold | precision | recall | flag_rate |
| --- | --- | --- | --- | --- |
| 1.000 | 0.450 | 0.671 | 0.394 | 0.130 |
| 2.000 | 0.320 | 0.565 | 0.542 | 0.212 |
| 3.000 | 0.250 | 0.503 | 0.620 | 0.273 |
| 5.000 | 0.150 | 0.356 | 0.802 | 0.498 |
| 8.000 | 0.120 | 0.313 | 0.867 | 0.612 |

## Top SHAP drivers

| description | mean_abs_shap |
| --- | --- |
| Worst repayment delay (months) | 0.346 |
| Repayment status, Sep | 0.305 |
| Months with a late payment | 0.103 |
| Amount paid, Sep | 0.086 |
| Amount paid, Aug | 0.085 |
| Latest balance as share of limit | 0.082 |
| Average balance as share of limit | 0.081 |
| Credit limit | 0.080 |

## Fairness at threshold 0.15

| attribute | flag_rate_difference | flag_rate_ratio | fpr_difference | equalized_odds_difference | needs_review |
| --- | --- | --- | --- | --- | --- |
| sex | 0.035 | 0.933 | 0.026 | 0.026 | False |
| age_band | 0.091 | 0.834 | 0.085 | 0.085 | False |
| marital_status | 0.011 | 0.979 | 0.024 | 0.024 | False |

### sex

| group | customers | default_rate | flag_rate | true_positive_rate | false_positive_rate |
| --- | --- | --- | --- | --- | --- |
| female | 3628 | 0.208 | 0.484 | 0.799 | 0.401 |
| male | 2372 | 0.241 | 0.519 | 0.806 | 0.428 |

### age_band

| group | customers | default_rate | flag_rate | true_positive_rate | false_positive_rate |
| --- | --- | --- | --- | --- | --- |
| under_30 | 1926 | 0.219 | 0.532 | 0.824 | 0.450 |
| 30_39 | 2206 | 0.199 | 0.455 | 0.790 | 0.371 |
| 40_49 | 1296 | 0.245 | 0.500 | 0.789 | 0.406 |
| 50_plus | 572 | 0.260 | 0.545 | 0.799 | 0.456 |

### marital_status

| group | customers | default_rate | flag_rate | true_positive_rate | false_positive_rate |
| --- | --- | --- | --- | --- | --- |
| married | 2731 | 0.239 | 0.491 | 0.791 | 0.396 |
| other | 73 | 0.192 | 0.616 | 0.857 | 0.559 |
| single | 3196 | 0.207 | 0.501 | 0.811 | 0.421 |

![Precision-recall](figures/pr_curves.png)
![Threshold](figures/threshold_costs.png)
![SHAP](figures/shap_importance.png)
![Fairness](figures/fairness_rates.png)
