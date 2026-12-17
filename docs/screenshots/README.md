# Screenshots to capture

Run `make data && make train && make app`, open http://localhost:8501 in a browser at about
1400 px wide, and save each capture into this folder with the file name below. Then add the
overview image near the top of the main README.

| File | What to show |
| --- | --- |
| `01-overview.png` | Overview tab at the validated threshold (0.15): the four metric cards, PR curves and SHAP drivers |
| `02-threshold.png` | Threshold tab with the slider moved to about 0.30, so the cost curve marker is off the minimum |
| `03-explain-high-risk.png` | Explain a customer tab, highest-risk customer selected, showing the reasons list and SHAP chart |
| `04-explain-low-risk.png` | Same tab with "Lowest risk first" selected, to show the "in the customer's favour" reasons |
| `05-fairness-age.png` | Fairness tab grouped by age band, showing the bar chart and the group table |
| `06-empty-state.png` | The dashboard started with `CREDIT_ARTIFACTS_DIR=/tmp/none make app`, showing the empty state |
