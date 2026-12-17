"""The two models: a logistic regression baseline and a LightGBM challenger.

Neither model is re-weighted for class imbalance. Re-weighting distorts the predicted
probabilities, and the imbalance is handled where it matters for the business: by choosing the
decision threshold from the cost of each kind of error (see `evaluation.py`).
"""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def build_logistic() -> Pipeline:
    """Standardised logistic regression: simple, transparent, a fair bar to beat."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2_000))


def fit_logistic(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    return build_logistic().fit(X_train, y_train)


def build_lightgbm(seed: int) -> lgb.LGBMClassifier:
    """Gradient-boosted trees with conservative settings for 18,000 training rows."""
    return lgb.LGBMClassifier(
        n_estimators=2_000,  # upper bound; early stopping picks the real number
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def fit_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    seed: int,
) -> lgb.LGBMClassifier:
    """Fit with early stopping on validation PR-AUC (LightGBM's "average_precision")."""
    model = build_lightgbm(seed)
    model.fit(
        X_train,
        y_train,
        eval_X=(X_valid,),
        eval_y=(y_valid,),
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=100, first_metric_only=True, verbose=False)],
    )
    return model
