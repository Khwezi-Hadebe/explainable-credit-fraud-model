"""End-to-end training run: split, fit, tune the threshold, explain, audit, save.

The validation set is used for early stopping and for choosing the threshold. The test set is
touched once, at the end, for every number that is reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from credit_risk import artifacts, data
from credit_risk.config import Settings
from credit_risk.data import SENSITIVE, TARGET, Splits
from credit_risk.evaluation import (
    Costs,
    best_threshold,
    cost_sensitivity,
    decision_metrics,
    ranking_metrics,
    threshold_table,
)
from credit_risk.explain import Explanation, explain, global_importance
from credit_risk.fairness import GroupAudit, audit
from credit_risk.features import FEATURES, feature_matrix
from credit_risk.models import fit_lightgbm, fit_logistic


@dataclass(frozen=True)
class TrainingResult:
    metrics: dict[str, Any]
    explanation: Explanation
    fairness: list[GroupAudit]
    scored_test: pd.DataFrame
    thresholds_valid: pd.DataFrame


@dataclass(frozen=True)
class FittedModels:
    lightgbm: lgb.LGBMClassifier
    logistic: Pipeline


def fit_models(splits: Splits, seed: int) -> FittedModels:
    X_train, y_train = feature_matrix(splits.train), splits.train[TARGET]
    X_valid, y_valid = feature_matrix(splits.valid), splits.valid[TARGET]
    return FittedModels(
        lightgbm=fit_lightgbm(X_train, y_train, X_valid, y_valid, seed),
        logistic=fit_logistic(X_train, y_train),
    )


def score(models: FittedModels, df: pd.DataFrame) -> dict[str, pd.Series]:
    """Predicted probability of default from each model."""
    X = feature_matrix(df)
    return {
        "lightgbm": pd.Series(np.asarray(models.lightgbm.predict_proba(X))[:, 1], index=df.index),
        "logistic": pd.Series(np.asarray(models.logistic.predict_proba(X))[:, 1], index=df.index),
    }


def _model_metrics(
    y_valid: pd.Series,
    valid_score: pd.Series,
    y_test: pd.Series,
    test_score: pd.Series,
    costs: Costs,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Ranking metrics, tuned thresholds and test decisions for one model."""
    table = threshold_table(y_valid, valid_score, costs)
    cost_threshold = best_threshold(table)
    f1_threshold = best_threshold(table, "f1")
    metrics = {
        "valid": ranking_metrics(y_valid, valid_score),
        "test": ranking_metrics(y_test, test_score),
        "thresholds": {"cost_optimal": cost_threshold, "f1_optimal": f1_threshold},
        "test_decisions": {
            "default_0.5": decision_metrics(y_test, test_score, 0.5, costs).as_dict(),
            "f1_optimal": decision_metrics(y_test, test_score, f1_threshold, costs).as_dict(),
            "cost_optimal": decision_metrics(y_test, test_score, cost_threshold, costs).as_dict(),
        },
    }
    return metrics, table


def run_training(settings: Settings, df: pd.DataFrame | None = None) -> TrainingResult:
    """Train, evaluate, explain and audit; save artifacts and return the results."""
    df = data.load_clean(settings.clean_file) if df is None else df
    splits = data.split(df, settings.random_seed)
    costs = Costs(settings.cost_false_negative, settings.cost_false_positive)
    models = fit_models(splits, settings.random_seed)
    valid_scores, test_scores = score(models, splits.valid), score(models, splits.test)

    metrics: dict[str, Any] = {
        "costs": {"false_negative": costs.false_negative, "false_positive": costs.false_positive},
        "rows": {"train": len(splits.train), "valid": len(splits.valid), "test": len(splits.test)},
        "lightgbm_trees": int(models.lightgbm.best_iteration_ or models.lightgbm.n_estimators),
        "models": {},
    }
    tables: dict[str, pd.DataFrame] = {}
    for name in ("lightgbm", "logistic"):
        metrics["models"][name], tables[name] = _model_metrics(
            splits.valid[TARGET], valid_scores[name], splits.test[TARGET], test_scores[name], costs
        )

    metrics["cost_sensitivity"] = cost_sensitivity(
        splits.valid[TARGET], valid_scores["lightgbm"], splits.test[TARGET], test_scores["lightgbm"]
    ).to_dict("records")

    threshold = metrics["models"]["lightgbm"]["thresholds"]["cost_optimal"]
    X_test = feature_matrix(splits.test)
    explanation = explain(models.lightgbm, X_test)
    fairness = audit(
        splits.test[TARGET], test_scores["lightgbm"], threshold, splits.test[SENSITIVE]
    )
    metrics["shap_base_value"] = explanation.base_value
    metrics["global_importance"] = global_importance(explanation.values).head(15).to_dict("records")
    metrics["fairness"] = {
        "threshold": threshold,
        "summary": [group.summary() for group in fairness],
        "by_group": {group.attribute: group.by_group.to_dict("records") for group in fairness},
    }

    scored_test = pd.concat(
        [
            splits.test[["customer_id", TARGET, *SENSITIVE]],
            pd.DataFrame({f"score_{k}": v for k, v in test_scores.items()}),
            X_test[FEATURES],
        ],
        axis=1,
    )
    artifacts.save_run(
        settings.artifacts_dir,
        lightgbm_model=models.lightgbm,
        logistic_model=models.logistic,
        scored_test=scored_test,
        shap_test=explanation.values.reset_index(drop=True),
        thresholds_valid=tables["lightgbm"],
        metrics=metrics,
    )
    return TrainingResult(metrics, explanation, fairness, scored_test, tables["lightgbm"])
