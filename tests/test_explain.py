import numpy as np
import pandas as pd
import pytest

from credit_risk.data import TARGET, clean
from credit_risk.explain import explain, global_importance, reason_codes
from credit_risk.features import feature_matrix
from credit_risk.models import fit_lightgbm
from tests.conftest import make_raw_frame


@pytest.fixture(scope="module")
def fitted() -> tuple[object, pd.DataFrame]:
    df = clean(make_raw_frame(n=800, seed=3))
    X, y = feature_matrix(df), df[TARGET]
    model = fit_lightgbm(X[:600], y[:600], X[600:], y[600:], seed=0)
    return model, X[600:]


def test_shap_values_add_up_to_the_model_score(fitted: tuple[object, pd.DataFrame]) -> None:
    model, X = fitted
    explanation = explain(model, X)  # type: ignore[arg-type]
    raw_score = model.predict_proba(X, raw_score=True)  # type: ignore[attr-defined]
    rebuilt = explanation.base_value + explanation.values.sum(axis=1)
    np.testing.assert_allclose(rebuilt, raw_score, atol=1e-6)


def test_global_importance_is_sorted_and_described(fitted: tuple[object, pd.DataFrame]) -> None:
    model, X = fitted
    importance = global_importance(explain(model, X).values)  # type: ignore[arg-type]
    assert importance["mean_abs_shap"].is_monotonic_decreasing
    assert importance["description"].str.len().gt(0).all()


def test_reason_codes_pick_the_largest_risk_drivers() -> None:
    shap_row = pd.Series({"credit_limit": -0.4, "pay_status_1": 1.2, "max_months_late": 0.5})
    features = pd.Series({"credit_limit": 20_000, "pay_status_1": 2, "max_months_late": 2})
    risk = reason_codes(shap_row, features, top_n=2)
    assert [r.feature for r in risk] == ["pay_status_1", "max_months_late"]
    assert risk[0].description == "Repayment status, Sep"
    relief = reason_codes(shap_row, features, direction="relief")
    assert [r.feature for r in relief] == ["credit_limit"]
    with pytest.raises(ValueError, match="direction"):
        reason_codes(shap_row, features, direction="sideways")
