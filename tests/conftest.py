"""Shared fixtures: a synthetic dataset in the exact layout of the UCI spreadsheet.

Default risk rises with late repayments and high utilisation, so models trained on it learn
something real, but the data is small enough for tests to run in seconds without a download.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk.data import clean


def make_raw_frame(n: int = 1_200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    limit = rng.choice([20_000, 50_000, 100_000, 200_000, 500_000], size=n)
    delay = rng.choice([-2, -1, 0, 1, 2, 3], size=(n, 6), p=[0.1, 0.2, 0.45, 0.12, 0.1, 0.03])
    utilisation = rng.uniform(0, 1.1, size=(n, 1))
    bills = (limit[:, None] * utilisation * rng.uniform(0.8, 1.0, size=(n, 6))).round()
    paid = (bills * rng.uniform(0, 0.6, size=(n, 6))).round()
    score = -2.2 + 0.7 * delay.clip(min=0).sum(axis=1) / 2 + 1.2 * utilisation[:, 0]
    default = (rng.uniform(size=n) < 1 / (1 + np.exp(-score))).astype(int)

    frame: dict[str, object] = {
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": limit,
        "SEX": rng.choice([1, 2], size=n),
        "EDUCATION": rng.choice([0, 1, 2, 3, 4, 5, 6], size=n),
        "MARRIAGE": rng.choice([0, 1, 2, 3], size=n),
        "AGE": rng.integers(21, 75, size=n),
    }
    for i, name in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
        frame[name] = delay[:, i]
    for m in range(6):
        frame[f"BILL_AMT{m + 1}"] = bills[:, m]
    for m in range(6):
        frame[f"PAY_AMT{m + 1}"] = paid[:, m]
    frame["default payment next month"] = default
    return pd.DataFrame(frame)


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    return make_raw_frame()


@pytest.fixture
def clean_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    return clean(raw_frame)
