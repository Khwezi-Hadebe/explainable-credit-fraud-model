"""Project settings, read once from environment variables with sensible defaults.

Everything that changes between machines (folders) or between experiments (costs, seed) lives
here, so the rest of the code never reads the environment directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW_FILE_NAME = "default of credit card clients.xls"


def _path_from_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def _float_from_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, got {value!r}") from error


@dataclass(frozen=True)
class Settings:
    """Folders, costs and the random seed for one run."""

    data_dir: Path
    artifacts_dir: Path
    reports_dir: Path
    random_seed: int
    # Relative cost of each kind of mistake. A missed default (false negative) costs the bank
    # most of the exposure; declining a good customer (false positive) costs the lost margin.
    cost_false_negative: float
    cost_false_positive: float

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def raw_file(self) -> Path:
        return self.raw_dir / RAW_FILE_NAME

    @property
    def clean_file(self) -> Path:
        return self.processed_dir / "credit_default_clean.parquet"

    @classmethod
    def from_env(cls) -> Settings:
        settings = cls(
            data_dir=_path_from_env("CREDIT_DATA_DIR", PROJECT_ROOT / "data"),
            artifacts_dir=_path_from_env("CREDIT_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"),
            reports_dir=_path_from_env("CREDIT_REPORTS_DIR", PROJECT_ROOT / "reports"),
            random_seed=int(_float_from_env("CREDIT_RANDOM_SEED", 42)),
            cost_false_negative=_float_from_env("CREDIT_COST_FN", 5.0),
            cost_false_positive=_float_from_env("CREDIT_COST_FP", 1.0),
        )
        if settings.cost_false_negative <= 0 or settings.cost_false_positive <= 0:
            raise ValueError("CREDIT_COST_FN and CREDIT_COST_FP must both be positive")
        return settings
