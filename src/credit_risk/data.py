"""Load, clean, validate and split the credit default data.

The source is 30,000 credit card holders from a Taiwanese bank (April to September 2005),
published by Yeh and Lien (2009) on the UCI Machine Learning Repository. Amounts are in New
Taiwan dollars. The target is whether the customer defaulted on the October 2005 payment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "default"
MONTHS = range(1, 7)  # 1 = September 2005 (most recent) ... 6 = April 2005
PAY_STATUS = [f"pay_status_{m}" for m in MONTHS]
BILL_AMOUNT = [f"bill_amount_{m}" for m in MONTHS]
PAY_AMOUNT = [f"pay_amount_{m}" for m in MONTHS]

# Attributes the model is not allowed to use. They are kept only for the fairness audit.
SENSITIVE = ["sex", "age_band", "marital_status"]

_RAW_RENAMES = {
    "ID": "customer_id",
    "LIMIT_BAL": "credit_limit",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marital_status",
    "AGE": "age",
    "PAY_0": "pay_status_1",  # the source skips PAY_1; renamed so months line up
    **{f"PAY_{m}": f"pay_status_{m}" for m in range(2, 7)},
    **{f"BILL_AMT{m}": f"bill_amount_{m}" for m in MONTHS},
    **{f"PAY_AMT{m}": f"pay_amount_{m}" for m in MONTHS},
    "default payment next month": TARGET,
}

SEX_LABELS = {1: "male", 2: "female"}
EDUCATION_LABELS = {1: "graduate_school", 2: "university", 3: "high_school"}  # rest: "other"
MARITAL_LABELS = {1: "married", 2: "single"}  # 3 and the undocumented 0: "other"
AGE_BINS = [0, 29, 39, 49, 200]
AGE_LABELS = ["under_30", "30_39", "40_49", "50_plus"]


def level_order(column: str, levels: pd.Index) -> pd.Index:
    """Sort key for group levels: age bands youngest first, everything else alphabetically."""
    if column == "age_band":
        return pd.Index([AGE_LABELS.index(level) for level in levels])
    return levels


class DataValidationError(ValueError):
    """The data does not meet the expectations the model relies on."""


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def load_raw(path: Path) -> pd.DataFrame:
    """Read the UCI spreadsheet. Row 1 holds X1..X23 codes; row 2 holds the real headers."""
    return pd.read_excel(path, header=1, engine="calamine")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, decode categories and add an age band.

    Education codes 0, 4, 5 and 6 and marital status codes 0 and 3 are undocumented or
    "other" in the source, so they are grouped into a single "other" level.
    """
    missing = set(_RAW_RENAMES) - set(raw.columns)
    if missing:
        raise DataValidationError(f"Raw data is missing columns: {sorted(missing)}")
    df = raw.rename(columns=_RAW_RENAMES)[list(_RAW_RENAMES.values())].copy()
    df["sex"] = df["sex"].map(SEX_LABELS)
    df["education"] = df["education"].map(EDUCATION_LABELS).fillna("other")
    df["marital_status"] = df["marital_status"].map(MARITAL_LABELS).fillna("other")
    df["age_band"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    return df


def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the cleaned data breaks an assumption used downstream."""
    problems: list[str] = []
    if df.empty:
        problems.append("no rows")
    if df.isna().any().any():
        problems.append(f"missing values in {df.columns[df.isna().any()].tolist()}")
    if not df[TARGET].isin([0, 1]).all():
        problems.append("target has values other than 0 and 1")
    if df["customer_id"].duplicated().any():
        problems.append("duplicate customer_id values")
    if (df["credit_limit"] <= 0).any():
        problems.append("non-positive credit limits")
    if not df["age"].between(18, 100).all():
        problems.append("ages outside 18 to 100")
    if not df[PAY_STATUS].isin(range(-2, 10)).all().all():
        problems.append("repayment status outside -2 to 9")
    if problems:
        raise DataValidationError("; ".join(problems))


def split(df: pd.DataFrame, seed: int) -> Splits:
    """Stratified 60 / 20 / 20 split into train, validation (threshold tuning) and test."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=seed)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    return Splits(
        train=train.reset_index(drop=True),
        valid=valid.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def prepare(raw_file: Path, clean_file: Path) -> pd.DataFrame:
    """Load, clean and validate the raw file, and save the result as Parquet."""
    df = clean(load_raw(raw_file))
    validate(df)
    clean_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(clean_file, index=False)
    return df


def load_clean(clean_file: Path) -> pd.DataFrame:
    if not clean_file.exists():
        raise FileNotFoundError(f"{clean_file} not found. Run `make data` first.")
    return pd.read_parquet(clean_file)
