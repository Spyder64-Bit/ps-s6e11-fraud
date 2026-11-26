"""Loading the competition data and the original dataset it was generated from."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ORIGINAL = ROOT / "data" / "external" / "original" / "credit_card_fraud_2026.csv"

TARGET = "is_fraud"
ID = "id"

CATEGORICAL = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOLEAN = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


def _prepare(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    df = df.copy()
    for col in BOOLEAN:
        df[col] = df[col].astype("int8")
    for col in CATEGORICAL:
        df[col] = pd.Categorical(df[col], categories=categories[col])
    return df


def load() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return ``(X, y, X_test, X_orig, y_orig)``.

    Categorical columns share one set of categories across all three frames,
    so category codes mean the same thing everywhere.
    """
    train = pd.read_csv(RAW / "train.csv")
    test = pd.read_csv(RAW / "test.csv")
    orig = pd.read_csv(ORIGINAL).drop(columns="transaction_id")

    categories = {col: sorted(set(train[col]) | set(test[col]) | set(orig[col])) for col in CATEGORICAL}
    features = [c for c in train.columns if c not in (ID, TARGET)]

    X = _prepare(train[features], categories)
    y = train[TARGET].astype("int8")
    X_test = _prepare(test[features], categories)
    X_orig = _prepare(orig[features], categories)
    y_orig = orig[TARGET].astype("int8")
    return X, y, X_test, X_orig, y_orig


def test_ids() -> pd.Series:
    return pd.read_csv(RAW / "test.csv", usecols=[ID])[ID]
