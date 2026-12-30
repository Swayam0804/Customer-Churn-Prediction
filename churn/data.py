"""Load and validate the Telco customer data."""

from pathlib import Path

import pandas as pd

ID_COLUMN = "customerID"
TARGET = "Churn"
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def read_customers(path: str | Path) -> pd.DataFrame:
    """Read a customer CSV and convert blank TotalCharges values to NaN."""
    df = pd.read_csv(path)
    missing = [column for column in FEATURES if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    charges = df["TotalCharges"]
    if not pd.api.types.is_numeric_dtype(charges):
        # Only blanks become NaN. Any other text raises an error.
        charges = pd.to_numeric(charges.str.strip().replace("", None))
    return df.assign(TotalCharges=charges)


def training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return features and a 0/1 target, dropping rows with missing values."""
    if TARGET not in df.columns:
        raise ValueError(f"Training data needs a '{TARGET}' column")
    df = df.dropna(subset=[*FEATURES, TARGET])
    unexpected = set(df[TARGET]) - {"Yes", "No"}
    if unexpected:
        raise ValueError(f"'{TARGET}' must be Yes or No, found: {sorted(map(str, unexpected))}")
    return df[FEATURES], (df[TARGET] == "Yes").astype(int)


def prediction_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return features for scoring, keeping every row.

    Customers in their first month have no TotalCharges yet, so it is set to 0.
    """
    new_customer = df["TotalCharges"].isna() & (df["tenure"] == 0)
    features = df[FEATURES].assign(TotalCharges=df["TotalCharges"].mask(new_customer, 0.0))
    incomplete = features.isna().any(axis=1)
    if incomplete.any():
        raise ValueError(
            f"{incomplete.sum()} row(s) have missing values, first at data row {incomplete.to_numpy().argmax() + 1}"
        )
    return features
