"""Tests use made-up customers, so they run without downloading the dataset."""

import numpy as np
import pandas as pd
import pytest

from churn import predict, train
from churn.data import CATEGORICAL_FEATURES, prediction_data, read_customers, training_data
from churn.model import best_threshold, fit_model


@pytest.fixture
def customers():
    rng = np.random.default_rng(0)
    n = 400
    tenure = rng.integers(1, 72, n)
    monthly = rng.uniform(20, 110, n).round(2)
    df = pd.DataFrame({column: rng.choice(["No", "Yes"], n) for column in CATEGORICAL_FEATURES})
    df["Contract"] = rng.choice(["Month-to-month", "One year", "Two year"], n)
    df["customerID"] = [f"C{i:03d}" for i in range(n)]
    df["SeniorCitizen"] = rng.integers(0, 2, n)
    df["tenure"] = tenure
    df["MonthlyCharges"] = monthly
    df["TotalCharges"] = (tenure * monthly).round(2)
    # Short-tenure customers churn more often
    df["Churn"] = np.where(rng.random(n) < np.where(tenure < 20, 0.8, 0.1), "Yes", "No")
    return df


@pytest.fixture
def csv_path(customers, tmp_path):
    path = tmp_path / "customers.csv"
    customers.to_csv(path, index=False)
    return path


def test_blank_total_charges_dropped_for_training_but_scored(customers, tmp_path):
    customers["TotalCharges"] = customers["TotalCharges"].astype(str)
    customers.loc[0, ["tenure", "TotalCharges"]] = [0, " "]
    path = tmp_path / "blank.csv"
    customers.to_csv(path, index=False)
    df = read_customers(path)

    X, _ = training_data(df)
    assert len(X) == len(customers) - 1

    features = prediction_data(df)
    assert len(features) == len(customers)
    assert features.loc[0, "TotalCharges"] == 0


def test_missing_values_are_rejected_when_scoring(customers):
    customers.loc[3, "MonthlyCharges"] = np.nan
    with pytest.raises(ValueError, match="data row 4"):
        prediction_data(customers)


def test_missing_column_is_named(customers, tmp_path):
    path = tmp_path / "bad.csv"
    customers.drop(columns="Contract").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Contract"):
        read_customers(path)


def test_best_threshold_maximises_recall_within_precision_limit():
    y = [0, 0, 1, 0, 1, 1]
    proba = [0.1, 0.2, 0.3, 0.4, 0.8, 0.9]
    assert best_threshold(y, proba, min_precision=0.75) == 0.3
    assert best_threshold(y, proba, min_precision=0.9) == 0.8


def test_unreachable_precision_raises():
    with pytest.raises(ValueError, match="No threshold"):
        best_threshold([1, 0], [0.1, 0.9], min_precision=0.9)


def test_predict_uses_the_chosen_threshold(customers):
    X, y = training_data(customers)
    model = fit_model(X, y)
    expected = model.predict_proba(X)[:, 1] >= model.threshold
    assert (model.predict(X) == expected).all()
    assert model.threshold != 0.5


def test_unknown_category_is_rejected(customers):
    X, y = training_data(customers)
    model = fit_model(X, y)
    customers.loc[0, "Contract"] = "Weekly"
    with pytest.raises(ValueError, match="unknown categories"):
        predict.score(model, customers)


def test_train_then_predict_from_the_command_line(csv_path, customers, tmp_path):
    model_path = tmp_path / "models" / "model.joblib"
    output = tmp_path / "predictions.csv"
    train.main(["--data", str(csv_path), "--model", str(model_path)])
    predict.main([str(csv_path), "--model", str(model_path), "--output", str(output)])

    result = pd.read_csv(output)
    assert list(result.columns) == ["customerID", "churn_probability", "likely_to_churn"]
    assert list(result["customerID"]) == list(customers["customerID"])
    assert result["churn_probability"].between(0, 1).all()
    assert set(result["likely_to_churn"]) == {"Yes", "No"}


def test_predict_without_a_model_explains_what_to_do(csv_path, tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        predict.main([str(csv_path), "--model", str(tmp_path / "none.joblib")])
    assert error.value.code == 1
    assert "churn.train" in capsys.readouterr().err
