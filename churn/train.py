"""Train the churn model, report held-out results and save it.

Usage: python -m churn.train
"""

import argparse
from pathlib import Path

import joblib
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from churn.data import read_customers, training_data
from churn.model import RANDOM_STATE, fit_model

DEFAULT_DATA = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DEFAULT_MODEL = Path("models/churn_model.joblib")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the churn model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="training CSV (default: %(default)s)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="where to save the model (default: %(default)s)")
    parser.add_argument("--min-precision", type=float, default=0.50, help="lowest acceptable precision when choosing the threshold (default: %(default)s)")
    args = parser.parse_args(argv)

    try:
        X, y = training_data(read_customers(args.data))
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
        model = fit_model(X_train, y_train, args.min_precision)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Threshold : {model.threshold:.3f}")
    print(f"AUC Score : {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.3f}\n")
    print(classification_report(y_test, model.predict(X_test), target_names=["No Churn", "Churn"]))

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"Saved model to {args.model}")


if __name__ == "__main__":
    main()
