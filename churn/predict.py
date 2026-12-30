"""Score customers from a CSV with a saved churn model.

Usage: python -m churn.predict customers.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from churn.data import ID_COLUMN, prediction_data, read_customers
from churn.train import DEFAULT_MODEL


def score(model, customers: pd.DataFrame) -> pd.DataFrame:
    """Return each customer's churn probability and whether they are flagged."""
    features = prediction_data(customers)
    result = pd.DataFrame(
        {
            "churn_probability": model.predict_proba(features)[:, 1].round(4),
            "likely_to_churn": pd.Series(model.predict(features)).map({1: "Yes", 0: "No"}).to_numpy(),
        }
    )
    if ID_COLUMN in customers.columns:
        result.insert(0, ID_COLUMN, customers[ID_COLUMN].to_numpy())
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict churn for the customers in a CSV.")
    parser.add_argument("customers", type=Path, help="CSV with the same columns as the training data (Churn not needed)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="saved model (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"), help="where to save the results (default: %(default)s)")
    args = parser.parse_args(argv)

    if not args.model.exists():
        parser.exit(1, f"Error: no model at {args.model}. Run 'python -m churn.train' first.\n")
    try:
        result = score(joblib.load(args.model), read_customers(args.customers))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    result.to_csv(args.output, index=False)
    flagged = (result["likely_to_churn"] == "Yes").sum()
    print(f"Flagged {flagged} of {len(result)} customers. Saved to {args.output}")


if __name__ == "__main__":
    main()
