"""Build the churn model and choose its decision threshold."""

import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import FixedThresholdClassifier, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    """Encode, scale and classify, so raw customer rows can go straight in."""
    encode = make_column_transformer(
        ("passthrough", NUMERIC_FEATURES),
        (OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL_FEATURES),
    )
    return make_pipeline(encode, StandardScaler(), LogisticRegression(max_iter=2000))


def best_threshold(y_true, proba, min_precision: float) -> float:
    """Return the threshold with the highest recall that keeps precision >= min_precision."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = precision[:-1] >= min_precision
    if not ok.any():
        raise ValueError(f"No threshold reaches a precision of {min_precision}")
    return float(thresholds[ok][np.argmax(recall[:-1][ok])])


def fit_model(X, y, min_precision: float = 0.50) -> FixedThresholdClassifier:
    """Choose the threshold from out-of-fold predictions, then fit on all of X.

    The threshold is stored in the returned model, so predict() applies it.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(build_pipeline(), X, y, cv=cv, method="predict_proba")[:, 1]
    threshold = best_threshold(y, proba, min_precision)
    model = FixedThresholdClassifier(build_pipeline(), threshold=threshold, response_method="predict_proba")
    return model.fit(X, y)
