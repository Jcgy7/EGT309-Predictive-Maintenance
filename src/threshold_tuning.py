import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.evaluate import evaluate_model


def tune_threshold(
    model: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series
) -> tuple[float, pd.DataFrame]:
    """Find the prediction threshold with the highest validation F1 score."""

    # Get the predicted probability of requiring maintenance
    probabilities = model.predict_proba(X_val)[:, 1]

    results = []

    # Test thresholds from 0.01 to 0.99 in increments of 0.01
    for value in range(1, 100):
        threshold = value / 100

        # Convert probabilities into binary predictions
        predictions = (probabilities >= threshold).astype(int)

        metrics = evaluate_model(y_val, predictions)

        results.append({
            "threshold": threshold,
            **metrics
        })

    comparison = pd.DataFrame(results)

    # Select the highest F1 score, preferring precision when tied
    best_result = comparison.sort_values(
        ["f1_score", "precision", "threshold"],
        ascending=False
    ).iloc[0]

    best_threshold = float(best_result["threshold"])

    return best_threshold, comparison


def predict_with_threshold(
    model: Pipeline,
    X: pd.DataFrame,
    threshold: float
) -> np.ndarray:
    """Generate maintenance predictions using a selected threshold."""

    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")

    probabilities = model.predict_proba(X)[:, 1]

    return (probabilities >= threshold).astype(int)