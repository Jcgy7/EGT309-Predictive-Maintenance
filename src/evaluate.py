from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)


def evaluate_model(
    y_true: pd.Series,
    y_pred: np.ndarray
) -> dict[str, float]:
    """Calculate evaluation metrics for a classification model."""

    # Compare actual labels with model predictions
    # Convert scores to standard Python floats
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0))
    }


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    output_path: str
) -> None:
    """Generate and save a confusion matrix for a model."""

    # Create the output folder if it does not exist
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Create a graph with enough space for all labels
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[0, 1],
        display_labels=["No maintenance", "Maintenance required"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title(f"{model_name} - Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")

    # Save the complete graph without cutting off labels
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)