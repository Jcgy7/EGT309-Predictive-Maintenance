from pathlib import Path

import numpy as np
import pandas as pd

from src.train import ModelTrainer
from src.evaluate import evaluate_model, save_confusion_matrix


def compare_models(
    trainer: ModelTrainer,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    output_dir: str
) -> pd.DataFrame:
    """Compare trained models and save their evaluation results."""

    results = []

    # Create the results folder if needed
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    # Evaluate each trained model
    for name, model in trainer.models.items():
        predictions = np.asarray(model.predict(X_val))

        metrics = evaluate_model(y_val, predictions)
        results.append({"model": name, **metrics})

        # Save a confusion matrix for each model
        filename = name.lower().replace(" ", "_")

        save_confusion_matrix(
            y_val,
            predictions,
            name,
            str(folder / f"{filename}_confusion_matrix.png")
        )

    # Combine and export all evaluation scores
    comparison = pd.DataFrame(results)
    comparison.to_csv(folder / "model_comparison.csv", index=False)

    return comparison