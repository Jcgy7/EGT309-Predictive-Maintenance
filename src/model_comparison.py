from pathlib import Path

import numpy as np
import pandas as pd

from src.train import ModelTrainer
from src.evaluate import evaluate_model, save_confusion_matrix
from src.threshold_tuning import tune_threshold, predict_with_threshold


def compare_models(
    trainer: ModelTrainer,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    output_dir: str,
    optimise_thresholds: bool = False
) -> pd.DataFrame:
    """Compare trained models and save their evaluation results."""

    results = []

    # Create the results folder if needed
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    for name, model in trainer.models.items():
        filename = name.lower().replace(" ", "_")
        threshold = 0.5

        # Find the best threshold using validation data
        if optimise_thresholds:
            threshold, threshold_results = tune_threshold(
                model,
                X_val,
                y_val
            )

            # Save the results of every tested threshold
            threshold_results.to_csv(
                folder / f"{filename}_threshold_results.csv",
                index=False
            )

            predictions = predict_with_threshold(
                model,
                X_val,
                threshold
            )

            print(f"{name} best threshold: {threshold:.2f}")

        else:
            predictions = np.asarray(model.predict(X_val))

        # Calculate evaluation metrics
        metrics = evaluate_model(y_val, predictions)

        results.append({
            "model": name,
            "threshold": threshold,
            **metrics
        })

        # Save a confusion matrix for each model
        save_confusion_matrix(
            y_val,
            predictions,
            name,
            str(folder / f"{filename}_confusion_matrix.png")
        )

    # Combine and export all evaluation scores
    comparison = pd.DataFrame(results)

    comparison.to_csv(
        folder / "model_comparison.csv",
        index=False
    )

    return comparison