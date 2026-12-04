import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from src.train import ModelTrainer
from src.evaluate import evaluate_model, save_confusion_matrix
from src.threshold_tuning import predict_with_threshold


def train_final_model(
    X_development: pd.DataFrame,
    y_development: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: dict[str, Any],
    cleaning_config: dict[str, Any],
    final_config: dict[str, Any]
) -> dict[str, float]:
    """Retrain, evaluate and save the selected classification model."""

    model_name = final_config["model_name"]
    threshold = float(final_config["threshold"])

    if not 0 < threshold < 1:
        raise ValueError("Invalid final model threshold.")

    # Recreate the selected model configuration
    trainer = ModelTrainer(
        config["random_state"],
        config["model_parameters"],
        cleaning_config,
        balance_classes=final_config["balance_classes"],
        engineer_features=final_config["engineer_features"]
    )

    if model_name not in trainer.models:
        raise ValueError(f"Unknown model: {model_name}")

    model = trainer.models[model_name]
    model.set_params(**final_config["model_parameters"])

    # Apply class balancing when enabled in the configuration
    fit_parameters: dict[str, Any] = {}

    if final_config["balance_classes"]:
        fit_parameters["model__sample_weight"] = compute_sample_weight(
            class_weight="balanced",
            y=y_development
        )

    # Retrain using the combined training and validation datasets
    print(f"\nTraining final model: {model_name}")
    print(f"Development samples: {len(X_development)}")

    model.fit(
        X_development,
        y_development,
        **fit_parameters
    )

    # Evaluate using the reserved test dataset and fixed threshold
    predictions = predict_with_threshold(
        model,
        X_test,
        threshold
    )

    metrics = evaluate_model(y_test, predictions)

    # Create directories for model and evaluation outputs
    model_dir = Path("saved_model")
    results_dir = Path("results/final")

    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save the complete pipeline and prediction settings
    model_bundle = {
        "model": model,
        "model_name": model_name,
        "threshold": threshold,
        "feature_columns": X_development.columns.tolist()
    }

    joblib.dump(
        model_bundle,
        model_dir / "maintenance_model.joblib"
    )

    # Export final test metrics
    pd.DataFrame([{
        "model": model_name,
        "threshold": threshold,
        **metrics
    }]).to_csv(
        results_dir / "test_results.csv",
        index=False
    )

    save_confusion_matrix(
        y_test,
        predictions,
        model_name,
        str(results_dir / "confusion_matrix.png")
    )

    # Record the selected configuration for reproducibility
    with open(results_dir / "model_config.json", "w") as file:
        json.dump(final_config, file, indent=4)

    print("\nFinal model saved successfully!")

    return metrics