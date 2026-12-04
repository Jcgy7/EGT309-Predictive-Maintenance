from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.utils.class_weight import compute_sample_weight

from src.data_cleaning import DataCleaner
from src.feature_engineering import FeatureEngineer


class ModelTrainer:
    """Handles preprocessing and training of machine learning models."""

    def __init__(
        self,
        random_state: int,
        model_parameters: dict[str, dict[str, Any]],
        cleaning_config: dict[str, Any],
        balance_classes: bool = False,
        engineer_features: bool = False
    ):
        self.balance_classes = balance_classes
        self.engineer_features = engineer_features

        classifiers = {
            "Logistic Regression": LogisticRegression(
                random_state=random_state,
                **model_parameters["logistic_regression"]
            ),
            "Random Forest": RandomForestClassifier(
                random_state=random_state,
                **model_parameters["random_forest"]
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=random_state,
                **model_parameters["gradient_boosting"]
            )
        }

        self.models: dict[str, Pipeline] = {}

        # Build a separate preprocessing pipeline for each model
        for name, classifier in classifiers.items():
            steps: list[tuple[str, Any]] = [
                ("cleaning", DataCleaner(**cleaning_config))
            ]

            # Generate additional features when enabled
            if self.engineer_features:
                steps.append(("features", FeatureEngineer()))

            # Only Logistic Regression requires feature scaling here
            if name == "Logistic Regression":
                steps.append(("scaling", StandardScaler()))

            steps.append(("model", classifier))

            self.models[name] = Pipeline(steps)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Clean, transform and train each model."""

        fit_parameters: dict[str, Any] = {}

        # Give minority class samples greater importance
        if self.balance_classes:
            fit_parameters["model__sample_weight"] = compute_sample_weight(
                class_weight="balanced",
                y=y_train
            )
            print("Class balancing enabled.")

        if self.engineer_features:
            print("Feature engineering enabled.")

        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train, **fit_parameters)

        print("All models trained successfully!")