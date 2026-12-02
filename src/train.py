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


class ModelTrainer:
    """Handles preprocessing and training of machine learning models."""

    def __init__(
        self,
        random_state: int,
        model_parameters: dict[str, dict[str, Any]],
        cleaning_config: dict[str, Any],
        balance_classes: bool = False
    ):
        self.balance_classes = balance_classes

        # Logistic Regression benefits from feature scaling
        self.models = {
            "Logistic Regression": Pipeline([
                ("cleaning", DataCleaner(**cleaning_config)),
                ("scaling", StandardScaler()),
                ("model", LogisticRegression(
                    random_state=random_state,
                    **model_parameters["logistic_regression"]
                ))
            ]),

            # Tree-based models do not require feature scaling
            "Random Forest": Pipeline([
                ("cleaning", DataCleaner(**cleaning_config)),
                ("model", RandomForestClassifier(
                    random_state=random_state,
                    **model_parameters["random_forest"]
                ))
            ]),

            "Gradient Boosting": Pipeline([
                ("cleaning", DataCleaner(**cleaning_config)),
                ("model", GradientBoostingClassifier(
                    random_state=random_state,
                    **model_parameters["gradient_boosting"]
                ))
            ])
        }

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Clean and train each model using the training dataset."""

        fit_parameters = {}

        # Give minority class samples greater importance during training
        if self.balance_classes:
            fit_parameters["model__sample_weight"] = compute_sample_weight(
                class_weight="balanced",
                y=y_train
            )
            print("Class balancing enabled.")

        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train, **fit_parameters)

        print("All models trained successfully!")