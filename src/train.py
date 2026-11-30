from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)


class ModelTrainer:
    """Handles the training of machine learning models."""

    def __init__(
        self,
        random_state: int,
        model_parameters: dict[str, dict[str, Any]]
    ):
        # Initialise models using settings from the configuration file
        self.models = {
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

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Train each model using the training dataset."""

        # Loop through and train each model
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)

        print("All models trained successfully!")