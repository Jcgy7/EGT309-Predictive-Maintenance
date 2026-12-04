import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.data_loader import DataLoader
from src.data_split import split_data
from src.feature_engineering import FeatureEngineer
from src.train import ModelTrainer
from src.evaluate import evaluate_model
from src.threshold_tuning import (
    tune_threshold,
    predict_with_threshold
)


class TestModelPipeline(unittest.TestCase):
    """Test the main components of the machine learning pipeline."""

    def setUp(self) -> None:
        """Create artificial machine readings for testing."""

        self.df = pd.DataFrame({
            "timestamp": pd.date_range(
                "2025-01-01", periods=20, freq="min"
            ),
            "temperature": np.linspace(50, 100, 20),
            "vibration": np.linspace(10, 90, 20),
            "maintenance_required": [0, 1] * 10
        })

        self.features = ["temperature", "vibration"]
        self.target = "maintenance_required"

    def test_data_loader(self) -> None:
        """Verify CSV ingestion and SQLite retrieval."""

        with TemporaryDirectory() as directory:
            csv_path = Path(directory) / "readings.csv"
            db_path = Path(directory) / "readings.db"

            self.df.to_csv(csv_path, index=False)

            loader = DataLoader(str(csv_path), str(db_path))
            loaded = loader.load_data()

            self.assertEqual(loaded.shape, self.df.shape)
            self.assertTrue(db_path.exists())

            pd.testing.assert_series_equal(
                loaded[self.target],
                self.df[self.target]
            )

    def test_missing_csv(self) -> None:
        """Reject a missing dataset."""

        with TemporaryDirectory() as directory:
            loader = DataLoader(
                str(Path(directory) / "missing.csv"),
                str(Path(directory) / "readings.db")
            )

            with self.assertRaises(FileNotFoundError):
                loader.load_data()

    def test_chronological_split(self) -> None:
        """Verify split sizes and chronological ordering."""

        shuffled = self.df.sample(frac=1, random_state=42)

        X_train, X_val, X_test, _, _, _ = split_data(
            shuffled, self.features, self.target, 0.2, 0.25
        )

        self.assertEqual(len(X_train), 12)
        self.assertEqual(len(X_val), 4)
        self.assertEqual(len(X_test), 4)

        self.assertLess(X_train.index.max(), X_val.index.min())
        self.assertLess(X_val.index.max(), X_test.index.min())

    def test_target_leakage(self) -> None:
        """Prevent the target from becoming an input feature."""

        with self.assertRaises(ValueError):
            split_data(
                self.df,
                self.features + [self.target],
                self.target,
                0.2,
                0.25
            )

    def test_invalid_target(self) -> None:
        """Reject labels outside the binary target classes."""

        self.df.loc[0, self.target] = 2

        with self.assertRaises(ValueError):
            split_data(
                self.df, self.features, self.target, 0.2, 0.25
            )

    def test_missing_feature(self) -> None:
        """Reject unavailable input features."""

        with self.assertRaises(ValueError):
            split_data(
                self.df,
                ["missing_sensor"],
                self.target,
                0.2,
                0.25
            )

    def test_feature_engineering(self) -> None:
        """Verify engineered values and preserve the original data."""

        X = self.df[self.features].copy()
        original = X.copy()

        engineer = FeatureEngineer()
        transformed = engineer.fit_transform(X)

        self.assertEqual(transformed.shape[1], 5)

        np.testing.assert_allclose(
            transformed["vibration_squared"],
            X["vibration"] ** 2
        )

        pd.testing.assert_frame_equal(X, original)

    def test_evaluation_metrics(self) -> None:
        """Verify metrics against known predictions."""

        actual = pd.Series([0, 0, 1, 1])
        predicted = np.array([0, 1, 1, 1])

        metrics = evaluate_model(actual, predicted)

        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1_score"], 0.8)

    def test_model_training(self) -> None:
        """Verify training and threshold prediction for all models."""

        X = self.df[self.features].copy()
        y = self.df[self.target]

        # Include dirty readings to test integrated preprocessing
        X.loc[0, "temperature"] = np.nan
        X.loc[1, "vibration"] = -10.0

        parameters = {
            "logistic_regression": {"max_iter": 1000},
            "random_forest": {"n_estimators": 5},
            "gradient_boosting": {"n_estimators": 5}
        }

        trainer = ModelTrainer(
            random_state=42,
            model_parameters=parameters,
            cleaning_config={
                "temperature_strategy": "mean",
                "correct_negative_vibration": True
            },
            balance_classes=True,
            engineer_features=True
        )

        trainer.train(X.iloc[:16], y.iloc[:16])

        for name, model in trainer.models.items():
            with self.subTest(model=name):
                threshold, results = tune_threshold(
                    model, X.iloc[16:], y.iloc[16:]
                )

                predictions = predict_with_threshold(
                    model, X.iloc[16:], threshold
                )

                self.assertEqual(len(results), 99)
                self.assertEqual(len(predictions), 4)
                self.assertTrue(set(predictions).issubset({0, 1}))

                with self.assertRaises(ValueError):
                    predict_with_threshold(model, X, 1.5)


if __name__ == "__main__":
    unittest.main()