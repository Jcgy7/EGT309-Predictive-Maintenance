import unittest
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from src.data_cleaning import DataCleaner


class TestPipelineIntegration(unittest.TestCase):
    """Test DataCleaner integration with a machine learning pipeline."""

    def test_pipeline_integration(self):
        """Verify pipeline training, prediction and training-only imputation."""

        # Training data
        X_train = pd.DataFrame({
            "temperature": [60.0, 70.0, 95.0, None],
            "vibration": [-20.0, 30.0, -80.0, 90.0]
        })

        y_train = [0, 0, 1, 1]

        # Unseen testing data
        X_test = pd.DataFrame({
            "temperature": [None, 120.0],
            "vibration": [-40.0, 85.0]
        })

        # Create the machine learning pipeline
        pipeline = Pipeline([
            ("cleaning", DataCleaner()),
            ("scaling", StandardScaler()),
            ("model", LogisticRegression(random_state=42))
        ])

        # Train the pipeline
        pipeline.fit(X_train, y_train)

        # Generate predictions
        predictions = pipeline.predict(X_test)

        cleaner = pipeline.named_steps["cleaning"]
        cleaned_test = cleaner.transform(X_test)

        # Verify pipeline results
        self.assertEqual(len(predictions), len(X_test))
        self.assertTrue(set(predictions).issubset({0, 1}))

        # Verify training-only imputation
        self.assertAlmostEqual(cleaner.temperature_fill_value_, 75.0)
        self.assertAlmostEqual(cleaned_test["temperature"].iloc[0], 75.0)

        # Verify vibration correction
        self.assertEqual(cleaned_test["vibration"].iloc[0], 40.0)

        # Verify original data is unchanged
        self.assertTrue(pd.isna(X_test["temperature"].iloc[0]))
        self.assertEqual(X_test["vibration"].iloc[0], -40.0)


if __name__ == "__main__":
    unittest.main()