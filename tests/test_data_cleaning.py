import unittest
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from src.data_cleaning import DataCleaner


class TestDataCleaner(unittest.TestCase):
    """Test machine data cleaning operations."""

    def setUp(self):
        """Create sample data for each test."""

        self.df = pd.DataFrame({
            "temperature": [60.0, 70.0, 95.0, np.nan],
            "vibration": [-30.0, 40.0, -50.0, 60.0],
            "timestamp": [
                "2025-01-01 00:00:00",
                "2025-01-01 00:01:00",
                "2025-01-01 00:02:00",
                "2025-01-01 00:03:00"
            ]
        })

    def test_mean_imputation(self):
        cleaner = DataCleaner(temperature_strategy="mean")
        cleaned = cleaner.fit_transform(self.df)

        self.assertEqual(cleaned["temperature"].iloc[3], 75.0)
        self.assertEqual(cleaned["temperature"].isna().sum(), 0)

    def test_median_imputation(self):
        cleaner = DataCleaner(temperature_strategy="median")
        cleaned = cleaner.fit_transform(self.df)

        self.assertEqual(cleaned["temperature"].iloc[3], 70.0)

    def test_vibration_correction(self):
        cleaned = DataCleaner().fit_transform(self.df)

        self.assertTrue((cleaned["vibration"] >= 0).all())
        self.assertEqual(cleaned["vibration"].iloc[0], 30.0)

    def test_timestamp_conversion(self):
        cleaned = DataCleaner().fit_transform(self.df)

        self.assertTrue(
            pd.api.types.is_datetime64_any_dtype(cleaned["timestamp"])
        )

    def test_original_data_unchanged(self):
        original = self.df.copy()

        DataCleaner().fit_transform(self.df)

        pd.testing.assert_frame_equal(self.df, original)

    def test_row_count(self):
        cleaned = DataCleaner().fit_transform(self.df)

        self.assertEqual(len(cleaned), len(self.df))

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            DataCleaner().fit("invalid")

    def test_missing_column(self):
        invalid_df = self.df.drop(columns=["temperature"])

        with self.assertRaises(ValueError):
            DataCleaner().fit(invalid_df)

    def test_invalid_strategy(self):
        with self.assertRaises(ValueError):
            DataCleaner(temperature_strategy="mode").fit(self.df)

    def test_missing_vibration(self):
        self.df.loc[0, "vibration"] = np.nan

        with self.assertRaises(ValueError):
            DataCleaner().fit(self.df)

    def test_transform_before_fit(self):
        with self.assertRaises(NotFittedError):
            DataCleaner().transform(self.df)

    def test_training_mean_preserved(self):
        cleaner = DataCleaner().fit(self.df)

        test_df = pd.DataFrame({
            "temperature": [100.0, np.nan],
            "vibration": [30.0, 40.0]
        })

        cleaned = cleaner.transform(test_df)

        # Use training mean, not test mean
        self.assertEqual(cleaned["temperature"].iloc[1], 75.0)

    def test_vibration_correction_disabled(self):
        cleaner = DataCleaner(correct_negative_vibration=False)
        cleaned = cleaner.fit_transform(self.df)

        self.assertEqual(cleaned["vibration"].iloc[0], -30.0)


if __name__ == "__main__":
    unittest.main()