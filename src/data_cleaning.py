import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class DataCleaner(BaseEstimator, TransformerMixin):
    """Clean machine sensor readings."""

    def __init__(self):
        self.temperature_mean = None

    def validate_data(self, df: pd.DataFrame) -> None:
        """Check that the input contains the required columns."""

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Input dataset is empty.")

        required_columns = ["temperature", "vibration"]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )