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
            raise ValueError(f"Missing columns: {missing_columns}")

    def clean_readings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Correct vibration readings and timestamp format."""

        self.validate_data(df)

        # Preserve the original data
        df = df.copy()

        # Convert vibration to magnitude
        df["vibration"] = df["vibration"].abs()

        # Convert timestamp if available
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        return df