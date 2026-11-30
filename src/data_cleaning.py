import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class DataCleaner(BaseEstimator, TransformerMixin):
    """Clean machine sensor readings."""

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

    def fit(self, df: pd.DataFrame, y=None):
        """Learn the mean temperature from training data."""

        self.validate_data(df)

        self.temperature_mean_ = df["temperature"].mean()

        if pd.isna(self.temperature_mean_):
            raise ValueError("No valid temperature readings.")

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean readings and fill missing temperatures."""

        check_is_fitted(self, "temperature_mean_")

        df = self.clean_readings(df)

        # Fill missing temperatures
        df["temperature"] = df["temperature"].fillna(
            self.temperature_mean_
        )

        return df