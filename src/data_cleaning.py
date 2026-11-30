import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class DataCleaner(TransformerMixin, BaseEstimator):
    """Clean machine sensor readings."""

    def __init__(
        self,
        temperature_strategy: str = "mean",
        correct_negative_vibration: bool = True
    ):
        self.temperature_strategy = temperature_strategy
        self.correct_negative_vibration = correct_negative_vibration

    def validate_data(self, df: pd.DataFrame) -> None:
        """Check input data and required columns."""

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
        """Correct vibration and timestamp format."""

        self.validate_data(df)

        # Preserve original data
        df = df.copy()

        if self.correct_negative_vibration:
            df["vibration"] = df["vibration"].abs()

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        return df

    def fit(self, df: pd.DataFrame, y=None):
        """Learn the temperature imputation value."""

        self.validate_data(df)

        if self.temperature_strategy == "mean":
            self.temperature_fill_value_ = df["temperature"].mean()

        elif self.temperature_strategy == "median":
            self.temperature_fill_value_ = df["temperature"].median()

        else:
            raise ValueError("Temperature strategy must be mean or median.")

        if pd.isna(self.temperature_fill_value_):
            raise ValueError("No valid temperature readings.")

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean readings and fill missing temperatures."""

        check_is_fitted(self, "temperature_fill_value_")

        df = self.clean_readings(df)

        df["temperature"] = df["temperature"].fillna(
            self.temperature_fill_value_
        )

        return df