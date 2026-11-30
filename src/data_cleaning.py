import numpy as np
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

    def validate_config(self) -> None:
        """Check cleaning configuration."""

        if self.temperature_strategy not in ["mean", "median"]:
            raise ValueError("Temperature strategy must be mean or median.")

        if not isinstance(self.correct_negative_vibration, bool):
            raise TypeError("Vibration correction must be a boolean.")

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

        # Check sensor data types and values
        for col in required_columns:
            if not pd.api.types.is_any_real_numeric_dtype(df[col]):
                raise TypeError(f"{col} must contain numerical values.")

            if np.isinf(df[col].dropna()).any():
                raise ValueError(f"{col} contains infinite values.")

        if df["vibration"].isna().any():
            raise ValueError("Vibration contains missing values.")

    def clean_readings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Correct vibration and timestamp format."""

        self.validate_config()
        self.validate_data(df)

        # Preserve original data
        df = df.copy()

        if self.correct_negative_vibration:
            df["vibration"] = df["vibration"].abs()

        if "timestamp" in df.columns:
            try:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            except (ValueError, TypeError) as e:
                raise ValueError("Invalid timestamp format.") from e

            if df["timestamp"].isna().any():
                raise ValueError("Timestamp contains missing values.")

        return df

    def fit(self, df: pd.DataFrame, y=None):
        """Learn the temperature imputation value."""

        self.validate_config()
        self.validate_data(df)

        if self.temperature_strategy == "mean":
            fill_value = df["temperature"].mean()
        else:
            fill_value = df["temperature"].median()

        if pd.isna(fill_value) or not np.isfinite(fill_value):
            raise ValueError("No valid temperature imputation value.")

        self.temperature_fill_value_ = fill_value

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean readings and fill missing temperatures."""

        check_is_fitted(self, "temperature_fill_value_")

        df = self.clean_readings(df)

        df["temperature"] = df["temperature"].fillna(
            self.temperature_fill_value_
        )

        return df   