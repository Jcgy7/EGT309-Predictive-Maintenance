import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class FeatureEngineer(TransformerMixin, BaseEstimator):
    """Generate additional features from cleaned sensor readings."""

    def fit(self, X: pd.DataFrame, y=None) -> "FeatureEngineer":
        """Learn reference values from the training dataset."""

        # Use the training median as the reference temperature
        self.temperature_reference_ = float(X["temperature"].median())

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Generate features without modifying the original readings."""

        check_is_fitted(self, "temperature_reference_")

        df = X.copy()

        # Measure how far temperature deviates from its typical value
        df["temperature_deviation"] = (
            df["temperature"] - self.temperature_reference_
        ).abs()

        # Capture non-linear changes in vibration intensity
        df["vibration_squared"] = df["vibration"] ** 2

        # Capture combined temperature and vibration abnormalities
        df["temperature_vibration_interaction"] = (
            df["temperature_deviation"] * df["vibration"]
        )

        return df