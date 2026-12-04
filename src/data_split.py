import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    test_size: float,
    validation_size: float
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.Series, pd.Series, pd.Series
]:
    """Split data chronologically into training, validation and testing sets."""

    # Validate the configured split proportions
    if not 0 < test_size < 1:
        raise ValueError("Test size must be between 0 and 1.")

    if not 0 < validation_size < 1:
        raise ValueError("Validation size must be between 0 and 1.")

    # Ensure the feature list is valid
    if not feature_columns:
        raise ValueError("At least one input feature is required.")

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Duplicate input features are not allowed.")

    # Prevent the target from accidentally becoming an input
    if target_column in feature_columns:
        raise ValueError("The target cannot be used as an input feature.")

    # Check that all required columns exist
    required_columns = set(feature_columns + [target_column, "timestamp"])
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    # Convert timestamps and arrange readings from oldest to newest
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    if df["timestamp"].isna().any():
        raise ValueError("Dataset contains missing timestamps.")

    df = df.sort_values("timestamp", kind="stable")

    # Separate input features and target labels
    X = df[feature_columns]
    y = df[target_column]

    # Ensure the target contains valid binary labels
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError("Target labels must contain only 0 and 1.")

    # Reserve the newest readings for final testing
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        shuffle=False
    )

    # Separate training and validation data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_size,
        shuffle=False
    )

    # Both classes must be represented during training
    if y_train.nunique() != 2:
        raise ValueError("Training data must contain both target classes.")

    return X_train, X_val, X_test, y_train, y_val, y_test