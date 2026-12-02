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

    # Convert timestamps and arrange readings from oldest to newest
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    if df["timestamp"].isna().any():
        raise ValueError("Dataset contains missing timestamps.")

    df = df.sort_values("timestamp", kind="stable")

    # Separate input features and target labels
    X = df[feature_columns]
    y = df[target_column]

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

    return X_train, X_val, X_test, y_train, y_val, y_test