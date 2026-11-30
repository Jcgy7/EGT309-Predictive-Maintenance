import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    test_size: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the dataset into training and testing sets."""

    # Arrange readings from oldest to newest
    df = df.sort_values("timestamp")

    # X contains the inputs, y contains the expected answers
    X = df[feature_columns]
    y = df[target_column]

    # Split the data while preserving chronological order
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        shuffle=False
    )

    return X_train, X_test, y_train, y_test