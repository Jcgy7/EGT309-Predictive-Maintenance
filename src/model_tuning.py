from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


def tune_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    parameter_grid: dict[str, list[Any]],
    n_splits: int = 3
) -> GridSearchCV:
    """Find the best model parameters using chronological cross-validation."""

    # Preserve chronological order during cross-validation
    cv = TimeSeriesSplit(n_splits=n_splits)

    # Compare parameter combinations using F1 score
    search = GridSearchCV(
        estimator=model,
        param_grid=parameter_grid,
        scoring="f1",
        cv=cv,
        n_jobs=2,
        refit=True,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    print(f"Best parameters: {search.best_params_}")
    print(f"Best CV F1 score: {search.best_score_:.4f}")

    return search