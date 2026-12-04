from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

from src.threshold_tuning import predict_with_threshold


def save_feature_importance(
    model: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    threshold: float,
    output_dir: str,
    random_state: int
) -> pd.DataFrame:
    """Measure and save the importance of each input feature."""

    # Evaluate feature importance using the selected threshold
    def score(
        estimator: Pipeline,
        X: pd.DataFrame,
        y: pd.Series
    ) -> float:
        predictions = predict_with_threshold(
            estimator, X, threshold
        )

        return float(
            f1_score(y, predictions, zero_division=0)
        )

    # Shuffle each feature to measure its effect on performance
    result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring=score,
        n_repeats=5,
        random_state=random_state
    )

    importance = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": result["importances_mean"],
        "importance_std": result["importances_std"]
    })

    importance = importance.sort_values(
        "importance_mean",
        ascending=False
    )

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    # Export numerical feature importance results
    importance.to_csv(
        folder / "feature_importance.csv",
        index=False
    )

    # Visualise the contribution of each feature
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.barh(
        importance["feature"],
        importance["importance_mean"],
        xerr=importance["importance_std"]
    )

    ax.invert_yaxis()
    ax.set_xlabel("Decrease in F1 score")
    ax.set_title("Permutation Feature Importance")
    ax.axvline(0, color="black", linewidth=1)

    fig.tight_layout()
    fig.savefig(
        folder / "feature_importance.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    return importance