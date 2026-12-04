from pathlib import Path

import pandas as pd

from src.evaluate import evaluate_model


def audit_features(
    df: pd.DataFrame,
    target_column: str,
    output_dir: str
) -> pd.DataFrame:
    """Check whether operational features reproduce maintenance labels."""

    target = df[target_column]

    # Identify conditions that may directly determine the target
    low_life = df["predicted_remaining_life"] < 20
    machine_failure = df["machine_status"] == 2
    anomaly = df["anomaly_flag"] == 1

    rules = {
        "Low remaining life": low_life,
        "Machine failure": machine_failure,
        "Anomaly detected": anomaly,
        "Combined rule": low_life | machine_failure | anomaly
    }

    results = []

    # Compare each rule against the actual maintenance labels
    for name, rule in rules.items():
        predictions = rule.astype(int).to_numpy()

        results.append({
            "rule": name,
            **evaluate_model(target, predictions)
        })

    comparison = pd.DataFrame(results)

    # Export evidence of potential target leakage
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        folder / "feature_audit.csv",
        index=False
    )

    return comparison