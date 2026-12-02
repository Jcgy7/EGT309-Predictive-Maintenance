import json
from pathlib import Path

from src.data_loader import DataLoader
from src.data_split import split_data
from src.train import ModelTrainer
from src.model_comparison import compare_models


def main() -> None:
    """Run the machine learning pipeline."""

    # Load pipeline and data cleaning settings
    config_dir = Path(__file__).parent

    with open(config_dir / "config.json", "r") as file:
        config = json.load(file)

    with open(config_dir / "cleaning_config.json", "r") as file:
        cleaning_config = json.load(file)

    # Load the dataset using SQLite
    loader = DataLoader(
        config["csv_path"],
        config["db_path"]
    )
    df = loader.load_data()

    print("Data loaded successfully!")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # Split the dataset chronologically
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df,
        config["feature_columns"],
        config["target_column"],
        config["test_size"],
        config["validation_size"]
    )

    print("\nData split successfully!")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Testing samples: {len(X_test)}")

    # Train all three baseline models
    trainer = ModelTrainer(
        config["random_state"],
        config["model_parameters"],
        cleaning_config
    )
    trainer.train(X_train, y_train)

    # Compare models using validation data only
    comparison = compare_models(
        trainer,
        X_val,
        y_val,
        "results/baseline"
    )

    print("\nBaseline model comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()