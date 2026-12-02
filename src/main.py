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

    # Read the experimental settings
    balance_classes = config["balance_classes"]
    engineer_features = config["engineer_features"]

    # Identify the experiment from the enabled techniques
    experiment_names = {
        (False, False): "baseline",
        (True, False): "balanced",
        (False, True): "engineered",
        (True, True): "combined"
    }

    experiment_name = experiment_names[
        (balance_classes, engineer_features)
    ]

    print(f"\nRunning experiment: {experiment_name}")

    # Train models using the selected experimental settings
    trainer = ModelTrainer(
        config["random_state"],
        config["model_parameters"],
        cleaning_config,
        balance_classes=balance_classes,
        engineer_features=engineer_features
    )
    trainer.train(X_train, y_train)

    # Evaluate on validation data without using the test set
    comparison = compare_models(
        trainer,
        X_val,
        y_val,
        f"results/{experiment_name}"
    )

    print(f"\n{experiment_name.capitalize()} model comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()