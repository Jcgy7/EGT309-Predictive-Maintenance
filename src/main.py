import json
from pathlib import Path

from src.data_loader import DataLoader
from src.data_split import split_data


def main() -> None:
    """Run the machine learning pipeline."""

    # Load settings from the configuration file
    config_path = Path(__file__).with_name("config.json")

    with open(config_path, "r") as file:
        config = json.load(file)

    # Load the dataset using SQLite
    loader = DataLoader(
        config["csv_path"],
        config["db_path"]
    )

    df = loader.load_data()

    print("Data loaded successfully!")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # Separate training and testing data
    X_train, X_test, y_train, y_test = split_data(
        df,
        config["feature_columns"],
        config["target_column"],
        config["test_size"]
    )

    print("\nData split successfully!")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")


if __name__ == "__main__":
    main()