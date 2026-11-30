import json
from pathlib import Path

from src.data_loader import DataLoader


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


if __name__ == "__main__":
    main()