import sqlite3
from contextlib import closing

import pandas as pd


class DataLoader:
    """Handles data ingestion using SQLite."""

    def __init__(self, csv_path: str, db_path: str):
        self.csv_path = csv_path
        self.db_path = db_path

    def load_data(self) -> pd.DataFrame:
        """Import the CSV into SQLite and retrieve the data."""

        # Read the CSV and handle common file errors
        try:
            df = pd.read_csv(self.csv_path)

        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Dataset not found: {self.csv_path}"
            ) from error

        except pd.errors.EmptyDataError as error:
            raise ValueError("The CSV file is empty.") from error

        # Ensure the dataset contains records
        if df.empty:
            raise ValueError("The dataset contains no records.")

        # Connect to the SQLite database
        with closing(sqlite3.connect(self.db_path)) as conn:

            # Store the dataset in a database table
            df.to_sql(
                "machine_readings",
                conn,
                if_exists="replace",
                index=False
            )

            # Retrieve the data using SQL
            return pd.read_sql_query(
                "SELECT * FROM machine_readings", conn
            )