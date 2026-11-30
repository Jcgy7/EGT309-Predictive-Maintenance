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

        # Read the original CSV dataset
        df = pd.read_csv(self.csv_path)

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