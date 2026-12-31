"""Print basic facts about the downloaded dataset. Reads only, runs no quality checks."""

import json
import sys
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/raw/pusht.parquet")
METADATA_PATH = Path("data/raw/info.json")
FIX_HINT = "Run the download commands in README.md from the project folder, then try again."


def load_metadata(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_table(path: Path) -> pd.DataFrame:
    table = pd.read_parquet(path)
    if table.empty:
        raise ValueError(f"{path} has no rows")
    return table


def print_heading(title: str) -> None:
    print(f"\n=== {title} ===")


def show_metadata(metadata: dict) -> None:
    print_heading("1. Dataset version and frame rate")
    print("Version:", metadata["codebase_version"])
    print("FPS:", metadata["fps"])


def show_table_overview(table: pd.DataFrame) -> None:
    print_heading("2. Number of rows and columns")
    print("Rows:", len(table))
    print("Columns:", len(table.columns))

    print_heading("3. Column names and types")
    print(table.dtypes.to_string())

    print_heading("4. First five rows")
    print(table.head(5).to_string())


def show_episodes(table: pd.DataFrame) -> None:
    print_heading("5. Number of unique episodes")
    print("Unique episodes:", table["episode_index"].nunique())

    print_heading("6. First episode")
    first_episode_index = table["episode_index"].iloc[0]
    first_episode = table[table["episode_index"] == first_episode_index]
    print("Episode index:", first_episode_index)
    print("Frame count:", len(first_episode))
    print("Start time (s):", first_episode["timestamp"].min())
    print("End time (s):", first_episode["timestamp"].max())


def show_sample_vectors(table: pd.DataFrame, metadata: dict) -> None:
    print_heading("7. Sample action and observation.state (first row)")
    for column in ["action", "observation.state"]:
        sample = table[column].iloc[0]
        print(column)
        if table[column].isna().iloc[0]:
            print("  Value: missing (this cell is empty)")
        else:
            print("  Value:", sample)
            print("  Size in data:", len(sample))
        print("  Shape in info.json:", metadata["features"][column]["shape"])


def show_missing_values(table: pd.DataFrame) -> None:
    print_heading("8. Missing values in each column")
    print(table.isna().sum().to_string())
    print("Note: this counts empty cells. It does not look inside action or state lists.")


def main() -> None:
    try:
        metadata = load_metadata(METADATA_PATH)
        table = load_table(DATA_PATH)
        show_metadata(metadata)
        show_table_overview(table)
        show_episodes(table)
        show_sample_vectors(table, metadata)
        show_missing_values(table)
    except FileNotFoundError as error:
        sys.exit(f"Error: file not found: {error}\n{FIX_HINT}")
    except KeyError as error:
        sys.exit(f"Error: expected field {error} is missing from the data or info.json.\n{FIX_HINT}")
    except ValueError as error:
        sys.exit(f"Error: a data file could not be read: {error}\n{FIX_HINT}")


if __name__ == "__main__":
    main()
