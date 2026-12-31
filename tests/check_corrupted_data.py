"""Add known problems to a copy of the real dataset, run the tool and compare the results.

Run from the project folder: python tests/check_corrupted_data.py
The files in data/raw are only read. Copies go to data/corrupted, reports to reports/corrupted.
"""

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
RAW_DATA = PROJECT / "data/raw/pusht.parquet"
RAW_METADATA = PROJECT / "data/raw/info.json"
DATA_FOLDER = PROJECT / "data/corrupted"
REPORT_FOLDER = PROJECT / "reports/corrupted"
ALL_RULES = ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08"]

# Expected findings: rule, episode, frame, field, reason. "" means the number is missing or invalid.
EXPECTED = [
    ("R02", "1", "", "frame_index", "frame 10 made empty"),
    ("R04", "1", "11", "frame_index", "follows from the empty frame number"),
    ("R02", "1", "", "frame_index", "frame 20 made negative"),
    ("R04", "1", "21", "frame_index", "follows from the negative frame number"),
    ("R02", "2", "", "frame_index", "frame 10 changed to 10.5"),
    ("R04", "2", "11", "frame_index", "follows from the decimal frame number"),
    ("R02", "2", "", "frame_index", "frame 20 changed to 1e20"),
    ("R04", "2", "21", "frame_index", "follows from the very large frame number"),
    ("R02", "", "10", "episode_index", "episode number of episode 3 frame 10 made negative"),
    ("R04", "3", "11", "frame_index", "follows from the negative episode number"),
    ("R03", "4", "10", "frame_index", "first extra copy of frame 10"),
    ("R03", "4", "10", "frame_index", "second extra copy of frame 10"),
    ("R04", "5", "11", "frame_index", "frame 10 removed, time still correct"),
    ("R04", "6", "12", "frame_index", "frames 10 and 11 removed"),
    ("R05", "6", "12", "timestamp", "later times moved 0.2 s earlier to hide the gap"),
    ("R05", "7", "10", "timestamp", "time of frame 10 moved 0.05 s later"),
    ("R05", "7", "11", "timestamp", "same change, seen from the next frame"),
    ("R05", "8", "10", "timestamp", "time made empty"),
    ("R05", "8", "20", "timestamp", "time made infinite"),
    ("R06", "9", "10", "observation.state", "one value instead of two"),
    ("R06", "9", "20", "observation.state", "NaN inside the list"),
    ("R06", "9", "30", "observation.state", "cell made empty"),
    ("R07", "10", "10", "action", "three values instead of two"),
    ("R07", "10", "20", "action", "infinite value inside the list"),
    ("R07", "10", "30", "action", "cell made empty"),
    ("R08", "11", "10", "observation.state[0]", "first number changed to 100000"),
    ("R08", "11", "20", "action[0]", "both numbers changed to 100000"),
    ("R08", "11", "20", "action[1]", "both numbers changed to 100000"),
    ("R06", "12", "10", "observation.state", "NaN, in the same frame as the next line"),
    ("R07", "12", "10", "action", "one value, in the same frame as the line above"),
]
# 5 rows with an invalid number + 21 different frames named in the other findings.
EXPECTED_AFFECTED_FRAMES = 26
# 25650 real rows + 2 extra copies - 3 removed rows.
EXPECTED_ROWS = 25649

EXPECTED_MISSING_COLUMN = [("R01", "", "", "action", "action column removed")]


def add_problems(table: pd.DataFrame) -> pd.DataFrame:
    """Return a changed copy. Every change here has its line in EXPECTED."""
    table = table.astype({"frame_index": float})  # so the column can hold empty and decimal numbers

    def row_of(episode, frame):
        return table.index[(table["episode_index"] == episode) & (table["frame_index"] == frame)][0]

    def numbers(*values):
        return np.array(values, dtype="float32")

    changes = [
        (row_of(1, 10), "frame_index", np.nan),
        (row_of(1, 20), "frame_index", -1),
        (row_of(2, 10), "frame_index", 10.5),
        (row_of(2, 20), "frame_index", 1e20),
        (row_of(3, 10), "episode_index", -1),
        (row_of(7, 10), "timestamp", 1.05),
        (row_of(8, 10), "timestamp", np.nan),
        (row_of(8, 20), "timestamp", np.inf),
        (row_of(9, 10), "observation.state", numbers(200)),
        (row_of(9, 20), "observation.state", numbers(np.nan, 200)),
        (row_of(9, 30), "observation.state", None),
        (row_of(10, 10), "action", numbers(200, 200, 200)),
        (row_of(10, 20), "action", numbers(200, np.inf)),
        (row_of(10, 30), "action", None),
        (row_of(11, 10), "observation.state", numbers(100000, 200)),
        (row_of(11, 20), "action", numbers(100000, 100000)),
        (row_of(12, 10), "observation.state", numbers(np.nan, 200)),
        (row_of(12, 10), "action", numbers(200)),
    ]
    repeated = table.loc[[row_of(4, 10)] * 2]
    removed = [row_of(5, 10), row_of(6, 10), row_of(6, 11)]
    moved_earlier = (table["episode_index"] == 6) & (table["frame_index"] >= 12)

    for row, column, value in changes:
        table.at[row, column] = value
    table.loc[moved_earlier, "timestamp"] -= 0.2
    table = pd.concat([table.drop(index=removed), repeated])
    return table.sort_index(kind="stable").reset_index(drop=True)


def save_expected(expected: list, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "expected_findings.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["rule_id", "episode_index", "frame_index", "field", "change_made"])
        writer.writerows(expected)


def run_tool(data: Path, folder: Path) -> int:
    command = ["-m", "src.cli", "--input", data, "--metadata", RAW_METADATA, "--output-dir", folder]
    return subprocess.run([sys.executable, *map(str, command)], cwd=PROJECT, stdout=subprocess.DEVNULL).returncode


def compare(title: str, expected: list, folder: Path, numbers: list) -> bool:
    """Print expected against found. A rule matches only if every episode, frame and field agrees."""
    with (folder / "quality_issues.csv").open(newline="", encoding="utf-8") as file:
        found = [(f["rule_id"], f["episode_index"], f["frame_index"], f["field"]) for f in csv.DictReader(file)]
    print(f"\n{title}\n{'':24}{'expected':>9}{'found':>9}  match")
    all_match = True
    for rule in ALL_RULES:
        wanted = Counter(line[:4] for line in expected if line[0] == rule)
        got = Counter(line for line in found if line[0] == rule)
        all_match = all_match and wanted == got
        print(f"{rule:24}{wanted.total():>9}{got.total():>9}  {'yes' if wanted == got else 'NO'}")
    for name, wanted, got in numbers:
        all_match = all_match and wanted == got
        print(f"{name:24}{wanted:>9}{got:>9}  {'yes' if wanted == got else 'NO'}")
    return all_match


def check(title: str, table: pd.DataFrame, name: str, expected: list, folder: Path, rows: int, affected: int) -> bool:
    save_expected(expected, folder)
    data = DATA_FOLDER / name
    table.to_parquet(data, index=False)
    exit_code = run_tool(data, folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    numbers = [
        ("rows scanned", rows, summary["rows_scanned"]),
        ("unique affected frames", affected, summary["unique_affected_frames"]),
        ("exit code", 1, exit_code),
    ]
    return compare(title, expected, folder, numbers)


def raw_hashes() -> list[str]:
    return [hashlib.sha256(path.read_bytes()).hexdigest() for path in (RAW_DATA, RAW_METADATA)]


def main() -> int:
    hashes_before = raw_hashes()
    raw = pd.read_parquet(RAW_DATA)
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)
    results = [
        check("Problems for R02 to R08", add_problems(raw), "pusht_corrupted.parquet", EXPECTED,
              REPORT_FOLDER, EXPECTED_ROWS, EXPECTED_AFFECTED_FRAMES),
        check("Missing action column", raw.drop(columns="action"), "pusht_missing_action.parquet",
              EXPECTED_MISSING_COLUMN, REPORT_FOLDER / "missing_column", len(raw), 0),
    ]
    unchanged = raw_hashes() == hashes_before
    print("\nFiles in data/raw unchanged:", "yes" if unchanged else "NO")
    print("Everything matches:", "yes" if all(results) and unchanged else "NO")
    return 0 if all(results) and unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
