"""Quality checks R01 to R08. Reads the table, never changes it and writes no files."""

import math
from dataclasses import dataclass
from itertools import pairwise
from numbers import Real

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["episode_index", "frame_index", "timestamp", "observation.state", "action"]
ALL_RULES = ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08"]
WARNING_RULES = ["R08"]
MAX_INDEX = 2**63 - 1  # the largest whole number a 64-bit column can hold
DEFAULT_TIME_TOLERANCE = 0.02  # seconds
DEFAULT_MAD_CUTOFF = 3.5
MAD_SCALE = 0.6745  # makes a MAD score comparable to a number of standard deviations


@dataclass
class Finding:
    episode_index: int | None
    frame_index: int | None
    rule_id: str
    severity: str
    field: str
    observed_value: str
    message: str
    row: int | None = None  # source row, used for counting and not saved in the CSV


@dataclass
class ValidationResult:
    findings: list[Finding]
    checked_rules: list[str]
    skipped: list[str]


def make_finding(rule_id, field, observed_value, message, episode=None, frame=None, row=None) -> Finding:
    severity = "warning" if rule_id in WARNING_RULES else "error"
    return Finding(episode, frame, rule_id, severity, field, str(observed_value), message, row)


# Helpers for single values


def is_empty(value) -> bool:
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


def number_or_nan(value) -> float:
    """Return the value as a float, or NaN if it is not a number (text and True/False are not)."""
    is_number = isinstance(value, Real) and not isinstance(value, bool)
    return float(value) if is_number else math.nan


def show(value) -> str:
    if is_empty(value):
        return "empty"
    return str(value.tolist() if isinstance(value, np.ndarray) else value)


def index_problem(value) -> str | None:
    """Say what is wrong with an episode or frame number, or return None if it is fine."""
    if is_empty(value):
        return "is empty"
    number = number_or_nan(value)
    if math.isnan(number):
        return "is not a number"
    if number < 0:
        return "is negative"
    if not number.is_integer():
        return "is not a whole number"
    if int(value) > MAX_INDEX:
        return "is too large"
    return None


def clean_index(value) -> int | None:
    return None if index_problem(value) else int(value)


def vector_numbers(cell) -> list[float]:
    """Return the numbers in one cell. A single number counts as a list of one."""
    values = [cell] if pd.api.types.is_scalar(cell) else list(cell)
    return [number_or_nan(value) for value in values]


def vector_problems(cell, expected_length: int) -> list[str]:
    if is_empty(cell):
        return ["is empty"]
    numbers = vector_numbers(cell)
    problems = []
    if len(numbers) != expected_length:
        problems.append(f"has length {len(numbers)}, expected {expected_length}")
    bad_positions = [i for i, number in enumerate(numbers) if not math.isfinite(number)]
    if bad_positions:
        problems.append(f"has a missing or invalid number at position {bad_positions}")
    return problems


# Preparation


def build_rows(table: pd.DataFrame) -> pd.DataFrame:
    """One line per source row: clean episode and frame (None if invalid) and the time."""
    return pd.DataFrame(
        {
            "episode": pd.Series([clean_index(v) for v in table["episode_index"]], dtype=object),
            "frame": pd.Series([clean_index(v) for v in table["frame_index"]], dtype=object),
            "timestamp": table["timestamp"],
            "time": pd.Series([number_or_nan(v) for v in table["timestamp"]], dtype=float),
        }
    )


# Rules


def check_required_columns(table: pd.DataFrame) -> list[Finding]:
    """R01"""
    return [
        make_finding(
            "R01", column, "missing",
            f'Required column "{column}" is missing. Add it or rename the matching column, then run again.',
        )
        for column in REQUIRED_COLUMNS
        if column not in table.columns
    ]


def check_index_numbers(table: pd.DataFrame, rows: pd.DataFrame) -> list[Finding]:
    """R02"""
    findings = []
    for column in ["episode_index", "frame_index"]:
        for row, value in zip(rows.itertuples(), table[column]):
            problem = index_problem(value)
            if problem:
                message = f"Row {row.Index}: {column} {problem}. This row is left out of R03, R04 and R05."
                findings.append(
                    make_finding("R02", column, show(value), message, row.episode, row.frame, row.Index)
                )
    return findings


def check_repeated_frames(usable: pd.DataFrame) -> list[Finding]:
    """R03"""
    findings = []
    copies = usable.groupby(["episode", "frame"])["frame"].transform("size")
    extra_copies = usable[usable.duplicated(["episode", "frame"], keep="first")]
    for row in extra_copies.itertuples():
        count = copies[row.Index]
        message = f"Row {row.Index}: extra copy. {count} rows share frame {row.frame} in episode {row.episode}."
        findings.append(
            make_finding("R03", "frame_index", f"{count} rows", message, row.episode, row.frame, row.Index)
        )
    return findings


def check_frame_gaps(first_copies: pd.DataFrame) -> list[Finding]:
    """R04"""
    findings = []
    for episode, group in first_copies.groupby("episode"):
        for earlier, later in pairwise(group.itertuples()):
            absent = later.frame - earlier.frame - 1
            if absent > 0:
                message = (
                    f"Frame {earlier.frame} is followed by frame {later.frame}. "
                    f"Frame numbers absent between them: {absent}."
                )
                observed = f"{earlier.frame} to {later.frame}"
                findings.append(
                    make_finding("R04", "frame_index", observed, message, episode, later.frame, later.Index)
                )
    return findings


def check_invalid_timestamps(usable: pd.DataFrame) -> list[Finding]:
    """R05, part 1: timestamps that are empty or not a real number."""
    findings = []
    for row in usable[~np.isfinite(usable["time"])].itertuples():
        problem = "is empty" if is_empty(row.timestamp) else "is not a real number"
        message = f"Row {row.Index}: timestamp {problem}. It is left out of the timing comparison."
        findings.append(
            make_finding("R05", "timestamp", show(row.timestamp), message, row.episode, row.frame, row.Index)
        )
    return findings


def check_timing(first_copies: pd.DataFrame, fps: float, tolerance: float) -> list[Finding]:
    """R05, part 2: time between frames compared with the difference in frame numbers."""
    findings = []
    timed = first_copies[np.isfinite(first_copies["time"])]
    for episode, group in timed.groupby("episode"):
        for earlier, later in pairwise(group.itertuples()):
            expected = (later.frame - earlier.frame) / fps
            actual = later.time - earlier.time
            # Rounding to a millionth of a second removes tiny decimal storage errors.
            if round(abs(actual - expected), 6) > tolerance:
                message = (
                    f"Frame {earlier.frame} to frame {later.frame} took {actual:.6g} s, "
                    f"expected {expected:.6g} s (tolerance {tolerance} s)."
                )
                findings.append(
                    make_finding("R05", "timestamp", f"{actual:.6g} s", message, episode, later.frame, later.Index)
                )
    return findings


def check_vectors(
    table: pd.DataFrame, rows: pd.DataFrame, column: str, rule_id: str, expected_length: int
) -> list[Finding]:
    """R06 for observation.state and R07 for action"""
    findings = []
    for row, cell in zip(rows.itertuples(), table[column]):
        problems = vector_problems(cell, expected_length)
        if problems:
            message = f"Row {row.Index}: {column} {' and '.join(problems)}."
            findings.append(
                make_finding(rule_id, column, show(cell), message, row.episode, row.frame, row.Index)
            )
    return findings


def check_outliers(
    table: pd.DataFrame, rows: pd.DataFrame, column: str, expected_length: int, cutoff: float
) -> tuple[list[Finding], list[str]]:
    """R08: compare each number with the median of the whole dataset. Also return what was skipped."""
    findings, skipped = [], []
    vectors = [vector_numbers(cell) for cell in table[column]]
    for position in range(expected_length):
        name = f"{column}[{position}]"
        valid = {
            row: numbers[position]
            for row, numbers in enumerate(vectors)
            if len(numbers) == expected_length and math.isfinite(numbers[position])
        }
        if not valid:
            skipped.append(f"R08 skipped {name}: it has no valid numbers.")
            continue
        values = pd.Series(valid)
        median = values.median()
        distance = (values - median).abs()
        mad = distance.median()
        if mad == 0:
            skipped.append(f"R08 skipped {name}: MAD is zero, so a score cannot be calculated.")
            continue
        scores = MAD_SCALE * distance / mad
        for row, score in scores[scores > cutoff].items():
            message = (
                f"Row {row}: {name} is unusual but valid. MAD score {score:.2f} is above {cutoff} "
                f"(dataset median {median:.6g}, MAD {mad:.6g})."
            )
            episode, frame = rows.at[row, "episode"], rows.at[row, "frame"]
            findings.append(make_finding("R08", name, f"{values[row]:.6g}", message, episode, frame, row))
    return findings, skipped


def validate(
    table: pd.DataFrame,
    fps: float,
    state_length: int,
    action_length: int,
    time_tolerance: float = DEFAULT_TIME_TOLERANCE,
    mad_cutoff: float = DEFAULT_MAD_CUTOFF,
) -> ValidationResult:
    """Run every rule. If a required column is missing, report R01 and stop."""
    missing_columns = check_required_columns(table)
    if missing_columns:
        skipped = ["R02 to R08 did not run because a required column is missing."]
        return ValidationResult(missing_columns, ["R01"], skipped)

    table = table.reset_index(drop=True)  # a new table, numbered from row 0
    rows = build_rows(table)
    usable = rows.dropna(subset=["episode", "frame"]).astype({"episode": int, "frame": int})
    first_copies = usable.drop_duplicates(["episode", "frame"]).sort_values(["episode", "frame"])

    state_outliers, state_skipped = check_outliers(table, rows, "observation.state", state_length, mad_cutoff)
    action_outliers, action_skipped = check_outliers(table, rows, "action", action_length, mad_cutoff)
    findings = [
        *check_index_numbers(table, rows),
        *check_repeated_frames(usable),
        *check_frame_gaps(first_copies),
        *check_invalid_timestamps(usable),
        *check_timing(first_copies, fps, time_tolerance),
        *check_vectors(table, rows, "observation.state", "R06", state_length),
        *check_vectors(table, rows, "action", "R07", action_length),
        *state_outliers,
        *action_outliers,
    ]
    return ValidationResult(findings, ALL_RULES, state_skipped + action_skipped)
