"""Turn the findings into quality_issues.csv and summary.json, and read saved reports back."""

import csv
import io
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.validators import ALL_RULES, Finding, ValidationResult, clean_index

CSV_NAME = "quality_issues.csv"
SUMMARY_NAME = "summary.json"
CSV_COLUMNS = [
    "episode_index", "frame_index", "rule_id", "severity", "field", "observed_value", "message",
]
NOT_CHECKED = [
    "Video and camera images",
    "Columns other than the five required ones",
    "Frames absent before the first or after the last frame found in an episode",
    "Small timing errors that stay within the tolerance but add up over an episode",
    "Row and episode totals written in the metadata",
]


class ReportError(Exception):
    """The reports cannot be saved or read. The message says why."""


@dataclass
class SavedReport:
    csv_content: bytes
    json_content: bytes
    findings: pd.DataFrame
    summary: dict


def count_affected_frames(findings: list[Finding]) -> int:
    """Count each frame once. A row with an invalid episode or frame number counts by its row."""
    affected = set()
    for finding in findings:
        if finding.episode_index is not None and finding.frame_index is not None:
            affected.add((finding.episode_index, finding.frame_index))
        elif finding.row is not None:
            affected.add(("row", finding.row))
    return len(affected)


def count_episodes(table: pd.DataFrame) -> int | None:
    """Count different valid episode numbers, or return None if the column is missing."""
    if "episode_index" not in table.columns:
        return None
    return len({clean_index(value) for value in table["episode_index"]} - {None})


def build_summary(table: pd.DataFrame, result: ValidationResult, settings: dict) -> dict:
    rules = Counter(finding.rule_id for finding in result.findings)
    severities = Counter(finding.severity for finding in result.findings)
    return {
        "rows_scanned": len(table),
        "unique_episodes": count_episodes(table),
        "findings_by_rule": {rule: rules[rule] for rule in ALL_RULES},
        "findings_by_severity": {name: severities[name] for name in ["error", "warning"]},
        "unique_affected_frames": count_affected_frames(result.findings),
        "validation_scope": {
            "rules_run": result.checked_rules,
            "skipped": result.skipped,
            "settings": settings,
            "not_checked": NOT_CHECKED,
        },
    }


def findings_to_csv(findings: list[Finding]) -> str:
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for finding in findings:
        writer.writerow([getattr(finding, column) for column in CSV_COLUMNS])
    return text.getvalue()


def put_back(path: Path, old_content: bytes | None) -> None:
    """Undo a replaced file. None means there was no file before."""
    if old_content is None:
        path.unlink(missing_ok=True)
    elif path.read_bytes() != old_content:
        path.write_bytes(old_content)


def swap_in_new_files(folder: Path, names: list[str]) -> None:
    """Replace every file or none, so the reports in a folder always belong together."""
    paths = [folder / name for name in names]
    old_contents = [path.read_bytes() if path.exists() else None for path in paths]
    try:
        for path in paths:
            path.with_name(f"{path.name}.tmp").replace(path)
    except BaseException:  # any failure, including Ctrl+C
        for path, old_content in zip(paths, old_contents):
            put_back(path, old_content)
        raise


def replace_files(folder: Path, files: dict[str, str]) -> None:
    """Write temporary files first, so a failed run leaves the old reports as they were."""
    try:
        for name, text in files.items():
            if (folder / name).is_dir():
                raise IsADirectoryError(f"{folder / name} is a folder")
            (folder / f"{name}.tmp").write_text(text, encoding="utf-8", newline="")
        swap_in_new_files(folder, list(files))
    finally:
        for name in files:
            (folder / f"{name}.tmp").unlink(missing_ok=True)


def save_reports(folder: Path, findings: list[Finding], summary: dict) -> None:
    files = {CSV_NAME: findings_to_csv(findings), SUMMARY_NAME: json.dumps(summary, indent=2) + "\n"}
    try:
        folder.mkdir(parents=True, exist_ok=True)
        replace_files(folder, files)
    except OSError as error:
        raise ReportError(
            f"Could not save the reports in {folder}: {error}\n"
            "Choose another --output-dir, or check that the folder can be written to."
        ) from error


def read_findings(content: bytes) -> pd.DataFrame:
    """Read the CSV as text, except episode and frame, which become whole numbers or stay empty."""
    findings = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    if list(findings.columns) != CSV_COLUMNS:
        raise ValueError("the column names are not the expected ones")
    for column in ["episode_index", "frame_index"]:
        numbers = [int(text) if text else None for text in findings[column]]
        findings[column] = pd.Series(numbers, dtype="Int64")
    return findings


def read_summary(content: bytes) -> dict:
    summary = json.loads(content)
    needed = {"rows_scanned", "unique_episodes", "findings_by_rule", "findings_by_severity", "validation_scope"}
    if not isinstance(summary, dict) or not needed <= summary.keys():
        raise ValueError("some totals are missing")
    if not {"rules_run", "skipped", "settings"} <= summary["validation_scope"].keys():
        raise ValueError("the validation scope is not complete")
    return summary


def read_reports(folder: Path) -> SavedReport:
    contents = []
    for name, read in [(CSV_NAME, read_findings), (SUMMARY_NAME, read_summary)]:
        path = folder / name
        if not path.is_file():
            raise ReportError(f"Report not found: {path}")
        try:
            content = path.read_bytes()
            contents.append((content, read(content)))
        except (OSError, ValueError, OverflowError, AttributeError) as error:
            raise ReportError(f"Could not read {path}: {error}") from error
    (csv_content, findings), (json_content, summary) = contents
    return SavedReport(csv_content, json_content, findings, summary)


def find_mismatches(findings: pd.DataFrame, summary: dict) -> list[str]:
    """Compare the counts in the CSV with the counts in the summary."""
    mismatches = []
    for column, key in [("rule_id", "findings_by_rule"), ("severity", "findings_by_severity")]:
        in_csv, in_summary = Counter(findings[column]), Counter(summary[key])
        for name in sorted(in_csv.keys() | in_summary.keys()):
            if in_csv[name] != in_summary[name]:
                mismatches.append(f"{name}: {CSV_NAME} has {in_csv[name]}, {SUMMARY_NAME} has {in_summary[name]}")
    return mismatches
