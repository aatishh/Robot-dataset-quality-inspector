"""Tests for src/cli.py. All data is small, made up and written to a temporary folder."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import cli

PROJECT = Path(__file__).resolve().parent.parent
METADATA = {"fps": 10, "features": {"action": {"shape": [2]}, "observation.state": {"shape": [2]}}}


class Files:
    """One temporary folder with a clean dataset, its metadata and a place for the reports."""

    def __init__(self, folder):
        self.data = folder / "data.parquet"
        self.metadata = folder / "info.json"
        self.reports = folder / "reports"
        self.metadata.write_text(json.dumps(METADATA))
        self.table = pd.DataFrame(
            {
                "episode_index": [0] * 11,
                "frame_index": range(11),
                "timestamp": [i / 10 for i in range(11)],
                "observation.state": [[1.0 * i, 2.0 * i] for i in range(11)],
                "action": [[3.0 * i, 4.0 * i] for i in range(11)],
            }
        )
        self.save(self.table)

    def save(self, table):
        table.to_parquet(self.data)

    def save_with_outlier(self):
        self.table.at[10, "action"] = [100000.0, 5.0]
        self.save(self.table)

    def save_with_wrong_time(self):
        self.table.at[5, "timestamp"] = 0.55
        self.save(self.table)

    def options(self, *extra):
        paths = ["--input", self.data, "--metadata", self.metadata, "--output-dir", self.reports]
        return [str(part) for part in [*paths, *extra]]

    def summary(self):
        return json.loads((self.reports / "summary.json").read_text())

    def add_old_reports(self):
        self.reports.mkdir()
        for name in ("quality_issues.csv", "summary.json"):
            (self.reports / name).write_text("old report")

    def old_reports_are_unchanged(self):
        return [path.read_text() for path in self.reports.iterdir()] == ["old report", "old report"]


@pytest.fixture
def files(tmp_path):
    return Files(tmp_path)


# Exit codes 0 and 1


def test_clean_data_returns_0_and_creates_both_reports(files, capsys):
    assert cli.main(files.options()) == 0
    assert (files.reports / "quality_issues.csv").read_text().count("\n") == 1
    assert files.summary()["rows_scanned"] == 11
    output = capsys.readouterr().out
    assert "Rows scanned: 11" in output and "no errors found (exit code 0)" in output


def test_warnings_only_return_0(files):
    files.save_with_outlier()
    assert cli.main(files.options()) == 0
    assert files.summary()["findings_by_severity"] == {"error": 0, "warning": 1}


def test_errors_return_1(files, capsys):
    files.save_with_wrong_time()
    assert cli.main(files.options()) == 1
    assert files.summary()["findings_by_rule"]["R05"] == 2
    assert "errors found (exit code 1)" in capsys.readouterr().out


def test_missing_column_returns_1_and_creates_both_reports(files, capsys):
    files.save(files.table.drop(columns="action"))
    assert cli.main(files.options()) == 1
    assert "R01,error,action" in (files.reports / "quality_issues.csv").read_text()
    assert files.summary()["findings_by_rule"]["R01"] == 1
    output = capsys.readouterr().out
    assert "R01: 1" in output and "R02: not run" in output


def test_input_files_are_not_changed(files):
    before = files.data.read_bytes(), files.metadata.read_bytes()
    cli.main(files.options())
    assert (files.data.read_bytes(), files.metadata.read_bytes()) == before


# Exit code 2


def assert_run_failed(files, capsys, options, expected_text):
    """Exit code 2, a clear message, and an old report that stays as it was."""
    files.add_old_reports()
    assert cli.main(options) == 2
    errors = capsys.readouterr().err
    assert expected_text in errors
    assert "No new report was created" in errors
    assert files.old_reports_are_unchanged()


def test_missing_input_file(files, capsys):
    files.data.unlink()
    assert_run_failed(files, capsys, files.options(), "File not found")


def test_empty_input_file(files, capsys):
    files.data.write_bytes(b"")
    assert_run_failed(files, capsys, files.options(), "empty file")


def test_input_with_no_rows(files, capsys):
    files.save(files.table.head(0))
    assert_run_failed(files, capsys, files.options(), "has no rows")


@pytest.mark.parametrize("text, expected", [("{", "as JSON"), ("{}", "fps"), ('{"fps": 10}', "observation.state")])
def test_unusable_metadata(files, capsys, text, expected):
    files.metadata.write_text(text)
    assert_run_failed(files, capsys, files.options(), expected)


@pytest.mark.parametrize(
    "option, value",
    [("--time-tolerance", value) for value in ("-0.1", "nan", "inf", "-inf", "abc", "")]
    + [("--mad-cutoff", value) for value in ("0", "-1", "nan", "inf", "-inf", "abc", "")],
)
def test_wrong_setting(files, capsys, option, value):
    assert_run_failed(files, capsys, files.options(option, value), option)


def test_missing_option(files, capsys):
    assert_run_failed(files, capsys, files.options()[2:], "--input")


def test_unexpected_crash_returns_2(files, capsys, monkeypatch):
    def crash(*_):
        raise RuntimeError("made up crash")

    monkeypatch.setattr(cli, "validate", crash)
    assert_run_failed(files, capsys, files.options(), "RuntimeError: made up crash")


def test_crash_after_saving_returns_2_and_says_the_reports_are_new(files, capsys, monkeypatch):
    def crash(*_):
        raise RuntimeError("made up crash")

    monkeypatch.setattr(cli, "print_summary", crash)
    assert cli.main(files.options()) == 2
    errors = capsys.readouterr().err
    assert "The new reports were saved" in errors and "No new report" not in errors


def test_locked_summary_returns_2_and_keeps_both_old_reports(files, capsys, monkeypatch):
    real_replace = Path.replace

    def replace(self, target):
        if Path(target).name == "summary.json":
            raise PermissionError("summary.json is locked")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    assert_run_failed(files, capsys, files.options(), "summary.json is locked")


def test_output_folder_that_is_a_file(files, capsys):
    files.reports.write_text("not a folder")
    assert cli.main(files.options()) == 2
    assert "Choose another --output-dir" in capsys.readouterr().err
    assert files.reports.read_text() == "not a folder"


# Settings


def test_time_tolerance_setting_is_used_and_saved(files):
    files.save_with_wrong_time()
    assert cli.main(files.options("--time-tolerance", "0.06")) == 0
    assert files.summary()["validation_scope"]["settings"]["time_tolerance_seconds"] == 0.06


def test_zero_time_tolerance_is_allowed(files):
    assert cli.main(files.options("--time-tolerance", "0")) == 0


def test_mad_cutoff_setting_is_used_and_saved(files):
    files.save_with_outlier()
    assert cli.main(files.options("--mad-cutoff", "1000000")) == 0
    assert files.summary()["findings_by_rule"]["R08"] == 0
    assert files.summary()["validation_scope"]["settings"]["mad_cutoff"] == 1000000


# The real command, started as its own process


def run_command(files, *python_options):
    command = [sys.executable, *python_options, "-m", "src.cli", *files.options()]
    return subprocess.run(command, cwd=PROJECT, capture_output=True, text=True)


def test_command_returns_the_exit_code_to_the_terminal(files):
    assert run_command(files).returncode == 0
    files.save_with_wrong_time()
    assert run_command(files).returncode == 1
    files.data.unlink()
    assert run_command(files).returncode == 2


def test_missing_packages_return_2(files):
    result = run_command(files, "-S")  # -S hides the installed packages, such as pandas
    assert result.returncode == 2
    assert "could not start" in result.stderr and "No new report was created" in result.stderr
