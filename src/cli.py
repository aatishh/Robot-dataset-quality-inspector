"""Command line tool: check a dataset, save the reports and return an exit code."""

import argparse
import math
import sys
import traceback
from pathlib import Path

NO_ERRORS = 0
ERRORS_FOUND = 1
RUN_FAILED = 2

try:
    from src.loader import LoadError, load_metadata, load_table, read_fps, read_vector_length
    from src.report import CSV_NAME, SUMMARY_NAME, ReportError, build_summary, save_reports
    from src.validators import DEFAULT_MAD_CUTOFF, DEFAULT_TIME_TOLERANCE, validate
except Exception as error:
    # Python itself would stop with code 1 here, which must only mean "errors found in the data".
    print(f"Error: RDQI could not start: {error}", file=sys.stderr)
    print("Use Python 3.12 or newer and follow the install steps in README.md.", file=sys.stderr)
    print("No new report was created.", file=sys.stderr)
    sys.exit(RUN_FAILED)


class OptionError(Exception):
    """The command was typed with a wrong or missing option."""


class OptionParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise OptionError(f"{message}\nRun python -m src.cli --help to see every option.")


def real_number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text} is not a real number")
    return value


def time_tolerance(text: str) -> float:
    value = real_number(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is below zero, use zero or more")
    return value


def mad_cutoff(text: str) -> float:
    value = real_number(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text} is not above zero")
    return value


def read_options(arguments: list[str] | None) -> argparse.Namespace:
    parser = OptionParser(prog="python -m src.cli", description="Check a robot demonstration dataset.")
    parser.add_argument("--input", type=Path, required=True, help="dataset parquet file")
    parser.add_argument("--metadata", type=Path, required=True, help="dataset info.json file")
    parser.add_argument("--output-dir", type=Path, required=True, help="folder for the two reports")
    parser.add_argument(
        "--time-tolerance", type=time_tolerance, default=DEFAULT_TIME_TOLERANCE, metavar="SECONDS",
        help="allowed timing difference between frames, zero or more (default: %(default)s)",
    )
    parser.add_argument(
        "--mad-cutoff", type=mad_cutoff, default=DEFAULT_MAD_CUTOFF, metavar="SCORE",
        help="a higher MAD score gives a warning, above zero (default: %(default)s)",
    )
    return parser.parse_args(arguments)


def create_reports(options: argparse.Namespace) -> dict:
    """Load the files, run the checks, save both reports and return the summary."""
    metadata = load_metadata(options.metadata)
    fps = read_fps(metadata)
    state_length = read_vector_length(metadata, "observation.state")
    action_length = read_vector_length(metadata, "action")
    table = load_table(options.input)
    result = validate(table, fps, state_length, action_length, options.time_tolerance, options.mad_cutoff)
    settings = {
        "input": str(options.input),
        "metadata": str(options.metadata),
        "time_tolerance_seconds": options.time_tolerance,
        "mad_cutoff": options.mad_cutoff,
        "fps": fps,
        "state_length": state_length,
        "action_length": action_length,
    }
    summary = build_summary(table, result, settings)
    save_reports(options.output_dir, result.findings, summary)
    return summary


def print_summary(summary: dict, folder: Path, exit_code: int) -> None:
    scope = summary["validation_scope"]
    severities = summary["findings_by_severity"]
    episodes = summary["unique_episodes"]
    print("RDQI summary")
    print("Rows scanned:", summary["rows_scanned"])
    print("Unique episodes:", "unknown" if episodes is None else episodes)
    for rule, count in summary["findings_by_rule"].items():
        print(f"{rule}:", count if rule in scope["rules_run"] else "not run")
    print("Errors:", severities["error"])
    print("Warnings:", severities["warning"])
    print("Unique affected frames:", summary["unique_affected_frames"])
    print("Skipped:", " ".join(scope["skipped"]) or "nothing")
    print("Reports saved:", folder / CSV_NAME, "and", folder / SUMMARY_NAME)
    print("Result:", "errors found" if exit_code == ERRORS_FOUND else "no errors found", f"(exit code {exit_code})")


def main(arguments: list[str] | None = None) -> int:
    outcome = "No new report was created. Any report already in the output folder is from an earlier run."
    try:
        options = read_options(arguments)
        summary = create_reports(options)
        outcome = f"The new reports were saved in {options.output_dir}, but the run did not finish."
        exit_code = ERRORS_FOUND if summary["findings_by_severity"]["error"] else NO_ERRORS
        print_summary(summary, options.output_dir, exit_code)
        return exit_code
    except (OptionError, LoadError, ReportError) as error:
        print(f"Error: {error}", file=sys.stderr)
    except (Exception, KeyboardInterrupt) as error:
        traceback.print_exc()
        print(f"Error: the run stopped unexpectedly: {type(error).__name__}: {error}", file=sys.stderr)
    print(f"{outcome} (exit code {RUN_FAILED})", file=sys.stderr)
    return RUN_FAILED


if __name__ == "__main__":
    sys.exit(main())
