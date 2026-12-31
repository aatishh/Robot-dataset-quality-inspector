"""Streamlit dashboard. It shows saved reports and reads the dataset only for the plots."""

import math
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.loader import LoadError, load_table
from src.report import CSV_NAME, SUMMARY_NAME, ReportError, SavedReport, find_mismatches, read_reports
from src.validators import ALL_RULES, WARNING_RULES, clean_index, is_empty, vector_numbers

PROJECT = Path(__file__).resolve().parent
RAW_FILES = ["data/raw/pusht.parquet", "data/raw/info.json"]

DOWNLOAD_DATA = (
    "curl -fL -o data/raw/pusht.parquet "
    "https://huggingface.co/datasets/lerobot/pusht/resolve/main/data/chunk-000/file-000.parquet\n"
    "curl -fL -o data/raw/info.json https://huggingface.co/datasets/lerobot/pusht/raw/main/meta/info.json"
)
CHECK_REAL_DATA = (
    "python -m src.cli --input data/raw/pusht.parquet --metadata data/raw/info.json --output-dir reports"
)
CHECK_CORRUPTED_DATA = "python tests/check_corrupted_data.py"


@dataclass
class Source:
    """Where one report and its dataset are, and the commands that create them."""

    report_folder: str
    dataset: str
    report_command: str
    dataset_command: str


SOURCES = {
    "Real dataset": Source("reports", "data/raw/pusht.parquet", CHECK_REAL_DATA, DOWNLOAD_DATA),
    "Corrupted copy": Source(
        "reports/corrupted", "data/corrupted/pusht_corrupted.parquet", CHECK_CORRUPTED_DATA, CHECK_CORRUPTED_DATA
    ),
    "Missing action column": Source(
        "reports/corrupted/missing_column", "data/corrupted/pusht_missing_action.parquet",
        CHECK_CORRUPTED_DATA, CHECK_CORRUPTED_DATA,
    ),
}
RULE_NAMES = {
    "R01": "Required column is missing",
    "R02": "Invalid episode or frame number",
    "R03": "Extra copy of a frame",
    "R04": "Gap between frame numbers",
    "R05": "Invalid timestamp or wrong timing",
    "R06": "Invalid observation.state",
    "R07": "Invalid action",
    "R08": "Unusual but valid number",
}
ALL_EPISODES = "All episodes"
NO_EPISODE = "No valid episode number"
ALL_SEVERITIES = "All severities"
LINE_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#17becf", "#8c564b", "#7f7f7f"]
FLAG_COLORS = {"flagged: error": "#d62728", "flagged: warning": "#ff9900"}


# Preparing the data. These functions do not draw anything.


def filter_findings(findings: pd.DataFrame, episode: str | int, severity: str) -> pd.DataFrame:
    if episode == NO_EPISODE:
        findings = findings[findings["episode_index"].isna()]
    elif episode != ALL_EPISODES:
        findings = findings[(findings["episode_index"] == episode).fillna(False)]
    if severity != ALL_SEVERITIES:
        findings = findings[findings["severity"] == severity]
    return findings


def rule_table(summary: dict) -> pd.DataFrame:
    rules_run = summary["validation_scope"]["rules_run"]
    return pd.DataFrame(
        {
            "Rule": ALL_RULES,
            "What it reports": [RULE_NAMES[rule] for rule in ALL_RULES],
            "Severity": ["warning" if rule in WARNING_RULES else "error" for rule in ALL_RULES],
            "Findings": [
                f"{summary['findings_by_rule'][rule]:,}" if rule in rules_run else "not run" for rule in ALL_RULES
            ],
        }
    ).set_index("Rule")


def collect_points(rows: pd.DataFrame, column: str, length: int) -> tuple[pd.DataFrame, Counter]:
    """Return the values that can be drawn, and count the others by reason. No value is changed."""
    points, left_out = [], Counter()
    for frame, cell in zip(rows["frame"], rows[column]):
        numbers = [] if is_empty(cell) else vector_numbers(cell)
        if pd.isna(frame):
            left_out["without a valid frame number"] += length
        elif is_empty(cell):
            left_out["in an empty cell"] += length
        elif len(numbers) != length:
            left_out["in a list with the wrong length"] += length
        else:
            for position, number in enumerate(numbers):
                if math.isfinite(number):
                    points.append((f"{column}[{position}]", frame, number))
                else:
                    left_out["missing or infinite"] += 1
    table = pd.DataFrame(points, columns=["line", "frame", "value"]).sort_values(["line", "frame"], kind="stable")
    # A new part starts after every absent frame, so the chart leaves a gap instead of joining the ends.
    table["part"] = table.groupby("line")["frame"].diff().gt(1).cumsum()
    return table, left_out


def collect_flags(findings: pd.DataFrame, episode: int) -> pd.DataFrame:
    """Return one line per flagged frame of the episode, with its rules and its worst severity."""
    flagged = filter_findings(findings, episode, ALL_SEVERITIES).dropna(subset=["frame_index"])
    flags = [
        (frame, "flagged: error" if "error" in set(group["severity"]) else "flagged: warning",
         ", ".join(sorted(set(group["rule_id"]))))
        for frame, group in flagged.groupby("frame_index")
    ]
    return pd.DataFrame(flags, columns=["frame", "line", "rules"])


def build_chart(points: pd.DataFrame, flags: pd.DataFrame, column: str, length: int, episode: int) -> alt.LayerChart:
    lines = {f"{column}[{i}]": LINE_COLORS[i % len(LINE_COLORS)] for i in range(length)}
    colors = lines | {name: color for name, color in FLAG_COLORS.items() if name in set(flags["line"])}
    x = alt.X(
        "frame:Q", title="Frame number", axis=alt.Axis(format="d", tickMinStep=1),
        scale=alt.Scale(zero=False, nice=False),
    )
    color = alt.Color(
        "line:N", legend=alt.Legend(title="Legend", orient="top"), scale=alt.Scale(domain=list(colors), range=list(colors.values()))
    )
    flag_layer = alt.Chart(flags).mark_rule(strokeDash=[4, 3], strokeWidth=2).encode(
        x=x, color=color,
        tooltip=[alt.Tooltip("frame:Q", title="Frame", format="d"), alt.Tooltip("rules:N", title="Rules")],
    )
    line_layer = alt.Chart(points).mark_line(opacity=0.7, point=alt.OverlayMarkDef(size=14)).encode(
        x=x, y=alt.Y("value:Q", title=f"Value of {column}", scale=alt.Scale(zero=False)), color=color,
        detail="part:N",
        tooltip=[
            alt.Tooltip("line:N", title="Line"), alt.Tooltip("frame:Q", title="Frame", format="d"),
            alt.Tooltip("value:Q", title="Value"),
        ],
    )
    return (flag_layer + line_layer).properties(title=f"{column} in episode {episode}", height=400)


# Showing the page


def show_command(command: str) -> None:
    """Show a command, and the download before it if the command needs files that are not there."""
    raw_is_missing = not all((PROJECT / name).is_file() for name in RAW_FILES)
    if raw_is_missing and command != DOWNLOAD_DATA:
        command = f"{DOWNLOAD_DATA}\n{command}"
    st.code(command, language="sh", wrap_lines=True)


def show_problem(error: Exception, advice: str, command: str) -> None:
    """Show the first line of an error and the command that fixes it."""
    st.error(str(error).splitlines()[0].replace(f"{PROJECT}/", ""))
    st.markdown(advice)
    show_command(command)


def show_warnings(report: SavedReport, table: pd.DataFrame | None, source: Source) -> None:
    problems = find_mismatches(report.findings, report.summary)
    if problems:
        problems = [f"{CSV_NAME} and {SUMMARY_NAME} do not match.", *problems]
    rows_scanned = report.summary["rows_scanned"]
    if table is not None and len(table) != rows_scanned:
        problems.append(f"The report describes {rows_scanned:,} rows, but {source.dataset} has {len(table):,}.")
    used = report.summary["validation_scope"]["settings"]["input"]
    if (PROJECT / used).resolve() != (PROJECT / source.dataset).resolve():
        problems.append(f"The report was made from {used}, but the plots use {source.dataset}.")
    if problems:
        st.warning("\n\n".join([*problems, "Do not rely on this page until you create the report again with:"]))
        show_command(source.report_command)


def show_totals(report: SavedReport) -> None:
    summary = report.summary
    episodes, severities = summary["unique_episodes"], summary["findings_by_severity"]
    st.subheader("Full report")
    totals = {
        "Total rows": f"{summary['rows_scanned']:,}",
        "Unique episodes": "unknown" if episodes is None else f"{episodes:,}",
        "Errors": f"{severities['error']:,}",
        "Warnings": f"{severities['warning']:,}",
    }
    for box, (label, value) in zip(st.columns(4), totals.items()):
        box.metric(label, value, border=True)
    st.caption("These totals always describe the full report. The filters below change only the table.")
    st.markdown("**Issues by rule**")
    st.table(rule_table(summary))
    for reason in summary["validation_scope"]["skipped"]:
        st.info(reason)
    with st.container(horizontal=True):
        st.download_button(f"Download {CSV_NAME}", report.csv_content, CSV_NAME, "text/csv")
        st.download_button(f"Download {SUMMARY_NAME}", report.json_content, SUMMARY_NAME, "application/json")
    st.caption("The downloads contain the full report, not the filtered table.")


def show_findings(report: SavedReport, name: str) -> None:
    findings = report.findings
    st.subheader("Flagged records")
    if findings.empty:
        rules_run = report.summary["validation_scope"]["rules_run"]
        if sum(report.summary["findings_by_rule"].values()) == 0:
            st.success(f"No findings. {len(rules_run)} of {len(ALL_RULES)} rules ran and reported nothing.")
        else:
            st.info(f"{CSV_NAME} has no records.")
        return
    episodes = sorted(findings["episode_index"].dropna().unique())
    without_episode = [NO_EPISODE] if findings["episode_index"].isna().any() else []
    left, right = st.columns(2)
    episode = left.selectbox(
        "Episode", [ALL_EPISODES, *without_episode, *episodes], key=f"episode filter {name}",
        format_func=lambda choice: choice if isinstance(choice, str) else f"Episode {choice}",
    )
    severity = right.selectbox("Severity", [ALL_SEVERITIES, "error", "warning"], key=f"severity filter {name}")
    shown = filter_findings(findings, episode, severity)
    st.caption(f"Showing {len(shown):,} of {len(findings):,} findings. A blank number is missing or invalid.")
    if shown.empty:
        st.info("No findings match these two filters.")
        return
    st.dataframe(
        shown, hide_index=True, placeholder="", row_height=72,  # Streamlit wraps text only from this height
        column_config={
            "episode_index": st.column_config.NumberColumn("Episode", format="%d", width=65),
            "frame_index": st.column_config.NumberColumn("Frame", format="%d", width=65),
            "rule_id": st.column_config.TextColumn("Rule", width=55),
            "severity": st.column_config.TextColumn("Severity", width=75),
            "field": st.column_config.TextColumn("Field", width=150),
            "observed_value": st.column_config.TextColumn("Observed value", width=150),
            "message": st.column_config.TextColumn("Message", width=560),
        },
    )


def choose_episode(episodes: pd.Series, findings: pd.DataFrame, name: str) -> int:
    """Let the user pick an episode. The first one with findings is chosen at the start."""
    choices = sorted(episodes.dropna().unique())
    counts = Counter(findings["episode_index"].dropna())
    first_flagged = next((i for i, episode in enumerate(choices) if counts[episode]), 0)
    return st.selectbox(
        "Episode to plot", choices, index=first_flagged, key=f"episode plot {name}",
        format_func=lambda episode: f"Episode {episode} ({counts[episode]} findings)",
    )


def show_plot(rows: pd.DataFrame, flags: pd.DataFrame, column: str, length: int, episode: int) -> None:
    if column not in rows.columns:
        st.info(f"There is no {column} plot, because the dataset has no {column} column.")
        return
    points, left_out = collect_points(rows, column, length)
    if points.empty:
        st.info(f"There is no {column} plot, because no value in episode {episode} can be drawn.")
    else:
        st.altair_chart(build_chart(points, flags, column, length, episode), width="stretch")
    if left_out:
        reasons = ", ".join(f"{count} {reason}" for reason, count in left_out.items())
        st.caption(f"Left out of the {column} plot: {left_out.total()} of {len(rows) * length} values ({reasons}).")
    else:
        st.caption(f"All {len(rows) * length} values of {column} are drawn.")


def show_plots(table: pd.DataFrame, report: SavedReport, name: str) -> None:
    absent = [column for column in ["episode_index", "frame_index"] if column not in table.columns]
    if absent:
        st.info(f"There are no plots, because the dataset has no {' and no '.join(absent)} column.")
        return
    table = table.reset_index(drop=True)
    table["episode"] = pd.Series([clean_index(value) for value in table["episode_index"]], dtype="Int64")
    table["frame"] = pd.Series([clean_index(value) for value in table["frame_index"]], dtype="Int64")
    without_episode = table["episode"].isna().sum()
    if without_episode == len(table):
        st.info("There are no plots, because no row has a valid episode number.")
        return
    episode = choose_episode(table["episode"], report.findings, name)
    flags = collect_flags(report.findings, episode)
    notes = ["The report flags no frame in this episode."]
    if not flags.empty:
        notes = ["Dashed lines mark every flagged frame, whatever the rule. Point at one to see its rules."]
    in_episode = filter_findings(report.findings, episode, ALL_SEVERITIES)
    without_frame = in_episode["frame_index"].isna().sum()
    if without_frame:
        notes.append(f"Findings here that cannot be marked, because they have no valid frame number: {without_frame}.")
    if without_episode:
        notes.append(f"Rows that are in no plot, because they have no valid episode number: {without_episode}.")
    st.caption(" ".join(notes))
    rows = table[(table["episode"] == episode).fillna(False)]
    settings = report.summary["validation_scope"]["settings"]
    show_plot(rows, flags, "action", settings["action_length"], episode)
    show_plot(rows, flags, "observation.state", settings["state_length"], episode)


def show_report(name: str, source: Source) -> None:
    try:
        report = read_reports(PROJECT / source.report_folder)
    except ReportError as error:
        show_problem(error, "Create this report from the project folder with:", source.report_command)
        return
    try:
        table, dataset_error = load_table(PROJECT / source.dataset), None
    except LoadError as error:
        table, dataset_error = None, error
    show_warnings(report, table, source)
    show_totals(report)
    show_findings(report, name)
    st.subheader("Action and state plots")
    if dataset_error:
        show_problem(dataset_error, "The plots need this dataset. Get it from the project folder with:",
                     source.dataset_command)
    else:
        show_plots(table, report, name)


def main() -> None:
    st.set_page_config(page_title="RDQI", layout="wide")
    st.title("Robot Dataset Quality Inspector")
    name = st.radio("Report", list(SOURCES), horizontal=True)
    source = SOURCES[name]
    st.caption(
        f"Saved report from {source.report_folder} about {source.dataset}. "
        "This page does not run the checks. Video was not checked."
    )
    try:
        show_report(name, source)
    except Exception as error:  # never show a raw error page
        traceback.print_exc()
        show_problem(
            RuntimeError(f"This report could not be shown ({type(error).__name__}). The terminal has the details."),
            "Creating the report again may fix it:", source.report_command,
        )


if __name__ == "__main__":
    main()
