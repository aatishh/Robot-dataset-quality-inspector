"""Tests for app.py. The page runs in a temporary folder with small made up data."""

import json
import math
import shlex
import shutil
from pathlib import Path

import pandas as pd
import pytest
from check_corrupted_data import add_problems
from streamlit.testing.v1 import AppTest

import app
from src import cli
from src.report import CSV_COLUMNS, read_reports

PROJECT = Path(__file__).resolve().parent.parent
METADATA = {"fps": 10, "features": {"action": {"shape": [2]}, "observation.state": {"shape": [2]}}}
REAL, CORRUPTED, MISSING_COLUMN = app.SOURCES


def make_table():
    """13 clean episodes with 40 frames each."""
    frames = [(episode, frame) for episode in range(13) for frame in range(40)]
    vectors = [[100.0 + 5 * frame, 100.0 + 5 * frame] for _, frame in frames]
    return pd.DataFrame(
        {
            "episode_index": [episode for episode, _ in frames],
            "frame_index": [frame for _, frame in frames],
            "timestamp": [frame / 10 for _, frame in frames],
            "observation.state": vectors,
            "action": vectors,
        }
    )


def create_report(source):
    options = ["--input", source.dataset, "--metadata", "data/raw/info.json", "--output-dir", source.report_folder]
    return cli.main(options)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A small copy of the project with all three reports, made by the real command."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(PROJECT / "app.py", tmp_path)
    for folder in ("data/raw", "data/corrupted"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "data/raw/info.json").write_text(json.dumps(METADATA))
    clean = make_table()
    tables = {REAL: clean, CORRUPTED: add_problems(clean), MISSING_COLUMN: clean.drop(columns="action")}
    for name, table in tables.items():
        table.to_parquet(tmp_path / app.SOURCES[name].dataset)
    assert [create_report(source) for source in app.SOURCES.values()] == [0, 1, 1]
    return tmp_path


def open_page(folder, report=REAL):
    page = AppTest.from_file(str(folder / "app.py"), default_timeout=30).run()
    if report != REAL:
        page.radio[0].set_value(report).run()
    assert not page.exception
    return page


def totals(page):
    return {box.label: box.value for box in page.metric}


def texts(page, *kinds):
    return "\n".join(str(element.value) for kind in kinds for element in getattr(page, kind))


def rule_counts(page):
    return page.table[0].value["Findings"].to_dict()


def chart_count(page):
    return len(page.get("vega_lite_chart"))


def select(page, label, value):
    next(box for box in page.selectbox if box.label == label).set_value(value).run()
    assert not page.exception


# The three reports


def test_report_without_findings(project):
    page = open_page(project)
    assert totals(page) == {"Total rows": "520", "Unique episodes": "13", "Errors": "0", "Warnings": "0"}
    assert set(rule_counts(page).values()) == {"0"}
    assert "No findings. 8 of 8 rules ran" in texts(page, "success")
    assert len(page.dataframe) == 0
    assert chart_count(page) == 2
    assert not page.warning and not page.error


def test_corrupted_report(project):
    page = open_page(project, CORRUPTED)
    assert totals(page) == {"Total rows": "519", "Unique episodes": "13", "Errors": "27", "Warnings": "3"}
    assert rule_counts(page) == {
        "R01": "0", "R02": "5", "R03": "2", "R04": "7", "R05": "5", "R06": "4", "R07": "4", "R08": "3",
    }
    assert len(page.dataframe[0].value) == 30
    assert not page.warning and not page.error


def test_missing_column_report(project):
    page = open_page(project, MISSING_COLUMN)
    assert totals(page)["Errors"] == "1"
    assert rule_counts(page) == {"R01": "1"} | {rule: "not run" for rule in app.ALL_RULES[1:]}
    assert "R02 to R08 did not run" in texts(page, "info")
    assert "no action plot, because the dataset has no action column" in texts(page, "info")
    assert chart_count(page) == 1


def test_reports_stored_in_git_open_without_the_datasets(tmp_path):
    shutil.copy(PROJECT / "app.py", tmp_path)
    for source in app.SOURCES.values():
        (tmp_path / source.report_folder).mkdir(parents=True, exist_ok=True)
        for name in ("quality_issues.csv", "summary.json"):
            shutil.copy(PROJECT / source.report_folder / name, tmp_path / source.report_folder)
    found = {name: totals(open_page(tmp_path, name)) for name in app.SOURCES}
    assert found == {
        REAL: {"Total rows": "25,650", "Unique episodes": "206", "Errors": "0", "Warnings": "0"},
        CORRUPTED: {"Total rows": "25,649", "Unique episodes": "206", "Errors": "27", "Warnings": "3"},
        MISSING_COLUMN: {"Total rows": "25,650", "Unique episodes": "206", "Errors": "1", "Warnings": "0"},
    }


def test_page_says_what_the_totals_and_filters_mean_and_that_video_was_not_checked(project):
    captions = texts(open_page(project), "caption")
    assert "totals always describe the full report" in captions
    assert "filters below change only the table" in captions
    assert "Video was not checked" in captions


def test_downloads_are_the_saved_files(project):
    page = open_page(project, CORRUPTED)
    assert [button.label for button in page.download_button] == ["Download quality_issues.csv", "Download summary.json"]
    folder = project / app.SOURCES[CORRUPTED].report_folder
    report = read_reports(folder)
    assert report.csv_content == (folder / "quality_issues.csv").read_bytes()
    assert report.json_content == (folder / "summary.json").read_bytes()


# Filters


def test_filters_change_only_the_table(project):
    page = open_page(project, CORRUPTED)
    totals_before, rules_before = totals(page), rule_counts(page)
    select(page, "Episode", 11)
    assert page.dataframe[0].value["rule_id"].tolist() == ["R08", "R08", "R08"]
    select(page, "Severity", "error")
    assert len(page.dataframe) == 0
    assert "No findings match these two filters" in texts(page, "info")
    select(page, "Episode", app.ALL_EPISODES)
    assert len(page.dataframe[0].value) == 27
    assert (totals(page), rule_counts(page)) == (totals_before, rules_before)


@pytest.mark.parametrize("report, rule", [(CORRUPTED, "R02"), (MISSING_COLUMN, "R01")])
def test_findings_without_a_valid_episode_have_their_own_choice(project, report, rule):
    page = open_page(project, report)
    select(page, "Episode", app.NO_EPISODE)
    assert page.dataframe[0].value["rule_id"].tolist() == [rule]


def test_numbers_are_whole_and_invalid_ones_are_empty(project):
    shown = open_page(project, CORRUPTED).dataframe[0].value
    assert list(shown.columns) == CSV_COLUMNS
    assert str(shown["episode_index"].dtype) == str(shown["frame_index"].dtype) == "Int64"
    assert shown["episode_index"].isna().sum() == 1
    assert shown["frame_index"].isna().sum() == 4


# Missing, damaged and mismatched files


def test_missing_report_shows_its_command(project):
    (project / "reports/summary.json").unlink()
    page = open_page(project)
    assert "Report not found: reports/summary.json" in texts(page, "error")
    assert texts(page, "code") == app.CHECK_REAL_DATA
    assert not page.metric
    python, module_option, module, *options = shlex.split(texts(page, "code"))
    assert (python, module_option, module) == ("python", "-m", "src.cli")
    assert cli.main(options) == 0  # the command on the page really creates the missing report
    assert totals(open_page(project))["Total rows"] == "520"


def test_commands_on_the_page_are_the_ones_in_the_readme():
    readme = (PROJECT / "README.md").read_text().splitlines()
    for command in (app.DOWNLOAD_DATA, app.CHECK_REAL_DATA, app.CHECK_CORRUPTED_DATA):
        assert set(command.splitlines()) <= set(readme)


def test_missing_corrupted_dataset_shows_its_command_and_keeps_the_report(project):
    (project / app.SOURCES[CORRUPTED].dataset).unlink()
    page = open_page(project, CORRUPTED)
    assert "File not found: data/corrupted/pusht_corrupted.parquet" in texts(page, "error")
    assert texts(page, "code") == app.CHECK_CORRUPTED_DATA
    assert totals(page)["Errors"] == "27" and len(page.dataframe[0].value) == 30


def test_command_includes_the_download_when_the_raw_files_are_missing(project):
    (project / app.SOURCES[REAL].dataset).unlink()
    (project / app.SOURCES[CORRUPTED].dataset).unlink()
    assert texts(open_page(project), "code") == app.DOWNLOAD_DATA
    assert texts(open_page(project, CORRUPTED), "code") == f"{app.DOWNLOAD_DATA}\n{app.CHECK_CORRUPTED_DATA}"


@pytest.mark.parametrize("name", ["quality_issues.csv", "summary.json"])
@pytest.mark.parametrize("text", ["", "not a report", "{}", "[]"])
def test_damaged_report_shows_its_command(project, name, text):
    (project / "reports" / name).write_text(text)
    page = open_page(project)
    assert f"Could not read reports/{name}" in texts(page, "error")
    assert texts(page, "code") == app.CHECK_REAL_DATA


def test_unexpected_problem_shows_a_message_instead_of_an_error_page(project):
    path = project / "reports/summary.json"
    summary = json.loads(path.read_text())
    del summary["validation_scope"]["settings"]["action_length"]
    path.write_text(json.dumps(summary))
    page = open_page(project)
    assert "This report could not be shown (KeyError)" in texts(page, "error")
    assert app.CHECK_REAL_DATA in texts(page, "code")


def test_csv_and_summary_that_do_not_match_show_a_warning(project):
    shutil.copy(project / "reports/corrupted/quality_issues.csv", project / "reports")
    page = open_page(project)
    warning = texts(page, "warning")
    assert "quality_issues.csv and summary.json do not match" in warning
    assert "R04: quality_issues.csv has 7, summary.json has 0" in warning
    assert app.CHECK_REAL_DATA in texts(page, "code")


def test_no_success_message_when_only_the_csv_is_empty(project):
    shutil.copy(project / "reports/quality_issues.csv", project / "reports/corrupted")
    page = open_page(project, CORRUPTED)
    assert "do not match" in texts(page, "warning")
    assert not page.success


def test_different_row_count_shows_a_warning(project):
    make_table().head(500).to_parquet(project / app.SOURCES[REAL].dataset)
    assert "describes 520 rows, but data/raw/pusht.parquet has 500" in texts(open_page(project), "warning")


def test_report_made_from_another_dataset_shows_a_warning(project):
    for name in ("quality_issues.csv", "summary.json"):
        shutil.copy(project / "reports/corrupted" / name, project / "reports")
    assert "made from data/corrupted/pusht_corrupted.parquet" in texts(open_page(project), "warning")


# Plots


def test_every_corrupted_episode_can_be_plotted(project):
    page = open_page(project, CORRUPTED)
    for episode in range(13):
        select(page, "Episode to plot", episode)
        assert chart_count(page) == 2, episode
        assert not page.error, episode


def test_page_says_how_many_values_were_left_out(project):
    page = open_page(project, CORRUPTED)
    assert "action plot: 4 of 80 values (4 without a valid frame number)" in texts(page, "caption")
    assert "no valid episode number: 1" in texts(page, "caption")
    assert "no valid frame number: 2" in texts(page, "caption")
    select(page, "Episode to plot", 0)
    assert "flags no frame in this episode" in texts(page, "caption")
    select(page, "Episode to plot", 10)
    reasons = "2 in a list with the wrong length, 1 missing or infinite, 2 in an empty cell"
    assert f"action plot: 5 of 80 values ({reasons})" in texts(page, "caption")
    assert "All 80 values of observation.state are drawn" in texts(page, "caption")


def test_episode_where_no_value_can_be_drawn(project):
    table = make_table()
    table["action"] = [None if episode == 0 else value for episode, value in zip(table["episode_index"], table["action"])]
    table.to_parquet(project / app.SOURCES[REAL].dataset)
    create_report(app.SOURCES[REAL])
    page = open_page(project)
    assert "no value in episode 0 can be drawn" in texts(page, "info")
    assert "action plot: 80 of 80 values (80 in an empty cell)" in texts(page, "caption")
    assert chart_count(page) == 1


@pytest.mark.parametrize("column", ["episode_index", "frame_index"])
def test_dataset_without_episode_or_frame_column(project, column):
    make_table().drop(columns=column).to_parquet(project / app.SOURCES[REAL].dataset)
    create_report(app.SOURCES[REAL])
    page = open_page(project)
    assert f"no plots, because the dataset has no {column} column" in texts(page, "info")
    assert chart_count(page) == 0


def test_points_keep_gaps_and_values_as_they_are():
    cells = [[1.0, 10.0], [math.nan, 20.0], [3.0, math.inf], None, [5.0], [6.0, 60.0], [7.0, 70.0]]
    rows = pd.DataFrame({"frame": pd.Series([0, 1, 2, 3, 4, 5, None], dtype="Int64"), "action": cells})
    points, left_out = app.collect_points(rows, "action", 2)
    first = points[points["line"] == "action[0]"]
    assert list(zip(first["frame"], first["value"])) == [(0, 1.0), (2, 3.0), (5, 6.0)]
    assert first["part"].nunique() == 3  # nothing joins frame 0 to 2, or 2 to 5
    second = points[points["line"] == "action[1]"]
    assert list(zip(second["frame"], second["value"])) == [(0, 10.0), (1, 20.0), (5, 60.0)]
    assert second["part"].nunique() == 2
    assert left_out == {
        "missing or infinite": 2, "in an empty cell": 2, "in a list with the wrong length": 2,
        "without a valid frame number": 2,
    }


def test_flagged_frames_are_marked_once_with_every_rule(project):
    findings = read_reports(project / "reports/corrupted").findings
    assert app.collect_flags(findings, 12).values.tolist() == [[10, "flagged: error", "R06, R07"]]
    assert app.collect_flags(findings, 11)["line"].tolist() == ["flagged: warning", "flagged: warning"]
    assert app.collect_flags(findings, 1)["frame"].tolist() == [11, 21]
    assert app.collect_flags(findings, 0).empty


def test_chart_has_a_title_axis_names_and_a_legend(project):
    findings = read_reports(project / "reports/corrupted").findings
    rows = pd.DataFrame({"frame": [9, 10], "action": [[1.0, 2.0], [3.0, 4.0]]})
    points, _ = app.collect_points(rows, "action", 2)
    chart = app.build_chart(points, app.collect_flags(findings, 12), "action", 2, 12).to_dict()
    flags, lines = (layer["encoding"] for layer in chart["layer"])
    assert chart["title"] == "action in episode 12"
    assert (lines["x"]["title"], lines["y"]["title"]) == ("Frame number", "Value of action")
    assert lines["color"]["legend"]["title"] == "Legend"
    assert lines["color"]["scale"]["domain"] == ["action[0]", "action[1]", "flagged: error"]
    assert flags["x"]["field"] == "frame"
