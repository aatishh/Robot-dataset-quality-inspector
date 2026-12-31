"""Tests for src/report.py. All findings and tables are small and made up."""

import csv
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.report import (
    CSV_COLUMNS, ReportError, build_summary, count_affected_frames, findings_to_csv, save_reports,
)
from src.validators import ALL_RULES, ValidationResult, make_finding, validate


def make_table(frames, actions=None):
    """Build one episode at 10 frames per second. Every row has a correct time."""
    count = len(frames)
    return pd.DataFrame(
        {
            "episode_index": [0] * count,
            "frame_index": pd.Series(frames, dtype=object),
            "timestamp": [i / 10 for i in range(count)],
            "observation.state": [[1.0 * i, 2.0 * i] for i in range(count)],
            "action": actions or [[3.0 * i, 4.0 * i] for i in range(count)],
        }
    )


def run(table):
    return validate(table, fps=10, state_length=2, action_length=2)


def read_csv(text):
    return list(csv.DictReader(text.splitlines()))


# quality_issues.csv


def test_csv_without_findings_has_only_the_column_names():
    assert findings_to_csv([]) == "episode_index,frame_index,rule_id,severity,field,observed_value,message\n"


def test_csv_has_one_line_per_finding_and_no_row_column():
    findings = [
        make_finding("R07", "action", "[1.0, nan]", 'Has a comma, and "quotes".', episode=3, frame=5, row=40),
        make_finding("R08", "action[0]", "1000", "Unusual.", episode=3, frame=6, row=41),
    ]
    lines = read_csv(findings_to_csv(findings))
    assert len(lines) == 2
    assert list(lines[0]) == CSV_COLUMNS
    assert lines[0] == {
        "episode_index": "3", "frame_index": "5", "rule_id": "R07", "severity": "error", "field": "action",
        "observed_value": "[1.0, nan]", "message": 'Has a comma, and "quotes".',
    }
    assert lines[1]["severity"] == "warning"


def test_csv_leaves_an_invalid_frame_number_empty():
    lines = read_csv(findings_to_csv(run(make_table([0, 1, None])).findings))
    assert (lines[0]["episode_index"], lines[0]["frame_index"], lines[0]["observed_value"]) == ("0", "", "empty")


# Unique affected frames


def test_no_findings_means_no_affected_frames():
    assert count_affected_frames([]) == 0


def test_one_frame_with_several_findings_counts_once():
    table = make_table([0, 1, 2], actions=[[0.0, 0.0], None, [6.0, 8.0]])
    table.at[1, "observation.state"] = [math.nan, 2.0]
    findings = run(table).findings
    assert [f.rule_id for f in findings] == ["R06", "R07"]
    assert count_affected_frames(findings) == 1


def test_two_rows_with_invalid_frame_numbers_in_one_episode_count_as_two():
    findings = run(make_table([0, 1, None, None])).findings
    assert [f.rule_id for f in findings] == ["R02", "R02"]
    assert count_affected_frames(findings) == 2


def test_one_row_with_an_invalid_frame_number_and_an_invalid_action_counts_once():
    findings = run(make_table([0, 1, None], actions=[[0.0, 0.0], [3.0, 4.0], None])).findings
    assert [f.rule_id for f in findings] == ["R02", "R07"]
    assert count_affected_frames(findings) == 1


def test_extra_copies_of_one_frame_count_once():
    findings = run(make_table([0, 1, 1, 1])).findings
    assert [f.rule_id for f in findings] == ["R03", "R03"]
    assert count_affected_frames(findings) == 1


def test_same_frame_number_in_two_episodes_counts_as_two():
    findings = [make_finding("R07", "action", "empty", "", episode=e, frame=5, row=e) for e in (0, 1)]
    assert count_affected_frames(findings) == 2


def test_missing_column_counts_as_zero_affected_frames():
    findings = run(make_table([0, 1]).drop(columns="action")).findings
    assert [f.rule_id for f in findings] == ["R01"]
    assert count_affected_frames(findings) == 0


# summary.json


def test_summary_without_findings():
    table = make_table([0, 1, 2])
    summary = build_summary(table, run(table), {"mad_cutoff": 3.5})
    assert summary["rows_scanned"] == 3
    assert summary["unique_episodes"] == 1
    assert summary["findings_by_rule"] == dict.fromkeys(ALL_RULES, 0)
    assert summary["findings_by_severity"] == {"error": 0, "warning": 0}
    assert summary["unique_affected_frames"] == 0
    scope = summary["validation_scope"]
    assert scope["rules_run"] == ALL_RULES
    assert scope["skipped"] == []
    assert scope["settings"] == {"mad_cutoff": 3.5}
    assert "Video and camera images" in scope["not_checked"]


def test_summary_counts_findings_by_rule_and_severity():
    findings = [make_finding(rule, "", "", "", episode=0, frame=0, row=0) for rule in ("R03", "R03", "R08")]
    summary = build_summary(make_table([0]), ValidationResult(findings, ALL_RULES, []), {})
    assert summary["findings_by_rule"] == {**dict.fromkeys(ALL_RULES, 0), "R03": 2, "R08": 1}
    assert summary["findings_by_severity"] == {"error": 2, "warning": 1}


def test_summary_says_which_rules_did_not_run():
    table = make_table([0, 1]).drop(columns="episode_index")
    summary = build_summary(table, run(table), {})
    assert summary["unique_episodes"] is None
    assert summary["validation_scope"]["rules_run"] == ["R01"]
    assert "R02 to R08 did not run" in summary["validation_scope"]["skipped"][0]


def test_summary_says_which_numbers_were_skipped_for_zero_mad():
    table = make_table([0, 1, 2], actions=[[7.0, 0.0], [7.0, 1.0], [7.0, 2.0]])
    skipped = build_summary(table, run(table), {})["validation_scope"]["skipped"]
    assert len(skipped) == 1 and "action[0]" in skipped[0] and "MAD is zero" in skipped[0]


def test_unique_episodes_counts_only_valid_numbers():
    table = make_table([0, 1, 2, 3])
    table["episode_index"] = [0, 1, -1, None]
    assert build_summary(table, run(table), {})["unique_episodes"] == 2


# Saving


def test_save_reports_creates_the_folder_and_both_files(tmp_path):
    folder = tmp_path / "new" / "reports"
    save_reports(folder, [], {"rows_scanned": 3})
    assert sorted(path.name for path in folder.iterdir()) == ["quality_issues.csv", "summary.json"]
    assert json.loads((folder / "summary.json").read_text()) == {"rows_scanned": 3}


def lock(monkeypatch, name):
    """Make replacing one file fail, the way a locked file does."""
    real_replace = Path.replace

    def replace(self, target):
        if Path(target).name == name:
            raise PermissionError(f"{name} is locked")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)


@pytest.mark.parametrize("locked", ["quality_issues.csv", "summary.json"])
def test_one_locked_file_keeps_both_old_reports(tmp_path, monkeypatch, locked):
    (tmp_path / "quality_issues.csv").write_text("old csv")
    (tmp_path / "summary.json").write_text("old summary")
    lock(monkeypatch, locked)
    with pytest.raises(ReportError, match="locked"):
        save_reports(tmp_path, [], {})
    assert {path.name: path.read_text() for path in tmp_path.iterdir()} == {
        "quality_issues.csv": "old csv", "summary.json": "old summary",
    }


def test_failed_first_save_leaves_no_report_behind(tmp_path, monkeypatch):
    lock(monkeypatch, "summary.json")
    with pytest.raises(ReportError):
        save_reports(tmp_path, [], {})
    assert list(tmp_path.iterdir()) == []


def test_failed_save_keeps_the_old_csv_and_leaves_no_temporary_files(tmp_path):
    (tmp_path / "quality_issues.csv").write_text("old report")
    (tmp_path / "summary.json").mkdir()  # a folder with this name blocks the second file
    with pytest.raises(ReportError, match="Choose another --output-dir"):
        save_reports(tmp_path, [], {})
    assert (tmp_path / "quality_issues.csv").read_text() == "old report"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["quality_issues.csv", "summary.json"]
