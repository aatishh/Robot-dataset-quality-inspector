"""Tests for src/validators.py. All data is small and made up. The frame rate is 10."""

import math

import pandas as pd
import pytest

from src.validators import MAX_INDEX, REQUIRED_COLUMNS, validate


def make_episode(frames, times, episode=0):
    """Build rows with two gently rising numbers in both state and action."""
    count = len(frames)
    return pd.DataFrame(
        {
            "episode_index": [episode] * count,
            "frame_index": frames,
            "timestamp": times,
            "observation.state": [[1.0 * i, 2.0 * i] for i in range(count)],
            "action": [[3.0 * i, 4.0 * i] for i in range(count)],
        }
    )


def clean_episode(episode=0):
    return make_episode([0, 1, 2], [0.0, 0.1, 0.2], episode)


def with_value(table, column, row, value):
    """Return a copy of the table with one cell replaced."""
    values = table[column].tolist()
    values[row] = value
    return table.assign(**{column: pd.Series(values, dtype=object)})


def run(table, **settings):
    return validate(table, fps=10, state_length=2, action_length=2, **settings)


def rule_ids(result):
    return [finding.rule_id for finding in result.findings]


# Clean data


def test_clean_episode_has_no_findings():
    result = run(clean_episode())
    assert result.findings == []
    assert result.skipped == []
    assert result.checked_rules == ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08"]


def test_second_episode_restarting_at_zero_has_no_findings():
    table = pd.concat([clean_episode(0), clean_episode(1)])
    assert run(table).findings == []


def test_the_last_row_of_one_episode_is_not_compared_with_the_next_episode():
    # Across the two episodes both the frame number and the time jump.
    table = pd.concat([clean_episode(0), make_episode([5, 6, 7], [50.0, 50.1, 50.2], episode=1)])
    assert run(table).findings == []


def test_partial_episode_not_starting_at_frame_zero_has_no_findings():
    assert run(make_episode([5, 6, 7], [0.5, 0.6, 0.7])).findings == []


def test_episode_with_one_row_has_no_findings():
    assert run(make_episode([4], [0.4])).findings == []


def test_rows_in_a_different_order_have_no_findings():
    assert run(make_episode([0, 2, 1], [0.0, 0.2, 0.1])).findings == []


def test_source_table_is_not_changed():
    table = with_value(make_episode([0, 0, 3], [0.0, 0.1, 0.9]), "action", 1, None)
    before = table.copy(deep=True)
    run(table)
    pd.testing.assert_frame_equal(table, before)


# R01


@pytest.mark.parametrize("column", REQUIRED_COLUMNS)
def test_missing_required_column_stops_the_run(column):
    result = run(clean_episode().drop(columns=column))
    assert [(f.rule_id, f.severity, f.field) for f in result.findings] == [("R01", "error", column)]
    assert result.checked_rules == ["R01"]
    assert "did not run" in result.skipped[0]


def test_each_missing_column_gets_its_own_finding():
    result = run(clean_episode().drop(columns=["action", "timestamp"]))
    assert [f.field for f in result.findings] == ["timestamp", "action"]


# R02


@pytest.mark.parametrize("column", ["episode_index", "frame_index"])
@pytest.mark.parametrize(
    "value, problem",
    [
        (None, "is empty"),
        (math.nan, "is empty"),
        (-1, "is negative"),
        (1.5, "is not a whole number"),
        (math.inf, "is not a whole number"),
        ("2", "is not a number"),
        (1e20, "is too large"),
        (MAX_INDEX + 1, "is too large"),
    ],
)
def test_invalid_index_number(column, value, problem):
    result = run(with_value(clean_episode(), column, 2, value))
    assert rule_ids(result) == ["R02"]
    finding = result.findings[0]
    assert (finding.severity, finding.field) == ("error", column)
    assert "Row 2" in finding.message and problem in finding.message


def test_whole_numbers_stored_as_decimals_are_valid():
    assert run(make_episode([0.0, 1.0, 2.0], [0.0, 0.1, 0.2])).findings == []


def test_largest_allowed_episode_number_is_valid():
    assert run(clean_episode(episode=MAX_INDEX)).findings == []


def test_row_with_invalid_frame_is_left_out_of_r03_r04_and_r05():
    table = make_episode([0, 1, None, None], [0.0, 0.1, math.nan, 9.0])
    assert rule_ids(run(table)) == ["R02", "R02"]


# R03


def test_repeated_frame_flags_only_the_extra_copies():
    result = run(make_episode([0, 1, 1, 1, 2], [0.0, 0.1, 0.1, 0.1, 0.2]))
    assert rule_ids(result) == ["R03", "R03"]
    assert [f.frame_index for f in result.findings] == [1, 1]
    assert "Row 2" in result.findings[0].message and "Row 3" in result.findings[1].message
    assert all("3 rows share frame 1" in f.message for f in result.findings)


def test_same_frame_number_in_two_episodes_is_not_a_repeat():
    assert "R03" not in rule_ids(run(pd.concat([clean_episode(0), clean_episode(1)])))


def test_timing_uses_the_first_copy_of_a_repeated_frame():
    good_copy_first = make_episode([0, 1, 1, 2], [0.0, 0.1, 5.0, 0.2])
    bad_copy_first = make_episode([0, 1, 1, 2], [0.0, 5.0, 0.1, 0.2])
    assert rule_ids(run(good_copy_first)) == ["R03"]
    assert rule_ids(run(bad_copy_first)) == ["R03", "R05", "R05"]


# R04 and R05


def test_gap_with_correct_time_gives_only_r04():
    result = run(make_episode([0, 2], [0.0, 0.2]))
    assert rule_ids(result) == ["R04"]
    finding = result.findings[0]
    assert (finding.episode_index, finding.frame_index, finding.severity) == (0, 2, "error")
    assert "Frame 0" in finding.message and "frame 2" in finding.message


def test_gap_with_wrong_time_gives_r04_and_r05():
    assert rule_ids(run(make_episode([0, 2], [0.0, 0.1]))) == ["R04", "R05"]


def test_one_wrong_timestamp_in_the_middle_gives_two_r05_findings():
    result = run(make_episode([0, 1, 2, 3], [0.0, 0.15, 0.2, 0.3]))
    assert rule_ids(result) == ["R05", "R05"]
    assert [f.frame_index for f in result.findings] == [1, 2]
    assert "Frame 0 to frame 1" in result.findings[0].message
    assert "Frame 1 to frame 2" in result.findings[1].message


def test_time_tolerance_is_adjustable():
    table = make_episode([0, 1], [0.0, 0.15])
    assert rule_ids(run(table)) == ["R05"]
    assert rule_ids(run(table, time_tolerance=0.06)) == []


def test_difference_equal_to_the_tolerance_is_accepted():
    assert run(make_episode([10, 11], [1.0, 1.12])).findings == []
    assert rule_ids(run(make_episode([10, 11], [1.0, 1.121]))) == ["R05"]


def test_frame_rate_changes_the_expected_time():
    table = make_episode([0, 1, 2], [0.0, 0.5, 1.0])
    assert validate(table, fps=2, state_length=2, action_length=2).findings == []
    assert rule_ids(run(table)) == ["R05", "R05"]


@pytest.mark.parametrize("value", [None, math.nan, math.inf, "0.1"])
def test_invalid_timestamp_is_reported_once(value):
    result = run(with_value(clean_episode(), "timestamp", 1, value))
    assert rule_ids(result) == ["R05"]
    assert result.findings[0].frame_index == 1


# R06 and R07


@pytest.mark.parametrize("column, rule_id", [("observation.state", "R06"), ("action", "R07")])
@pytest.mark.parametrize(
    "value, problem",
    [
        ([1.0], "length 1, expected 2"),
        ([1.0, 2.0, 3.0], "length 3, expected 2"),
        ([], "length 0, expected 2"),
        ([1.0, math.nan], "position [1]"),
        ([math.inf, 2.0], "position [0]"),
        ([1.0, "2"], "position [1]"),
        (None, "is empty"),
    ],
)
def test_invalid_vector(column, rule_id, value, problem):
    result = run(with_value(clean_episode(), column, 1, value))
    assert rule_ids(result) == [rule_id]
    finding = result.findings[0]
    assert (finding.episode_index, finding.frame_index) == (0, 1)
    assert (finding.severity, finding.field) == ("error", column)
    assert problem in finding.message


# R08


def eleven_frames():
    return make_episode(list(range(11)), [i / 10 for i in range(11)])


@pytest.mark.parametrize("column", ["observation.state", "action"])
def test_large_outlier_gives_only_a_warning(column):
    result = run(with_value(eleven_frames(), column, 10, [1000.0, 5.0]))
    assert [(f.rule_id, f.severity, f.field) for f in result.findings] == [("R08", "warning", f"{column}[0]")]
    assert result.findings[0].frame_index == 10


def test_mad_cutoff_is_adjustable():
    # Numbers 0 to 9 and 20: median 5, MAD 3, so 20 scores 0.6745 * 15 / 3 = 3.37.
    table = with_value(eleven_frames(), "observation.state", 10, [20.0, 5.0])
    assert rule_ids(run(table)) == []
    assert rule_ids(run(table, mad_cutoff=3.3)) == ["R08"]


def test_outliers_are_compared_with_the_whole_dataset():
    # Episode 1 is steady at 1000, so it is only unusual next to episode 0.
    other = make_episode([0, 1], [0.0, 0.1], episode=1)
    other["action"] = [[1000.0, 5.0], [1000.0, 5.0]]
    result = run(pd.concat([eleven_frames(), other]))
    assert [(f.episode_index, f.field) for f in result.findings] == [(1, "action[0]"), (1, "action[0]")]


def test_zero_mad_is_skipped_and_reported():
    table = eleven_frames()
    table["action"] = [[7.0, float(i)] for i in range(10)] + [[1000.0, 10.0]]
    result = run(table)
    assert result.findings == []
    assert len(result.skipped) == 1
    assert "action[0]" in result.skipped[0] and "MAD is zero" in result.skipped[0]


def test_outlier_check_ignores_a_vector_with_the_wrong_length():
    result = run(with_value(eleven_frames(), "action", 10, [1000.0]))
    assert rule_ids(result) == ["R07"]


def test_outlier_check_ignores_only_the_invalid_number():
    result = run(with_value(eleven_frames(), "action", 10, [math.nan, 1000.0]))
    assert [(f.rule_id, f.field) for f in result.findings] == [("R07", "action"), ("R08", "action[1]")]


def test_column_without_valid_numbers_is_skipped_and_reported():
    table = clean_episode()
    table["action"] = [None, None, None]
    result = run(table)
    assert rule_ids(result) == ["R07", "R07", "R07"]
    assert len(result.skipped) == 2 and "no valid numbers" in result.skipped[0]
