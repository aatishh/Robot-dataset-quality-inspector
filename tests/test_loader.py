"""Tests for src/loader.py. All files are small, made up and written to a temporary folder."""

import json

import pandas as pd
import pytest

from src.loader import LoadError, load_metadata, load_table, read_fps, read_vector_length


def test_load_table_returns_the_saved_rows(tmp_path):
    path = tmp_path / "data.parquet"
    pd.DataFrame({"frame_index": [0, 1, 2]}).to_parquet(path)
    assert load_table(path)["frame_index"].tolist() == [0, 1, 2]


def test_load_table_does_not_change_the_file(tmp_path):
    path = tmp_path / "data.parquet"
    pd.DataFrame({"frame_index": [0, 1, 2]}).to_parquet(path)
    before = path.read_bytes()
    load_table(path)
    assert path.read_bytes() == before


def test_missing_table_file(tmp_path):
    with pytest.raises(LoadError, match="File not found.*nothing.parquet"):
        load_table(tmp_path / "nothing.parquet")


def test_empty_table_file(tmp_path):
    path = tmp_path / "data.parquet"
    path.touch()
    with pytest.raises(LoadError, match="empty file"):
        load_table(path)


def test_table_with_no_rows(tmp_path):
    path = tmp_path / "data.parquet"
    pd.DataFrame({"frame_index": []}).to_parquet(path)
    with pytest.raises(LoadError, match="has no rows"):
        load_table(path)


def test_table_file_that_is_not_parquet(tmp_path):
    path = tmp_path / "data.parquet"
    path.write_text("this is plain text, not parquet")
    with pytest.raises(LoadError, match="as parquet"):
        load_table(path)


def test_load_metadata_returns_the_saved_values(tmp_path):
    path = tmp_path / "info.json"
    path.write_text(json.dumps({"fps": 10}))
    assert load_metadata(path) == {"fps": 10}


def test_missing_metadata_file(tmp_path):
    with pytest.raises(LoadError, match="File not found.*info.json"):
        load_metadata(tmp_path / "info.json")


@pytest.mark.parametrize("text", ["", "{", "[1, 2]"])
def test_unusable_metadata_file(tmp_path, text):
    path = tmp_path / "info.json"
    path.write_text(text)
    with pytest.raises(LoadError, match="JSON"):
        load_metadata(path)


def test_read_fps():
    assert read_fps({"fps": 30}) == 30.0


@pytest.mark.parametrize("metadata", [{}, {"fps": 0}, {"fps": -10}, {"fps": "10"}, {"fps": True}])
def test_unusable_fps(metadata):
    with pytest.raises(LoadError, match="fps"):
        read_fps(metadata)


def test_read_vector_length():
    metadata = {"features": {"action": {"shape": [7]}}}
    assert read_vector_length(metadata, "action") == 7


@pytest.mark.parametrize(
    "features",
    [{}, {"action": {}}, {"action": {"shape": []}}, {"action": {"shape": [2, 3]}}, {"action": {"shape": [0]}}],
)
def test_unusable_vector_shape(features):
    with pytest.raises(LoadError, match="action"):
        read_vector_length({"features": features}, "action")
