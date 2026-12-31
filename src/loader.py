"""Load the dataset table and its metadata. Only reads files, never writes them."""

import json
import math
from pathlib import Path

import pandas as pd

FIX_HINT = (
    "Check the path. To get the PushT files again, run the download commands "
    "in README.md from the project folder."
)


class LoadError(Exception):
    """An input file cannot be used. The message tells the user how to fix it."""


def require_file(path: Path) -> None:
    if not path.is_file():
        raise LoadError(f"File not found: {path}\n{FIX_HINT}")


def load_metadata(path: Path) -> dict:
    require_file(path)
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LoadError(f"Could not read {path} as JSON: {error}\n{FIX_HINT}") from error
    if not isinstance(metadata, dict):
        raise LoadError(f"{path} must contain a JSON object with names and values.\n{FIX_HINT}")
    return metadata


def load_table(path: Path) -> pd.DataFrame:
    require_file(path)
    if path.stat().st_size == 0:
        raise LoadError(f"{path} is an empty file (0 bytes).\n{FIX_HINT}")
    try:
        table = pd.read_parquet(path)
    except (OSError, ValueError) as error:
        raise LoadError(f"Could not read {path} as parquet: {error}\n{FIX_HINT}") from error
    if len(table) == 0:
        raise LoadError(f"{path} has no rows, so there is nothing to check.\n{FIX_HINT}")
    return table


def read_fps(metadata: dict) -> float:
    fps = metadata.get("fps")
    is_number = isinstance(fps, (int, float)) and not isinstance(fps, bool)
    if not is_number or not math.isfinite(fps) or fps <= 0:
        raise LoadError(
            f'The metadata needs "fps" as a number above zero, but it has: {fps}. '
            'Correct it in the metadata file, for example "fps": 10.'
        )
    return float(fps)


def read_vector_length(metadata: dict, column: str) -> int:
    try:
        shape = metadata["features"][column]["shape"]
    except (KeyError, TypeError):
        shape = None
    is_flat_list = isinstance(shape, list) and len(shape) == 1
    if not is_flat_list or type(shape[0]) is not int or shape[0] <= 0:
        raise LoadError(
            f'The metadata needs a shape with one whole number for "{column}", but it has: {shape}. '
            f'Correct features > {column} > shape in the metadata file, for example [2].'
        )
    return shape[0]
