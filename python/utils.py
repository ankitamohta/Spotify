"""Shared utilities for the Spotify analysis project."""

from __future__ import annotations

import json
import re
from ast import literal_eval
from pathlib import Path
from typing import Any

import pandas as pd


def project_root() -> Path:
    """Return the project root directory."""

    return Path(__file__).resolve().parents[1]


def raw_data_dir() -> Path:
    """Return the directory containing the raw source data."""

    return project_root() / "data" / "raw"


def processed_data_dir() -> Path:
    """Return the directory containing processed outputs."""

    path = project_root() / "data" / "processed"
    path.mkdir(parents=True, exist_ok=True)
    return path


def python_output_dir() -> Path:
    """Return the directory used for chart outputs."""

    path = project_root() / "python" / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def tableau_data_dir() -> Path:
    """Return the Tableau data source directory."""

    path = project_root() / "tableau" / "data_source"
    path.mkdir(parents=True, exist_ok=True)
    return path


def powerbi_data_dir() -> Path:
    """Return the Power BI data source directory."""

    path = project_root() / "powerbi" / "data_source"
    path.mkdir(parents=True, exist_ok=True)
    return path


def standardize_column_name(name: str) -> str:
    """Convert a column name to lowercase snake_case."""

    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip().lower())
    return normalized.strip("_")


def standardize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with standardized column names."""

    result = frame.copy()
    result.columns = [standardize_column_name(column) for column in result.columns]
    return result


def read_csv_safe(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV file with a consistent error message for missing or invalid files."""

    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    try:
        return pd.read_csv(path, **kwargs)
    except Exception as exc:  # pragma: no cover - defensive file loading guard
        raise ValueError(f"Unable to read CSV file {path}: {exc}") from exc


def read_json_safe(path: Path) -> Any:
    """Read a JSON file with a consistent error message for missing or invalid files."""

    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:  # pragma: no cover - defensive file loading guard
        raise ValueError(f"Unable to read JSON file {path}: {exc}") from exc


def parse_list_value(value: Any) -> list[Any]:
    """Parse a stringified list into a Python list."""

    if value is None or pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    if not isinstance(value, str):
        return [value]

    stripped = value.strip()
    if stripped in {"", "[]", "{}", "None", "nan", "NaN"}:
        return []

    try:
        parsed = literal_eval(stripped)
    except (ValueError, SyntaxError):
        return [stripped]

    if parsed is None:
        return []

    if isinstance(parsed, list):
        return parsed

    if isinstance(parsed, tuple):
        return list(parsed)

    return [parsed]


def clean_text_series(series: pd.Series) -> pd.Series:
    """Trim whitespace and normalize blank strings to missing values."""

    cleaned = series.astype("string").str.strip()
    return cleaned.replace({"": pd.NA})


def to_numeric_series(series: pd.Series) -> pd.Series:
    """Convert a series to numeric values while preserving invalid entries as missing."""

    return pd.to_numeric(series, errors="coerce")


def to_datetime_series(series: pd.Series) -> pd.Series:
    """Convert a series to datetimes while preserving invalid entries as missing."""

    return pd.to_datetime(series, errors="coerce")


def first_non_empty(values: list[Any], default: str = "unknown") -> str:
    """Return the first non-empty string from a list-like collection."""

    for value in values:
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            return text
    return default
