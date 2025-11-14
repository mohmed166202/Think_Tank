"""Utility functions for configuration management, I/O, and directories.

This module centralizes file-system paths, config loading, and common helpers.
"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

import yaml
import pandas as pd


@dataclass
class ProjectPaths:
    data_raw: str
    data_dir: str
    data_processed_dir: str
    processed_file: str
    figures_dir: str
    reports_dir: str


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration.

    Args:
        config_path: Path to YAML config.

    Returns:
        Parsed config as dictionary.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_paths(cfg: Dict[str, Any]) -> ProjectPaths:
    """Extract and return typed project paths from config."""
    p = cfg["paths"]
    return ProjectPaths(
        data_raw=p["data_raw"],
        data_dir=p["data_dir"],
        data_processed_dir=p["data_processed_dir"],
        processed_file=p["processed_file"],
        figures_dir=p["figures_dir"],
        reports_dir=p["reports_dir"],
    )


def ensure_directories(paths: ProjectPaths) -> None:
    """Ensure required directories exist."""
    for d in [paths.data_dir, paths.data_processed_dir, paths.figures_dir, paths.reports_dir]:
        os.makedirs(d, exist_ok=True)


def read_raw_data(raw_csv_path: str, date_column: str, date_format: str) -> pd.DataFrame:
    """Read raw CSV with proper date parsing.

    Args:
        raw_csv_path: Path to `SupermarketSales.csv`.
        date_column: Name of the date column in the CSV.
        date_format: Date string format (e.g., "%d-%m-%Y").

    Returns:
        DataFrame with parsed dates.
    """
    df = pd.read_csv(raw_csv_path, engine="python")
    if date_column in df.columns:
        # First try strict format; then fallback to day-first inference
        parsed = pd.to_datetime(df[date_column], format=date_format, errors="coerce")
        if parsed.isna().all():
            parsed = pd.to_datetime(df[date_column], dayfirst=True, errors="coerce")
        df[date_column] = parsed
    return df


def write_parquet(df: pd.DataFrame, path: str) -> None:
    """Write DataFrame to parquet."""
    df.to_parquet(path, index=False)


def read_parquet(path: str) -> pd.DataFrame:
    """Read parquet to DataFrame."""
    return pd.read_parquet(path)


def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


