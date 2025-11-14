"""ETL pipeline for supermarket analytics.

Steps:
1) Load raw CSV and parse dates
2) Clean datatypes and handle missing values
3) Derive features (month, day, weekday, total_spent, avg_price)
4) Save processed dataset to data/processed

Run:
    python -m src.etl --config config.yaml
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

import numpy as np
import pandas as pd

from .utils import load_config, get_paths, ensure_directories, read_raw_data, write_parquet
from .schema import apply_required_mappings


def clean_dataframe(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Clean and standardize raw data frame.

    - Coerce numeric columns
    - Handle missing values
    - Standardize text columns (strip)
    """
    data_cfg = cfg["data"]

    numeric_cols = [
        data_cfg["unit_price_column"],
        data_cfg["quantity_column"],
        data_cfg["total_column"],
        data_cfg.get("rating_column", "Rating"),
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Basic missing value handling
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Strip strings
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Drop rows with missing date only if not all are missing
    date_col = data_cfg["date_column"]
    if date_col in df.columns:
        if df[date_col].notna().any():
            df = df.dropna(subset=[date_col])

    return df


def derive_features(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Create derived temporal and pricing features."""
    data_cfg = cfg["data"]
    date_col = data_cfg["date_column"]

    df["month"] = df[date_col].dt.to_period("M").dt.to_timestamp()
    df["day"] = df[date_col].dt.date
    df["weekday"] = df[date_col].dt.day_name()
    df["week"] = df[date_col].dt.to_period("W").dt.start_time

    qty_col = data_cfg["quantity_column"]
    unit_col = data_cfg["unit_price_column"]
    total_col = data_cfg["total_column"]

    # Ensure Total exists; compute if missing
    if total_col not in df.columns and unit_col in df.columns and qty_col in df.columns:
        df[total_col] = df[unit_col] * df[qty_col]

    if total_col in df.columns and qty_col in df.columns:
        df["avg_price"] = np.where(df[qty_col] > 0, df[total_col] / df[qty_col], np.nan)
    else:
        df["avg_price"] = np.nan

    # total_spent per invoice (alias of Total if exists)
    df["total_spent"] = df.get(total_col, np.nan)
    return df


def run_etl(cfg: Dict[str, Any]) -> str:
    paths = get_paths(cfg)
    ensure_directories(paths)

    data_cfg = cfg["data"]
    df = read_raw_data(paths.data_raw, data_cfg["date_column"], data_cfg["date_format"])
    # Map synonyms from the real dataset to canonical names expected by config
    df = apply_required_mappings(df, {
        "Date": data_cfg["date_column"],
        "Invoice ID": data_cfg.get("id_column", "Invoice ID"),
        "City": data_cfg["city_column"],
        "Branch": data_cfg["branch_column"],
        "Product line": data_cfg["product_column"],
        "Unit price": data_cfg["unit_price_column"],
        "Quantity": data_cfg["quantity_column"],
        "Total": data_cfg["total_column"],
        "Payment": data_cfg["payment_column"],
        "Rating": data_cfg["rating_column"],
    })
    df = clean_dataframe(df, cfg)
    df = derive_features(df, cfg)

    write_parquet(df, paths.processed_file)
    return paths.processed_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ETL for supermarket analytics")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    processed_path = run_etl(cfg)
    print(f"Processed data saved to: {processed_path}")


if __name__ == "__main__":
    main()


