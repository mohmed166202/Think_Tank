"""Feature engineering utilities (RFM and aggregates)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def compute_daily_sales(df: pd.DataFrame, date_col: str, value_col: str) -> pd.DataFrame:
    """Aggregate daily sales for overall trend analysis."""
    daily = (
        df.groupby(pd.Grouper(key=date_col, freq="D"))[value_col]
        .sum()
        .reset_index()
        .rename(columns={value_col: "sales"})
    )
    return daily


def _score_quintiles(series: pd.Series, reverse: bool = False) -> pd.Series:
    """Return integer scores 1..5 using percentile ranks. Handles low-variance/duplicate edges.

    If reverse=True, lower values receive higher scores (e.g., Recency).
    """
    if series.empty:
        return pd.Series([], dtype=int)
    ranks = series.rank(pct=True, method="average")
    if reverse:
        ranks = 1 - ranks
    # map percentiles to quintiles 1..5
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001]
    labels = [1, 2, 3, 4, 5]
    return pd.cut(ranks, bins=bins, labels=labels, include_lowest=True).astype(int)


def compute_rfm(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Compute RFM metrics at the customer level.

    Uses Invoice ID as transaction, and if customer identifier isn't present,
    falls back to invoice-level grouping (proxy for frequency/monetary).
    """
    data = cfg["data"]
    date_col = data["date_column"]
    total_col = data["total_column"]

    # Prefer a customer identifier if available; else use Gender + Customer type + City as proxy
    potential_ids = [
        data.get("customer_id_column"),
        "CustomerID",
        "Customer ID",
    ]
    customer_col = next((c for c in potential_ids if c and c in df.columns), None)
    if customer_col is None:
        proxy_cols = [c for c in [data.get("gender_column"), data.get("customer_type_column"), data.get("city_column")] if c in df.columns]
        if not proxy_cols:
            fallback_id = data.get("id_column")
            if fallback_id in df.columns:
                proxy_cols = [fallback_id]
            else:
                # create a temporary id from index if nothing exists
                df["_row_id_tmp_"] = df.index.astype(str)
                proxy_cols = ["_row_id_tmp_"]
        # Robust row-wise join across columns, guarantee 1D Series
        proxy_series = df[proxy_cols].astype(str).apply(
            lambda r: "-".join([str(x) for x in r.values.tolist()]), axis=1
        ).astype(str)
        df.loc[:, "customer_proxy_id"] = proxy_series.to_numpy()
        customer_col = "customer_proxy_id"

    reference_date = df[date_col].max() + pd.Timedelta(days=1)

    inv_col = data.get("id_column", "Invoice ID")
    rfm = df.groupby(customer_col).agg(
        last_purchase=(date_col, "max"),
        frequency=(inv_col, "nunique" if inv_col in df.columns else "size"),
        monetary=(total_col, "sum" if total_col in df.columns else "size"),
    )
    rfm["recency"] = (reference_date - rfm["last_purchase"]).dt.days
    # Safety: fill NaNs and enforce non-negative
    rfm["recency"] = rfm["recency"].fillna(rfm["recency"].max()).clip(lower=0)
    rfm["frequency"] = rfm["frequency"].fillna(0).clip(lower=0)
    rfm["monetary"] = rfm["monetary"].fillna(0).clip(lower=0)
    rfm = rfm.reset_index()

    # Robust quintile scoring via percentile ranks to avoid duplicate edges errors
    rfm["R"] = _score_quintiles(rfm["recency"], reverse=True)
    rfm["F"] = _score_quintiles(rfm["frequency"], reverse=False)
    rfm["M"] = _score_quintiles(rfm["monetary"], reverse=False)
    rfm["RFM_Score"] = rfm[["R", "F", "M"]].sum(axis=1)

    return rfm


def month_product_sales(df: pd.DataFrame, date_col: str, product_col: str, total_col: str) -> pd.DataFrame:
    """Monthly sales by product line for forecasting and ranking."""
    tmp = df.copy()
    tmp["month"] = pd.to_datetime(tmp[date_col]).dt.to_period("M").dt.to_timestamp()
    agg = tmp.groupby(["month", product_col])[total_col].sum().reset_index(name="sales")
    return agg


