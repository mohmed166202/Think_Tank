from __future__ import annotations

from typing import Dict
import pandas as pd

from .features import month_product_sales
from .models import forecast_prophet_or_sarimax


def bottom_up_forecast(df: pd.DataFrame, date_col: str, product_col: str, total_col: str, horizon_days: int, freq: str) -> Dict[str, pd.DataFrame]:
    monthly = month_product_sales(df, date_col, product_col, total_col)
    results: Dict[str, pd.DataFrame] = {}
    agg_all = []
    for pl in monthly[product_col].unique():
        sub = monthly[monthly[product_col] == pl].rename(columns={"month": date_col, "sales": "value"})[[date_col, "value"]]
        if len(sub) < 6:
            continue
        hist, fcst = forecast_prophet_or_sarimax(sub, date_col, "value", horizon=horizon_days, freq=freq)
        fcst[product_col] = pl
        results[pl] = fcst
        agg_all.append(fcst[[date_col, "yhat"]].assign(key="__all__"))
    if agg_all:
        total = pd.concat(agg_all).groupby(date_col)["yhat"].sum().reset_index().assign(level="total")
        results["__total__"] = total
    return results


