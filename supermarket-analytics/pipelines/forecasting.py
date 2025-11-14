from __future__ import annotations

import sys
import pandas as pd
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config, get_paths, read_parquet
from src.features import month_product_sales
from src.models import forecast_prophet_or_sarimax, evaluate_forecast


def main():
    cfg = load_config("config.yaml")
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)

    date_col = cfg["data"]["date_column"]
    total_col = cfg["data"]["total_column"]
    product_col = cfg["data"]["product_column"]

    monthly = month_product_sales(df, date_col, product_col, total_col)
    horizon = cfg["analysis"]["forecast_horizon_days"]
    freq = cfg["analysis"]["forecast_frequency"]

    results_dir = Path(paths.reports_dir) / "forecasting"
    results_dir.mkdir(parents=True, exist_ok=True)

    for pl in monthly[product_col].unique():
        sub = monthly[monthly[product_col] == pl].rename(columns={"month": date_col, "sales": "value"})[[date_col, "value"]]
        if len(sub) < 6:
            continue
        hist, fcst = forecast_prophet_or_sarimax(
            sub, date_col, "value", horizon=horizon, freq=freq,
            sarimax_order=tuple(cfg["analysis"]["sarimax_order"]),
            seasonal_order=tuple(cfg["analysis"]["seasonal_order"]) )
        merged = hist.dropna(subset=["value"]).merge(sub, on=date_col, how="left", suffixes=("_pred", "_actual"))
        metrics = evaluate_forecast(merged["value_actual"], hist["yhat"]) if "yhat" in hist else {"MAE": None, "RMSE": None, "MAPE": None}
        fcst.to_csv((results_dir / f"{pl}_forecast.csv").as_posix(), index=False)
    print(f"Forecasts saved to: {results_dir}")


if __name__ == "__main__":
    main()


