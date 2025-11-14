from __future__ import annotations

import sys
import warnings
import pandas as pd
from pathlib import Path

# Suppress SARIMAX warnings about insufficient observations
warnings.filterwarnings("ignore", message=r".*Too few observations.*", category=UserWarning, module=r"statsmodels.*")

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config, get_paths, read_parquet
from src.features import month_product_sales
from src.models import forecast_prophet_or_sarimax, evaluate_forecast


def rolling_backtest(series: pd.DataFrame, date_col: str, value_col: str, horizon: int, freq: str, min_train: int = 12):
    metrics = []
    # monthly series expected
    for end_idx in range(min_train, len(series) - horizon + 1):
        train = series.iloc[:end_idx][[date_col, value_col]]
        hist, fcst = forecast_prophet_or_sarimax(train, date_col, value_col, horizon=horizon, freq=freq)
        actual = series.iloc[end_idx:end_idx + horizon].set_index(date_col)[value_col]
        preds = fcst.set_index(date_col)["yhat"]
        m = evaluate_forecast(actual, preds)
        m.update({"cutoff": series.iloc[end_idx - 1][date_col]})
        metrics.append(m)
    return pd.DataFrame(metrics)


def main():
    cfg = load_config("config.yaml")
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)

    date_col = cfg["data"]["date_column"]
    total_col = cfg["data"]["total_column"]
    product_col = cfg["data"]["product_column"]

    monthly = month_product_sales(df, date_col, product_col, total_col)
    horizon = 3  # months
    freq = "MS"

    out_dir = Path(paths.reports_dir) / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for pl in monthly[product_col].unique():
        sub = monthly[monthly[product_col] == pl].rename(columns={"month": date_col, "sales": total_col})[[date_col, total_col]].sort_values(date_col)
        if len(sub) < 18:
            continue
        try:
            m = rolling_backtest(sub, date_col, total_col, horizon=horizon, freq=freq, min_train=12)
            if not m.empty and "RMSE" in m.columns:
                m.to_csv((out_dir / f"{pl}_metrics.csv").as_posix(), index=False)
                summary_rows.append({"product_line": pl, "MAE": m["MAE"].mean(), "RMSE": m["RMSE"].mean(), "MAPE": m["MAPE"].mean()})
        except Exception as e:
            print(f"Backtest failed for {pl}: {e}")

    if summary_rows:
        pd.DataFrame(summary_rows).sort_values("RMSE").to_csv((out_dir / "summary.csv").as_posix(), index=False)
    else:
        print("No product lines had sufficient data for backtesting.")
    print(f"Backtests saved to: {out_dir}")


if __name__ == "__main__":
    main()


