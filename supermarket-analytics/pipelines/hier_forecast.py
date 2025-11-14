from __future__ import annotations

import sys
import warnings
from pathlib import Path
import pandas as pd

# Suppress SARIMAX warnings about insufficient observations
warnings.filterwarnings("ignore", message=r".*Too few observations.*", category=UserWarning, module=r"statsmodels.*")

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config, get_paths, read_parquet
from src.hier_forecast import bottom_up_forecast


def main():
    cfg = load_config("config.yaml")
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)

    date_col = cfg["data"]["date_column"]
    total_col = cfg["data"]["total_column"]
    product_col = cfg["data"]["product_column"]

    res = bottom_up_forecast(df, date_col, product_col, total_col, cfg["analysis"]["forecast_horizon_days"], "MS")
    out_dir = Path(paths.reports_dir) / "hier_forecast"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, fcst in res.items():
        fcst.to_csv((out_dir / f"{key}_forecast.csv").as_posix(), index=False)
    print(f"Hierarchical forecasts saved to: {out_dir}")


if __name__ == "__main__":
    main()


