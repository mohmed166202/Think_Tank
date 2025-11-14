from __future__ import annotations

import sys
import pandas as pd
import plotly.express as px
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config, get_paths, read_parquet
from src.features import compute_daily_sales


def main():
    cfg = load_config("config.yaml")
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)

    date_col = cfg["data"]["date_column"]
    total_col = cfg["data"]["total_column"]
    product_col = cfg["data"]["product_column"]
    city_col = cfg["data"]["city_column"]

    figures_dir = Path(paths.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Daily trend
    daily = compute_daily_sales(df, date_col, total_col)
    fig = px.line(daily, x=date_col, y="sales", title="Daily Sales (EGP)")
    fig.write_image((figures_dir / "daily_sales.png").as_posix())

    # Top product lines
    pl = df.groupby(product_col)[total_col].sum().reset_index().sort_values(total_col, ascending=False).head(10)
    px.bar(pl, x=product_col, y=total_col, title="Top Product Lines by Revenue (EGP)").write_image((figures_dir / "top_product_lines.png").as_posix())

    # City performance
    city_perf = df.groupby(city_col)[total_col].sum().reset_index().sort_values(total_col, ascending=False)
    px.bar(city_perf, x=city_col, y=total_col, title="City Performance (EGP)").write_image((figures_dir / "city_performance.png").as_posix())

    print(f"Figures saved to: {figures_dir}")


if __name__ == "__main__":
    main()


