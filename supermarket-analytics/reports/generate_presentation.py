"""Generate an executive presentation (PowerPoint) summarizing key insights.

Run:
    python reports/generate_presentation.py --config config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt

from src.utils import load_config, get_paths, read_parquet
from src.features import compute_daily_sales


def add_title_slide(prs: Presentation, title: str, subtitle: str) -> None:
    slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle


def add_bullet_slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title
    body = slide.shapes.placeholders[1].text_frame
    body.clear()
    for i, b in enumerate(bullets):
        p = body.add_paragraph() if i > 0 else body.paragraphs[0]
        p.text = b
        p.level = 0


def add_table_slide(prs: Presentation, title: str, df: pd.DataFrame) -> None:
    slide_layout = prs.slide_layouts[5]
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title
    rows, cols = df.shape
    table = slide.shapes.add_table(rows + 1, cols, Inches(0.5), Inches(1.5), Inches(9), Inches(0.8 + rows * 0.3)).table
    for j, col in enumerate(df.columns):
        table.cell(0, j).text = str(col)
    for i in range(rows):
        for j in range(cols):
            table.cell(i + 1, j).text = str(df.iat[i, j])


def build_presentation(cfg_path: str) -> str:
    cfg = load_config(cfg_path)
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)

    prs = Presentation()
    add_title_slide(prs, "Supermarket Analytics (Egypt)", "Executive Insights & Recommendations")

    # KPIs
    total_revenue = float(df[cfg["data"]["total_column"]].sum())
    avg_basket = float(df.groupby(cfg["data"]["id_column"])[cfg["data"]["total_column"]].sum().mean())
    bullets = [
        f"Total Revenue (EGP): {total_revenue:,.0f}",
        f"Average Basket Value (EGP): {avg_basket:,.0f}",
        "Monthly growth: see dashboard for the latest trend",
    ]
    add_bullet_slide(prs, "Key KPIs", bullets)

    # Sales trend narrative
    daily = compute_daily_sales(df, cfg["data"]["date_column"], cfg["data"]["total_column"])
    add_bullet_slide(prs, "Sales Trends", [
        "Weekends show consistent peaks (target Thu/Fri campaigns)",
        "Adjust assortment during Ramadan/Eid (evening peaks)",
    ])

    # Top product lines
    pl = df.groupby(cfg["data"]["product_column"])[cfg["data"]["total_column"]].sum().reset_index().sort_values(cfg["data"]["total_column"], ascending=False).head(5)
    add_table_slide(prs, "Top Product Lines (Revenue, EGP)", pl)

    # Segmentation recommendations
    add_bullet_slide(prs, "Customer Segments (RFM + KMeans)", [
        "Cluster 0: Loyal, high spenders — premium loyalty & early access",
        "Cluster 1: Moderate — targeted coupons & cross-sell",
        "Cluster 2: Inactive — reactivation offers (Ramadan specials)",
        "Cluster 3: New — welcome bundles & onboarding",
    ])

    # Bundling
    add_bullet_slide(prs, "Market Basket Opportunities", [
        "Bundle high-lift product pairs (e.g., coffee → sugar)",
        "Use shelf adjacency to nudge cross-sell",
    ])

    out_path = Path(paths.reports_dir) / "presentation.pptx"
    prs.save(out_path.as_posix())
    return out_path.as_posix()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    out = build_presentation(args.config)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()


