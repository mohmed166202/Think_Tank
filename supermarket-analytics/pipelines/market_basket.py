from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config, get_paths, read_parquet
from src.models import prepare_basket, association_rules_top


def main():
    cfg = load_config("config.yaml")
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)

    invoice_col = cfg["data"]["id_column"]
    product_col = cfg["data"]["product_column"]
    quantity_col = cfg["data"]["quantity_column"]

    basket = prepare_basket(df, invoice_col, product_col, quantity_col)
    rules = association_rules_top(
        basket, min_support=cfg["analysis"]["min_support"], min_confidence=cfg["analysis"]["min_confidence"]
    )
    out = Path(paths.reports_dir) / "association_rules.csv"
    rules.to_csv(out.as_posix(), index=False)
    print(f"Association rules saved to: {out}")


if __name__ == "__main__":
    main()


