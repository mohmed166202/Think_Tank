from __future__ import annotations

import sys
import pandas as pd
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config, get_paths, read_parquet
from src.features import compute_rfm
from src.models import kmeans_rfm_clusters


def main():
    cfg = load_config("config.yaml")
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)

    rfm = compute_rfm(df, cfg)
    rfm_clust, pca = kmeans_rfm_clusters(rfm, n_clusters=cfg["analysis"]["rfm"]["n_clusters"])
    out = Path(paths.reports_dir) / "rfm_clusters.csv"
    rfm_clust.to_csv(out.as_posix(), index=False)
    print(f"RFM clusters saved to: {out}")


if __name__ == "__main__":
    main()


