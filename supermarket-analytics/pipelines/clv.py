from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config, get_paths, read_parquet
from src.clv import fit_clv


def main():
    cfg = load_config("config.yaml")
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)
    res = fit_clv(df, cfg)
    out = Path(paths.reports_dir) / "clv_summary.parquet"
    if res.get("ok"):
        res["summary"].to_parquet(out.as_posix(), index=False)  # type: ignore
        print(f"CLV summary saved to: {out}")
    else:
        print(f"CLV unavailable: {res.get('reason')}")


if __name__ == "__main__":
    main()


