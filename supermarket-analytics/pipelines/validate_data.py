from __future__ import annotations

import sys
import json
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config, get_paths, read_parquet
from src.validators import validate_processed


def main():
    cfg = load_config("config.yaml")
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)
    report = validate_processed(df, cfg)
    out = Path(paths.reports_dir) / "validation_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"Validation saved to: {out}")


if __name__ == "__main__":
    main()


