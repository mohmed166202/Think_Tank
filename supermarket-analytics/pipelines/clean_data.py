from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config
from src.etl import run_etl


def main():
    cfg = load_config("config.yaml")
    out = run_etl(cfg)
    print(f"Processed saved to: {out}")


if __name__ == "__main__":
    main()


