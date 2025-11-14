from __future__ import annotations

from typing import Dict, Any, List
import pandas as pd


def nonnull_ratio(df: pd.DataFrame, column: str) -> float:
    total = len(df)
    if total == 0:
        return 0.0
    return float(df[column].notna().mean()) if column in df.columns else 0.0


def validate_processed(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    data = cfg["data"]
    checks: List[Dict[str, Any]] = []
    required = [
        data["date_column"], data["total_column"], data["product_column"],
        data["city_column"], data["quantity_column"], data["unit_price_column"],
    ]
    for col in required:
        checks.append({
            "check": f"column_exists:{col}",
            "pass": col in df.columns
        })
    # Basic completeness thresholds
    for col, thr in [(data["date_column"], 0.95), (data["total_column"], 0.98)]:
        ratio = nonnull_ratio(df, col)
        checks.append({
            "check": f"nonnull_ratio>={thr}:{col}",
            "value": round(ratio, 4),
            "pass": ratio >= thr
        })
    # No negative totals/quantities
    if data["total_column"] in df.columns:
        neg = int((df[data["total_column"]] < 0).sum())
        checks.append({"check": "no_negative_total", "value": neg, "pass": neg == 0})
    if data["quantity_column"] in df.columns:
        negq = int((df[data["quantity_column"]] < 0).sum())
        checks.append({"check": "no_negative_qty", "value": negq, "pass": negq == 0})
    return {"summary": {"passed": all(c.get("pass", True) for c in checks)}, "checks": checks}


