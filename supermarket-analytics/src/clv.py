from __future__ import annotations

from typing import Dict, Any
import pandas as pd

try:
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    _LIFETIMES = True
except Exception:
    _LIFETIMES = False


def prepare_lifetimes_summary(df: pd.DataFrame, date_col: str, id_col: str, monetary_col: str) -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df["order_value"] = df[monetary_col]
    summary = df.groupby(id_col).agg(
        frequency=(id_col, "count"),
        monetary_value=("order_value", "mean"),
        recency=(date_col, lambda x: (x.max() - x.min()).days),
        T=(date_col, lambda x: (df[date_col].max() - x.min()).days),
    )
    summary = summary[summary["frequency"] > 1]
    return summary


def fit_clv(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    data = cfg["data"]
    id_col = data.get("id_column", "Invoice ID")
    date_col = data["date_column"]
    total_col = data["total_column"]

    if not _LIFETIMES:
        return {"ok": False, "reason": "lifetimes missing"}

    summary = prepare_lifetimes_summary(df, date_col, id_col, total_col)
    if summary.empty or len(summary) < 10:
        return {"ok": False, "reason": f"insufficient repeat customers (found {len(summary)} with frequency>1, need >=10)"}

    bgf = BetaGeoFitter(penalizer_coef=0.001)
    bgf.fit(summary["frequency"], summary["recency"], summary["T"])

    ggf = GammaGammaFitter(penalizer_coef=0.001)
    # ensure positive monetary
    summary = summary[summary["monetary_value"] > 0]
    ggf.fit(summary["frequency"], summary["monetary_value"])

    expected_purchases_6m = bgf.conditional_expected_number_of_purchases_up_to_time(180, summary["frequency"], summary["recency"], summary["T"])  # days
    expected_monetary = ggf.conditional_expected_average_profit(summary["frequency"], summary["monetary_value"])
    summary["CLV_6m"] = expected_purchases_6m * expected_monetary

    return {"ok": True, "summary": summary.reset_index()}


