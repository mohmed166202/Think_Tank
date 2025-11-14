from __future__ import annotations

from typing import Dict, List
import pandas as pd


SYNONYMS: Dict[str, List[str]] = {
    "Date": ["Date", "Invoice Date"],
    "Invoice ID": ["Invoice ID", "Invoice"],
    "City": ["City"],
    "Branch": ["Branch"],
    "Customer type": ["Customer type", "CustomerType"],
    "Gender": ["Gender"],
    "Product line": ["Product line", "Category"],
    "Unit price": ["Unit price", "Unit Price", "Price"],
    "Quantity": ["Quantity", "Qty"],
    "Total": ["Total", "Sales", "Amount", "Revenue", "cogs"],
    "Payment": ["Payment", "Payment Method"],
    "Rating": ["Rating"],
}


def resolve_column(df: pd.DataFrame, wanted: str) -> str:
    """Return actual column name in df matching a wanted semantic name via synonyms/case-insensitive.
    If not found, returns the wanted string (may not exist).
    """
    # direct match
    if wanted in df.columns:
        return wanted
    wanted_norm = wanted.strip().lower()
    for c in df.columns:
        if c.strip().lower() == wanted_norm:
            return c
    # synonyms
    for cand in SYNONYMS.get(wanted, []):
        if cand in df.columns:
            return cand
        cand_norm = cand.strip().lower()
        for c in df.columns:
            if c.strip().lower() == cand_norm:
                return c
    return wanted


def apply_required_mappings(df: pd.DataFrame, required_cols: Dict[str, str]) -> pd.DataFrame:
    """Ensure required semantic columns exist by copying from synonyms when needed.
    required_cols maps semantic names to target canonical names used in config (e.g., {"Total": "Total"}).
    """
    out = df.copy()
    for semantic, target in required_cols.items():
        if target not in out.columns:
            actual = resolve_column(out, semantic)
            if actual in out.columns:
                out[target] = out[actual]
    return out



