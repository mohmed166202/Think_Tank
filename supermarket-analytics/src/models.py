"""Modeling utilities: forecasting, clustering (RFM + KMeans), association rules, inventory.

All functions are designed to be imported in notebooks and the Streamlit app.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    from prophet import Prophet
    _PROPHET_AVAILABLE = True
except Exception:
    _PROPHET_AVAILABLE = False

from mlxtend.frequent_patterns import apriori, association_rules


def forecast_prophet_or_sarimax(ts_df: pd.DataFrame, date_col: str, value_col: str, horizon: int, freq: str = "D",
                                sarimax_order: Tuple[int, int, int] = (1, 1, 1), seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7)) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast a univariate time series using Prophet if available, else SARIMAX.

    Returns (history_with_pred, forecast_df)
    history_with_pred contains actuals and in-sample predictions where possible.
    forecast_df contains future predictions for the horizon.
    """
    df = ts_df[[date_col, value_col]].dropna().sort_values(date_col).copy()
    df = df.set_index(date_col).asfreq(freq).fillna(0).reset_index()

    if _PROPHET_AVAILABLE:
        try:
            train = df.rename(columns={date_col: "ds", value_col: "y"})
            m = Prophet()
            m.fit(train)
            future = m.make_future_dataframe(periods=horizon, freq=freq, include_history=True)
            fcst = m.predict(future)
            history = fcst[["ds", "yhat"]].merge(train, on="ds", how="left")
            history = history.rename(columns={"ds": date_col, "yhat": "yhat"})
            forecast = fcst[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(horizon).rename(columns={"ds": date_col})
            return history, forecast
        except Exception:
            pass  # fall back to SARIMAX

    else:
        df_idx = df.set_index(date_col).asfreq(freq).fillna(0)
        model = SARIMAX(df_idx[value_col], order=sarimax_order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
        in_sample = res.get_prediction(start=0, end=len(df_idx) - 1).predicted_mean
        history = df_idx.copy()
        history["yhat"] = in_sample
        history = history.reset_index()
        future = res.get_forecast(steps=horizon)
        forecast = future.summary_frame()[["mean", "mean_ci_lower", "mean_ci_upper"]].reset_index()
        forecast = forecast.rename(columns={"index": date_col, "mean": "yhat", "mean_ci_lower": "yhat_lower", "mean_ci_upper": "yhat_upper"})
        return history, forecast

    # If Prophet failed and fallback didn't run above, run SARIMAX now
    df_idx = df.set_index(date_col).asfreq(freq).fillna(0)
    model = SARIMAX(df_idx[value_col], order=sarimax_order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    in_sample = res.get_prediction(start=0, end=len(df_idx) - 1).predicted_mean
    history = df_idx.copy()
    history["yhat"] = in_sample
    history = history.reset_index()
    future = res.get_forecast(steps=horizon)
    forecast = future.summary_frame()[["mean", "mean_ci_lower", "mean_ci_upper"]].reset_index()
    forecast = forecast.rename(columns={"index": date_col, "mean": "yhat", "mean_ci_lower": "yhat_lower", "mean_ci_upper": "yhat_upper"})
    return history, forecast


def evaluate_forecast(actual: pd.Series, predicted: pd.Series) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE."""
    actual, predicted = actual.align(predicted, join="inner")
    mae = np.mean(np.abs(actual - predicted))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mape = float(np.mean(np.where(actual != 0, np.abs((actual - predicted) / actual), 0)))
    return {"MAE": float(mae), "RMSE": rmse, "MAPE": mape}


def segment_profile_table(rfm_clusters: pd.DataFrame) -> pd.DataFrame:
    """Summarize clusters with size, revenue, mean R/F/M and top categories.

    Expects rfm_clusters to include columns: cluster, recency, frequency, monetary, and optionally city/product.
    """
    cols = [c for c in ["cluster", "recency", "frequency", "monetary"] if c in rfm_clusters.columns]
    if "cluster" not in rfm_clusters.columns:
        return pd.DataFrame()
    base = rfm_clusters.groupby("cluster").agg(
        size=(cols[0], "size"),
        avg_recency=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    ).reset_index()
    base["avg_recency"] = base["avg_recency"].round(1)
    base["avg_frequency"] = base["avg_frequency"].round(2)
    base["avg_monetary"] = base["avg_monetary"].round(2)
    return base.sort_values("cluster")


def kmeans_rfm_clusters(rfm: pd.DataFrame, n_clusters: int = 4) -> Tuple[pd.DataFrame, PCA]:
    """Cluster customers using RFM metrics. Returns (rfm_with_labels, fitted_PCA)."""
    features = rfm[["recency", "frequency", "monetary"]].copy()
    # If not enough samples, return without clustering to avoid crashes in some environments
    if len(features) == 0:
        rfm["cluster"] = []
        rfm[["pc1", "pc2"]] = 0
        return rfm, PCA(n_components=2)
    n_clusters = max(1, min(n_clusters, len(features)))
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    rfm["cluster"] = km.fit_predict(X)
    pca = PCA(n_components=2, random_state=42)
    rfm[["pc1", "pc2"]] = pca.fit_transform(X)
    return rfm, pca


def prepare_basket(df: pd.DataFrame, invoice_col: str, product_col: str, quantity_col: str) -> pd.DataFrame:
    """Prepare transaction-product matrix (one-hot, bool dtype) for Apriori."""
    basket = (df.groupby([invoice_col, product_col])[quantity_col].sum().unstack(fill_value=0) > 0).astype(bool)
    return basket


def _window_start(series: pd.Series, window_days: int) -> pd.Series:
    """Helper to bucket dates into windows."""
    if series.empty:
        return series
    base = series.min().normalize()
    delta_days = (series.dt.normalize() - base).dt.days
    bucket = (delta_days // max(1, int(window_days))) * max(1, int(window_days))
    return base + pd.to_timedelta(bucket, unit="D")


def prepare_proxy_basket(
    df: pd.DataFrame,
    date_col: str,
    product_col: str,
    quantity_col: str,
    city_col: str,
    customer_type_col: str,
    gender_col: str,
    window_days: int = 1,
) -> pd.DataFrame:
    """Aggregate multi-invoice baskets by proxy customer within a time window.

    Proxy id = City-CustomerType-Gender. window_days=1 groups by same day; use 7 for weekly windows.
    Returns a boolean one-hot transaction x product matrix.
    """
    df2 = df.copy()
    df2[date_col] = pd.to_datetime(df2[date_col])
    proxy = []
    for col in [city_col, customer_type_col, gender_col]:
        proxy.append(df2[col].astype(str) if col in df2.columns else "")
    df2["proxy_id"] = (proxy[0] + "-" + proxy[1] + "-" + proxy[2]).astype(str)
    df2["window_start"] = _window_start(df2[date_col], max(1, int(window_days)))
    tx_col = "txn_group"
    df2[tx_col] = df2["proxy_id"].astype(str) + "|" + df2["window_start"].astype(str)
    basket = (df2.groupby([tx_col, product_col])[quantity_col].sum().unstack(fill_value=0) > 0).astype(bool)
    return basket


def top_cooccurrence_pairs(basket_onehot: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Compute top product pairs by co-occurrence and normalized lift-like score as fallback."""
    if basket_onehot.empty:
        return pd.DataFrame()
    B = basket_onehot.astype(int)
    item_counts = B.sum(axis=0)
    co = (B.T @ B).astype(int)
    pairs = []
    items = list(co.columns)
    total_tx = float(B.shape[0])
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if j <= i:
                continue
            c = int(co.loc[a, b])
            if c == 0:
                continue
            support = c / total_tx
            lift = (c * total_tx) / max(int(item_counts[a]) * int(item_counts[b]), 1)
            pairs.append({"Antecedent products": a, "Recommended add-ons": b, "Support": support, "Lift": lift})
    res = pd.DataFrame(pairs).sort_values(["Lift", "Support"], ascending=False).head(top_n)
    return res


def association_rules_top(basket_onehot: pd.DataFrame, min_support: float = 0.02, min_confidence: float = 0.3, top_n: int = 10) -> pd.DataFrame:
    """Run Apriori and return top-N rules by lift."""
    freq_items = apriori(basket_onehot, min_support=min_support, use_colnames=True)
    rules = association_rules(freq_items, metric="confidence", min_threshold=min_confidence)
    rules = rules.sort_values("lift", ascending=False).head(top_n).reset_index(drop=True)
    return rules


def reorder_point(mean_daily_demand: float, lead_time_days: int, demand_std: float, z_value: float = 1.65) -> float:
    """Compute basic reorder point with safety stock: ROP = d*L + z*sqrt(L)*sigma."""
    return float(mean_daily_demand * lead_time_days + z_value * np.sqrt(lead_time_days) * demand_std)


