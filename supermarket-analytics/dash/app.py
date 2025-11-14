import os
import warnings
# Set env/warnings BEFORE importing heavy libs so messages are suppressed at source
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
try:
    # Monkey-patch loky physical core detection on Windows where 'wmic' is absent
    from joblib.externals import loky as _loky  # type: ignore
    def _safe_count_physical_cores(*args, **kwargs):
        # Return (count, exception) tuple as expected by joblib.loky
        return (os.cpu_count() or 1, None)
    try:
        _loky.backend.context._count_physical_cores = _safe_count_physical_cores  # type: ignore[attr-defined]
    except Exception:
        pass
except Exception:
    pass
try:
    # Altair deprecation warnings emitted via Streamlit charts
    from altair.utils.deprecation import AltairDeprecationWarning
    warnings.filterwarnings("ignore", category=AltairDeprecationWarning)
    warnings.filterwarnings("ignore", category=AltairDeprecationWarning, module=r"streamlit.*")
    warnings.filterwarnings("ignore", message=r"Deprecated since `altair=5\.5\.0`\.", category=Warning)
except Exception:
    pass
warnings.filterwarnings(
    "ignore",
    message=r"Could not find the number of physical cores",
    category=UserWarning,
    module=r"joblib.*",
)
warnings.filterwarnings(
    "ignore",
    message=r".*Could not find the number of physical cores.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    category=Warning,
    module=r"streamlit\.elements\.vega_charts",
)

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path
import plotly.express as px

# Ensure project root is on sys.path so `src` imports work when running from dash/
ROOT = Path(__file__).resolve().parents[1]
if ROOT.as_posix() not in [p.replace("\\", "/") for p in sys.path]:
    sys.path.insert(0, ROOT.as_posix())

from src.utils import load_config, get_paths, read_parquet
from src.features import compute_daily_sales, month_product_sales, compute_rfm
from src.models import (
    forecast_prophet_or_sarimax, evaluate_forecast, kmeans_rfm_clusters,
    prepare_basket, association_rules_top, segment_profile_table,
)
# Import new functions with fallback
try:
    from src.models import prepare_proxy_basket, top_cooccurrence_pairs
except (ImportError, AttributeError):
    # Re-import models module to ensure latest version
    import importlib
    import src.models
    importlib.reload(src.models)
    try:
        from src.models import prepare_proxy_basket, top_cooccurrence_pairs
    except (ImportError, AttributeError):
        # Fallback implementations if still not available
        def prepare_proxy_basket(*args, **kwargs):
            return pd.DataFrame()
        def top_cooccurrence_pairs(*args, **kwargs):
            return pd.DataFrame()

st.set_page_config(page_title="Supermarket Analytics - Egypt", layout="wide")

@st.cache_data(show_spinner=False)
def load_data():
    cfg = load_config("config.yaml")
    paths = get_paths(cfg)
    df = read_parquet(paths.processed_file)
    return cfg, paths, df


cfg, paths, df = load_data()
def resolve_col(df_in: pd.DataFrame, desired: str) -> str:
    if desired in df_in.columns:
        return desired
    desired_norm = desired.strip().lower()
    for c in df_in.columns:
        if c.strip().lower() == desired_norm:
            return c
    return desired  # return as-is if not found

data_cfg = cfg["data"].copy()
date_col = resolve_col(df, data_cfg["date_column"])
product_col = resolve_col(df, data_cfg["product_column"]) 
city_col = resolve_col(df, data_cfg["city_column"]) 
total_col = resolve_col(df, data_cfg["total_column"]) 
ctype_col = resolve_col(df, data_cfg["customer_type_column"]) 
gender_col = resolve_col(df, data_cfg["gender_column"]) 
invoice_col = resolve_col(df, data_cfg["id_column"]) 
qty_col = resolve_col(df, data_cfg["quantity_column"]) 
unit_col = resolve_col(df, data_cfg["unit_price_column"]) 

# Fallback if Total column missing
if total_col not in df.columns and unit_col in df.columns and qty_col in df.columns:
    df[total_col] = df[unit_col] * df[qty_col]

st.title("Advanced Supermarket Analytics (Egypt)")
st.caption("Currency: EGP. Note: Ramadan/Eid seasonality may shift demand patterns.")

with st.sidebar:
    st.header("Filters")
    city_sel = st.multiselect("City", sorted(df[city_col].dropna().unique().tolist()) if city_col in df.columns else [])
    product_sel = st.multiselect("Product line", sorted(df[product_col].dropna().unique().tolist()) if product_col in df.columns else [])
    ctype_sel = st.multiselect("Customer type", sorted(df[ctype_col].dropna().unique().tolist()) if ctype_col in df.columns else [])

fdf = df.copy()
if city_sel:
    fdf = fdf[fdf[city_col].isin(city_sel)]
if product_sel:
    fdf = fdf[fdf[product_col].isin(product_sel)]
if ctype_sel:
    fdf = fdf[fdf[ctype_col].isin(ctype_sel)]

if fdf.empty or date_col not in fdf.columns or total_col not in fdf.columns:
    st.warning("No data available for current filters. Clear filters to view insights.")
    total_revenue = 0.0
    avg_basket = 0.0
    monthly = pd.DataFrame({date_col: [], total_col: []})
    monthly_growth = 0.0
else:
    # KPIs
    total_revenue = float(fdf[total_col].sum())
    avg_basket = float((fdf.groupby(invoice_col)[total_col].sum()).mean()) if invoice_col in fdf.columns else 0.0
    monthly = fdf.set_index(date_col).resample("MS")[total_col].sum().reset_index()
    monthly_growth = float(((monthly[total_col].iloc[-1] / monthly[total_col].iloc[-2] - 1) * 100) if len(monthly) >= 2 else 0)

col1, col2, col3 = st.columns(3)
col1.metric("Total Revenue (EGP)", f"{total_revenue:,.0f}")
col2.metric("Avg Basket Value (EGP)", f"{avg_basket:,.0f}")
col3.metric("Monthly Growth %", f"{monthly_growth:.1f}%")

# Executive insights (auto-generated bullets)
def generate_insights(df_in: pd.DataFrame) -> list[str]:
    insights = []
    if total_revenue > 0 and monthly_growth != 0:
        trend = "up" if monthly_growth > 0 else "down"
        insights.append(f"Revenue is {trend} {abs(monthly_growth):.1f}% MoM; adjust procurement and staffing accordingly.")
    if product_col in df_in.columns:
        top_line = df_in.groupby(product_col)[total_col].sum().sort_values(ascending=False).head(1)
        if not top_line.empty:
            pl_name = top_line.index[0]
            share = float(top_line.iloc[0] / max(total_revenue, 1) * 100)
            insights.append(f"'{pl_name}' contributes ~{share:.1f}% of revenue; ensure availability and cross-sell bundles.")
    if payment_col := cfg["data"].get("payment_column"):
        if payment_col in df_in.columns:
            dominant = df_in[payment_col].value_counts(normalize=True).head(1)
            if not dominant.empty:
                insights.append(f"Payment mix led by {dominant.index[0]} (~{dominant.iloc[0]*100:.0f}%); consider targeted offers with this channel.")
    return insights

insights = generate_insights(fdf)
if insights:
    with st.expander("Executive insights", expanded=True):
        for i in insights:
            st.markdown(f"- {i}")

tabs = st.tabs(["Overview", "Trends", "Forecast", "Segments", "Bundles"])

with tabs[0]:
    colA, colB = st.columns([2,1])
    with colA:
        st.subheader("City Performance")
        city_perf = fdf.groupby(city_col)[total_col].sum().reset_index().sort_values(total_col, ascending=False)
        st.plotly_chart(px.bar(city_perf, x=city_col, y=total_col), use_container_width=True)
    with colB:
        st.subheader("Top/Bottom Product Lines")
        pl_sum = fdf.groupby(product_col)[total_col].sum().sort_values(ascending=False)
        top5 = pl_sum.head(5).rename("EGP").to_frame()
        bottom5 = pl_sum.tail(5).rename("EGP").to_frame()
        st.markdown("**Top 5**")
        st.dataframe(top5)
        st.markdown("**Bottom 5**")
        st.dataframe(bottom5)

with tabs[1]:
    st.subheader("Sales Over Time")
    daily = compute_daily_sales(fdf, date_col, total_col)
    fig_daily = px.line(daily, x=date_col, y="sales")
    st.plotly_chart(fig_daily, use_container_width=True)
    # Pareto chart
    st.subheader("Pareto by Product Line")
    pareto = pl_sum.reset_index().rename(columns={0: total_col}) if isinstance(pl_sum, pd.Series) else pl_sum.reset_index()
    pareto["cum_share"] = pareto[total_col].cumsum() / max(pareto[total_col].sum(), 1)
    fig_p = px.bar(pareto, x=product_col, y=total_col)
    fig_p.add_scatter(x=pareto[product_col], y=pareto["cum_share"], mode="lines", yaxis="y2")
    st.plotly_chart(fig_p, use_container_width=True)

with tabs[2]:
    st.subheader("Forecast (Next 3 Months) by Product Line")
    options = sorted(df[product_col].dropna().unique().tolist()) if product_col in df.columns else []
    sel_line = st.selectbox("Select product line", options, index=None, placeholder="Select a product line")
    if sel_line:
        monthly_all = month_product_sales(fdf, date_col, product_col, total_col)
        sub = monthly_all[monthly_all[product_col] == sel_line].rename(columns={"month": date_col, "sales": "value"})[[date_col, "value"]]
    else:
        sub = pd.DataFrame(columns=[date_col, "value"])
    if (product_col in fdf.columns) and len(sub) >= 6:
        hist, fcst = forecast_prophet_or_sarimax(
            sub, date_col, "value", horizon=cfg["analysis"]["forecast_horizon_days"], freq=cfg["analysis"]["forecast_frequency"],
            sarimax_order=tuple(cfg["analysis"]["sarimax_order"]), seasonal_order=tuple(cfg["analysis"]["seasonal_order"]) )
        # Rename columns for clarity in visuals/tables
        hist_named = hist.rename(columns={"value": "Actual", "yhat": "Forecast"})
        fcst_named = fcst.rename(columns={"yhat": "Forecast", "yhat_lower": "Lower bound", "yhat_upper": "Upper bound"})
        fig_hist = px.line(hist_named, x=date_col, y=["Actual", "Forecast"])
        st.plotly_chart(fig_hist, use_container_width=True)
        fig_fcst = px.line(fcst_named, x=date_col, y=["Forecast", "Lower bound", "Upper bound"])
        st.plotly_chart(fig_fcst, use_container_width=True)
        st.caption("This forecast helps anticipate stock demand and prepare for high-sales periods.")
    elif sel_line:
        st.info("Not enough history to forecast for this product line.")
    else:
        st.info("Select a product line to see the forecast.")

with tabs[3]:
    st.subheader("Customer Cluster Explorer (RFM)")
    cfg_resolved = cfg.copy()
    cfg_resolved["data"] = cfg["data"].copy()
    cfg_resolved["data"].update({
        "date_column": date_col,
        "product_column": product_col,
        "city_column": city_col,
        "total_column": total_col,
        "customer_type_column": ctype_col,
        "gender_column": gender_col,
        "id_column": invoice_col,
        "quantity_column": qty_col,
        "unit_price_column": unit_col,
    })
    rfm = compute_rfm(fdf, cfg_resolved)
    rfm_clust, _ = kmeans_rfm_clusters(rfm, n_clusters=cfg["analysis"]["rfm"]["n_clusters"])
    # Derive human-friendly cluster names based on monetary/frequency/recency ranking
    prof = segment_profile_table(rfm_clust).copy()
    if not prof.empty:
        order = prof.sort_values(["avg_monetary", "avg_frequency", "avg_recency"], ascending=[False, False, True])
        labels = {}
        for idx, cluster in enumerate(order["cluster"].tolist()):
            if idx == 0:
                labels[cluster] = "Loyal High-Value"
            elif idx == 1:
                labels[cluster] = "Growth Potential"
            elif idx == 2:
                labels[cluster] = "At-Risk"
            else:
                labels[cluster] = "Churn Risk"
        rfm_clust["cluster_name"] = rfm_clust["cluster"].map(labels)
        prof["cluster_name"] = prof["cluster"].map(labels)
    else:
        rfm_clust["cluster_name"] = rfm_clust.get("cluster", 0).astype(str)
        prof = segment_profile_table(rfm_clust)
        prof["cluster_name"] = prof["cluster"].astype(str)
    fig_clusters = px.scatter(rfm_clust, x="pc1", y="pc2", color="cluster_name")
    st.plotly_chart(fig_clusters, use_container_width=True)
    # Order and rename profile table columns
    prof_tbl = prof[["cluster", "cluster_name", "size", "avg_recency", "avg_frequency", "avg_monetary"]].rename(columns={
        "cluster": "Cluster ID",
        "cluster_name": "Cluster",
        "size": "Customers",
        "avg_recency": "Avg Recency (days)",
        "avg_frequency": "Avg Frequency",
        "avg_monetary": "Avg Monetary (EGP)",
    })
    st.dataframe(prof_tbl, use_container_width=True)
    st.caption("Clusters are named by value and engagement: Loyal High-Value, Growth Potential, At-Risk, Churn Risk.")

with tabs[4]:
    st.subheader("Recommended Bundles (Association Rules)")
    try:
        method = st.selectbox("Basket definition", [
            "Invoice baskets (default)",
            "Proxy baskets - same day",
            "Proxy baskets - 7-day window",
        ])
        if method == "Invoice baskets (default)":
            basket = prepare_basket(fdf, invoice_col, product_col, qty_col)
        elif method == "Proxy baskets - same day":
            basket = prepare_proxy_basket(
                fdf, date_col, product_col, qty_col, city_col, ctype_col, gender_col, window_days=1
            )
        else:
            basket = prepare_proxy_basket(
                fdf, date_col, product_col, qty_col, city_col, ctype_col, gender_col, window_days=7
            )
        # Adaptive thresholds based on current filtered sample size
        n_tx = basket.shape[0]
        adaptive_support = max(0.002, min(cfg["analysis"]["min_support"], 10 / max(n_tx, 1)))
        adaptive_conf = min(0.3, cfg["analysis"]["min_confidence"]) if n_tx < 500 else cfg["analysis"]["min_confidence"]
        rules = association_rules_top(
            basket,
            min_support=adaptive_support,
            min_confidence=adaptive_conf,
            top_n=10,
        )
        # Fallback: broaden scope if no rules under current filters
        if rules.empty and (city_sel or product_sel or ctype_sel):
            basket_all = prepare_basket(df, invoice_col, product_col, qty_col)
            n_tx_all = basket_all.shape[0]
            adaptive_support_all = max(0.002, min(cfg["analysis"]["min_support"], 10 / max(n_tx_all, 1)))
            rules = association_rules_top(
                basket_all,
                min_support=adaptive_support_all,
                min_confidence=adaptive_conf,
                top_n=10,
            )
            if not rules.empty:
                st.info("No strong rules under current filters; showing bundles from all transactions.")
        show = rules[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
        show["Antecedent products"] = show["antecedents"].apply(lambda x: ", ".join(sorted(list(x))))
        show["Recommended add-ons"] = show["consequents"].apply(lambda x: ", ".join(sorted(list(x))))
        show = show.drop(columns=["antecedents", "consequents"]).rename(columns={
            "support": "Support",
            "confidence": "Confidence",
            "lift": "Lift"
        })
        if show.empty:
            # Co-occurrence fallback for a strong narrative even if Apriori fails
            fallback = top_cooccurrence_pairs(basket, top_n=10)
            if not fallback.empty:
                st.info("No Apriori rules found. Showing top co-occurring product pairs (lift).")
                st.dataframe(fallback)
            else:
                st.warning("No association rules found. Try clearing filters or expanding the date range. Thresholds were auto-adjusted based on data size.")
        else:
            st.dataframe(show[["Antecedent products", "Recommended add-ons", "Support", "Confidence", "Lift"]])
        st.caption("Insight: Use high-lift rules for bundle offers and shelf adjacency (e.g., coffee → sugar).")
    except Exception as e:
        st.warning(f"Association rules unavailable: {e}")

st.markdown("---")
st.caption("© Supermarket Analytics • Built for Egypt (EGP)")


