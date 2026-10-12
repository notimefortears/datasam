import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.core.data_loader import DataLoader
from src.core.data_profiler import DataProfiler
from src.analytics.anomaly_detector import AnomalyDetector
from src.analytics.forecaster import TimeSeriesForecaster
from src.analytics.cohort_analyzer import CohortAnalyzer
from src.analytics.insight_generator import InsightGenerator
from src.visualizations import charts
from config.settings import SETTINGS

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataSam · Smart Analytics Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #F8FAFC; }
    .main-title { font-size: 2.2rem; font-weight: 800; color: #1E1B4B; line-height: 1.2; }
    .main-sub   { font-size: 1rem; color: #6B7280; margin-bottom: 1.5rem; }
    .kpi-card   { background: white; border-radius: 12px; padding: 1.2rem 1.4rem;
                  border-left: 4px solid #4F46E5; box-shadow: 0 1px 4px rgba(0,0,0,0.07); }
    .kpi-val    { font-size: 1.9rem; font-weight: 700; color: #111827; }
    .kpi-lbl    { font-size: 0.78rem; color: #6B7280; text-transform: uppercase;
                  letter-spacing: 0.06em; margin-top: 2px; }
    .insight-box{ background: #F0F9FF; border-radius: 10px; padding: 1.5rem;
                  border: 1px solid #BAE6FD; }
    .badge-green{ background:#D1FAE5; color:#065F46; border-radius:6px;
                  padding:2px 8px; font-size:0.8rem; font-weight:600; }
    .badge-red  { background:#FEE2E2; color:#991B1B; border-radius:6px;
                  padding:2px 8px; font-size:0.8rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 DataSam")
    st.caption("Smart Analytics Engine")
    st.divider()

    source = st.radio("Data source", ["Upload your own file", "Sample dataset"])
    df: pd.DataFrame | None = None

    if source == "Upload your own file":
        uploaded = st.file_uploader(
            "CSV · Excel · JSON", type=["csv", "xlsx", "xls", "json"]
        )
        if uploaded:
            with st.spinner("Loading …"):
                try:
                    df = DataLoader.from_upload(uploaded)
                    st.success(f"{len(df):,} rows · {len(df.columns)} columns")
                except Exception as e:
                    st.error(str(e))
    else:
        choice = st.selectbox("Dataset", [
            "E-commerce Transactions",
            "Financial Time Series",
            "SaaS User Retention",
        ])
        file_map = {
            "E-commerce Transactions": "ecommerce.csv",
            "Financial Time Series": "finance.csv",
            "SaaS User Retention": "saas.csv",
        }
        p = Path(__file__).parent / "examples" / file_map[choice]
        if p.exists():
            df = DataLoader.from_path(p)
            st.success(f"{len(df):,} rows · {len(df.columns)} columns")
        else:
            st.warning("Sample files not found.\nRun: `python examples/generate_sample_data.py`")

    if df is not None:
        st.divider()
        st.markdown("**Analysis settings**")
        SETTINGS.anomaly_contamination = st.slider(
            "Anomaly sensitivity", 0.01, 0.20, 0.05, 0.01,
            help="Expected fraction of anomalies (contamination parameter)"
        )
        SETTINGS.forecast_periods = st.slider("Forecast horizon (periods)", 7, 90, 30)


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">DataSam · Smart Analytics Engine</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="main-sub">Drop any dataset — get ensemble anomaly detection, '
    'time-series forecasting, cohort analysis, and auto-generated business insights.</p>',
    unsafe_allow_html=True,
)

if df is None:
    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in [
        (c1, "3-Method", "Anomaly Ensemble"),
        (c2, "Auto-Forecast", "Best-Model Forecasting"),
        (c3, "Zero Config", "Schema Auto-Detection"),
        (c4, "Business Report", "Business Insight Engine"),
    ]:
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-val">{val}</div>'
                f'<div class="kpi-lbl">{lbl}</div></div>',
                unsafe_allow_html=True,
            )
    st.stop()

# ── Profile ────────────────────────────────────────────────────────────────────
profiler = DataProfiler()
schema = profiler.profile(df)

# ── Tabs ───────────────────────────────────────────────────────────────────────
t_overview, t_anomaly, t_forecast, t_cohort, t_insights = st.tabs([
    "📋 Overview",
    "🔍 Anomaly Detection",
    "📈 Forecasting",
    "👥 Cohort Analysis",
    "💡 Insights Report",
])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — Overview
# ════════════════════════════════════════════════════════════════════════════════
with t_overview:
    completeness = (1 - df.isnull().mean().mean()) * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Completeness", f"{completeness:.1f}%")
    if schema.primary_metric and schema.primary_metric in df.columns:
        c4.metric(schema.primary_metric, f"{df[schema.primary_metric].sum():,.0f}")

    left, right = st.columns([3, 1])
    with left:
        if schema.has_time_series and schema.primary_date and schema.primary_metric:
            try:
                fig = charts.overview_timeseries(df, schema.primary_metric, schema.primary_date)
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                st.info("Could not render time-series overview.")
        elif schema.primary_metric:
            fig = charts.distribution_chart(df, schema.primary_metric)
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("**Detected schema**")
        if schema.date_columns:
            st.success(f"Dates: {', '.join(schema.date_columns)}")
        if schema.metric_columns:
            st.info(f"Metrics: {', '.join(schema.metric_columns[:5])}")
        if schema.dimension_columns:
            st.info(f"Dimensions: {', '.join(schema.dimension_columns[:5])}")
        if schema.id_columns:
            st.info(f"IDs: {', '.join(schema.id_columns[:3])}")

    with st.expander("Raw data (first 200 rows)"):
        st.dataframe(df.head(200), use_container_width=True)

    with st.expander("Statistical summary"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — Anomaly Detection
# ════════════════════════════════════════════════════════════════════════════════
with t_anomaly:
    st.subheader("Ensemble Anomaly Detection")
    st.caption(
        "Isolation Forest + Z-score (3σ) + IQR (1.5×). "
        "A point is flagged only when **≥ 2 of 3** methods agree — minimising false positives."
    )

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        st.warning("No numeric columns found.")
    else:
        default_cols = schema.metric_columns[:min(3, len(schema.metric_columns))] or numeric_cols[:2]
        sel_cols = st.multiselect("Feature columns", numeric_cols, default=default_cols)

        if st.button("Run Anomaly Detection", type="primary", key="btn_anom"):
            if not sel_cols:
                st.warning("Select at least one column.")
            else:
                with st.spinner("Running ensemble …"):
                    det = AnomalyDetector()
                    st.session_state.anomaly_result = det.detect(df, sel_cols)

        if "anomaly_result" in st.session_state:
            res = st.session_state.anomaly_result
            rate_pct = res.anomaly_rate * 100
            badge = (
                f'<span class="badge-green">Rate: {rate_pct:.1f}%</span>'
                if rate_pct < 8
                else f'<span class="badge-red">Rate: {rate_pct:.1f}%</span>'
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Anomalies flagged", res.anomaly_count)
            c2.metric("Anomaly rate", f"{rate_pct:.1f}%")
            c3.metric("Clean records", f"{len(df) - res.anomaly_count:,}")

            x_col = schema.primary_date or df.columns[0]
            y_col = schema.primary_metric or sel_cols[0]
            try:
                fig = charts.anomaly_chart(res, x_col, y_col)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Chart error: {e}")

            with st.expander("Anomaly records (top 100 by score)"):
                top_anom = (
                    res.df[res.df[res.anomaly_col]]
                    .sort_values(res.score_col, ascending=False)
                    .head(100)
                )
                st.dataframe(top_anom, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — Forecasting
# ════════════════════════════════════════════════════════════════════════════════
with t_forecast:
    st.subheader("Time Series Forecasting")
    st.caption(
        "Fits both **Holt-Winters** (ETS) and **ARIMA** on a training split, "
        "then picks the model with lower holdout MAPE automatically."
    )

    if not schema.has_time_series:
        st.warning("No date + metric columns detected. Cannot generate a forecast.")
    else:
        dc = st.selectbox("Date column", schema.date_columns)
        mc = st.selectbox(
            "Metric to forecast", schema.metric_columns,
            index=schema.metric_columns.index(schema.primary_metric)
            if schema.primary_metric in schema.metric_columns else 0,
        )
        freq = st.selectbox(
            "Aggregation frequency", ["D", "W", "M"],
            format_func=lambda x: {"D": "Daily", "W": "Weekly", "M": "Monthly"}[x],
            index=2,
        )

        if st.button("Generate Forecast", type="primary", key="btn_fc"):
            with st.spinner("Training models …"):
                try:
                    ts_df = df.copy()
                    ts_df[dc] = pd.to_datetime(ts_df[dc])
                    ts = ts_df.set_index(dc)[mc].resample(freq).sum().dropna()
                    if len(ts) < 6:
                        st.error("Need at least 6 time periods after aggregation.")
                    else:
                        fc = TimeSeriesForecaster()
                        st.session_state.forecast_result = fc.forecast(ts, SETTINGS.forecast_periods)
                        st.session_state.forecast_metric = mc
                        st.success(f"Best model: **{st.session_state.forecast_result.method}** "
                                   f"(MAPE {st.session_state.forecast_result.mape:.1f}%)")
                except Exception as e:
                    st.error(f"Forecasting failed: {e}")

        if "forecast_result" in st.session_state:
            res = st.session_state.forecast_result
            fig = charts.forecast_chart(res, st.session_state.get("forecast_metric", mc))
            st.plotly_chart(fig, use_container_width=True)

            last = res.historical.iloc[-1]
            end = res.forecast.iloc[-1]
            chg = (end - last) / (abs(last) + 1e-9) * 100
            c1, c2, c3 = st.columns(3)
            c1.metric("Last observed", f"{last:,.2f}")
            c2.metric("End-period forecast", f"{end:,.2f}", delta=f"{chg:+.1f}%")
            c3.metric("Trend", res.trend_direction.upper())

            with st.expander("Forecast table"):
                fc_df = pd.DataFrame({
                    "forecast": res.forecast,
                    "lower_95": res.lower_ci,
                    "upper_95": res.upper_ci,
                })
                st.dataframe(fc_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — Cohort Analysis
# ════════════════════════════════════════════════════════════════════════════════
with t_cohort:
    st.subheader("Cohort Retention Analysis")
    st.caption(
        "Groups users by their first-activity month and tracks what fraction "
        "return in subsequent months. Optionally computes cumulative LTV."
    )

    if not schema.has_cohort_data:
        st.warning("Need at least one ID column and one date column for cohort analysis.")
    else:
        uc = st.selectbox("User / entity ID column", schema.id_columns)
        dc_c = st.selectbox("Date column", schema.date_columns, key="coh_date")
        vc_opts = ["(none)"] + schema.metric_columns
        vc = st.selectbox("Value column for LTV (optional)", vc_opts)

        if st.button("Run Cohort Analysis", type="primary", key="btn_coh"):
            with st.spinner("Computing cohorts …"):
                try:
                    val_col = None if vc == "(none)" else vc
                    analyzer = CohortAnalyzer()
                    st.session_state.cohort_result = analyzer.analyze(df, uc, dc_c, val_col)
                    st.session_state.cohort_value_col = val_col
                except Exception as e:
                    st.error(f"Cohort analysis failed: {e}")

        if "cohort_result" in st.session_state:
            res = st.session_state.cohort_result
            med = res.median_retention_by_period

            c1, c2, c3 = st.columns(3)
            c1.metric("Cohorts analysed", len(res.cohort_sizes))
            if len(med) > 1:
                c2.metric("Median Month-1 retention", f"{med.iloc[1]:.1f}%")
            if len(med) > 3:
                c3.metric("Median Month-3 retention", f"{med.iloc[3]:.1f}%")

            try:
                fig = charts.cohort_heatmap(res)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Heatmap error: {e}")

            val_col = st.session_state.get("cohort_value_col")
            if val_col and not res.avg_ltv_curve.empty:
                try:
                    fig_ltv = charts.ltv_bar(res.avg_ltv_curve, val_col)
                    st.plotly_chart(fig_ltv, use_container_width=True)
                except Exception:
                    pass

            with st.expander("Retention matrix (%)"):
                st.dataframe(res.retention_pct.round(1), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — Insights Report
# ════════════════════════════════════════════════════════════════════════════════
with t_insights:
    st.subheader("Auto-Generated Insights Report")
    st.caption(
        "A business-language narrative synthesised from all analyses you have run. "
        "Exportable as Markdown."
    )

    has_any = any(
        k in st.session_state for k in ["anomaly_result", "forecast_result", "cohort_result"]
    )
    if not has_any:
        st.info(
            "Run at least one analysis (Anomaly Detection, Forecasting, or Cohort Analysis) "
            "to unlock the insights report."
        )
    else:
        if st.button("Generate Report", type="primary", key="btn_ins"):
            with st.spinner("Synthesising insights …"):
                gen = InsightGenerator()
                report = gen.generate(
                    df=df,
                    anomaly_result=st.session_state.get("anomaly_result"),
                    forecast_result=st.session_state.get("forecast_result"),
                    cohort_result=st.session_state.get("cohort_result"),
                    metric_col=schema.primary_metric,
                    date_col=schema.primary_date,
                )
                st.session_state.insights_report = report

        if "insights_report" in st.session_state:
            st.markdown(
                f'<div class="insight-box">\n\n{st.session_state.insights_report}\n\n</div>',
                unsafe_allow_html=True,
            )
            st.download_button(
                "⬇ Download report (Markdown)",
                data=st.session_state.insights_report,
                file_name="datasam_insights.md",
                mime="text/markdown",
            )
