import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

_C = {
    "primary": "#4F46E5",
    "accent": "#06B6D4",
    "danger": "#EF4444",
    "success": "#10B981",
    "bg": "#F8FAFC",
}


def anomaly_chart(result, x_col: str, y_col: str, title: str = "Anomaly Detection") -> go.Figure:
    df = result.df.copy()
    normal = df[~df[result.anomaly_col]]
    anom = df[df[result.anomaly_col]]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=normal[x_col], y=normal[y_col], mode="markers", name="Normal",
        marker=dict(color=_C["primary"], size=5, opacity=0.55),
    ))
    fig.add_trace(go.Scatter(
        x=anom[x_col], y=anom[y_col], mode="markers", name="Anomaly",
        marker=dict(color=_C["danger"], size=10, symbol="x",
                    line=dict(width=2, color="#991B1B")),
        customdata=anom[[result.score_col, result.votes_col]].values,
        hovertemplate=(
            f"<b>Anomaly</b><br>{x_col}: %{{x}}<br>{y_col}: %{{y:,.2f}}<br>"
            "Score: %{customdata[0]:.3f}<br>Votes: %{customdata[1]}/3<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=title, xaxis_title=x_col, yaxis_title=y_col,
        plot_bgcolor=_C["bg"], paper_bgcolor="white",
        hovermode="closest", height=450, legend=dict(orientation="h", y=1.05),
    )
    return fig


def forecast_chart(result, metric_name: str = "Value") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result.historical.index, y=result.historical.values,
        mode="lines", name="Historical",
        line=dict(color=_C["primary"], width=2),
    ))
    ci_x = list(result.upper_ci.index) + list(result.lower_ci.index[::-1])
    ci_y = list(result.upper_ci.values) + list(result.lower_ci.values[::-1])
    fig.add_trace(go.Scatter(
        x=ci_x, y=ci_y, fill="toself",
        fillcolor="rgba(6,182,212,0.12)", line=dict(color="rgba(0,0,0,0)"),
        name="95% CI", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=result.forecast.index, y=result.forecast.values,
        mode="lines", name=f"Forecast ({result.method})",
        line=dict(color=_C["accent"], width=2, dash="dash"),
    ))
    fig.update_layout(
        title=f"{metric_name} — {result.method} Forecast (MAPE {result.mape:.1f}%)",
        yaxis_title=metric_name, plot_bgcolor=_C["bg"], paper_bgcolor="white",
        height=450, hovermode="x unified",
        legend=dict(orientation="h", y=1.05),
    )
    return fig


def cohort_heatmap(result) -> go.Figure:
    pct = result.retention_pct.fillna(0).round(1)
    fig = go.Figure(data=go.Heatmap(
        z=pct.values,
        x=[f"Month {c}" for c in pct.columns],
        y=[str(r) for r in pct.index],
        colorscale=[[0, "#FEF2F2"], [0.3, "#FCA5A5"], [0.55, "#F97316"],
                    [0.75, "#4F46E5"], [1, "#1E1B4B"]],
        text=pct.values,
        texttemplate="%{text:.0f}%",
        colorbar=dict(title="Retention %"),
        zmin=0, zmax=100,
    ))
    fig.update_layout(
        title="Cohort Retention Heatmap",
        xaxis_title="Period since first activity",
        yaxis_title="Cohort (month joined)",
        height=max(320, 46 * len(pct) + 120),
        paper_bgcolor="white",
    )
    return fig


def ltv_bar(avg_ltv_curve: pd.Series, value_col: str = "Value") -> go.Figure:
    fig = go.Figure(go.Bar(
        x=[f"Month {i}" for i in avg_ltv_curve.index],
        y=avg_ltv_curve.values,
        marker_color=_C["primary"],
        text=avg_ltv_curve.round(2).values,
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Cumulative Average LTV per User — {value_col}",
        yaxis_title=f"Avg cumulative {value_col}",
        plot_bgcolor=_C["bg"], paper_bgcolor="white", height=340,
    )
    return fig


def overview_timeseries(df: pd.DataFrame, metric_col: str, date_col: str, freq: str = "D") -> go.Figure:
    ts = df.copy()
    ts[date_col] = pd.to_datetime(ts[date_col])
    ts = ts.set_index(date_col)[metric_col].resample(freq).sum()
    freq_label = {"D": "Daily", "W": "Weekly", "M": "Monthly"}.get(freq, freq)

    fig = go.Figure(go.Scatter(
        x=ts.index, y=ts.values,
        fill="tozeroy", mode="lines",
        line=dict(color=_C["primary"], width=2),
        fillcolor="rgba(79,70,229,0.08)",
    ))
    fig.update_layout(
        title=f"{freq_label} {metric_col}",
        yaxis_title=metric_col, plot_bgcolor=_C["bg"], paper_bgcolor="white",
        height=360, hovermode="x unified",
    )
    return fig


def distribution_chart(df: pd.DataFrame, col: str) -> go.Figure:
    fig = px.histogram(df, x=col, nbins=60, color_discrete_sequence=[_C["primary"]])
    fig.update_layout(
        title=f"Distribution of {col}", plot_bgcolor=_C["bg"],
        paper_bgcolor="white", height=340,
    )
    return fig
