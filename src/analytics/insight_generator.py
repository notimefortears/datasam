import pandas as pd
import numpy as np
from typing import Optional


class InsightGenerator:
    """Rule-based business narrative engine — no API key required."""

    def generate(
        self,
        df: pd.DataFrame,
        anomaly_result=None,
        forecast_result=None,
        cohort_result=None,
        metric_col: Optional[str] = None,
        date_col: Optional[str] = None,
    ) -> str:
        sections = [
            self._overview(df, metric_col),
        ]
        if anomaly_result:
            sections.append(self._anomaly(anomaly_result, df, metric_col, date_col))
        if forecast_result:
            sections.append(self._forecast(forecast_result, metric_col))
        if cohort_result:
            sections.append(self._cohort(cohort_result))
        sections.append(self._recommendations(anomaly_result, forecast_result, cohort_result))
        return "\n\n---\n\n".join(sections)

    # ── sections ───────────────────────────────────────────────────────────────

    def _overview(self, df: pd.DataFrame, metric_col: Optional[str]) -> str:
        completeness = (1 - df.isnull().mean().mean()) * 100
        lines = [
            "## Executive Summary",
            f"The dataset contains **{len(df):,} records** across **{len(df.columns)} dimensions** "
            f"with a data completeness of **{completeness:.1f}%**.",
        ]
        if metric_col and metric_col in df.columns:
            s = df[metric_col].dropna()
            cv = s.std() / (s.mean() + 1e-9) * 100
            variability = (
                "**high variability** — expect significant fluctuations" if cv > 50
                else "**moderate variability** — relatively predictable behaviour" if cv > 20
                else "**low variability** — very consistent data"
            )
            lines.append(
                f"The primary metric **{metric_col}** totals **{s.sum():,.2f}** "
                f"(mean {s.mean():,.2f}, median {s.median():,.2f}). "
                f"Coefficient of variation: {cv:.1f}% — indicating {variability}."
            )
        return "\n".join(lines)

    def _anomaly(self, result, df, metric_col, date_col) -> str:
        pct = result.anomaly_rate * 100
        lines = [
            "## Anomaly Detection",
            f"The ensemble detector (Isolation Forest + Z-score + IQR) flagged "
            f"**{result.anomaly_count} records ({pct:.1f}%)** as statistical outliers.",
        ]
        if result.anomaly_count > 0 and metric_col and date_col:
            anom = result.df[result.df[result.anomaly_col]].copy()
            if date_col in anom.columns and metric_col in anom.columns:
                anom[date_col] = pd.to_datetime(anom[date_col])
                top = anom.nlargest(1, result.score_col).iloc[0]
                lines.append(
                    f"Highest-scoring anomaly: **{str(top[date_col])[:10]}** — "
                    f"{metric_col} = **{top[metric_col]:,.2f}**."
                )
        quality = (
            "The low rate suggests **excellent data quality and stable operations**." if pct < 2
            else "The anomaly rate is within **normal operational bounds** (2–8%)." if pct < 8
            else "The elevated rate warrants **immediate investigation** into data quality and process stability."
        )
        lines.append(quality)
        return "\n".join(lines)

    def _forecast(self, result, metric_col: Optional[str]) -> str:
        last_hist = float(result.historical.iloc[-1])
        last_pred = float(result.forecast.iloc[-1])
        change_pct = (last_pred - last_hist) / (abs(last_hist) + 1e-9) * 100
        arrow = "▲" if change_pct > 0 else "▼"
        trend_msg = {
            "up": "an **upward trend** — growth momentum is strong",
            "down": "a **downward trend** — potential challenges require attention",
            "stable": "a **stable trend** — consistent performance expected",
        }
        confidence = (
            "**High confidence** (MAPE < 10%)" if result.mape < 10
            else "**Moderate confidence** (MAPE 10–25%)" if result.mape < 25
            else "**Limited confidence** — high volatility makes precise prediction difficult"
        )
        return "\n".join([
            "## Forecasting Outlook",
            f"The **{result.method}** model projects "
            + trend_msg.get(result.trend_direction, "an uncertain trend")
            + f" over the next forecast period.",
            f"Projected end-period {metric_col or 'value'}: **{last_pred:,.2f}** "
            f"({arrow} {abs(change_pct):.1f}% vs. last observed). {confidence}.",
        ])

    def _cohort(self, result) -> str:
        med = result.median_retention_by_period
        lines = [
            "## Cohort & Retention Analysis",
            f"Analysed **{len(result.cohort_sizes)} monthly cohorts**.",
        ]
        if len(med) > 1:
            m1 = med.iloc[1]
            quality = "strong" if m1 > 40 else "average" if m1 > 20 else "weak"
            lines.append(f"Median Month-1 retention: **{m1:.1f}%** — **{quality}** early engagement.")
        if len(med) > 3:
            m3 = med.iloc[3]
            m1 = med.iloc[1] if len(med) > 1 else m3
            decay = (m1 - m3) / (m1 + 1e-9) * 100
            assessment = (
                "concerning churn rate — early intervention recommended" if decay > 50
                else "typical SaaS churn curve" if decay > 25
                else "exceptional long-term retention"
            )
            lines.append(
                f"Median Month-3 retention: **{m3:.1f}%** "
                f"({decay:.0f}% decay vs. Month-1 — {assessment})."
            )
        return "\n".join(lines)

    def _recommendations(self, anomaly_result, forecast_result, cohort_result) -> str:
        recs = []
        if anomaly_result and anomaly_result.anomaly_rate > 0.05:
            recs.append(
                "**Investigate flagged anomalies** — cross-reference with operational events "
                "(promotions, outages, policy changes) to determine root cause."
            )
        if forecast_result:
            if forecast_result.trend_direction == "down":
                recs.append(
                    "**Address declining trend** — run causal analysis to determine whether "
                    "the drop is seasonal, market-driven, or operational."
                )
            elif forecast_result.trend_direction == "up":
                recs.append(
                    "**Scale for growth** — ensure operational capacity matches projected demand."
                )
        if cohort_result and len(cohort_result.median_retention_by_period) > 1:
            if cohort_result.median_retention_by_period.iloc[1] < 30:
                recs.append(
                    "**Improve early retention** — Month-1 drop-off is high. "
                    "Focus on onboarding UX and early engagement triggers."
                )
        recs += [
            "**Establish a monitoring cadence** — schedule weekly anomaly scans and monthly cohort reviews.",
            "**Enrich with external signals** — seasonality calendars, competitor benchmarks, "
            "and macro indicators will improve forecast accuracy.",
        ]
        numbered = "\n".join(f"{i+1}. {r}" for i, r in enumerate(recs))
        return f"## Strategic Recommendations\n\n{numbered}"
