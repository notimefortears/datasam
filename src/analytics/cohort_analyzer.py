import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import SETTINGS


@dataclass
class CohortResult:
    retention_matrix: pd.DataFrame
    retention_pct: pd.DataFrame
    cohort_sizes: pd.Series
    avg_ltv_curve: pd.Series
    median_retention_by_period: pd.Series


class CohortAnalyzer:
    """Monthly cohort retention + optional cumulative LTV analysis."""

    def analyze(
        self,
        df: pd.DataFrame,
        user_col: str,
        date_col: str,
        value_col: Optional[str] = None,
    ) -> CohortResult:
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        first = (
            df.groupby(user_col)[date_col]
            .min()
            .reset_index()
            .rename(columns={date_col: "cohort_date"})
        )
        first["cohort"] = first["cohort_date"].dt.to_period("M")

        df = df.merge(first[[user_col, "cohort"]], on=user_col)
        df["order_period"] = df[date_col].dt.to_period("M")
        df["period_number"] = (df["order_period"] - df["cohort"]).apply(
            lambda x: x.n if hasattr(x, "n") else int(x)
        )
        df = df[df["period_number"] >= 0]

        sizes = first.groupby("cohort").size()
        valid_cohorts = sizes[sizes >= SETTINGS.min_cohort_size].index
        df = df[df["cohort"].isin(valid_cohorts)]
        sizes = sizes[valid_cohorts]

        retention = (
            df.groupby(["cohort", "period_number"])[user_col]
            .nunique()
            .unstack(fill_value=0)
        )
        retention_pct = retention.divide(sizes, axis=0) * 100

        ltv = pd.Series(dtype=float)
        if value_col and value_col in df.columns:
            total = (
                df.groupby(["cohort", "period_number"])[value_col]
                .sum()
                .unstack(fill_value=0)
                .cumsum(axis=1)
            )
            ltv = total.divide(sizes, axis=0).mean()

        return CohortResult(
            retention_matrix=retention,
            retention_pct=retention_pct,
            cohort_sizes=sizes,
            avg_ltv_curve=ltv,
            median_retention_by_period=retention_pct.median(),
        )
