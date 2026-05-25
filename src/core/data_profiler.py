import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataSchema:
    date_columns: list = field(default_factory=list)
    metric_columns: list = field(default_factory=list)
    dimension_columns: list = field(default_factory=list)
    id_columns: list = field(default_factory=list)
    primary_date: Optional[str] = None
    primary_metric: Optional[str] = None
    primary_entity_id: Optional[str] = None

    @property
    def has_time_series(self) -> bool:
        return bool(self.date_columns) and bool(self.metric_columns)

    @property
    def has_cohort_data(self) -> bool:
        return bool(self.id_columns) and bool(self.date_columns)


class DataProfiler:
    _ID_HINTS = {"id", "key", "uuid", "guid", "ref", "no", "num", "code", "user", "customer", "order"}
    _DATE_HINTS = {"date", "time", "day", "month", "year", "week", "period", "dt", "ts",
                   "timestamp", "created", "updated", "at"}
    _METRIC_HINTS = {"amount", "revenue", "sales", "price", "value", "total", "count",
                     "volume", "qty", "quantity", "rate", "score", "mrr", "ltv"}

    def profile(self, df: pd.DataFrame) -> DataSchema:
        schema = DataSchema()
        for col in df.columns:
            role = self._detect_role(df, col)
            getattr(schema, f"{role}_columns", []).append(col)

        schema.primary_date = self._pick_primary(df, schema.date_columns, self._DATE_HINTS)
        schema.primary_metric = self._pick_primary_metric(df, schema.metric_columns)
        schema.primary_entity_id = schema.id_columns[0] if schema.id_columns else None
        return schema

    def _detect_role(self, df: pd.DataFrame, col: str) -> str:
        series = df[col]
        col_lower = col.lower()
        n = max(len(series), 1)
        cardinality_ratio = series.nunique() / n

        if self._is_date(series, col_lower):
            return "date"

        if pd.api.types.is_numeric_dtype(series):
            if any(h in col_lower for h in self._ID_HINTS) and cardinality_ratio > 0.8:
                return "id"
            if cardinality_ratio < 0.05:
                return "dimension"
            return "metric"

        if pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
            if cardinality_ratio > 0.7:
                return "id"
            return "dimension"

        return "metric"

    def _is_date(self, series: pd.Series, col_lower: str) -> bool:
        if any(h in col_lower for h in self._DATE_HINTS):
            return True
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        if pd.api.types.is_object_dtype(series):
            try:
                pd.to_datetime(series.dropna().head(20), format="mixed")
                return True
            except (ValueError, TypeError):
                pass
        return False

    def _pick_primary(self, df: pd.DataFrame, candidates: list, hints: set) -> Optional[str]:
        if not candidates:
            return None
        for hint in hints:
            for col in candidates:
                if hint in col.lower():
                    return col
        return candidates[0]

    def _pick_primary_metric(self, df: pd.DataFrame, candidates: list) -> Optional[str]:
        if not candidates:
            return None
        for hint in self._METRIC_HINTS:
            for col in candidates:
                if hint in col.lower():
                    return col
        variances = {c: df[c].var() for c in candidates if df[c].notna().any()}
        return max(variances, key=variances.get) if variances else candidates[0]
