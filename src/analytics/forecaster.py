import pandas as pd
import numpy as np
from dataclasses import dataclass
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import SETTINGS


@dataclass
class ForecastResult:
    historical: pd.Series
    forecast: pd.Series
    lower_ci: pd.Series
    upper_ci: pd.Series
    method: str
    mape: float
    trend_direction: str  # 'up' | 'down' | 'stable'


class TimeSeriesForecaster:
    """Fits Holt-Winters and ARIMA; picks the model with lower holdout MAPE."""

    def forecast(self, ts: pd.Series, periods: int = None) -> ForecastResult:
        if periods is None:
            periods = SETTINGS.forecast_periods

        ts = ts.dropna().sort_index()
        if len(ts) < 6:
            return self._naive(ts, periods)

        holdout = max(min(int(len(ts) * 0.2), periods), 1)
        train = ts.iloc[:-holdout]
        test = ts.iloc[-holdout:]

        candidates = {}
        for name, fn in [("Holt-Winters", self._holt_winters), ("ARIMA", self._arima)]:
            try:
                candidates[name] = fn(train, test, ts, periods)
            except Exception:
                pass

        if not candidates:
            return self._naive(ts, periods)

        return min(candidates.values(), key=lambda r: r.mape)

    # ── private helpers ────────────────────────────────────────────────────────

    def _holt_winters(self, train, test, full_ts, periods) -> ForecastResult:
        n = len(full_ts)
        sp = 12 if n >= 24 else 4 if n >= 8 else None
        trend = "add" if n >= 4 else None
        seasonal = "add" if sp and n >= sp * 2 else None

        def _fit(series):
            return ExponentialSmoothing(
                series, trend=trend, seasonal=seasonal,
                seasonal_periods=sp, damped_trend=bool(trend),
            ).fit(optimized=True, use_brute=False)

        val_fc = _fit(train).forecast(len(test))
        mape = _mape(test.values, val_fc.values)

        full_model = _fit(full_ts)
        pred = full_model.forecast(periods)
        resid_std = full_model.resid.std()
        return ForecastResult(
            historical=full_ts, forecast=pred,
            lower_ci=pred - 1.96 * resid_std,
            upper_ci=pred + 1.96 * resid_std,
            method="Holt-Winters", mape=mape,
            trend_direction=_trend(full_ts),
        )

    def _arima(self, train, test, full_ts, periods) -> ForecastResult:
        best_aic, best_order = np.inf, (1, 1, 1)
        for p, d, q in [(1, 1, 1), (0, 1, 1), (1, 1, 0), (2, 1, 1)]:
            try:
                m = SARIMAX(train, order=(p, d, q), trend="c").fit(disp=False, maxiter=100)
                if m.aic < best_aic:
                    best_aic, best_order = m.aic, (p, d, q)
            except Exception:
                pass

        val_model = SARIMAX(train, order=best_order, trend="c").fit(disp=False, maxiter=100)
        val_fc = val_model.forecast(len(test))
        mape = _mape(test.values, val_fc.values)

        full_model = SARIMAX(full_ts, order=best_order, trend="c").fit(disp=False, maxiter=100)
        fc = full_model.get_forecast(periods)
        ci = fc.conf_int(alpha=0.05)
        return ForecastResult(
            historical=full_ts, forecast=fc.predicted_mean,
            lower_ci=ci.iloc[:, 0], upper_ci=ci.iloc[:, 1],
            method="ARIMA", mape=mape,
            trend_direction=_trend(full_ts),
        )

    def _naive(self, ts, periods) -> ForecastResult:
        freq = pd.infer_freq(ts.index) or "D"
        idx = pd.date_range(ts.index[-1], periods=periods + 1, freq=freq)[1:]
        pred = pd.Series(ts.iloc[-1], index=idx)
        std = ts.std()
        return ForecastResult(
            historical=ts, forecast=pred,
            lower_ci=pred - 1.96 * std, upper_ci=pred + 1.96 * std,
            method="Naive", mape=0.0, trend_direction=_trend(ts),
        )


def _mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = actual != 0
    if not mask.any():
        return np.inf
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def _trend(ts: pd.Series) -> str:
    if len(ts) < 3:
        return "stable"
    x = np.arange(len(ts))
    slope = np.polyfit(x, ts.values.astype(float), 1)[0]
    pct = abs(slope * len(ts)) / (abs(ts.mean()) + 1e-9)
    if pct < 0.05:
        return "stable"
    return "up" if slope > 0 else "down"
