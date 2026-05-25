import pandas as pd
import numpy as np
from dataclasses import dataclass
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy import stats

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import SETTINGS

_ANOMALY_COL = "is_anomaly"
_SCORE_COL = "anomaly_score"
_VOTES_COL = "anomaly_votes"


@dataclass
class AnomalyResult:
    df: pd.DataFrame
    anomaly_col: str = _ANOMALY_COL
    score_col: str = _SCORE_COL
    votes_col: str = _VOTES_COL
    anomaly_count: int = 0
    anomaly_rate: float = 0.0


class AnomalyDetector:
    """Ensemble of Isolation Forest + Z-score + IQR. Flags records where ≥2 methods agree."""

    def detect(self, df: pd.DataFrame, columns: list) -> AnomalyResult:
        result_df = df.copy()
        feature_df = df[columns].select_dtypes(include="number").dropna()

        if len(feature_df) < 10:
            result_df[_ANOMALY_COL] = False
            result_df[_SCORE_COL] = 0.0
            result_df[_VOTES_COL] = 0
            return AnomalyResult(df=result_df)

        scaler = StandardScaler()
        X = scaler.fit_transform(feature_df)

        votes = np.zeros(len(feature_df))

        # Method 1 — Isolation Forest
        iso = IsolationForest(
            contamination=SETTINGS.anomaly_contamination, random_state=42, n_jobs=-1
        )
        iso_pred = iso.fit_predict(X)
        iso_scores = -iso.score_samples(X)
        votes += (iso_pred == -1).astype(float)

        # Method 2 — Z-score (max across columns)
        z = np.abs(stats.zscore(X, axis=0))
        votes += (z.max(axis=1) > SETTINGS.z_score_threshold).astype(float)

        # Method 3 — IQR (any column outside fence)
        for i in range(X.shape[1]):
            q1, q3 = np.percentile(X[:, i], 25), np.percentile(X[:, i], 75)
            iqr = q3 - q1
            votes += (
                (X[:, i] < q1 - SETTINGS.iqr_multiplier * iqr)
                | (X[:, i] > q3 + SETTINGS.iqr_multiplier * iqr)
            ).astype(float)

        is_anomaly = votes >= 2
        max_iso = iso_scores.max() + 1e-9
        combined_score = (iso_scores / max_iso + z.max(axis=1) / (z.max() + 1e-9)) / 2

        result_df[_ANOMALY_COL] = False
        result_df[_SCORE_COL] = 0.0
        result_df[_VOTES_COL] = 0
        result_df.loc[feature_df.index, _ANOMALY_COL] = is_anomaly
        result_df.loc[feature_df.index, _SCORE_COL] = combined_score
        result_df.loc[feature_df.index, _VOTES_COL] = votes.astype(int)

        n_anom = int(is_anomaly.sum())
        return AnomalyResult(
            df=result_df,
            anomaly_count=n_anom,
            anomaly_rate=n_anom / len(feature_df),
        )
