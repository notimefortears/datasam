from dataclasses import dataclass


@dataclass
class AppSettings:
    app_title: str = "DataSam · Smart Analytics Engine"
    anomaly_contamination: float = 0.05
    forecast_periods: int = 30
    min_cohort_size: int = 5
    z_score_threshold: float = 3.0
    iqr_multiplier: float = 1.5


SETTINGS = AppSettings()
