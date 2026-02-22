from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Data
    data_path: Path = Path("data/NYC.csv")
    pickup_datetime_col: str = "pickup_datetime"
    target_col: str = "trip_duration"

    # Split strategy (time-based)
    test_days: int = 14

    # Features
    include_raw_coordinates: bool = True

    # Model hyperparameters (RandomForestRegressor)
    rf_n_estimators: int = 200
    rf_max_depth: int | None = 20
    rf_min_samples_leaf: int = 1
    rf_random_state: int = 42
    rf_n_jobs: int = -1

    # Artifacts / registry
    artifacts_dir: Path = Path("artifacts")
    models_dirname: str = "models"
    stats_dirname: str = "stats"
    metrics_dirname: str = "metrics"
    registry_filename: str = "registry.json"
    latest_filename: str = "latest.json"

    # SQLite logging
    sqlite_path: Path = Path("artifacts/predictions.sqlite")

    # Drift detection (simple z-score / std ratio thresholds)
    drift_z_threshold: float = 3.0
    drift_std_ratio_lower: float = 0.5
    drift_std_ratio_upper: float = 2.0


SETTINGS = Settings()

