from __future__ import annotations

import math
from typing import Any

import pandas as pd

from app.config import Settings
from app.features.geospatial import haversine_km
from app.features.time_features import add_time_features


FEATURE_COLUMNS = [
    "distance_km",
    "hour",
    "day_of_week",
    "is_weekend",
    "passenger_count",
]

COORD_COLUMNS = [
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
]


def build_features(df_raw: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    df = df_raw.copy()

    df = add_time_features(df, settings.pickup_datetime_col)
    df["passenger_count"] = pd.to_numeric(df["passenger_count"], errors="coerce")

    for c in COORD_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["distance_km"] = haversine_km(
        pickup_lat=df["pickup_latitude"].to_numpy(dtype=float),
        pickup_lng=df["pickup_longitude"].to_numpy(dtype=float),
        dropoff_lat=df["dropoff_latitude"].to_numpy(dtype=float),
        dropoff_lng=df["dropoff_longitude"].to_numpy(dtype=float),
    )

    base_cols = FEATURE_COLUMNS.copy()
    if settings.include_raw_coordinates:
        base_cols.extend(COORD_COLUMNS)

    X = df[base_cols].copy()

    # Minimal NA strategy: drop rows with missing required fields.
    X = X.dropna(axis=0)
    X.columns = [str(c) for c in X.columns]
    # Make sklearn-friendly numeric dtypes (avoid pandas nullable Int64).
    X = X.astype(float)
    return X


def training_stats(X: pd.DataFrame) -> dict[str, Any]:
    means = X.mean(numeric_only=True).to_dict()
    stds = X.std(numeric_only=True, ddof=0).to_dict()
    # Avoid zeros and NaNs in JSON; downstream drift checker treats missing as "cannot evaluate".
    cleaned_stds: dict[str, Any] = {}
    for k, v in stds.items():
        fv = float(v) if v is not None else None
        if fv is None or math.isnan(fv) or fv == 0.0:
            cleaned_stds[k] = None
        else:
            cleaned_stds[k] = fv

    return {"feature_means": {k: float(v) for k, v in means.items()}, "feature_stds": cleaned_stds}

