from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from app.config import Settings
from app.features.build import build_features


def predict_one(
    *,
    model: Any,
    settings: Settings,
    feature_columns: list[str] | None = None,
    pickup_latitude: float,
    pickup_longitude: float,
    dropoff_latitude: float,
    dropoff_longitude: float,
    pickup_datetime: datetime,
    passenger_count: int,
) -> tuple[float, dict[str, Any]]:
    df = pd.DataFrame(
        [
            {
                "pickup_latitude": pickup_latitude,
                "pickup_longitude": pickup_longitude,
                "dropoff_latitude": dropoff_latitude,
                "dropoff_longitude": dropoff_longitude,
                settings.pickup_datetime_col: pickup_datetime.isoformat(sep=" "),
                "passenger_count": passenger_count,
            }
        ]
    )

    X = build_features(df, settings)
    # Inference-time NA fallback: if anything is missing, return a conservative baseline.
    if len(X) != 1:
        return 600.0, {"distance_km": 0.0, "hour": int(pickup_datetime.hour)}

    cols = feature_columns
    if cols is None and hasattr(model, "feature_names_in_"):
        cols = list(getattr(model, "feature_names_in_"))
    if cols:
        # Add any missing columns as zeros, then reorder.
        for c in cols:
            if c not in X.columns:
                X[c] = 0.0
        X = X[cols]

    pred = float(model.predict(X)[0])

    return pred, {"distance_km": float(X.iloc[0]["distance_km"]), "hour": int(X.iloc[0]["hour"])}

