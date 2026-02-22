from __future__ import annotations

import pandas as pd


def add_time_features(df: pd.DataFrame, pickup_datetime_col: str) -> pd.DataFrame:
    dt = pd.to_datetime(df[pickup_datetime_col], utc=False, errors="coerce")
    df = df.copy()
    df["hour"] = dt.dt.hour.astype("Int64")
    df["day_of_week"] = dt.dt.dayofweek.astype("Int64")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("Int64")
    return df

