from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import SETTINGS, Settings
from app.models.train import train_and_evaluate_on_df


def simulate_rolling_retrain(
    *,
    settings: Settings,
    data_path: Path,
    start_date: str | None = None,
    end_date: str | None = None,
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    df_full = pd.read_csv(data_path, nrows=max_rows)
    df_full[settings.pickup_datetime_col] = pd.to_datetime(df_full[settings.pickup_datetime_col], errors="coerce")
    df_full = df_full.dropna(subset=[settings.pickup_datetime_col, settings.target_col])
    df_full = df_full.sort_values(settings.pickup_datetime_col)

    min_dt = df_full[settings.pickup_datetime_col].min().normalize()
    max_dt = df_full[settings.pickup_datetime_col].max().normalize()

    if start_date:
        min_dt = pd.to_datetime(start_date).normalize()
    if end_date:
        max_dt = pd.to_datetime(end_date).normalize()

    metrics_all: list[dict[str, Any]] = []
    current = min_dt + timedelta(days=settings.test_days + 1)
    while current <= max_dt:
        # Train with the same split rule, but using data up to 'current' to simulate "available so far".
        end = current + timedelta(days=1)
        df_slice = df_full[df_full[settings.pickup_datetime_col] < end]
        metrics = train_and_evaluate_on_df(settings, df_slice)
        metrics["simulated_train_end"] = end.isoformat()
        metrics_all.append(metrics)

        current += timedelta(days=1)

    return metrics_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate rolling retraining every 24h.")
    parser.add_argument("--data-path", type=str, default=str(SETTINGS.data_path))
    parser.add_argument("--start-date", type=str, default=None, help="YYYY-MM-DD (optional)")
    parser.add_argument("--end-date", type=str, default=None, help="YYYY-MM-DD (optional)")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap for faster simulation")
    args = parser.parse_args()

    out = simulate_rolling_retrain(
        settings=SETTINGS,
        data_path=Path(args.data_path),
        start_date=args.start_date,
        end_date=args.end_date,
        max_rows=args.max_rows,
    )
    print(json.dumps(out[-3:], indent=2))
    print(f"trained_versions={len(out)}")


if __name__ == "__main__":
    main()

