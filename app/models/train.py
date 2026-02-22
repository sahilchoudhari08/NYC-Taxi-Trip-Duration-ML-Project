from __future__ import annotations

import json
import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.config import Settings, SETTINGS
from app.features.build import build_features, training_stats
from app.services.registry_service import RegistryService


def _utc_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _settings_for_json(settings: Settings) -> dict[str, Any]:
    raw = asdict(settings)
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, Path):
            out[k] = str(v)
        else:
            out[k] = v
    return out


def _ensure_dirs(settings: Settings) -> dict[str, Path]:
    base = settings.artifacts_dir
    models_dir = base / settings.models_dirname
    stats_dir = base / settings.stats_dirname
    metrics_dir = base / settings.metrics_dirname
    for d in (base, models_dir, stats_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)
    return {"base": base, "models": models_dir, "stats": stats_dir, "metrics": metrics_dir}


def train_and_evaluate_on_df(settings: Settings, df: pd.DataFrame) -> dict[str, Any]:
    df[settings.pickup_datetime_col] = pd.to_datetime(df[settings.pickup_datetime_col], errors="coerce")
    df = df.dropna(subset=[settings.pickup_datetime_col, settings.target_col])
    df = df.sort_values(settings.pickup_datetime_col).reset_index(drop=True)

    cutoff = df[settings.pickup_datetime_col].max() - timedelta(days=settings.test_days)
    train_df = df[df[settings.pickup_datetime_col] < cutoff]
    test_df = df[df[settings.pickup_datetime_col] >= cutoff]

    X_train = build_features(train_df, settings)
    y_train = pd.to_numeric(train_df.loc[X_train.index, settings.target_col], errors="coerce").astype(float)
    X_test = build_features(test_df, settings)
    y_test = pd.to_numeric(test_df.loc[X_test.index, settings.target_col], errors="coerce").astype(float)

    model = RandomForestRegressor(
        n_estimators=settings.rf_n_estimators,
        max_depth=settings.rf_max_depth,
        min_samples_leaf=settings.rf_min_samples_leaf,
        random_state=settings.rf_random_state,
        n_jobs=settings.rf_n_jobs,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse**0.5
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    dirs = _ensure_dirs(settings)
    version = _utc_ts()
    model_path = dirs["models"] / f"model_{version}.joblib"
    stats_path = dirs["stats"] / f"stats_{version}.json"
    metrics_path = dirs["metrics"] / f"metrics_{version}.json"

    settings_json = _settings_for_json(settings)
    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X_train.columns),
            "settings": settings_json,
            "version": version,
        },
        model_path,
    )

    stats = training_stats(X_train[["distance_km", "hour"]].copy())
    stats["version"] = version
    stats["cutoff_datetime"] = cutoff.isoformat()
    stats["train_rows"] = int(len(X_train))
    stats["test_rows"] = int(len(X_test))
    stats_path.write_text(json.dumps(stats, indent=2))

    metrics = {
        "version": version,
        "cutoff_datetime": cutoff.isoformat(),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "settings": settings_json,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))

    registry = RegistryService(settings)
    registry.register_version(
        version=version,
        model_path=model_path,
        stats_path=stats_path,
        metrics_path=metrics_path,
    )

    return metrics


def train_and_evaluate(settings: Settings, data_path: Path | None = None) -> dict[str, Any]:
    data_path = data_path or settings.data_path
    df = pd.read_csv(data_path)
    return train_and_evaluate_on_df(settings, df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a RandomForest model (time-based split).")
    parser.add_argument("--data-path", type=str, default=str(SETTINGS.data_path))
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap for faster local runs")
    args = parser.parse_args()

    df = pd.read_csv(Path(args.data_path), nrows=args.max_rows)
    metrics = train_and_evaluate_on_df(SETTINGS, df)
    print(json.dumps(metrics, indent=2))

