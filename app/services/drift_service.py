from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import Settings
from app.models.model_loader import ModelLoader


@dataclass
class OnlineStats:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float | None:
        if self.n < 2:
            return None
        return self.m2 / self.n

    @property
    def std(self) -> float | None:
        v = self.variance
        if v is None:
            return None
        return math.sqrt(v)


class DriftService:
    def __init__(self, settings: Settings, *, model_loader: ModelLoader):
        self.settings = settings
        self.model_loader = model_loader

        self.training_means: dict[str, float] = {}
        self.training_stds: dict[str, float] = {}
        self.training_version: str | None = None

        self.distance_stats = OnlineStats()
        self.hour_stats = OnlineStats()
        self.last_warning: dict[str, Any] | None = None

    def load_training_stats_from_latest(self) -> None:
        stats_path = self.model_loader.current_stats_path
        if stats_path is None:
            # Fallback: try to locate from latest.json
            latest_path = self.settings.artifacts_dir / self.settings.latest_filename
            if latest_path.exists():
                latest = json.loads(latest_path.read_text())
                if latest.get("stats_path"):
                    stats_path = Path(latest["stats_path"])

        if stats_path is None or not stats_path.exists():
            self.training_means = {}
            self.training_stds = {}
            self.training_version = self.model_loader.current_version
            return

        stats = json.loads(Path(stats_path).read_text())
        self.training_means = {k: float(v) for k, v in stats.get("feature_means", {}).items() if v is not None}
        self.training_stds = {k: float(v) for k, v in stats.get("feature_stds", {}).items() if v is not None}
        self.training_version = stats.get("version") or self.model_loader.current_version

        # Reset online stats for a new model baseline
        self.distance_stats = OnlineStats()
        self.hour_stats = OnlineStats()
        self.last_warning = None

    def _check_feature(self, *, name: str, incoming: OnlineStats) -> list[str]:
        reasons: list[str] = []
        if incoming.n < 30:
            return reasons  # too little data to judge

        train_mean = self.training_means.get(name)
        train_std = self.training_stds.get(name)
        inc_std = incoming.std
        if train_mean is None or train_std is None or inc_std is None or train_std == 0.0:
            return reasons

        z = abs(incoming.mean - train_mean) / train_std
        if z > self.settings.drift_z_threshold:
            reasons.append(f"{name}_mean_z>{self.settings.drift_z_threshold:.1f}")

        ratio = inc_std / train_std if train_std > 0 else None
        if ratio is not None and (
            ratio < self.settings.drift_std_ratio_lower or ratio > self.settings.drift_std_ratio_upper
        ):
            reasons.append(f"{name}_std_ratio_outside[{self.settings.drift_std_ratio_lower},{self.settings.drift_std_ratio_upper}]")

        return reasons

    def update_and_check(self, *, distance_km: float, hour: int) -> dict[str, Any]:
        self.distance_stats.update(float(distance_km))
        self.hour_stats.update(float(hour))

        reasons: list[str] = []
        reasons += self._check_feature(name="distance_km", incoming=self.distance_stats)
        reasons += self._check_feature(name="hour", incoming=self.hour_stats)

        warning = len(reasons) > 0
        out = {
            "warning": warning,
            "reasons": reasons,
            "n": self.distance_stats.n,
            "training_version": self.training_version,
        }
        if warning:
            self.last_warning = out
        return out

    def get_state(self) -> dict[str, Any]:
        return {
            "training_version": self.training_version,
            "training_means": self.training_means,
            "training_stds": self.training_stds,
            "incoming": {
                "n": self.distance_stats.n,
                "distance_km_mean": self.distance_stats.mean,
                "distance_km_std": self.distance_stats.std,
                "hour_mean": self.hour_stats.mean,
                "hour_std": self.hour_stats.std,
            },
            "last_warning": self.last_warning,
            "thresholds": {
                "z": self.settings.drift_z_threshold,
                "std_ratio_lower": self.settings.drift_std_ratio_lower,
                "std_ratio_upper": self.settings.drift_std_ratio_upper,
            },
        }

