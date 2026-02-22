from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from app.config import Settings


@dataclass
class LoadedModel:
    model: Any
    feature_columns: list[str]
    version: str
    stats_path: Path | None = None


class ModelLoader:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: Any | None = None
        self.feature_columns: list[str] | None = None
        self.current_version: str | None = None
        self.current_stats_path: Path | None = None

    def _latest_path(self) -> Path:
        return self.settings.artifacts_dir / self.settings.latest_filename

    def load_latest_or_raise(self) -> LoadedModel:
        latest_path = self._latest_path()
        if not latest_path.exists():
            raise RuntimeError(
                f"No latest model found at {latest_path}. Train first: python -m app.models.train"
            )

        latest = json.loads(latest_path.read_text())
        model_path = Path(latest["model_path"])
        stats_path = Path(latest.get("stats_path")) if latest.get("stats_path") else None

        payload = joblib.load(model_path)
        self.model = payload["model"]
        self.feature_columns = payload.get("feature_columns")
        self.current_version = payload.get("version") or latest.get("version")
        self.current_stats_path = stats_path

        return LoadedModel(
            model=self.model,
            feature_columns=self.feature_columns or [],
            version=self.current_version or "unknown",
            stats_path=self.current_stats_path,
        )

