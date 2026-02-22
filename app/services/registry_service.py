from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings


class RegistryService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.registry_path = settings.artifacts_dir / settings.registry_filename
        self.latest_path = settings.artifacts_dir / settings.latest_filename
        self.settings.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def _load_registry(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"versions": []}
        return json.loads(self.registry_path.read_text())

    def register_version(self, *, version: str, model_path: Path, stats_path: Path, metrics_path: Path) -> None:
        reg = self._load_registry()
        entry = {
            "version": version,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "model_path": str(model_path),
            "stats_path": str(stats_path),
            "metrics_path": str(metrics_path),
        }
        reg["versions"].append(entry)
        self.registry_path.write_text(json.dumps(reg, indent=2))
        self.latest_path.write_text(json.dumps(entry, indent=2))

