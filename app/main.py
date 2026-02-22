from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router
from app.services.logging_service import LoggingService
from app.models.model_loader import ModelLoader
from app.services.drift_service import DriftService
from app.config import SETTINGS


def create_app() -> FastAPI:
    app = FastAPI(title="NYC Taxi Trip Duration Regressor", version="0.1.0")

    model_loader = ModelLoader(SETTINGS)
    drift_service = DriftService(SETTINGS, model_loader=model_loader)
    logging_service = LoggingService(SETTINGS)

    app.state.model_loader = model_loader
    app.state.drift_service = drift_service
    app.state.logging_service = logging_service

    @app.on_event("startup")
    def _startup() -> None:
        logging_service.init_db()
        model_loader.load_latest_or_raise()
        drift_service.load_training_stats_from_latest()

    app.include_router(router)
    return app


app = create_app()

