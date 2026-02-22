from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field
from starlette.responses import HTMLResponse

from app.models.predict import predict_one


router = APIRouter()
_UI_PATH = Path(__file__).resolve().parents[1] / "ui" / "index.html"


@router.get("/", response_class=HTMLResponse)
def ui() -> HTMLResponse:
    # Minimal, dependency-free UI.
    return HTMLResponse(_UI_PATH.read_text(encoding="utf-8"))


class PredictRequest(BaseModel):
    pickup_latitude: float = Field(..., ge=-90, le=90)
    pickup_longitude: float = Field(..., ge=-180, le=180)
    dropoff_latitude: float = Field(..., ge=-90, le=90)
    dropoff_longitude: float = Field(..., ge=-180, le=180)
    pickup_datetime: str
    passenger_count: int = Field(..., ge=0, le=9)


class PredictResponse(BaseModel):
    predicted_duration_seconds: float


@router.get("/health")
def health(request: Request) -> dict:
    model_loader = request.app.state.model_loader
    return {
        "status": "ok",
        "model_version": model_loader.current_version,
    }


@router.post("/predict", response_model=PredictResponse)
def predict(request_body: PredictRequest, request: Request, response: Response) -> PredictResponse:
    model_loader = request.app.state.model_loader
    drift_service = request.app.state.drift_service
    logging_service = request.app.state.logging_service

    pickup_dt = datetime.fromisoformat(request_body.pickup_datetime.replace("Z", "+00:00"))

    start = time.perf_counter()
    pred_seconds, derived = predict_one(
        model=model_loader.model,
        settings=model_loader.settings,
        feature_columns=model_loader.feature_columns,
        pickup_latitude=request_body.pickup_latitude,
        pickup_longitude=request_body.pickup_longitude,
        dropoff_latitude=request_body.dropoff_latitude,
        dropoff_longitude=request_body.dropoff_longitude,
        pickup_datetime=pickup_dt,
        passenger_count=request_body.passenger_count,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0

    drift = drift_service.update_and_check(distance_km=derived["distance_km"], hour=derived["hour"])
    if drift["warning"]:
        response.headers["X-Drift-Warning"] = "true"
        response.headers["X-Drift-Reasons"] = ",".join(drift["reasons"])
    else:
        response.headers["X-Drift-Warning"] = "false"

    logging_service.log_prediction(
        event_ts=datetime.utcnow(),
        model_version=model_loader.current_version or "unknown",
        prediction=float(pred_seconds),
        latency_ms=float(latency_ms),
        distance_km=float(derived["distance_km"]),
        hour=int(derived["hour"]),
        drift_warning=bool(drift["warning"]),
        drift_reasons=",".join(drift["reasons"]),
    )

    return PredictResponse(predicted_duration_seconds=float(pred_seconds))


@router.get("/metrics")
def metrics(request: Request) -> dict:
    logging_service = request.app.state.logging_service
    drift_service = request.app.state.drift_service

    agg = logging_service.get_aggregates()
    drift_state = drift_service.get_state()

    return {
        "predictions": agg,
        "drift": drift_state,
    }

