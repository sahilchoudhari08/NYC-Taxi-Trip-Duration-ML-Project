# NYC Taxi Trip Duration — Production-style ML Service

End-to-end regression service: train a model on NYC taxi data, serve predictions via FastAPI, log to SQLite, and monitor drift. Structured for a realistic ML lifecycle (versioning, rolling retrain simulation, Docker).

## Highlights (resume-friendly)

- **No data leakage** — Time-based train/test split; no future or target-derived features.
- **Feature parity** — Single feature pipeline used in both training and serving (Haversine distance, hour, day, weekend, passengers).
- **Model versioning & registry** — Versioned artifacts, `latest` pointer, training stats for drift baseline.
- **Observability** — Request logging (SQLite), latency tracking, drift detection (distance/hour vs training distribution), `/metrics` endpoint.
- **Rolling retrain simulation** — Day-by-day retraining with configurable date range; updates registry.
- **Deployable** — Dockerized FastAPI app; thin HTML UI at `/` for demo.

## Requirements

- **Python 3.11**
- Dataset: [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration) — place `train.csv` as `data/NYC.csv` (or set `--data-path`).

## Quick start (try in ~2 min)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m app.models.train --data-path data/NYC.csv --max-rows 200000
uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000/** (demo UI) or hit `/health`, `/predict`, `/metrics`.

## Project layout

```
app/
  api/routes.py       # /, /health, /predict, /metrics
  config.py           # Settings (split, model, drift thresholds)
  main.py             # FastAPI app wiring
  features/           # Haversine + time features; single build_features() for train & serve
  models/             # train, predict, model_loader
  services/           # logging (SQLite), drift, registry, retrain_service
  ui/index.html       # Thin demo UI (no framework)
artifacts/            # Created by training: models/, stats/, metrics/, registry, latest.json, predictions.sqlite
data/NYC.csv          # Your dataset
```

## Train (time-based split)

Writes versioned model + stats + metrics under `artifacts/` and updates `artifacts/latest.json`.

```bash
python -m app.models.train --data-path data/NYC.csv
```

Faster smoke test:

```bash
python -m app.models.train --data-path data/NYC.csv --max-rows 200000
```

## Run the API

```bash
uvicorn app.main:app --reload
```

| What | Where |
|------|--------|
| Demo UI | http://127.0.0.1:8000/ |
| OpenAPI docs | http://127.0.0.1:8000/docs |
| Health | `GET /health` — status + model version |
| Predict | `POST /predict` — JSON body (lat/lon, pickup_datetime, passenger_count) |
| Metrics | `GET /metrics` — prediction aggregates + drift state |

Example predict request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pickup_latitude":40.77,"pickup_longitude":-73.98,"dropoff_latitude":40.76,"dropoff_longitude":-73.96,"pickup_datetime":"2016-03-14T17:24:55","passenger_count":1}'
```

Response: `{"predicted_duration_seconds": <float>}`. If drift is detected, response headers include `X-Drift-Warning` and `X-Drift-Reasons`.

## Logging & drift

- **SQLite**: `artifacts/predictions.sqlite` — table `prediction_logs` (timestamp, model_version, prediction, latency_ms, distance_km, hour, drift_warning, drift_reasons).
- **Drift**: Incoming request distribution (distance_km, hour) is compared to training mean/std; configurable z-score and std-ratio thresholds in `app/config.py`. Warnings surface in headers and `/metrics`.

## Rolling retraining (simulation)

Simulates retraining every 24 hours over a date range; each run produces a new version and updates the registry.

```bash
python -m app.services.retrain_service --data-path data/NYC.csv --start-date 2016-03-01 --end-date 2016-03-07
```

With a row cap for speed:

```bash
python -m app.services.retrain_service --data-path data/NYC.csv --start-date 2016-03-01 --end-date 2016-03-07 --max-rows 200000
```

## Docker

**Requires a trained model first:** ensure `artifacts/` contains at least one run (e.g. run `train` above). `data/NYC.csv` is not copied into the image (see `.dockerignore`).

```bash
python -m app.models.train --data-path data/NYC.csv --max-rows 200000
docker build -t nyc-taxi-duration .
docker run --rm -p 8000:8000 nyc-taxi-duration
```

Then open http://127.0.0.1:8000/ or call the API as above.
