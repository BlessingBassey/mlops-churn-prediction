# churn-mlops

An end-to-end MLOps project for **customer churn prediction**: a model is trained
and versioned with MLflow, served through a FastAPI inference API, packaged with
Docker, orchestrated with Airflow, monitored for data drift, and tested and built
automatically in CI.

The focus is the engineering around the model: reproducible training, a model
registry with automatic promotion, a containerised service, scheduled pipelines and
monitoring.

## Architecture

```
 data/01_raw/churn.csv
          │
          ▼
 ┌───────────────────┐   metrics, params, model    ┌──────────────────────────┐
 │ Training          │ ──────────────────────────▶ │ MLflow tracking + model  │
 │ scripts/train.py  │                             │ registry (SQLite)        │
 └───────────────────┘                             └────────────┬─────────────┘
          │  promotes new version to the                        │ models:/churn_pipeline@champion
          │  "champion" alias only if it beats the current one  ▼
          │                                       ┌──────────────────────────┐
          │ reference feature distribution        │ FastAPI inference API    │
          ▼                                       │ /health  /predict        │
 data/03_processed/reference_features.csv         └────────────┬─────────────┘
          │                                                    │ logs every request's inputs
          ▼                                                    ▼
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ Drift monitoring (scripts/check_drift.py): per-feature KS test,         │
 │ reference vs. logged production inputs                                  │
 └─────────────────────────────────────────────────────────────────────────┘

 Airflow DAGs schedule the training pipeline and the daily drift check.
 GitHub Actions lints, tests and builds the Docker image on every push.
```

## What is in it

- **Training** (`src/churn_mlops/train.py`): a scikit-learn pipeline (preprocessing + `RandomForestClassifier`) with a train/validation/test split. Parameters, metrics and the model are logged to MLflow and registered as `churn_pipeline`.
- **Model promotion**: a new model version gets the `champion` alias only if its test ROC-AUC beats the current champion. The API always loads `models:/churn_pipeline@champion`.
- **Inference API** (`src/churn_mlops/api.py`): FastAPI with a validated request schema, `/health` and `/predict`. The model is loaded lazily on the first request and cached.
- **Drift monitoring** (`src/churn_mlops/monitoring.py`, `scripts/check_drift.py`): the API logs incoming features, and a two-sample Kolmogorov-Smirnov test per feature compares them with the training distribution. Only input drift is covered, not label drift or performance decay.
- **Orchestration** (`dags/`): an Airflow DAG for the training pipeline and one for scheduled drift checks.
- **Docker**: one image for both the training job and the API, run as a non-root user with a health check, and a Compose file that trains first and then serves.
- **CI** (`.github/workflows/ci.yml`): Ruff and Pytest, then a Docker build with a container smoke test. On pushes, the image is published to GitHub Container Registry.
- **Tests** (`tests/`): data loading, features, prediction, the API (model mocked) and drift detection.

Typical results on the included dataset (RandomForest, 200 trees): test accuracy about 0.93 and test ROC-AUC about 0.98.

**Dataset.** `data/01_raw/churn.csv` has 2,000 rows, 8 numeric features (already standardised) and a binary `churn` label. *[Add the dataset source or state that it is synthetic.]*

## Quick start with Docker

Requires Docker with Compose. From a fresh clone:

```bash
docker compose up --build
```

This builds the image, runs the **trainer** (trains the model and registers it as the champion), then starts the **API** on http://localhost:8000. Interactive API docs are at http://localhost:8000/docs.

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 0.25, "tenure": -1.17, "monthly_charges": 0.07, "total_charges": -0.89,
       "support_calls": 1.47, "contract_length": -1.81, "usage_score": 1.13,
       "payment_delay": -2.52}'
```

Run a drift check after sending some requests:

```bash
docker compose run --rm api python scripts/check_drift.py
```

State (models, MLflow database and artifacts, pipeline outputs) is kept in Docker volumes. Use `docker compose down -v` to reset everything.

## Run locally without Docker

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync                                                    # create the environment
uv run scripts/train.py                                    # 1. train and register the model
uv run uvicorn churn_mlops.api:app --reload --port 8000    # 2. serve it
```

Training must run first: the API loads the registered champion model from MLflow.

Other commands:

```bash
uv run scripts/evaluate.py     # score the raw dataset with the saved model
uv run scripts/check_drift.py  # drift check on logged API requests
uv run pytest                  # tests
uv run ruff check .            # lint
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse experiments
```

## Airflow (optional, local demo)

```bash
docker compose -f docker-compose.airflow.yml up
```

Airflow runs on http://localhost:8080 with the demo login `admin` / `admin`. **These credentials are for a local demo only; never reuse them on a shared or public deployment.** The DAGs are `customer_churn_ml_pipeline` (training, on demand) and `customer_churn_drift_monitoring` (daily).

## Project structure

```
.
├── src/churn_mlops/     # Installable package: data, features, train, predict, api, monitoring
├── scripts/             # Thin entry points: train, evaluate, check_drift
├── dags/                # Airflow DAGs: training pipeline and drift monitoring
├── tests/               # Pytest suite
├── config/config.yaml   # Paths, hyperparameters, MLflow and monitoring settings
├── data/                # 01_raw (committed), 02_interim … 04_predictions (generated)
├── notebooks/           # Exploration, importing from src/
├── Dockerfile           # Image for training and serving
├── docker-compose.yml   # trainer -> api
├── docker-compose.airflow.yml   # local Airflow demo
└── .github/workflows/   # CI: lint, test, Docker build and publish
```

## Credits

The project layout (`src/` package, thin scripts, notebooks importing from the package,
numbered data folders, uv-based tooling) follows the
[ML project template](https://github.com/Future-Proof-DS/mlops-project-structure-for-data-scientists)
from the [MLOps for Data Scientists](https://futureproofds.com/blog/mlops-for-data-scientists)
course by Andres Vourakis (MIT licence). The template ships the structure with stubs for
the ML code. The data pipeline, model training and registry promotion, FastAPI service,
Docker and Compose setup, Airflow DAGs, drift monitoring, tests and CI in this repository were added on top of it.

## Licence

MIT. See [LICENSE](LICENSE).
