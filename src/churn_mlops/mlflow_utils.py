"""Shared MLflow configuration helpers.

Both the training pipeline and the serving API need to point at the same
MLflow tracking store. Centralizing the URI resolution here means the two
can't silently drift out of sync (see: api.py used to skip the relative-path
resolution that train.py did, which meant the API could point at the wrong
mlflow.db depending on the current working directory it was started from).
"""

from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def resolve_tracking_uri(tracking_uri: str) -> str:
    """Resolve a (possibly relative) MLflow tracking URI against the project root.

    A relative sqlite path like `sqlite:///mlflow.db` means something
    different depending on the current working directory the process was
    started from (a local shell, Docker, Airflow, uvicorn...). Resolving it
    against the project root makes it consistent no matter where the process
    is launched from.
    """

    if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith(
        "sqlite:////"
    ):
        db_path = PROJECT_ROOT / tracking_uri.removeprefix("sqlite:///")
        # SQLite will not create missing parent directories (e.g. a fresh
        # clone has no mlruns/ yet), so make sure it exists.
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path}"

    return tracking_uri


def set_tracking_uri_from_config(mlflow_config: dict) -> str:
    """Resolve and set the MLflow tracking URI from a config dict.

    Returns the resolved URI (useful for logging).
    """

    resolved_uri = resolve_tracking_uri(mlflow_config["tracking_uri"])
    mlflow.set_tracking_uri(resolved_uri)
    return resolved_uri
