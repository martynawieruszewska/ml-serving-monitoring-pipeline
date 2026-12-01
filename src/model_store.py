import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from src.checks import require_file
from src.config import MODEL_ARCHIVE_DIR, MODEL_METADATA_PATH, MODEL_PATH, MODELS_DIR


def write_json(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def save_model(pipeline: Pipeline, metrics: dict) -> str:
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    metadata = {"model_version": version, "metrics": metrics}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(pipeline, MODEL_ARCHIVE_DIR / f"model_{version}.pkl")
    write_json(MODEL_METADATA_PATH, metadata)
    write_json(MODEL_ARCHIVE_DIR / f"model_{version}.json", metadata)

    return version


def current_model_version() -> str:
    require_file(MODEL_METADATA_PATH, "Train a model first: python -m src.train")

    with open(MODEL_METADATA_PATH) as f:
        return json.load(f)["model_version"]


def load_model() -> tuple[Pipeline, str]:
    require_file(MODEL_PATH, "Train a model first: python -m src.train")

    return joblib.load(MODEL_PATH), current_model_version()
