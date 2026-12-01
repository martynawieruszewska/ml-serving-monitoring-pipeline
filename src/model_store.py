import json
from datetime import datetime, timezone

import joblib
from sklearn.pipeline import Pipeline

from src.config import MODEL_METADATA_PATH, MODEL_PATH, MODELS_DIR


def save_model(pipeline: Pipeline) -> str:
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    with open(MODEL_METADATA_PATH, "w") as f:
        json.dump({"model_version": version}, f, indent=2)
        f.write("\n")

    return version


def current_model_version() -> str:
    with open(MODEL_METADATA_PATH) as f:
        return json.load(f)["model_version"]


def load_model() -> tuple[Pipeline, str]:
    return joblib.load(MODEL_PATH), current_model_version()
