import json

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import model_store


@pytest.fixture
def paths(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    model_path = models_dir / "model.pkl"
    metadata_path = models_dir / "model_metadata.json"

    monkeypatch.setattr(model_store, "MODELS_DIR", models_dir)
    monkeypatch.setattr(model_store, "MODEL_PATH", model_path)
    monkeypatch.setattr(model_store, "MODEL_METADATA_PATH", metadata_path)
    monkeypatch.setattr(model_store, "MODEL_ARCHIVE_DIR", models_dir / "archive")

    return {"model": model_path, "metadata": metadata_path, "archive": models_dir / "archive"}


def make_fitted_pipeline():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    return Pipeline([("model", LogisticRegression())]).fit(X, y)


def test_save_model_writes_model_and_metadata_and_returns_saved_version(paths):
    # models_dir does not exist yet, so this also checks that save_model creates it.
    version = model_store.save_model(make_fitted_pipeline())

    assert paths["model"].exists()
    assert paths["metadata"].exists()
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata == {"model_version": version}


def test_load_model_returns_working_model_and_saved_version(paths):
    pipeline = make_fitted_pipeline()
    saved_version = model_store.save_model(pipeline)
    X = np.array([[0.5], [2.5]])

    model, version = model_store.load_model()

    assert version == saved_version
    np.testing.assert_allclose(model.predict_proba(X), pipeline.predict_proba(X))


def test_current_model_version_reads_version_from_metadata(paths):
    paths["metadata"].parent.mkdir(parents=True)
    paths["metadata"].write_text(json.dumps({"model_version": "20260101T000000Z"}))

    assert model_store.current_model_version() == "20260101T000000Z"


def test_save_model_archives_versioned_copy_that_predicts_like_saved_pipeline(paths):
    # Checks that save_model() also writes model_<version>.pkl to the archive dir and that the archived copy predicts the same as the saved pipeline.
    pipeline = make_fitted_pipeline()
    X = np.array([[0.5], [2.5]])

    version = model_store.save_model(pipeline)

    archived_path = paths["archive"] / f"model_{version}.pkl"
    assert archived_path.exists()
    archived = joblib.load(archived_path)
    np.testing.assert_allclose(archived.predict_proba(X), pipeline.predict_proba(X))
