import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src import db, drift, model_store, retrain
from src.config import CATEGORICAL_FEATURES, ID_COLUMN, TARGET
from src.preprocessing import build_pipeline

CATEGORY_VALUES = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["Fiber optic", "DSL", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "Two year", "One year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
}


def make_customers(rng, ids):
    n = len(ids)
    tenure = rng.integers(0, 73, size=n)
    monthly = rng.uniform(20, 120, size=n)
    df = pd.DataFrame({ID_COLUMN: ids})
    for feature in CATEGORICAL_FEATURES:
        df[feature] = rng.choice(CATEGORY_VALUES[feature], size=n)
    df["SeniorCitizen"] = rng.integers(0, 2, size=n)
    df["tenure"] = tenure
    df["MonthlyCharges"] = monthly
    df["TotalCharges"] = tenure * monthly
    # Churn is fully determined by Contract, so a real pipeline learns it (roc_auc ~1.0) and the champion/challenger outcome is deterministic.
    df[TARGET] = np.where(df["Contract"] == "Month-to-month", "Yes", "No")
    return df


def make_dummy_pipeline(df):
    # Always predicts the class prior, so its roc_auc on any holdout is exactly 0.5.
    X, y = retrain.split_features_target(df)
    return Pipeline([("model", DummyClassifier(strategy="prior"))]).fit(X, y)


def make_real_pipeline(df):
    X, y = retrain.split_features_target(df)
    return build_pipeline().fit(X, y)


def write_champion(paths, pipeline):
    # Written directly instead of save_model(): its 1-second version could collide with a challenger promoted in the same second.
    joblib.dump(pipeline, paths["model"])
    paths["metadata"].write_text(json.dumps({"model_version": "v1"}))


@pytest.fixture
def paths(tmp_path, monkeypatch):
    db_path = tmp_path / "predictions.db"
    training_path = tmp_path / "training_data.csv"
    labeled_path = tmp_path / "labeled_traffic.csv"
    model_path = tmp_path / "model.pkl"
    metadata_path = tmp_path / "model_metadata.json"
    archive_dir = tmp_path / "archive"

    rng = np.random.default_rng(42)
    training = make_customers(rng, [f"T{i}" for i in range(200)])
    # 10 labeled customers overlap with training to exercise deduplication
    labeled = make_customers(rng, [f"T{i}" for i in range(10)] + [f"P{i}" for i in range(50)])
    training.to_csv(training_path, index=False)
    labeled.to_csv(labeled_path, index=False)

    monkeypatch.setattr(db, "DB_PATH", db_path)
    monkeypatch.setattr(drift, "DB_PATH", db_path)
    monkeypatch.setattr(drift, "TRAINING_DATA_PATH", training_path)
    monkeypatch.setattr(retrain, "TRAINING_DATA_PATH", training_path)
    monkeypatch.setattr(drift, "current_model_version", lambda: "v1")
    monkeypatch.setattr(drift, "MIN_LOGGED_PREDICTIONS", 100)
    monkeypatch.setattr(retrain, "LABELED_TRAFFIC_PATH", labeled_path)
    monkeypatch.setattr(model_store, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(model_store, "MODEL_PATH", model_path)
    monkeypatch.setattr(model_store, "MODEL_METADATA_PATH", metadata_path)
    monkeypatch.setattr(model_store, "MODEL_ARCHIVE_DIR", archive_dir)

    db.init_db()
    result = {
        "training": training_path,
        "labeled": labeled_path,
        "model": model_path,
        "metadata": metadata_path,
        "archive": archive_dir,
        "training_df": training,
        "labeled_df": labeled,
    }
    write_champion(result, make_real_pipeline(training))
    return result


def log_traffic(df, monthly_factor=1.0, model_version="v1"):
    for row in df.itertuples(index=False):
        db.log_prediction(
            {
                "tenure": int(row.tenure),
                "MonthlyCharges": float(row.MonthlyCharges) * monthly_factor,
                "TotalCharges": float(row.TotalCharges),
            },
            0.5,
            False,
            model_version=model_version,
        )


def snapshot(paths):
    return {
        "model": paths["model"].read_bytes(),
        "metadata": paths["metadata"].read_bytes(),
        "training": paths["training"].read_bytes(),
    }


def archived_models(paths):
    return sorted(p.name for p in paths["archive"].glob("*.pkl"))


def test_no_drift_keeps_champion_and_training_data(paths):
    # Checks that with traffic identical to training data, retrain() changes neither the champion, its metadata nor the training CSV, and archives nothing.
    log_traffic(paths["training_df"])
    before = snapshot(paths)

    retrain.retrain()

    assert snapshot(paths) == before
    assert archived_models(paths) == []


def test_drift_only_for_old_model_version_keeps_champion_and_training_data(paths):
    # Checks that shifted traffic logged only by an old model version ("v0") does not trigger retraining of the current model ("v1").
    log_traffic(paths["training_df"], monthly_factor=2.0, model_version="v0")
    before = snapshot(paths)

    retrain.retrain()

    assert snapshot(paths) == before
    assert archived_models(paths) == []


def test_drift_promotes_challenger_better_than_champion(paths):
    # Checks that with drift and a dummy champion (roc_auc 0.5), the real challenger is promoted: new version, archived copy, and a training CSV without duplicates or holdout customers.
    write_champion(paths, make_dummy_pipeline(paths["training_df"]))
    log_traffic(paths["training_df"], monthly_factor=2.0)

    retrain.retrain()

    version = model_store.current_model_version()
    assert version != "v1"
    model = joblib.load(paths["model"])
    features = paths["labeled_df"].drop(columns=[ID_COLUMN, TARGET])
    assert model.predict_proba(features).shape == (len(features), 2)
    assert archived_models(paths) == [f"model_{version}.pkl"]
    metadata = json.loads(paths["metadata"].read_text())
    assert "roc_auc" in metadata["metrics"]
    assert (paths["archive"] / f"model_{version}.json").exists()

    labeled_train, holdout = retrain.load_labeled_traffic()
    saved = pd.read_csv(paths["training"])
    assert not saved[ID_COLUMN].duplicated().any()
    assert not set(saved[ID_COLUMN]) & set(holdout[ID_COLUMN])
    expected = (set(paths["training_df"][ID_COLUMN]) | set(labeled_train[ID_COLUMN])) - set(holdout[ID_COLUMN])
    assert set(saved[ID_COLUMN]) == expected


def test_drift_keeps_champion_when_challenger_is_worse(paths, monkeypatch):
    # Checks that with drift, a dummy challenger (roc_auc 0.5) loses to the real champion, so the champion, its metadata and the training CSV stay unchanged and nothing is archived.
    monkeypatch.setattr(retrain, "build_pipeline", lambda: Pipeline([("model", DummyClassifier(strategy="prior"))]))
    evaluations = []
    real_evaluate = retrain.evaluate_model

    def recording_evaluate(pipeline, X, y):
        metrics = real_evaluate(pipeline, X, y)
        evaluations.append(metrics)
        return metrics

    monkeypatch.setattr(retrain, "evaluate_model", recording_evaluate)
    log_traffic(paths["training_df"], monthly_factor=2.0)
    before = snapshot(paths)

    retrain.retrain()

    # Guards against a vacuous pass: both models must actually have been compared, with the champion ahead.
    champion_metrics, challenger_metrics = evaluations
    assert challenger_metrics["roc_auc"] == 0.5 < champion_metrics["roc_auc"]
    assert snapshot(paths) == before
    assert archived_models(paths) == []


def test_load_combined_data_removes_holdout_customers_even_if_in_training(paths):
    # Checks that holdout customers are dropped from the combined data even when they already appear in the training CSV, and that no ID is duplicated.
    labeled = paths["labeled_df"]
    holdout = labeled[labeled[ID_COLUMN].isin(["T0", "T1", "P0", "P1"])]
    new_data = labeled[~labeled[ID_COLUMN].isin(holdout[ID_COLUMN])]

    combined = retrain.load_combined_data(new_data, holdout)

    assert not combined[ID_COLUMN].duplicated().any()
    assert not set(combined[ID_COLUMN]) & set(holdout[ID_COLUMN])
    expected = (set(paths["training_df"][ID_COLUMN]) | set(new_data[ID_COLUMN])) - set(holdout[ID_COLUMN])
    assert set(combined[ID_COLUMN]) == expected


def test_load_labeled_traffic_splits_into_disjoint_stratified_reproducible_sets(paths):
    # Checks the holdout size follows HOLDOUT_SIZE, train and holdout share no customer, the holdout has both classes and the split is identical on repeated calls.
    n = len(paths["labeled_df"])

    labeled_train, holdout = retrain.load_labeled_traffic()
    labeled_train_again, holdout_again = retrain.load_labeled_traffic()

    assert len(holdout) == math.ceil(n * retrain.HOLDOUT_SIZE)
    assert len(labeled_train) == n - len(holdout)
    assert not set(labeled_train[ID_COLUMN]) & set(holdout[ID_COLUMN])
    assert set(holdout[TARGET]) == {"Yes", "No"}
    pd.testing.assert_frame_equal(labeled_train, labeled_train_again)
    pd.testing.assert_frame_equal(holdout, holdout_again)


def test_load_labeled_traffic_exits_when_file_is_missing(tmp_path, monkeypatch):
    # Checks that load_labeled_traffic() stops with SystemExit naming LABELED_TRAFFIC_PATH when no labeled traffic has been generated.
    missing = tmp_path / "missing_labeled_traffic.csv"
    monkeypatch.setattr(retrain, "LABELED_TRAFFIC_PATH", missing)

    with pytest.raises(SystemExit) as excinfo:
        retrain.load_labeled_traffic()

    assert str(missing) in str(excinfo.value)
