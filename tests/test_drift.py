import numpy as np
import pandas as pd
import pytest

from src import db, drift


@pytest.fixture
def rng(tmp_path, monkeypatch):
    db_path = tmp_path / "predictions.db"
    training_path = tmp_path / "training_data.csv"

    rng = np.random.default_rng(42)
    tenure = rng.integers(0, 73, size=1000)
    monthly = rng.uniform(20, 120, size=1000)
    reference = pd.DataFrame(
        {
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": tenure * monthly,
        }
    )
    reference.to_csv(training_path, index=False)

    monkeypatch.setattr(db, "DB_PATH", db_path)
    monkeypatch.setattr(drift, "DB_PATH", db_path)
    monkeypatch.setattr(drift, "TRAINING_DATA_PATH", training_path)
    monkeypatch.setattr(drift, "current_model_version", lambda: "v1")
    monkeypatch.setattr(drift, "MIN_LOGGED_PREDICTIONS", 100)

    db.init_db()
    return rng


def log_traffic(tenure, monthly, model_version="v1"):
    for t, m in zip(tenure, monthly):
        db.log_prediction(
            {"tenure": int(t), "MonthlyCharges": float(m), "TotalCharges": float(t * m)},
            0.5,
            False,
            model_version=model_version,
        )


def test_no_drift_when_traffic_matches_training(rng):
    tenure = rng.integers(0, 73, size=500)
    monthly = rng.uniform(20, 120, size=500)
    log_traffic(tenure, monthly)

    results = drift.check_drift()

    assert not results["tenure"]
    assert not results["MonthlyCharges"]
    assert not results["TotalCharges"]


def test_drift_detected_when_monthly_charges_shift(rng):
    tenure = rng.integers(0, 73, size=500)
    monthly = rng.uniform(20, 120, size=500) * 2
    log_traffic(tenure, monthly)

    results = drift.check_drift()

    assert results["MonthlyCharges"]


def test_drift_ignores_logs_from_other_model_version(rng):
    # Shifted traffic logged by an old model must not count towards drift of the current model ("v1").
    tenure = rng.integers(0, 73, size=500)
    log_traffic(tenure, rng.uniform(20, 120, size=500) * 2, model_version="v0")
    log_traffic(tenure, rng.uniform(20, 120, size=500), model_version="v1")

    results = drift.check_drift()

    assert not results["MonthlyCharges"]


def test_check_drift_returns_empty_dict_when_current_version_has_no_logs(rng):
    tenure = rng.integers(0, 73, size=500)
    log_traffic(tenure, rng.uniform(20, 120, size=500) * 2, model_version="v0")

    results = drift.check_drift()

    assert results == {}


def test_check_drift_returns_empty_dict_below_min_logged_predictions(rng):
    # Clearly shifted traffic, but one log short of the minimum, so the KS test must not run.
    n = drift.MIN_LOGGED_PREDICTIONS - 1
    log_traffic(rng.integers(0, 73, size=n), rng.uniform(20, 120, size=n) * 2)

    results = drift.check_drift()

    assert results == {}


def test_check_drift_runs_at_exactly_min_logged_predictions(rng):
    n = drift.MIN_LOGGED_PREDICTIONS
    log_traffic(rng.integers(0, 73, size=n), rng.uniform(20, 120, size=n) * 2)

    results = drift.check_drift()

    assert results["MonthlyCharges"]


def test_load_logged_inputs_exits_without_creating_database_when_missing(tmp_path, monkeypatch):
    # Checks that a missing predictions DB gives SystemExit naming DB_PATH and is not silently created empty by sqlite3.connect.
    missing = tmp_path / "missing_predictions.db"
    monkeypatch.setattr(drift, "DB_PATH", missing)

    with pytest.raises(SystemExit) as excinfo:
        drift.load_logged_inputs("v1")

    assert str(missing) in str(excinfo.value)
    assert not missing.exists()
