import json
import sqlite3

import pandas as pd
from scipy.stats import ks_2samp

from src.checks import require_file
from src.config import DB_PATH, DRIFT_P_VALUE_THRESHOLD, MIN_LOGGED_PREDICTIONS, NUMERIC_FEATURES, TRAINING_DATA_PATH
from src.model_store import current_model_version
from src.preprocessing import clean_data


def load_logged_inputs(model_version: str) -> pd.DataFrame:
    require_file(DB_PATH, "Start the API (uvicorn src.api:app) and send traffic first: python -m src.simulate_traffic")

    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT
                input_json
            FROM predictions
            WHERE model_version = ?
            """,
            (model_version,),
        ).fetchall()

    records = [json.loads(row[0]) for row in rows]
    return pd.DataFrame(records)


def check_drift() -> dict:
    model_version = current_model_version()
    logged = load_logged_inputs(model_version)

    if len(logged) < MIN_LOGGED_PREDICTIONS:
        print(
            f"Only {len(logged)} predictions logged for model {model_version}, "
            f"need at least {MIN_LOGGED_PREDICTIONS} to check drift. If you just retrained, restart the API."
        )
        return {}

    reference = clean_data(pd.read_csv(TRAINING_DATA_PATH))

    results = {}

    for feature in NUMERIC_FEATURES:
        _, p_value = ks_2samp(reference[feature], logged[feature])
        drift = bool(p_value < DRIFT_P_VALUE_THRESHOLD)
        results[feature] = drift

        if drift:
            print(f"drift detected in feature {feature} (p={p_value:.4f})")
        else:
            print(f"no drift in feature {feature} (p={p_value:.4f})")

    return results


if __name__ == "__main__":
    check_drift()
