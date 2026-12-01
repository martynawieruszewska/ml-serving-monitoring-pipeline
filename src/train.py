import json

import pandas as pd
from sklearn.model_selection import train_test_split

from src.checks import require_file
from src.config import (
    ID_COLUMN,
    METRICS_PATH,
    PRODUCTION_DATA_PATH,
    PRODUCTION_SIZE,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REPORTS_DIR,
    SIMULATION_DIR,
    TARGET,
    TEST_SIZE,
    TRAINING_DATA_PATH,
)
from src.evaluation import evaluate_model
from src.model_store import save_model
from src.preprocessing import (
    build_pipeline,
)


def main() -> None:
    require_file(RAW_DATA_PATH, "Download it from Kaggle: blastchar/telco-customer-churn")

    df = pd.read_csv(RAW_DATA_PATH)

    df_model, df_production = train_test_split(
        df, test_size=PRODUCTION_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )

    SIMULATION_DIR.mkdir(parents=True, exist_ok=True)
    df_production.to_csv(PRODUCTION_DATA_PATH, index=False)
    df_model.to_csv(TRAINING_DATA_PATH, index=False)

    X = df_model.drop(columns=[ID_COLUMN, TARGET])
    y = df_model[TARGET].map({"Yes": 1, "No": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    metrics = evaluate_model(pipeline, X_test, y_test)
    print(metrics)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")

    version = save_model(pipeline, metrics)

    print(f"Metrics saved to {METRICS_PATH}")
    print(f"Model saved as version {version}")


if __name__ == "__main__":
    main()
