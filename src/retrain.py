import pandas as pd

from src.config import ID_COLUMN, LABELED_TRAFFIC_PATH, TARGET, TRAINING_DATA_PATH
from src.drift import (
    check_drift,
)
from src.model_store import save_model
from src.preprocessing import (
    build_pipeline,
)


def load_combined_data() -> pd.DataFrame:
    training = pd.read_csv(TRAINING_DATA_PATH)
    production = pd.read_csv(LABELED_TRAFFIC_PATH)

    return pd.concat([training, production], ignore_index=True).drop_duplicates(subset=[ID_COLUMN], keep="last")


def retrain():
    results = check_drift()

    if not any(results.values()):
        print("No drift detected")
        return

    df = load_combined_data()

    X = df.drop(columns=[ID_COLUMN, TARGET])
    y = df[TARGET].map({"Yes": 1, "No": 0})

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    version = save_model(pipeline)
    df.to_csv(TRAINING_DATA_PATH, index=False)
    print(f"Model retrained and saved as version {version}")


if __name__ == "__main__":
    retrain()
