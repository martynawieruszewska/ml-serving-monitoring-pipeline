import pandas as pd
from sklearn.model_selection import train_test_split

from src.checks import require_file
from src.config import HOLDOUT_SIZE, ID_COLUMN, LABELED_TRAFFIC_PATH, RANDOM_STATE, TARGET, TRAINING_DATA_PATH
from src.drift import (
    check_drift,
)
from src.evaluation import evaluate_model
from src.model_store import load_model, save_model
from src.preprocessing import (
    build_pipeline,
)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[ID_COLUMN, TARGET])
    y = df[TARGET].map({"Yes": 1, "No": 0})
    return X, y


def load_labeled_traffic() -> tuple[pd.DataFrame, pd.DataFrame]:
    require_file(LABELED_TRAFFIC_PATH, "Generate labeled traffic first: python -m src.simulate_traffic")

    labeled = pd.read_csv(LABELED_TRAFFIC_PATH)
    return train_test_split(labeled, test_size=HOLDOUT_SIZE, stratify=labeled[TARGET], random_state=RANDOM_STATE)


def load_combined_data(new_data: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    training = pd.read_csv(TRAINING_DATA_PATH)
    combined = pd.concat([training, new_data], ignore_index=True).drop_duplicates(subset=[ID_COLUMN], keep="last")
    return combined[~combined[ID_COLUMN].isin(holdout[ID_COLUMN])]


def retrain():
    results = check_drift()

    if not any(results.values()):
        print("No drift detected")
        return

    labeled_train, holdout = load_labeled_traffic()
    df = load_combined_data(labeled_train, holdout)

    X, y = split_features_target(df)
    challenger = build_pipeline()
    challenger.fit(X, y)

    champion, champion_version = load_model()
    X_holdout, y_holdout = split_features_target(holdout)
    champion_metrics = evaluate_model(champion, X_holdout, y_holdout)
    challenger_metrics = evaluate_model(challenger, X_holdout, y_holdout)

    print(f"Champion {champion_version}: {champion_metrics}")
    print(f"Challenger: {challenger_metrics}")

    if challenger_metrics["roc_auc"] < champion_metrics["roc_auc"]:
        print("Challenger is worse than champion, keeping the current model")
        return

    version = save_model(challenger, challenger_metrics)
    df.to_csv(TRAINING_DATA_PATH, index=False)
    print(f"Challenger promoted to production as version {version}")


if __name__ == "__main__":
    retrain()
