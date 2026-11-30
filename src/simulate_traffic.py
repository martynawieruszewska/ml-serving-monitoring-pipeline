import argparse

import httpx
import pandas as pd

from src.config import API_URL, ID_COLUMN, LABELED_TRAFFIC_PATH, PRODUCTION_DATA_PATH, TARGET, THRESHOLD


def apply_drift(df: pd.DataFrame, monthly_charges_factor: float) -> pd.DataFrame:

    df = df.copy()
    df["MonthlyCharges"] = (df["MonthlyCharges"] * monthly_charges_factor).round(2)

    return df


def to_payload(record: dict) -> dict:
    payload = {key: value for key, value in record.items() if key not in (ID_COLUMN, TARGET)}

    total_charges = str(payload["TotalCharges"]).strip()
    payload["TotalCharges"] = float(total_charges) if total_charges else 0.0

    return payload


def send_traffic(df: pd.DataFrame, url: str) -> list[float]:
    probabilities = []

    with httpx.Client() as client:
        for record in df.to_dict("records"):
            response = client.post(url, json=to_payload(record))
            response.raise_for_status()
            probabilities.append(response.json()["churn_probability"])

    return probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send simulated production traffic to the prediction API.")
    parser.add_argument("--drift-factor", type=float, default=1.0, help="multiplier for MonthlyCharges, 1.0 = no drift")
    parser.add_argument("--limit", type=int, default=None, help="number of rows to send, default: all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not PRODUCTION_DATA_PATH.exists():
        raise SystemExit(f"{PRODUCTION_DATA_PATH} not found. Run python -m src.train first.")

    traffic = pd.read_csv(PRODUCTION_DATA_PATH)
    if args.limit is not None:
        traffic = traffic.head(args.limit)
    traffic = apply_drift(traffic, args.drift_factor)

    try:
        probabilities = send_traffic(traffic, API_URL)
    except httpx.ConnectError:
        raise SystemExit(f"Cannot connect to the API at {API_URL}. Start it with: uvicorn src.api:app")

    traffic.to_csv(LABELED_TRAFFIC_PATH, index=False)

    probabilities = pd.Series(probabilities)
    print(f"Sent {len(probabilities)} requests (drift factor {args.drift_factor})")
    print(f"Mean churn probability: {probabilities.mean():.4f}")
    print(f"Predicted churn rate: {(probabilities >= THRESHOLD).mean():.1%}")
    print(f"Labeled traffic saved to {LABELED_TRAFFIC_PATH}")


if __name__ == "__main__":
    main()
