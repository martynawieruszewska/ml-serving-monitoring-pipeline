import httpx
import pandas as pd

from src.config import ID_COLUMN, TARGET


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
