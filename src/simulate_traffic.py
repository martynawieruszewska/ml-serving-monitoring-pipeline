import pandas as pd


def apply_drift(df: pd.DataFrame, monthly_charges_factor: float) -> pd.DataFrame:

    df = df.copy()
    df["MonthlyCharges"] = (df["MonthlyCharges"] * monthly_charges_factor).round(2)

    return df
