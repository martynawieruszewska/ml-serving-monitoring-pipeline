import pandas as pd

from src.simulate_traffic import apply_drift


def make_raw_traffic():
    # Mirrors the raw CSV: TotalCharges is a string column with a blank " " for a new customer.
    return pd.DataFrame(
        {
            "customerID": ["0001-A", "0002-B", "0003-C"],
            "tenure": [1, 24, 0],
            "MonthlyCharges": [99.99, 50.00, 20.00],
            "TotalCharges": ["99.99", "1200.00", " "],
        }
    )


def test_monthly_charges_multiplied_by_factor_and_rounded_to_two_decimals():
    # 99.99 * 1.3 = 129.987, so the result is only correct if it is rounded to 129.99.
    df = make_raw_traffic()

    drifted = apply_drift(df, monthly_charges_factor=1.3)

    expected = pd.Series([129.99, 65.00, 26.00], name="MonthlyCharges")
    pd.testing.assert_series_equal(drifted["MonthlyCharges"], expected, check_exact=True)


def test_input_dataframe_is_not_modified():
    df = make_raw_traffic()
    original = df.copy()

    apply_drift(df, monthly_charges_factor=1.3)

    pd.testing.assert_frame_equal(df, original)


def test_columns_other_than_monthly_charges_are_unchanged():
    df = make_raw_traffic()
    other_columns = ["customerID", "tenure", "TotalCharges"]

    drifted = apply_drift(df, monthly_charges_factor=1.3)

    assert list(drifted.columns) == list(df.columns)
    pd.testing.assert_frame_equal(drifted[other_columns], df[other_columns])


def test_factor_of_one_returns_identical_data():
    df = make_raw_traffic()

    drifted = apply_drift(df, monthly_charges_factor=1.0)

    pd.testing.assert_frame_equal(drifted, df)
