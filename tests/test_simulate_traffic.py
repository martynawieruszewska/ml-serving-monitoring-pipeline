import pandas as pd

from src.schemas import CustomerFeatures
from src.simulate_traffic import apply_drift, to_payload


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


def make_raw_record(**overrides):
    # A full row as read from the raw CSV, including customerID, Churn and TotalCharges as a string.
    record = {
        "customerID": "7590-VHVEG",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": "29.85",
        "Churn": "No",
    }
    record.update(overrides)
    return record


def test_payload_drops_id_and_target_and_keeps_other_fields():
    record = make_raw_record()

    payload = to_payload(record)

    assert "customerID" not in payload
    assert "Churn" not in payload
    expected_keys = set(record) - {"customerID", "Churn"}
    assert set(payload) == expected_keys
    for key in expected_keys - {"TotalCharges"}:
        assert payload[key] == record[key]


def test_payload_converts_total_charges_string_to_float():
    payload = to_payload(make_raw_record(TotalCharges="29.85"))

    assert isinstance(payload["TotalCharges"], float)
    assert payload["TotalCharges"] == 29.85


def test_payload_converts_blank_total_charges_to_zero():
    # New customers (tenure 0) have " " as TotalCharges in the raw CSV.
    payload = to_payload(make_raw_record(tenure=0, TotalCharges=" "))

    assert payload["TotalCharges"] == 0.0


def test_payload_does_not_modify_input_record():
    record = make_raw_record()
    original = dict(record)

    to_payload(record)

    assert record == original


def test_payload_from_full_record_passes_schema_validation():
    payload = to_payload(make_raw_record())

    CustomerFeatures.model_validate(payload)
