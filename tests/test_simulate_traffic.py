import json

import httpx
import pandas as pd
import pytest

from src import simulate_traffic
from src.schemas import CustomerFeatures
from src.simulate_traffic import apply_drift, send_traffic, to_payload

TEST_URL = "http://test-api/predict"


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


def make_traffic_df():
    return pd.DataFrame(
        [
            make_raw_record(customerID="A", tenure=1, TotalCharges="29.85"),
            make_raw_record(customerID="B", tenure=24, TotalCharges="716.40"),
            make_raw_record(customerID="C", tenure=0, TotalCharges=" "),
        ]
    )


def patch_client(monkeypatch, handler):
    # Replaces httpx.Client used by simulate_traffic with a client whose requests go to handler instead of the network.
    real_client = httpx.Client
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(simulate_traffic.httpx, "Client", lambda: real_client(transport=transport))


def fake_api(requests):
    # Records each request and answers with a probability derived from tenure, so the response order can be checked.
    def handler(request):
        requests.append(request)
        tenure = json.loads(request.content)["tenure"]
        return httpx.Response(200, json={"churn_probability": tenure / 100, "churn": False})

    return handler


def test_send_traffic_posts_once_per_row_to_given_url(monkeypatch):
    requests = []
    patch_client(monkeypatch, fake_api(requests))

    send_traffic(make_traffic_df(), TEST_URL)

    assert len(requests) == 3
    for request in requests:
        assert request.method == "POST"
        assert str(request.url) == TEST_URL


def test_send_traffic_payload_has_no_id_or_target_and_numeric_total_charges(monkeypatch):
    requests = []
    patch_client(monkeypatch, fake_api(requests))

    send_traffic(make_traffic_df(), TEST_URL)

    sent = [json.loads(request.content) for request in requests]
    for body in sent:
        assert "customerID" not in body
        assert "Churn" not in body
        assert isinstance(body["TotalCharges"], float)
    assert [body["TotalCharges"] for body in sent] == [29.85, 716.40, 0.0]


def test_send_traffic_returns_probabilities_in_row_order(monkeypatch):
    patch_client(monkeypatch, fake_api([]))

    probabilities = send_traffic(make_traffic_df(), TEST_URL)

    assert probabilities == [0.01, 0.24, 0.0]


@pytest.mark.parametrize("status_code", [422, 500])
def test_send_traffic_raises_on_api_error(monkeypatch, status_code):
    patch_client(monkeypatch, lambda request: httpx.Response(status_code, json={"detail": "error"}))

    with pytest.raises(httpx.HTTPStatusError):
        send_traffic(make_traffic_df(), TEST_URL)


def test_main_exits_when_production_data_is_missing(tmp_path, monkeypatch):
    # Checks that simulate_traffic.main() stops with SystemExit naming PRODUCTION_DATA_PATH before sending any traffic.
    missing = tmp_path / "missing_production_traffic.csv"
    monkeypatch.setattr(simulate_traffic, "PRODUCTION_DATA_PATH", missing)
    monkeypatch.setattr(simulate_traffic, "LABELED_TRAFFIC_PATH", tmp_path / "labeled_traffic.csv")
    monkeypatch.setattr("sys.argv", ["simulate_traffic"])

    with pytest.raises(SystemExit) as excinfo:
        simulate_traffic.main()

    assert str(missing) in str(excinfo.value)
