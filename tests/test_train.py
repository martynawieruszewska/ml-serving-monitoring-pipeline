import pytest

from src import train


def test_main_exits_when_raw_data_is_missing(tmp_path, monkeypatch):
    # Checks that train.main() stops with SystemExit naming RAW_DATA_PATH when the raw CSV is missing, before reading or writing anything.
    missing = tmp_path / "missing_raw.csv"
    monkeypatch.setattr(train, "RAW_DATA_PATH", missing)

    with pytest.raises(SystemExit) as excinfo:
        train.main()

    assert str(missing) in str(excinfo.value)
