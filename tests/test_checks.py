import pytest

from src.checks import require_file


def test_require_file_does_nothing_for_existing_file(tmp_path):
    # Checks that an existing file passes the check without raising.
    path = tmp_path / "exists.csv"
    path.write_text("a,b\n")

    require_file(path, "should not be shown")


def test_require_file_exits_with_path_and_hint_for_missing_file(tmp_path):
    # Checks that a missing file raises SystemExit whose message names both the path and the hint.
    path = tmp_path / "missing.csv"

    with pytest.raises(SystemExit) as excinfo:
        require_file(path, "Run python -m src.train first.")

    message = str(excinfo.value)
    assert str(path) in message
    assert "Run python -m src.train first." in message
