import os
import subprocess
import sys

from src import config


def read_api_url(api_url=None):
    # Imports config in a fresh interpreter, so the module-level os.environ read happens with the given environment and the config module of this test session stays untouched.
    env = os.environ.copy()
    env.pop("API_URL", None)
    if api_url is not None:
        env["API_URL"] = api_url

    result = subprocess.run(
        [sys.executable, "-c", "from src.config import API_URL; print(API_URL)"],
        cwd=config.ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_api_url_defaults_to_localhost_without_env_variable():
    # Checks that without API_URL in the environment, config falls back to the local API address.
    assert read_api_url() == "http://127.0.0.1:8000/predict"


def test_api_url_is_read_from_env_variable():
    # Checks that API_URL set in the environment (e.g. by docker-compose) overrides the default.
    assert read_api_url("http://api:8000/predict") == "http://api:8000/predict"
