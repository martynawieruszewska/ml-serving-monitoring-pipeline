from pathlib import Path


def require_file(path: Path, hint: str) -> None:
    if not path.exists():
        raise SystemExit(f"{path} not found. {hint}")
