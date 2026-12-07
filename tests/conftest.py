from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def client():
    if not (ROOT / "model" / "model.joblib").exists():
        from training.train import main
        main()
    from app.main import app
    with TestClient(app) as c:
        yield c
