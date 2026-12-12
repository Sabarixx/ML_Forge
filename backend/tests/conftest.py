"""Shared pytest fixtures isolating DB, disk storage, and rate limits per test."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from config import settings
from database import Base, get_db
from main import app
from rate_limit import limiter


@pytest.fixture()
def test_env(tmp_path, monkeypatch):
    """Provide an isolated SQLite DB, upload/model folders, and FastAPI TestClient."""
    db_file = tmp_path / "test_mlforge.db"
    upload_dir = tmp_path / "datasets"
    models_dir = tmp_path / "models"
    upload_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "MODELS_DIR", models_dir)
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    limiter.reset()

    engine = create_engine(
        f"sqlite:///{db_file}", connect_args={"check_same_thread": False}
    )

    @event.listens_for(Engine, "connect")
    def _enable_fk(dbapi_connection, _record):
        if type(dbapi_connection).__module__.startswith("sqlite3"):
            cur = dbapi_connection.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield {
            "client": client,
            "engine": engine,
            "upload_dir": upload_dir,
            "models_dir": models_dir,
        }
    app.dependency_overrides.clear()
    engine.dispose()


@pytest.fixture()
def client(test_env):
    """Shortcut fixture yielding the FastAPI TestClient directly."""
    return test_env["client"]


def signup_user(client: TestClient, email: str, password: str = "strongpass123") -> str:
    """Create a user via API and return their Bearer JWT token."""
    res = client.post("/auth/signup", json={"email": email, "password": password})
    assert res.status_code == 201, res.text
    return res.json()["access_token"]
