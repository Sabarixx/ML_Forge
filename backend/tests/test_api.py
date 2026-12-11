import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import Base, get_db  # noqa: E402
from main import app  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_mlforge.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_check(client):
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "MLForge running"


def test_signup_login_and_auth_guard(client):
    # Protected endpoint requires JWT token
    unauth = client.get("/datasets/")
    assert unauth.status_code == 401

    # Signup creates user and returns bearer token
    signup = client.post(
        "/auth/signup",
        json={"email": "engineer@example.com", "password": "strongpassword123"},
    )
    assert signup.status_code in (200, 201)
    token = signup.json()["access_token"]
    assert token

    # Login succeeds with same credentials
    login = client.post(
        "/auth/login",
        json={"email": "engineer@example.com", "password": "strongpassword123"},
    )
    assert login.status_code == 200
    assert login.json()["access_token"]

    # Authenticated dataset listing works and starts empty
    datasets = client.get("/datasets/", headers={"Authorization": f"Bearer {token}"})
    assert datasets.status_code == 200
    assert isinstance(datasets.json(), list)
