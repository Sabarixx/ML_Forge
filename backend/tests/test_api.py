"""Authentication, security header, CORS, config, and rate-limit tests."""

from datetime import datetime, timedelta, timezone

import pytest
from jose import jwt

from config import _resolve_secret_key, settings
from rate_limit import limiter
from tests.conftest import signup_user


def test_health_check_and_security_headers(client):
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["status"] == "MLForge running"
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_production_rejects_missing_or_weak_secret_key(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        _resolve_secret_key("production")

    monkeypatch.setenv("SECRET_KEY", "fallback-insecure-secret")
    with pytest.raises(RuntimeError):
        _resolve_secret_key("production")


def test_signup_validation_and_case_insensitive_deduplication(client):
    weak = client.post(
        "/auth/signup", json={"email": "weak@example.com", "password": "short"}
    )
    assert weak.status_code == 422

    too_long = client.post(
        "/auth/signup",
        json={"email": "long@example.com", "password": "a" * 80},
    )
    assert too_long.status_code == 422

    token = signup_user(client, "Engineer@Example.com", "strongpass123")
    assert token

    duplicate = client.post(
        "/auth/signup",
        json={"email": "  engineer@example.com ", "password": "strongpass123"},
    )
    assert duplicate.status_code == 400
    assert duplicate.json()["detail"] == "Email already registered"


def test_login_oauth_token_and_me_profile(client):
    signup_user(client, "alice@example.com", "strongpass123")

    # JSON login works and sets Cache-Control: no-store
    login = client.post(
        "/auth/login", json={"email": "ALICE@example.com", "password": "strongpass123"}
    )
    assert login.status_code == 200
    assert login.headers["cache-control"] == "no-store"
    token = login.json()["access_token"]

    # Wrong password and unknown user return identical uniform 401 message
    wrong_pw = client.post(
        "/auth/login", json={"email": "alice@example.com", "password": "wrongpassword"}
    )
    unknown_email = client.post(
        "/auth/login", json={"email": "missing@example.com", "password": "wrongpassword"}
    )
    assert wrong_pw.status_code == 401
    assert unknown_email.status_code == 401
    assert wrong_pw.json()["detail"] == unknown_email.json()["detail"] == "Invalid credentials"

    # OAuth2 password form flow for Swagger UI Authorize works
    oauth = client.post(
        "/auth/token",
        data={"username": "alice@example.com", "password": "strongpass123"},
    )
    assert oauth.status_code == 200
    assert oauth.json()["access_token"]

    # /auth/me resolves current user cleanly
    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"

    # Expired token fails with 401
    expired = jwt.encode(
        {
            "sub": "alice@example.com",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
        },
        settings.SECRET_KEY,
        algorithm=settings.ALGORITHM,
    )
    me_expired = client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert me_expired.status_code == 401


def test_cors_blocks_unlisted_origin(client):
    allowed = client.get(
        "/",
        headers={"Origin": "http://127.0.0.1:5500"},
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:5500"
    assert allowed.headers.get("access-control-allow-credentials") == "true"

    blocked = client.get("/", headers={"Origin": "https://evil-site.example"})
    assert "access-control-allow-origin" not in blocked.headers


def test_mounted_same_origin_frontend_serves_html(client):
    res = client.get("/app/")
    assert res.status_code == 200
    assert "MLForge" in res.text


def test_auth_rate_limiting(client, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    limiter.reset()

    for idx in range(25):
        res = client.post(
            "/auth/login",
            json={"email": f"user{idx}@example.com", "password": "wrong"},
        )
        assert res.status_code == 401

    throttled = client.post(
        "/auth/login",
        json={"email": "user99@example.com", "password": "wrong"},
    )
    assert throttled.status_code == 429
    assert "retry-after" in throttled.headers
