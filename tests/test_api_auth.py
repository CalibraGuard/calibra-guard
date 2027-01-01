
import pytest

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from api.auth import require_api_token
from api.config import get_api_token


VALID_TOKEN = "calibraguard-test-token-" + ("x" * 40)


def test_get_api_token_returns_environment_token(monkeypatch):
    monkeypatch.setenv("CALIBRAGUARD_API_TOKEN", VALID_TOKEN)

    assert get_api_token() == VALID_TOKEN


def test_get_api_token_rejects_missing_token(monkeypatch):
    monkeypatch.delenv("CALIBRAGUARD_API_TOKEN", raising=False)

    with pytest.raises(RuntimeError):
        get_api_token()


def test_get_api_token_rejects_short_token(monkeypatch):
    monkeypatch.setenv("CALIBRAGUARD_API_TOKEN", "short-token")

    with pytest.raises(RuntimeError):
        get_api_token()


def test_authentication_accepts_valid_token(monkeypatch):
    monkeypatch.setenv("CALIBRAGUARD_API_TOKEN", VALID_TOKEN)

    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer",
        credentials=VALID_TOKEN,
    )

    assert require_api_token(credentials) is None


def test_authentication_rejects_invalid_token(monkeypatch):
    monkeypatch.setenv("CALIBRAGUARD_API_TOKEN", VALID_TOKEN)

    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer",
        credentials="incorrect-token",
    )

    with pytest.raises(HTTPException) as exc_info:
        require_api_token(credentials)

    assert exc_info.value.status_code == 401


def test_authentication_rejects_missing_credentials(monkeypatch):
    monkeypatch.setenv("CALIBRAGUARD_API_TOKEN", VALID_TOKEN)

    with pytest.raises(HTTPException) as exc_info:
        require_api_token(None)

    assert exc_info.value.status_code == 401
