from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from flowmind.auth import TokenError, _caller_from_payload
from flowmind.server_http import RakAuthMiddleware
from flowmind.skills.localize_video import _ensure_local


def test_jwt_only_auth_middleware_enforces_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLOWMIND_AUTH_SECRET", "")
    monkeypatch.setenv("FLOWMIND_KERNEL_JWKS_URL", "https://auth.xrak.top/oauth2/jwks")

    from flowmind.config import reset_config_cache

    reset_config_cache()
    called = False
    sent: list[dict] = []

    async def app(scope, receive, send):
        nonlocal called
        called = True

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "http.request", "body": b""}

    mw = RakAuthMiddleware(app)
    asyncio.run(mw({"type": "http", "path": "/api/v1/jobs", "headers": []}, receive, send))
    assert not called
    assert sent[0]["status"] == 401


def test_caller_requires_non_empty_sub() -> None:
    with pytest.raises(TokenError):
        _caller_from_payload({"exp": 9999999999, "tid": "t1"})
    with pytest.raises(TokenError):
        _caller_from_payload({"exp": 9999999999, "tid": "t1", "sub": "   "})


def test_ensure_local_rejects_arbitrary_path_and_ssrf(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="禁止读取"):
        _ensure_local("/etc/passwd", tmp_path)
    with pytest.raises(ValueError, match="非公网"):
        _ensure_local("http://127.0.0.1/secret", tmp_path)
    with pytest.raises(ValueError, match="非公网"):
        _ensure_local("http://169.254.169.254/latest/meta-data/", tmp_path)
