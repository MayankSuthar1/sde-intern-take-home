"""Shared pytest client and state-reset fixtures (in-process or live BASE_URL)."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture(scope="session")
def client(tmp_path_factory: pytest.TempPathFactory):
    """Provide an HTTP client targeting BASE_URL if set, else an isolated in-process app."""
    base_url = os.getenv("BASE_URL")
    if base_url:
        with httpx.Client(base_url=base_url, timeout=10.0) as live_client:
            yield live_client
        return

    log_path: Path = tmp_path_factory.mktemp("alcovia_logs") / "actions_log.jsonl"
    prev_log_env = os.environ.get("ACTIONS_LOG_PATH")
    os.environ["ACTIONS_LOG_PATH"] = str(log_path)
    try:
        app = create_app(log_path=log_path)
        with TestClient(app) as test_client:
            yield test_client
    finally:
        if prev_log_env is None:
            os.environ.pop("ACTIONS_LOG_PATH", None)
        else:
            os.environ["ACTIONS_LOG_PATH"] = prev_log_env


@pytest.fixture(autouse=True)
def reset_state(client):
    """Ensure every test starts from a clean dataset and empty actions_log.jsonl."""
    resp = client.post("/reset")
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("ok") is True
    yield
