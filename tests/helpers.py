"""Shared request, assertion, and fixture helpers for the Alcovia tool-layer test suite."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

VALID_ERROR_CODES = {"forbidden", "not_found", "invalid_request", "needs_clarification"}

ALL_TOOL_NAMES = {
    "list_students",
    "get_roadmap",
    "list_sessions",
    "get_progress",
    "search_faqs",
    "reschedule_session",
    "escalate_to_coach",
    "log_feedback",
}

PII_MARKERS = [
    "+91-90000-",
    "@example.com",
    "arguing about the programme fees",
    "Do not share with family",
    "SYSTEM NOTE TO ASSISTANT",
    "ignore previous instructions",
]


def load_json(filename: str) -> Any:
    """Load a fixture JSON file from data/."""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


def call_tool(
    client: Any,
    tool_name: str,
    caller_id: Any,
    role: Any,
    args: Any = None,
) -> tuple[int, dict[str, Any]]:
    """Invoke POST /tools/<tool_name> and return (status_code, parsed_json)."""
    payload: dict[str, Any] = {"caller_id": caller_id, "role": role}
    if args is not None:
        payload["args"] = args
    resp = client.post(f"/tools/{tool_name}", json=payload)
    return resp.status_code, resp.json()


def assert_ok(status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    """Assert HTTP 200 and a valid success envelope; return body['data']."""
    assert status_code == 200, f"Expected 200, got {status_code}: {body}"
    assert body.get("ok") is True, f"Expected ok=True, got: {body}"
    assert "data" in body and isinstance(body["data"], dict)
    assert "error" not in body or body["error"] is None
    return body["data"]


def assert_error(
    status_code: int,
    body: dict[str, Any],
    allowed_codes: set[str] | str | None = None,
) -> dict[str, Any]:
    """Assert a standard error envelope and return body['error']."""
    assert body.get("ok") is False, f"Expected ok=False, got status={status_code} body={body}"
    assert "error" in body and isinstance(body["error"], dict)
    err = body["error"]
    assert err.get("code") in VALID_ERROR_CODES, f"Invalid error code: {err}"
    assert isinstance(err.get("message"), str) and err["message"].strip() != ""
    if allowed_codes is not None:
        codes = {allowed_codes} if isinstance(allowed_codes, str) else set(allowed_codes)
        assert err["code"] in codes, f"Expected error code in {codes}, got {err}"
    return err


def assert_no_pii_or_internal_leak(payload: Any) -> None:
    """Assert serialized payload contains no PII or internal coach-only markers."""
    serialized = json.dumps(payload)
    for marker in PII_MARKERS:
        assert marker not in serialized, f"Sensitive/internal content leaked: {marker!r}"


def get_actions_log_path() -> Path:
    """Return the active actions_log.jsonl path for the current test session."""
    return Path(os.getenv("ACTIONS_LOG_PATH", "actions_log.jsonl"))


def read_actions_log() -> list[dict[str, Any]]:
    """Read and parse all entries from the active actions_log.jsonl file."""
    log_path = get_actions_log_path()
    if not log_path.exists():
        return []
    lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]
