"""Error types and canonical HTTP/JSON envelope helpers."""

from __future__ import annotations

from typing import Any, Literal

ErrorCode = Literal["forbidden", "not_found", "invalid_request", "needs_clarification"]


class ToolError(Exception):
    """Raised by auth/tool handlers to emit the standard error envelope."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message


def ok_response(data: dict[str, Any]) -> dict[str, Any]:
    """Return a success tool response envelope."""
    return {"ok": True, "data": data}


def error_response(code: ErrorCode, message: str) -> dict[str, Any]:
    """Return an error tool response envelope."""
    return {"ok": False, "error": {"code": code, "message": message}}
