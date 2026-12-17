"""FastAPI HTTP entrypoint exposing the Alcovia assistant tool layer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.auth import authenticate
from app.errors import ErrorCode, ToolError, error_response, ok_response
from app.store import DEFAULT_DATA_DIR, DEFAULT_LOG_PATH, DataStore
from app.tools import TOOL_HANDLERS, TOOL_SPECS

ERROR_CODES_DOC = {
    "forbidden": "Caller is unrecognized, mismatched with role, or lacks permission for the target student or session.",
    "not_found": "The requested tool, roadmap, or session ID does not exist.",
    "invalid_request": (
        "Missing/malformed arguments or a business-rule refusal (e.g. past/cancelled session, "
        "<12h notice, winter break, workshop conflict, >3 reschedules/month, or paused student)."
    ),
    "needs_clarification": (
        "Request lacks required detail (e.g. a date without a time, or a datetime without a timezone offset)."
    ),
}


def create_app(
    data_dir: Path = DEFAULT_DATA_DIR,
    log_path: Path = DEFAULT_LOG_PATH,
) -> FastAPI:
    """Create a configured FastAPI app bound to its own isolated DataStore."""
    store = DataStore(data_dir=data_dir, log_path=log_path)
    api = FastAPI(title="Alcovia Tool Layer", version="0.1.0")
    api.state.store = store

    @api.exception_handler(ToolError)
    async def _handle_tool_error(_request: Request, exc: ToolError) -> JSONResponse:
        return JSONResponse(status_code=200, content=error_response(exc.code, exc.message))

    @api.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content=error_response("invalid_request", f"Invalid request payload: {exc.errors()}"),
        )

    @api.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code: ErrorCode = "not_found" if exc.status_code == 404 else "invalid_request"
        return JSONResponse(
            status_code=exc.status_code,
            content=error_response(code, str(exc.detail)),
        )

    @api.get("/tools")
    async def get_tools() -> dict[str, Any]:
        return {"tools": TOOL_SPECS, "error_codes": ERROR_CODES_DOC}

    @api.post("/reset")
    async def reset_state() -> dict[str, Any]:
        store.reset()
        return ok_response({"reset": True, "now": store.now.isoformat()})

    @api.post("/tools/{tool_name}")
    async def call_tool(tool_name: str, request: Request) -> dict[str, Any]:
        handler = TOOL_HANDLERS.get(tool_name)
        if handler is None:
            raise ToolError("not_found", f"Unknown tool '{tool_name}'.")

        content_type = request.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type and media_type != "application/json" and not media_type.endswith("+json"):
            raise ToolError("invalid_request", "Unsupported Content-Type; expected 'application/json'.")

        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise ToolError("invalid_request", "Request body must be valid JSON.") from exc

        if not isinstance(body, dict):
            raise ToolError(
                "invalid_request",
                "Request body must be a JSON object with 'caller_id', 'role', and 'args'.",
            )

        raw_args = body.get("args")
        if raw_args is None:
            args: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            raise ToolError("invalid_request", "'args' must be a JSON object.")

        ctx = authenticate(store, body.get("caller_id"), body.get("role"))
        data = handler(store, ctx, args)
        return ok_response(data)

    return api


app = create_app()
