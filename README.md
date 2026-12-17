# Alcovia Assistant Tool Layer

HTTP service exposing `GET /tools`, `POST /reset`, and `POST /tools/<tool_name>` with centralized role-based authorization, normalized data loading, and policy-enforced actions.

## Setup

Requires Python 3.12–3.13 and `uv`.

```bash
# Create and activate a virtual environment (uses .python-version)
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install runtime and dev dependencies from uv.lock
uv sync
```

## Running & Testing

Run commands directly in the activated `.venv`, or via `uv run` (which creates `.venv` and installs dependencies automatically):

```bash
# Start the HTTP service (port 8000)
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000

# Run the test suite (203 tests)
uv run pytest -v

# Optional: run against a live server
BASE_URL=http://127.0.0.1:8000 ACTIONS_LOG_PATH=./actions_log.jsonl uv run pytest -v
```

## Service Structure

- [`app/auth.py`](app/auth.py): Single authorization gate verifying `(caller_id, role)` against `students.json`, `parents.json`, or `coaches.json` and enforcing student-level scope.
- [`app/store.py`](app/store.py): Loads and normalizes `data/*.json` into memory using `meta.json` (`now` = `2026-12-21T10:00:00+05:30`, `Asia/Kolkata`) and appends successful actions to `actions_log.jsonl`.
- [`app/tools.py`](app/tools.py): Handlers, validation, TF-IDF FAQ retrieval, and JSON Schema (`parameters`) definitions for `GET /tools`.
- [`app/main.py`](app/main.py): FastAPI entrypoint emitting `{ "ok": true, "data": ... }` or `{ "ok": false, "error": ... }` consistently across all tool, validation, and HTTP errors.


## Test Suite

Tests live in `tests/` and cover schemas, contracts, and HTTP safety ([`test_contract_and_discovery.py`](tests/test_contract_and_discovery.py)), RBAC and privacy isolation ([`test_auth_and_privacy.py`](tests/test_auth_and_privacy.py)), read tools and data quirks ([`test_read_tools.py`](tests/test_read_tools.py)), and action policies and concurrency ([`test_actions.py`](tests/test_actions.py)).
