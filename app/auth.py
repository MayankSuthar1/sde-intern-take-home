"""Centralized caller authentication and row-level student authorization."""

from __future__ import annotations

from dataclasses import dataclass
import re

from app.errors import ToolError
from app.store import DataStore, normalize_id

VALID_ROLES = frozenset({"teen", "parent", "coach"})
_STUDENT_ID_RE = re.compile(r"^ST\d+$")


@dataclass(frozen=True)
class AuthContext:
    """Verified identity and allowed student scope for a single tool call."""

    caller_id: str
    role: str
    allowed_student_ids: frozenset[str]


def authenticate(store: DataStore, caller_id: object, role: object) -> AuthContext:
    """Validate (caller_id, role) against the store and resolve allowed students."""
    if not isinstance(caller_id, str) or not caller_id.strip():
        raise ToolError("invalid_request", "'caller_id' must be a non-empty string.")
    if not isinstance(role, str) or not role.strip():
        raise ToolError("invalid_request", "'role' must be one of 'teen', 'parent', or 'coach'.")

    normalized_role = role.strip().lower()
    if normalized_role not in VALID_ROLES:
        raise ToolError("invalid_request", "'role' must be one of 'teen', 'parent', or 'coach'.")

    cid = normalize_id(caller_id)

    if normalized_role == "teen":
        if cid not in store.students:
            raise ToolError("forbidden", f"Caller '{cid}' is not recognized for role 'teen'.")
        allowed = frozenset({cid})
    elif normalized_role == "parent":
        parent = store.parents.get(cid)
        if parent is None:
            raise ToolError("forbidden", f"Caller '{cid}' is not recognized for role 'parent'.")
        allowed = parent.student_ids
    else:
        coach = store.coaches.get(cid)
        if coach is None:
            raise ToolError("forbidden", f"Caller '{cid}' is not recognized for role 'coach'.")
        allowed = coach.student_ids

    return AuthContext(caller_id=cid, role=normalized_role, allowed_student_ids=allowed)


def authorize_student(ctx: AuthContext, student_id: object) -> str:
    """Ensure student_id is valid and within the caller's authorized scope."""
    if not isinstance(student_id, str) or not student_id.strip():
        raise ToolError("invalid_request", "'student_id' must be a non-empty string.")

    sid = normalize_id(student_id)
    if not _STUDENT_ID_RE.fullmatch(sid):
        raise ToolError(
            "invalid_request",
            f"'{student_id.strip()}' is not a valid student_id (expected e.g. 'ST001'). "
            "Call list_students first to resolve a student's name to a student_id.",
        )
    if sid not in ctx.allowed_student_ids:
        raise ToolError(
            "forbidden",
            f"Caller '{ctx.caller_id}' ({ctx.role}) is not allowed to access student '{sid}'.",
        )
    return sid
