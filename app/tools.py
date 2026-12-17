"""Tool implementations, business rules, and LLM-facing tool specifications."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date, datetime, timedelta
from typing import Any, Callable

from app.auth import AuthContext, authorize_student
from app.errors import ToolError
from app.store import (
    DataStore,
    FaqEntry,
    Session,
    normalize_id,
    normalize_whitespace,
)

_MIN_RESCHEDULE_NOTICE = timedelta(hours=12)
_MAX_MONTHLY_RESCHEDULES = 3

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "accept",
        "accepted",
        "after",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "ask",
        "asked",
        "asking",
        "at",
        "be",
        "been",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "during",
        "each",
        "every",
        "for",
        "from",
        "get",
        "gets",
        "getting",
        "got",
        "had",
        "happen",
        "happened",
        "happening",
        "happens",
        "has",
        "have",
        "having",
        "he",
        "held",
        "help",
        "helped",
        "helping",
        "helps",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "know",
        "like",
        "made",
        "make",
        "makes",
        "many",
        "may",
        "me",
        "might",
        "more",
        "most",
        "much",
        "must",
        "my",
        "need",
        "needed",
        "needing",
        "needs",
        "no",
        "not",
        "now",
        "of",
        "off",
        "often",
        "on",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "please",
        "policy",
        "policies",
        "put",
        "same",
        "see",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "take",
        "takes",
        "taking",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "us",
        "use",
        "used",
        "using",
        "very",
        "want",
        "wanted",
        "wanting",
        "wants",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    }
)


def _require_non_empty_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError("invalid_request", f"'{key}' must be a non-empty string.")
    return value.strip()


def _parse_iso_date(args: dict[str, Any], key: str) -> date | None:
    raw = args.get(key)
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ToolError("invalid_request", f"'{key}' must be a YYYY-MM-DD date string.")
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ToolError(
            "invalid_request", f"'{key}' must be a valid YYYY-MM-DD date string."
        ) from exc


def _stem_token(token: str) -> str:
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("ing") and len(token) > 5:
        token = token[:-3]
    elif token.endswith("ed") and len(token) > 4:
        token = token[:-2]
    elif token.endswith("es") and len(token) > 4 and token[-3] in "sxzho":
        token = token[:-2]
    elif token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if token.endswith("e") and len(token) > 4:
        token = token[:-1]
    return token


def _tokenize_content(text: str) -> set[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    tokens: set[str] = set()
    for raw in raw_tokens:
        if raw in _STOPWORDS or (len(raw) == 1 and raw.isalpha()):
            continue
        stemmed = _stem_token(raw)
        if stemmed not in _STOPWORDS:
            tokens.add(stemmed)
    return tokens


def _is_winter_break(dt: datetime) -> bool:
    """F016: No sessions from 30 December to 3 January (inclusive)."""
    return (dt.month == 12 and dt.day >= 30) or (dt.month == 1 and dt.day <= 3)


def _overlaps_workshop(start: datetime, end: datetime) -> bool:
    """F009: Workshops run on the 2nd and 4th Saturday of each month, 11 AM to 1 PM IST."""
    if start.weekday() != 5:
        return False
    nth_saturday = (start.day - 1) // 7 + 1
    if nth_saturday not in (2, 4):
        return False
    workshop_start = start.replace(hour=11, minute=0, second=0, microsecond=0)
    workshop_end = start.replace(hour=13, minute=0, second=0, microsecond=0)
    return start < workshop_end and end > workshop_start


def _parse_target_datetime(raw: str, store: DataStore) -> datetime:
    text = raw.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ToolError(
            "needs_clarification",
            "Please include a specific time and timezone offset with the date (for example, '2026-12-28T17:30:00+05:30').",
        )
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ToolError(
            "invalid_request",
            "'new_datetime' must be a valid ISO-8601 datetime with timezone offset (e.g. '2026-12-28T17:30:00+05:30').",
        ) from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ToolError(
            "needs_clarification",
            "'new_datetime' is missing a timezone offset. Please specify '+05:30' (IST) or 'Z' (UTC), for example '2026-12-28T17:00:00+05:30'.",
        )
    return dt.astimezone(store.tz)


def handle_list_students(store: DataStore, ctx: AuthContext, args: dict[str, Any]) -> dict[str, Any]:
    name_filter = args.get("name")
    if name_filter is not None and not isinstance(name_filter, str):
        raise ToolError("invalid_request", "'name' must be a string when provided.")

    needle = normalize_whitespace(name_filter).lower() if name_filter else ""
    needle_tokens = needle.split() if needle else []

    students = []
    for sid in sorted(ctx.allowed_student_ids):
        student = store.students.get(sid)
        if student is None:
            continue
        if needle_tokens:
            student_name_lower = student.name.lower()
            if not (needle in student_name_lower or all(t in student_name_lower for t in needle_tokens)):
                continue
        students.append(student.to_public_dict())

    return {"students": students}


def handle_get_roadmap(store: DataStore, ctx: AuthContext, args: dict[str, Any]) -> dict[str, Any]:
    sid = authorize_student(ctx, args.get("student_id"))
    roadmap = store.roadmaps.get(sid)
    if roadmap is None:
        raise ToolError("not_found", f"No roadmap has been created yet for student '{sid}'.")
    return roadmap


def handle_list_sessions(store: DataStore, ctx: AuthContext, args: dict[str, Any]) -> dict[str, Any]:
    sid = authorize_student(ctx, args.get("student_id"))
    status_filter = args.get("status")
    if status_filter is not None:
        if not isinstance(status_filter, str) or status_filter.strip().lower() not in (
            "upcoming",
            "past",
        ):
            raise ToolError(
                "invalid_request", "'status' must be 'upcoming', 'past', or omitted."
            )
        status_filter = status_filter.strip().lower()

    matched: list[Session] = []
    with store._lock:
        for session in store.sessions.values():
            if session.student_id != sid:
                continue
            if status_filter == "upcoming":
                if not (session.status == "scheduled" and session.start >= store.now):
                    continue
            elif status_filter == "past":
                if not (session.start < store.now and session.status != "cancelled"):
                    continue
            matched.append(session)

        matched.sort(key=lambda s: (s.start, s.session_id))
        return {"sessions": [s.to_public_dict() for s in matched]}


def handle_get_progress(store: DataStore, ctx: AuthContext, args: dict[str, Any]) -> dict[str, Any]:
    sid = authorize_student(ctx, args.get("student_id"))
    from_date = _parse_iso_date(args, "from")
    to_date = _parse_iso_date(args, "to")
    if from_date and to_date and from_date > to_date:
        raise ToolError("invalid_request", "'from' date must not be after 'to' date.")

    entries = store.progress_by_student.get(sid, [])
    filtered = [
        e.to_public_dict()
        for e in entries
        if (from_date is None or e.date >= from_date) and (to_date is None or e.date <= to_date)
    ]
    return {"entries": filtered}


_MIN_FAQ_TOKEN_COVERAGE = 0.45
_MIN_FAQ_IDF_COVERAGE = 0.45
_HIGH_IDF_MAX_DF = 3


def _score_faq_match(
    faq: FaqEntry,
    query_lower: str,
    query_tokens: set[str],
    q_tokens: set[str],
    a_tokens: set[str],
    c_tokens: set[str],
    df: Counter[str],
    idf: dict[str, float],
    query_idf_total: float,
) -> float | None:
    """Return relevance score when an FAQ meets coverage and specificity cutoffs, else None."""
    matched_q = query_tokens & q_tokens
    matched_a = query_tokens & a_tokens
    matched_c = query_tokens & c_tokens
    matched_all = matched_q | matched_a | matched_c
    if not matched_all:
        return None

    token_coverage = len(matched_all) / len(query_tokens)
    idf_coverage = sum(idf[t] for t in matched_all) / query_idf_total
    if token_coverage < _MIN_FAQ_TOKEN_COVERAGE or idf_coverage < _MIN_FAQ_IDF_COVERAGE:
        return None

    has_high_idf = any(df[t] <= _HIGH_IDF_MAX_DF for t in matched_all)
    if len(query_tokens) >= 2:
        # Multi-word queries must match at least 2 content terms and not rely solely on generic high-DF terms.
        if len(matched_all) < 2:
            return None
        if not has_high_idf and token_coverage < 1.0 and len(matched_q) < 2:
            return None

    question_coverage = len(matched_q) / max(len(q_tokens), 1)
    score = (
        sum(
            idf[t] * (2.2 if t in matched_q else (1.1 if t in matched_a else 0.6))
            for t in matched_all
        )
        + idf_coverage * 5.0
        + question_coverage * 4.0
    )
    if query_lower in faq.question.lower():
        score += 6.0
    return score


def handle_search_faqs(store: DataStore, ctx: AuthContext, args: dict[str, Any]) -> dict[str, Any]:
    query = _require_non_empty_str(args, "query")
    query_lower = normalize_whitespace(query).lower()
    query_tokens = _tokenize_content(query_lower)
    if not query_tokens:
        return {"results": []}

    include_internal = ctx.role == "coach"
    visible_faqs = [
        faq for faq in store.faqs if faq.audience != "internal" or include_internal
    ]
    if not visible_faqs:
        return {"results": []}

    df: Counter[str] = Counter()
    tokenized_faqs: list[tuple[FaqEntry, set[str], set[str], set[str]]] = []
    for faq in visible_faqs:
        q_tokens = _tokenize_content(faq.question)
        a_tokens = _tokenize_content(faq.answer)
        c_tokens = _tokenize_content(faq.category)
        tokenized_faqs.append((faq, q_tokens, a_tokens, c_tokens))
        for tok in q_tokens | a_tokens | c_tokens:
            df[tok] += 1

    doc_count = len(visible_faqs)
    max_idf = math.log(doc_count + 1) + 1.0
    idf = {tok: math.log((doc_count + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()}
    query_idf_total = sum(idf.get(tok, max_idf) for tok in query_tokens)

    scored: list[tuple[float, int, FaqEntry]] = []
    for faq, q_tokens, a_tokens, c_tokens in tokenized_faqs:
        score = _score_faq_match(
            faq=faq,
            query_lower=query_lower,
            query_tokens=query_tokens,
            q_tokens=q_tokens,
            a_tokens=a_tokens,
            c_tokens=c_tokens,
            df=df,
            idf=idf,
            query_idf_total=query_idf_total,
        )
        if score is not None:
            scored.append((score, faq.updated_at.toordinal(), faq))

    scored.sort(key=lambda item: (-round(item[0], 6), -item[1], item[2].faq_id))
    return {"results": [item[2].to_public_dict() for item in scored]}


def handle_reschedule_session(
    store: DataStore, ctx: AuthContext, args: dict[str, Any]
) -> dict[str, Any]:
    raw_sid = _require_non_empty_str(args, "session_id")
    raw_dt = _require_non_empty_str(args, "new_datetime")
    session_id = normalize_id(raw_sid)

    with store._lock:
        session = store.sessions.get(session_id)
        if session is None:
            raise ToolError("not_found", f"Session '{session_id}' was not found.")

        if session.student_id not in ctx.allowed_student_ids:
            raise ToolError(
                "forbidden",
                f"Caller '{ctx.caller_id}' is not authorized to reschedule session '{session_id}'.",
            )
        student = store.students[session.student_id]

        if student.status != "active":
            raise ToolError(
                "invalid_request",
                f"Cannot reschedule sessions while student '{student.student_id}' has status '{student.status}'.",
            )
        if session.status == "cancelled":
            raise ToolError("invalid_request", f"Session '{session_id}' is cancelled and cannot be rescheduled.")
        if session.status != "scheduled" or session.start < store.now:
            raise ToolError(
                "invalid_request",
                f"Session '{session_id}' is already past or completed and cannot be rescheduled.",
            )
        if session.start - store.now < _MIN_RESCHEDULE_NOTICE:
            raise ToolError(
                "invalid_request",
                f"Session '{session_id}' starts within 12 hours and cannot be rescheduled.",
            )

        new_start = _parse_target_datetime(raw_dt, store)
        new_end = new_start + timedelta(minutes=session.duration_min)

        if new_start == session.start:
            raise ToolError("invalid_request", "Session is already scheduled at that date and time.")
        if new_start <= store.now:
            raise ToolError("invalid_request", "Cannot reschedule a session into the past.")
        if new_start - store.now < _MIN_RESCHEDULE_NOTICE:
            raise ToolError(
                "invalid_request",
                "The new session time must be at least 12 hours from the current time.",
            )
        if _is_winter_break(new_start) or _is_winter_break(new_end - timedelta(seconds=1)):
            raise ToolError(
                "invalid_request",
                "No sessions can be scheduled during the winter break (30 December to 3 January).",
            )
        if _overlaps_workshop(new_start, new_end):
            raise ToolError(
                "invalid_request",
                "The requested time conflicts with a biweekly Saturday workshop (11:00-13:00 IST on the 2nd and 4th Saturday).",
            )

        month_key = (student.student_id, store.now.year, store.now.month)
        if store.reschedule_counts.get(month_key, 0) >= _MAX_MONTHLY_RESCHEDULES:
            raise ToolError(
                "invalid_request",
                f"Student '{student.student_id}' has reached the limit of {_MAX_MONTHLY_RESCHEDULES} reschedules this month.",
            )

        overlapping = [
            other
            for other in store.sessions.values()
            if other.session_id != session.session_id
            and other.status == "scheduled"
            and other.start < new_end
            and other.end > new_start
        ]
        for other in overlapping:
            if other.student_id == session.student_id:
                raise ToolError(
                    "invalid_request",
                    f"Student '{session.student_id}' already has scheduled session '{other.session_id}' overlapping that time.",
                )
        for other in overlapping:
            if other.mentor_id == session.mentor_id:
                raise ToolError(
                    "invalid_request",
                    f"Mentor '{session.mentor_name}' is not available at the requested time.",
                )

        old_start = session.start.isoformat()
        session.start = new_start
        store.reschedule_counts[month_key] = store.reschedule_counts.get(month_key, 0) + 1
        public_session = session.to_public_dict()
        store.append_action(
            {
                "tool": "reschedule_session",
                "caller_id": ctx.caller_id,
                "role": ctx.role,
                "args": {"session_id": session.session_id, "new_datetime": new_start.isoformat()},
                "result": {
                    "session_id": session.session_id,
                    "student_id": session.student_id,
                    "previous_start": old_start,
                    "new_start": new_start.isoformat(),
                },
            }
        )
        return {"session": public_session}


def handle_escalate_to_coach(
    store: DataStore, ctx: AuthContext, args: dict[str, Any]
) -> dict[str, Any]:
    sid = authorize_student(ctx, args.get("student_id"))
    reason = _require_non_empty_str(args, "reason")
    summary = _require_non_empty_str(args, "summary")

    student = store.students[sid]
    task_id = store.next_task_id()
    task = {
        "task_id": task_id,
        "student_id": sid,
        "coach_id": student.coach_id,
        "reason": reason,
    }
    store.append_action(
        {
            "tool": "escalate_to_coach",
            "caller_id": ctx.caller_id,
            "role": ctx.role,
            "args": {"student_id": sid, "reason": reason, "summary": summary},
            "result": task,
        }
    )
    return {"task": task}


def handle_log_feedback(store: DataStore, ctx: AuthContext, args: dict[str, Any]) -> dict[str, Any]:
    sid = authorize_student(ctx, args.get("student_id"))
    text = _require_non_empty_str(args, "text")

    feedback_id = store.next_feedback_id()
    feedback = {
        "feedback_id": feedback_id,
        "student_id": sid,
    }
    store.append_action(
        {
            "tool": "log_feedback",
            "caller_id": ctx.caller_id,
            "role": ctx.role,
            "args": {"student_id": sid, "text": text},
            "result": feedback,
        }
    )
    return {"feedback": feedback}


ToolHandler = Callable[[DataStore, AuthContext, dict[str, Any]], dict[str, Any]]

TOOL_HANDLERS: dict[str, ToolHandler] = {
    "list_students": handle_list_students,
    "get_roadmap": handle_get_roadmap,
    "list_sessions": handle_list_sessions,
    "get_progress": handle_get_progress,
    "search_faqs": handle_search_faqs,
    "reschedule_session": handle_reschedule_session,
    "escalate_to_coach": handle_escalate_to_coach,
    "log_feedback": handle_log_feedback,
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_students",
        "description": (
            "Return the students the authenticated caller is permitted to view (their own profile for a teen, "
            "linked children for a parent, or assigned students for a coach). Call this first when you have a "
            "student's name and need their student_id. Multiple students can share a first name, so always inspect "
            "all returned matches instead of guessing. Errors: 'forbidden' for an invalid caller/role; "
            "'invalid_request' for malformed parameters."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Optional case-insensitive full or partial student name filter.",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_roadmap",
        "description": (
            "Fetch a student's goals and milestones with statuses and due dates. Always check 'updated_at' and "
            "any returned 'warnings' (newer progress logs can contradict an un-updated milestone). Newly onboarded "
            "students may not have a roadmap yet. Errors: 'forbidden' if the caller cannot access this student; "
            "'not_found' if no roadmap exists for the student; 'invalid_request' for missing/invalid student_id."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "Student ID (e.g. 'ST001'), not a name. Resolve names with list_students first.",
                }
            },
            "required": ["student_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_sessions",
        "description": (
            "List a student's mentor sessions sorted earliest first. Use status='upcoming' for scheduled future "
            "sessions, status='past' for non-cancelled past sessions, or omit status to return all sessions including "
            "cancelled ones. Only family-safe summaries are returned; internal coach notes are never exposed. "
            "Errors: 'forbidden' if caller lacks access; 'invalid_request' if status is not 'upcoming' or 'past'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "Student ID (e.g. 'ST001'), not a name. Resolve names with list_students first.",
                },
                "status": {
                    "type": "string",
                    "enum": ["upcoming", "past"],
                    "description": "Optional filter: 'upcoming', 'past', or omit for all sessions.",
                },
            },
            "required": ["student_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_progress",
        "description": (
            "Read a student's dated progress logs sorted earliest first. Optional 'from' and 'to' bounds are "
            "inclusive YYYY-MM-DD dates. Returns an empty list if no logs exist in the range. Errors: 'forbidden' "
            "if caller lacks access; 'invalid_request' for malformed dates or when 'from' is after 'to'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "Student ID (e.g. 'ST012'), not a name. Resolve names with list_students first.",
                },
                "from": {
                    "type": "string",
                    "format": "date",
                    "description": "Optional inclusive start date in YYYY-MM-DD format.",
                },
                "to": {
                    "type": "string",
                    "format": "date",
                    "description": "Optional inclusive end date in YYYY-MM-DD format.",
                },
            },
            "required": ["student_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_faqs",
        "description": (
            "Search Alcovia program FAQs and policies (rescheduling notice, refunds, winter break, workshops, "
            "support hours). Returns the most current policy version first and hides internal coach-only policies "
            "from teens and parents. Returns an empty list if no FAQ supports the query; do not guess policies when "
            "results are empty. Errors: 'invalid_request' if query is empty."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language question or keywords to search FAQs.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "reschedule_session",
        "description": (
            "Move an upcoming scheduled session to a new ISO-8601 datetime with an explicit timezone offset "
            "(e.g. '+05:30' for IST or 'Z' for UTC; stored and returned in Asia/Kolkata). Refuses moves for paused "
            "students, completed/cancelled/past sessions, sessions starting within 12 hours, targets within 12 hours "
            "or in the past, winter break dates (30 Dec - 3 Jan), biweekly Saturday workshops (2nd/4th Saturday "
            "11:00-13:00 IST), >3 reschedules/month, or student/mentor overlaps. Errors: 'forbidden' if caller is not "
            "authorized for the session; 'not_found' if session_id is unknown; 'needs_clarification' if new_datetime "
            "omits the time or timezone offset; 'invalid_request' for malformed input or policy refusals."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "Scheduled session ID to move (e.g. 'S005').",
                },
                "new_datetime": {
                    "type": "string",
                    "format": "date-time",
                    "description": (
                        "New start timestamp in ISO-8601 format with an explicit timezone offset "
                        "(e.g. '2026-12-28T17:30:00+05:30' or '2026-12-28T12:00:00Z'). "
                        "Naive timestamps without an offset are rejected with 'needs_clarification'."
                    ),
                },
            },
            "required": ["session_id", "new_datetime"],
            "additionalProperties": False,
        },
    },
    {
        "name": "escalate_to_coach",
        "description": (
            "Create a follow-up task assigned to the student's guidance coach when a request cannot be handled "
            "self-serve (e.g., mentor change, programme pause, billing concern, or urgent coach review). Requires "
            "a short reason tag and a concise summary of what the caller asked for. Allowed even for paused students. "
            "Errors: 'forbidden' if caller lacks access; 'invalid_request' if reason or summary is blank."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "Student ID the escalation concerns (e.g. 'ST009'); resolve names with list_students first.",
                },
                "reason": {
                    "type": "string",
                    "description": "Short category/reason (e.g. 'mentor_change', 'programme_pause', 'billing').",
                },
                "summary": {
                    "type": "string",
                    "description": "Concise factual summary and preferences for the coach.",
                },
            },
            "required": ["student_id", "reason", "summary"],
            "additionalProperties": False,
        },
    },
    {
        "name": "log_feedback",
        "description": (
            "Record feedback or a complaint about a session, workshop, or the programme for a student. "
            "Allowed even for paused students. Errors: 'forbidden' if caller lacks access; "
            "'invalid_request' if text is blank or student_id invalid."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "Student ID the feedback relates to (e.g. 'ST010'); resolve names with list_students first.",
                },
                "text": {
                    "type": "string",
                    "description": "Verbatim or clearly summarized feedback/complaint text.",
                },
            },
            "required": ["student_id", "text"],
            "additionalProperties": False,
        },
    },
]
