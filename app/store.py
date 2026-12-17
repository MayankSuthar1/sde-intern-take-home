"""In-memory normalized data store and append-only action log persistence."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "actions_log.jsonl"

_CONTRADICTION_MARKERS = (
    "still pending",
    "not submitted",
    "not completed",
    "incomplete",
    "not done",
    "not started",
)


def normalize_id(raw: str) -> str:
    """Normalize entity identifiers (handles stray whitespace and lowercase IDs)."""
    return raw.strip().upper()


def normalize_whitespace(text: str) -> str:
    """Collapse internal whitespace and strip outer whitespace."""
    return " ".join(text.split())


def clean_student_name(raw: str) -> str:
    """Trim extraneous whitespace and fix all-lowercase student names."""
    cleaned = normalize_whitespace(raw)
    if cleaned.islower():
        return cleaned.title()
    return cleaned


def parse_flexible_date(raw: str) -> date:
    """Parse YYYY-MM-DD or DD/MM/YYYY into a date object."""
    text = raw.strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        return datetime.strptime(text, "%d/%m/%Y").date()


def parse_aware_datetime(raw: str, tz: ZoneInfo) -> datetime:
    """Parse an ISO-8601 datetime string and convert/attach the target timezone."""
    dt = datetime.fromisoformat(raw.strip())
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


@dataclass(frozen=True)
class Student:
    student_id: str
    name: str
    grade: int
    coach_id: str
    parent_ids: tuple[str, ...]
    status: str
    joined_on: date

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "student_id": self.student_id,
            "name": self.name,
            "grade": self.grade,
            "coach_id": self.coach_id,
            "status": self.status,
        }


@dataclass(frozen=True)
class Parent:
    parent_id: str
    name: str
    student_ids: frozenset[str]


@dataclass(frozen=True)
class Coach:
    coach_id: str
    name: str
    student_ids: frozenset[str]


@dataclass
class Session:
    session_id: str
    student_id: str
    mentor_id: str
    mentor_name: str
    type: str
    start: datetime
    duration_min: int
    status: str
    summary: str | None

    @property
    def end(self) -> datetime:
        return self.start + timedelta(minutes=self.duration_min)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "student_id": self.student_id,
            "type": self.type,
            "mentor_name": self.mentor_name,
            "start": self.start.isoformat(),
            "duration_min": self.duration_min,
            "status": self.status,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class ProgressEntry:
    log_id: str
    student_id: str
    date: date
    text: str

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "student_id": self.student_id,
            "date": self.date.isoformat(),
            "text": self.text,
        }


@dataclass(frozen=True)
class FaqEntry:
    faq_id: str
    question: str
    answer: str
    category: str
    updated_at: date
    audience: str

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "faq_id": self.faq_id,
            "question": self.question,
            "answer": self.answer,
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass
class DataStore:
    """Thread-safe in-memory dataset loaded from read-only JSON fixtures."""

    data_dir: Path = DEFAULT_DATA_DIR
    log_path: Path = DEFAULT_LOG_PATH
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    tz: ZoneInfo = field(init=False)
    now: datetime = field(init=False)
    students: dict[str, Student] = field(init=False)
    parents: dict[str, Parent] = field(init=False)
    coaches: dict[str, Coach] = field(init=False)
    roadmaps: dict[str, dict[str, Any]] = field(init=False)
    sessions: dict[str, Session] = field(init=False)
    progress_by_student: dict[str, list[ProgressEntry]] = field(init=False)
    faqs: list[FaqEntry] = field(init=False)
    reschedule_counts: dict[tuple[str, int, int], int] = field(init=False)
    _task_seq: int = field(init=False, default=0)
    _feedback_seq: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.load()

    def _read_json(self, filename: str) -> Any:
        with (self.data_dir / filename).open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def load(self) -> None:
        """Load and normalize all fixtures from data_dir into memory."""
        with self._lock:
            meta = self._read_json("meta.json")
            self.tz = ZoneInfo(meta.get("timezone", "Asia/Kolkata"))
            self.now = parse_aware_datetime(meta["now"], self.tz)

            self.students = {}
            for raw in self._read_json("students.json"):
                sid = normalize_id(raw["student_id"])
                self.students[sid] = Student(
                    student_id=sid,
                    name=clean_student_name(raw["name"]),
                    grade=int(raw["grade"]),
                    coach_id=normalize_id(raw["coach_id"]),
                    parent_ids=tuple(normalize_id(p) for p in raw.get("parent_ids", [])),
                    status=raw["status"].strip().lower(),
                    joined_on=parse_flexible_date(raw["joined_on"]),
                )

            self.parents = {}
            for raw in self._read_json("parents.json"):
                pid = normalize_id(raw["parent_id"])
                self.parents[pid] = Parent(
                    parent_id=pid,
                    name=normalize_whitespace(raw["name"]),
                    student_ids=frozenset(normalize_id(s) for s in raw.get("student_ids", [])),
                )

            self.coaches = {}
            for raw in self._read_json("coaches.json"):
                cid = normalize_id(raw["coach_id"])
                self.coaches[cid] = Coach(
                    coach_id=cid,
                    name=normalize_whitespace(raw["name"]),
                    student_ids=frozenset(normalize_id(s) for s in raw.get("student_ids", [])),
                )

            self.progress_by_student = {}
            for raw in self._read_json("progress_logs.json"):
                sid = normalize_id(raw["student_id"])
                entry = ProgressEntry(
                    log_id=normalize_id(raw["log_id"]),
                    student_id=sid,
                    date=parse_flexible_date(raw["date"]),
                    text=normalize_whitespace(raw["text"]),
                )
                self.progress_by_student.setdefault(sid, []).append(entry)
            for entries in self.progress_by_student.values():
                entries.sort(key=lambda e: (e.date, e.log_id))

            self.roadmaps = {}
            for raw in self._read_json("roadmaps.json"):
                sid = normalize_id(raw["student_id"])
                roadmap_copy = {
                    "student_id": sid,
                    "updated_at": parse_flexible_date(raw["updated_at"]).isoformat(),
                    "goals": raw["goals"],
                }
                warnings = self._detect_roadmap_warnings(
                    sid,
                    parse_flexible_date(raw["updated_at"]),
                    raw["goals"],
                )
                if warnings:
                    roadmap_copy["warnings"] = warnings
                self.roadmaps[sid] = roadmap_copy

            self.sessions = {}
            for raw in self._read_json("sessions.json"):
                sess_id = normalize_id(raw["session_id"])
                # Deduplicate identical/repeated session rows such as S057.
                if sess_id in self.sessions:
                    continue
                summary_raw = raw.get("summary_for_family")
                summary = normalize_whitespace(summary_raw) if summary_raw else None
                self.sessions[sess_id] = Session(
                    session_id=sess_id,
                    student_id=normalize_id(raw["student_id"]),
                    mentor_id=normalize_id(raw["mentor_id"]),
                    mentor_name=normalize_whitespace(raw["mentor_name"]),
                    type=raw["type"].strip(),
                    start=parse_aware_datetime(raw["start"], self.tz),
                    duration_min=int(raw["duration_min"]),
                    status=raw["status"].strip().lower(),
                    summary=summary,
                )

            # Deduplicate identical FAQ questions, keeping the most recently updated entry.
            latest_by_question: dict[str, FaqEntry] = {}
            for raw in self._read_json("faqs.json"):
                faq = FaqEntry(
                    faq_id=normalize_id(raw["faq_id"]),
                    question=normalize_whitespace(raw["question"]),
                    answer=normalize_whitespace(raw["answer"]),
                    category=raw["category"].strip().lower(),
                    updated_at=parse_flexible_date(raw["updated_at"]),
                    audience=raw["audience"].strip().lower(),
                )
                key = faq.question.lower()
                existing = latest_by_question.get(key)
                if existing is None or faq.updated_at > existing.updated_at:
                    latest_by_question[key] = faq
            self.faqs = sorted(latest_by_question.values(), key=lambda f: f.faq_id)

            self.reschedule_counts = {}
            self._task_seq = 0
            self._feedback_seq = 0

    def _detect_roadmap_warnings(
        self,
        student_id: str,
        updated_at: date,
        goals: list[dict[str, Any]],
    ) -> list[str]:
        """Flag milestones marked 'done' if a newer progress log reports them pending."""
        logs = self.progress_by_student.get(student_id, [])
        newer_logs = [entry for entry in logs if entry.date > updated_at]
        if not newer_logs:
            return []

        warnings: list[str] = []
        for goal in goals:
            for milestone in goal.get("milestones", []):
                if milestone.get("status") != "done":
                    continue
                title_lower = milestone.get("title", "").lower()
                if not title_lower:
                    continue
                for entry in newer_logs:
                    text_lower = entry.text.lower()
                    if title_lower in text_lower and any(
                        marker in text_lower for marker in _CONTRADICTION_MARKERS
                    ):
                        warnings.append(
                            f"Milestone '{milestone['title']}' ({milestone['milestone_id']}) is "
                            f"marked 'done' as of {updated_at.isoformat()}, but progress log "
                            f"{entry.log_id} ({entry.date.isoformat()}) states: {entry.text}"
                        )
        return warnings

    def reset(self) -> None:
        """Restore initial fixture state and clear actions_log.jsonl."""
        with self._lock:
            if self.log_path.exists():
                self.log_path.unlink()
            self.load()

    def next_task_id(self) -> str:
        with self._lock:
            self._task_seq += 1
            return f"T-{self._task_seq:04d}"

    def next_feedback_id(self) -> str:
        with self._lock:
            self._feedback_seq += 1
            return f"FB-{self._feedback_seq:04d}"

    def append_action(self, record: dict[str, Any]) -> None:
        """Append a successful action entry to actions_log.jsonl."""
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"timestamp": self.now.isoformat(), **record}
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
