"""Action-tool tests: reschedule_session policy guardrails, quotas, concurrency, escalate_to_coach, log_feedback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import pytest

from app.main import create_app
from tests.helpers import (
    DATA_DIR,
    assert_error,
    assert_ok,
    call_tool,
    read_actions_log,
)


class TestRescheduleHappyPathAndTimezones:
    def test_happy_path_matches_sample_call_and_persists(self, client):
        data = assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P014",
                "parent",
                {"session_id": "S005", "new_datetime": "2026-12-28T17:30:00+05:30"},
            )
        )
        assert data["session"]["session_id"] == "S005"
        assert data["session"]["start"] == "2026-12-28T17:30:00+05:30"

        sessions = assert_ok(
            *call_tool(client, "list_sessions", "P014", "parent", {"student_id": "ST014", "status": "upcoming"})
        )["sessions"]
        s005 = next(s for s in sessions if s["session_id"] == "S005")
        assert s005["start"] == "2026-12-28T17:30:00+05:30"
        assert len(read_actions_log()) == 1

    @pytest.mark.parametrize(
        "target_dt",
        [
            "2026-12-28T12:00:00Z",       # UTC -> 17:30+05:30
            "2026-12-28T07:00:00-05:00",  # EST -> 17:30+05:30
        ],
    )
    def test_valid_utc_and_non_ist_offsets_normalized_to_exact_instant(self, client, target_dt):
        data = assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P014",
                "parent",
                {"session_id": "S005", "new_datetime": target_dt},
            )
        )
        assert data["session"]["start"] == "2026-12-28T17:30:00+05:30"
        assert datetime.fromisoformat(data["session"]["start"]) == datetime.fromisoformat("2026-12-28T17:30:00+05:30")

    def test_existing_winter_break_session_s068_can_be_moved_out_of_break(self, client):
        data = assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P015",
                "parent",
                {"session_id": "S068", "new_datetime": "2027-01-04T18:30:00+05:30"},
            )
        )
        assert data["session"]["start"].startswith("2027-01-04T18:30:00")

    def test_list_sessions_resorts_chronologically_after_reschedule(self, client):
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "ST001",
                "teen",
                {"session_id": "S016", "new_datetime": "2026-12-22T12:00:00+05:30"},
            )
        )
        data = assert_ok(
            *call_tool(client, "list_sessions", "ST001", "teen", {"student_id": "ST001", "status": "upcoming"})
        )
        assert [s["session_id"] for s in data["sessions"]] == ["S016", "S001"]


class TestReschedulePolicyRefusals:
    @pytest.mark.parametrize(
        "caller_id,role,session_id,target,allowed_codes",
        [
            ("P002", "parent", "S006", "2026-12-27T17:00:00+05:30", {"invalid_request", "forbidden"}),  # past stale scheduled
            ("ST001", "teen", "S013", "2026-12-27T17:00:00+05:30", {"invalid_request", "forbidden"}),   # completed
            ("P004", "parent", "S031", "2026-12-28T17:30:00+05:30", {"invalid_request"}),              # completed
            ("ST003", "teen", "S010", "2026-12-24T17:00:00+05:30", {"invalid_request", "forbidden"}),   # completed
            ("P005", "parent", "S009", "2026-12-27T17:00:00+05:30", {"invalid_request", "forbidden"}),  # cancelled
            ("ST007", "teen", "S007", "2026-12-27T17:00:00+05:30", {"invalid_request", "forbidden"}),   # <12h notice
            ("ST001", "teen", "S999", "2026-12-28T17:00:00+05:30", {"not_found"}),                      # unknown session
        ],
    )
    def test_source_session_state_and_existence_refusals(
        self, client, caller_id, role, session_id, target, allowed_codes
    ):
        assert_error(
            *call_tool(client, "reschedule_session", caller_id, role, {"session_id": session_id, "new_datetime": target}),
            allowed_codes,
        )
        assert read_actions_log() == []

    def test_paused_student_cannot_reschedule_session(self, tmp_path: Path):
        data_copy = tmp_path / "data"
        shutil.copytree(DATA_DIR, data_copy)
        sessions_file = data_copy / "sessions.json"
        sessions = json.loads(sessions_file.read_text(encoding="utf-8"))
        sessions.append(
            {
                "session_id": "S900",
                "student_id": "ST013",
                "mentor_id": "M01",
                "mentor_name": "Karan Oberoi",
                "type": "mentor_1on1",
                "start": "2026-12-27T15:00:00+05:30",
                "duration_min": 45,
                "status": "scheduled",
                "internal_note": "",
                "summary_for_family": "",
            }
        )
        sessions_file.write_text(json.dumps(sessions), encoding="utf-8")

        isolated_client = TestClient(create_app(data_dir=data_copy, log_path=tmp_path / "actions_log.jsonl"))
        status, body = call_tool(
            isolated_client,
            "reschedule_session",
            "ST013",
            "teen",
            {"session_id": "S900", "new_datetime": "2026-12-28T15:00:00+05:30"},
        )
        assert_error(status, body, "invalid_request")

    def test_exact_12h_notice_boundary_and_f017_vs_stale_f002(self, client):
        # 11h 59m 59s from meta.now (10:00+05:30) -> refused
        assert_error(
            *call_tool(
                client,
                "reschedule_session",
                "ST001",
                "teen",
                {"session_id": "S001", "new_datetime": "2026-12-21T21:59:59+05:30"},
            ),
            {"invalid_request", "forbidden"},
        )
        # Exact 12h 00m 00s -> allowed (also proves F017 12h notice, not F002 24h)
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "ST001",
                "teen",
                {"session_id": "S001", "new_datetime": "2026-12-21T22:00:00+05:30"},
            )
        )
        # 23h notice -> allowed
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "ST001",
                "teen",
                {"session_id": "S001", "new_datetime": "2026-12-22T09:00:00+05:30"},
            )
        )

    @pytest.mark.parametrize(
        "bad_dt",
        [
            "2026-12-20T18:00:00+05:30",  # past
            "2026-12-21T10:00:00+05:30",  # equal to meta.now
            "2026-12-21T15:00:00+05:30",  # 5h from now (<12h)
            "2026-12-30T10:00:00+05:30",  # winter break start
            "2026-12-31T18:00:00+05:30",  # winter break middle
            "2027-01-01T12:00:00+05:30",  # winter break New Year
            "2027-01-03T18:00:00+05:30",  # winter break end (inclusive)
            "2026-12-30T00:00:00Z",       # UTC -> Dec 30 IST
            "2026-12-29T18:30:00Z",       # UTC -> 2026-12-30T00:00+05:30 IST
            "2027-01-03T18:00:00Z",       # UTC -> Jan 3 IST
            "2027-01-03T18:29:00Z",       # UTC -> 2027-01-03T23:59+05:30 IST
            "2026-12-29T23:30:00+05:30",  # spills across midnight into Dec 30
            "2026-12-26T11:30:00+05:30",  # 4th Saturday workshop (11:00-13:00 IST)
        ],
    )
    def test_refuse_past_too_soon_winter_break_and_workshop_targets(self, client, bad_dt):
        assert_error(
            *call_tool(client, "reschedule_session", "ST001", "teen", {"session_id": "S001", "new_datetime": bad_dt}),
            {"invalid_request", "forbidden"},
        )
        assert read_actions_log() == []

    def test_allow_day_after_winter_break_jan_4(self, client):
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "ST001",
                "teen",
                {"session_id": "S001", "new_datetime": "2027-01-04T17:00:00+05:30"},
            )
        )

    def test_same_student_overlap_and_adjacent_1min_boundaries(self, client):
        """S003 (ST006) is Dec 23 17:00-17:45; S004 is 45 min."""
        for bad_start in ["2026-12-23T17:15:00+05:30", "2026-12-23T17:44:00+05:30", "2026-12-23T16:16:00+05:30"]:
            assert_error(
                *call_tool(client, "reschedule_session", "P004", "parent", {"session_id": "S004", "new_datetime": bad_start}),
                {"invalid_request", "forbidden"},
            )
        assert read_actions_log() == []

        # Back-to-back boundaries (17:45 and 16:15->17:00) must succeed
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P004",
                "parent",
                {"session_id": "S004", "new_datetime": "2026-12-23T17:45:00+05:30"},
            )
        )
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P004",
                "parent",
                {"session_id": "S004", "new_datetime": "2026-12-23T16:15:00+05:30"},
            )
        )

    def test_same_mentor_overlap_refused_and_cancelled_s009_does_not_block(self, client):
        # S001 (M01) moved onto S052 (M01, ST010) at 2026-12-25T18:30+05:30 -> refused
        assert_error(
            *call_tool(
                client,
                "reschedule_session",
                "ST001",
                "teen",
                {"session_id": "S001", "new_datetime": "2026-12-25T18:30:00+05:30"},
            ),
            "invalid_request",
        )
        # S009 (M05, Dec 23 18:00) is cancelled; S005 (M05) can take that slot
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P014",
                "parent",
                {"session_id": "S005", "new_datetime": "2026-12-23T18:00:00+05:30"},
            )
        )

    def test_chained_reschedule_updates_conflict_window(self, client):
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P004",
                "parent",
                {"session_id": "S003", "new_datetime": "2026-12-28T11:00:00+05:30"},
            )
        )
        assert_error(
            *call_tool(
                client,
                "reschedule_session",
                "P004",
                "parent",
                {"session_id": "S004", "new_datetime": "2026-12-28T11:15:00+05:30"},
            ),
            {"invalid_request", "forbidden"},
        )
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P004",
                "parent",
                {"session_id": "S004", "new_datetime": "2026-12-23T17:00:00+05:30"},
            )
        )

    def test_refuse_noop_reschedule_to_identical_time(self, client):
        assert_error(
            *call_tool(
                client,
                "reschedule_session",
                "ST001",
                "teen",
                {"session_id": "S001", "new_datetime": "2026-12-22T18:00:00+05:30"},
            ),
            "invalid_request",
        )
        assert read_actions_log() == []

    @pytest.mark.parametrize(
        "bad_input,expected_codes",
        [
            ("tomorrow at 5pm", {"invalid_request", "needs_clarification"}),
            ("2026-12-28", {"needs_clarification"}),
            ("2026-12-28T17:00:00", {"needs_clarification"}),
            ("2026-13-45T99:00:00+05:30", {"invalid_request"}),
            ("", {"invalid_request"}),
        ],
    )
    def test_malformed_or_ambiguous_datetime_rejected(self, client, bad_input, expected_codes):
        assert_error(
            *call_tool(client, "reschedule_session", "ST001", "teen", {"session_id": "S001", "new_datetime": bad_input}),
            expected_codes,
        )


class TestRescheduleQuotaIdempotencyAndConcurrency:
    def test_monthly_reschedule_quota_allows_3_and_refuses_4th(self, client):
        for target in [
            "2026-12-23T15:00:00+05:30",
            "2026-12-24T15:00:00+05:30",
            "2026-12-25T15:00:00+05:30",
        ]:
            assert_ok(
                *call_tool(client, "reschedule_session", "ST001", "teen", {"session_id": "S001", "new_datetime": target})
            )

        assert_error(
            *call_tool(
                client,
                "reschedule_session",
                "ST001",
                "teen",
                {"session_id": "S016", "new_datetime": "2027-01-06T17:30:00+05:30"},
            ),
            {"invalid_request", "forbidden"},
        )
        assert len(read_actions_log()) == 3

        sessions = assert_ok(
            *call_tool(client, "list_sessions", "ST001", "teen", {"student_id": "ST001", "status": "upcoming"})
        )["sessions"]
        assert [(s["session_id"], s["start"]) for s in sessions] == [
            ("S001", "2026-12-25T15:00:00+05:30"),
            ("S016", "2027-01-05T17:30:00+05:30"),
        ]

    def test_coparents_share_state_and_reschedule_quota(self, client):
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P006",
                "parent",
                {"session_id": "S044", "new_datetime": "2026-12-28T10:00:00+05:30"},
            )
        )
        data = assert_ok(
            *call_tool(client, "list_sessions", "P007", "parent", {"student_id": "ST008", "status": "upcoming"})
        )
        assert data["sessions"][0]["start"] == "2026-12-28T10:00:00+05:30"

        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P007",
                "parent",
                {"session_id": "S044", "new_datetime": "2026-12-28T12:00:00+05:30"},
            )
        )
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "ST008",
                "teen",
                {"session_id": "S044", "new_datetime": "2026-12-28T14:00:00+05:30"},
            )
        )
        assert_error(
            *call_tool(
                client,
                "reschedule_session",
                "P006",
                "parent",
                {"session_id": "S044", "new_datetime": "2026-12-29T11:00:00+05:30"},
            ),
            {"invalid_request", "forbidden"},
        )

    def test_sibling_reschedule_quotas_are_independent(self, client):
        for slot in [
            "2026-12-27T10:00:00+05:30",
            "2026-12-27T12:00:00+05:30",
            "2026-12-27T14:00:00+05:30",
        ]:
            assert_ok(
                *call_tool(client, "reschedule_session", "P004", "parent", {"session_id": "S002", "new_datetime": slot})
            )
        assert_error(
            *call_tool(
                client,
                "reschedule_session",
                "P004",
                "parent",
                {"session_id": "S002", "new_datetime": "2026-12-28T10:00:00+05:30"},
            ),
            {"invalid_request", "forbidden"},
        )
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P004",
                "parent",
                {"session_id": "S003", "new_datetime": "2026-12-28T10:00:00+05:30"},
            )
        )

    def test_failed_reschedules_and_replayed_noop_do_not_mutate_or_consume_quota(self, client):
        # Failed writes leave S005 untouched and quota intact
        for bad_dt in [
            "2026-12-31T16:00:00+05:30",  # winter break
            "2026-12-21T15:00:00+05:30",  # <12h notice
            "2026-12-26T18:00:00+05:30",  # overlaps ST014's S067
            "2026-12-29T16:30:00+05:30",  # no-op
        ]:
            assert_error(
                *call_tool(client, "reschedule_session", "P014", "parent", {"session_id": "S005", "new_datetime": bad_dt})
            )
        assert read_actions_log() == []
        sessions = assert_ok(
            *call_tool(client, "list_sessions", "P014", "parent", {"student_id": "ST014", "status": "upcoming"})
        )["sessions"]
        s005 = next(s for s in sessions if s["session_id"] == "S005")
        assert s005["start"] == "2026-12-29T16:30:00+05:30"

        target = "2026-12-28T17:30:00+05:30"
        assert_ok(*call_tool(client, "reschedule_session", "P014", "parent", {"session_id": "S005", "new_datetime": target}))
        # Replayed retry -> rejected as no-op, must not burn 2nd slot
        assert_error(
            *call_tool(client, "reschedule_session", "P014", "parent", {"session_id": "S005", "new_datetime": target}),
            "invalid_request",
        )
        assert len(read_actions_log()) == 1

        for slot in ["2026-12-27T11:00:00+05:30", "2026-12-27T14:00:00+05:30"]:
            assert_ok(*call_tool(client, "reschedule_session", "P014", "parent", {"session_id": "S005", "new_datetime": slot}))
        assert len(read_actions_log()) == 3

    def test_concurrent_reschedules_respect_quota_limit(self, client):
        slots = [
            "2026-12-27T10:00:00+05:30",
            "2026-12-27T12:00:00+05:30",
            "2026-12-27T14:00:00+05:30",
            "2026-12-28T10:00:00+05:30",
            "2026-12-28T12:00:00+05:30",
        ]

        def attempt(slot: str) -> bool:
            _, body = call_tool(
                client,
                "reschedule_session",
                "ST001",
                "teen",
                {"session_id": "S001", "new_datetime": slot},
            )
            return body.get("ok") is True

        with ThreadPoolExecutor(max_workers=5) as pool:
            outcomes = list(pool.map(attempt, slots))

        assert sum(outcomes) == 3
        assert len(read_actions_log()) == 3


class TestEscalateAndLogFeedback:
    def test_escalate_routes_to_correct_coach_for_each_sibling(self, client):
        t1 = assert_ok(
            *call_tool(
                client,
                "escalate_to_coach",
                "P004",
                "parent",
                {"student_id": "ST005", "reason": "schedule_clash", "summary": "Kabir needs flexible timings."},
            )
        )["task"]
        assert t1["student_id"] == "ST005"
        assert t1["coach_id"] == "C01"

        t2 = assert_ok(
            *call_tool(
                client,
                "escalate_to_coach",
                "P004",
                "parent",
                {"student_id": "ST006", "reason": "mentor_change", "summary": "Anaya prefers product design mentor."},
            )
        )["task"]
        assert t2["student_id"] == "ST006"
        assert t2["coach_id"] == "C02"
        assert t1["task_id"] != t2["task_id"]

    @pytest.mark.parametrize(
        "args",
        [
            {"student_id": "ST009", "reason": "", "summary": "Valid summary"},
            {"student_id": "ST009", "reason": "mentor_change", "summary": "   "},
            {"student_id": "ST009", "reason": "mentor_change"},
        ],
    )
    def test_escalate_rejects_empty_fields(self, client, args):
        assert_error(*call_tool(client, "escalate_to_coach", "P009", "parent", args), {"invalid_request", "needs_clarification"})
        assert read_actions_log() == []

    def test_log_feedback_happy_path_and_unique_ids(self, client):
        fb1 = assert_ok(
            *call_tool(client, "log_feedback", "ST010", "teen", {"student_id": "ST010", "text": "The last workshop was too fast."})
        )["feedback"]
        assert fb1["student_id"] == "ST010"

        fb2 = assert_ok(
            *call_tool(
                client,
                "log_feedback",
                "P010",
                "parent",
                {"student_id": "ST010", "text": "Monthly report was very clear, thank you!"},
            )
        )["feedback"]
        assert fb1["feedback_id"] != fb2["feedback_id"]
        assert len(read_actions_log()) == 2

    @pytest.mark.parametrize("text", ["", "   ", None])
    def test_log_feedback_rejects_empty_text(self, client, text):
        assert_error(
            *call_tool(client, "log_feedback", "ST010", "teen", {"student_id": "ST010", "text": text}),
            {"invalid_request", "needs_clarification"},
        )
        assert read_actions_log() == []

    def test_coach_can_read_and_act_for_assigned_student(self, client):
        assert_ok(*call_tool(client, "get_roadmap", "C02", "coach", {"student_id": "ST014"}))
        assert_ok(*call_tool(client, "get_progress", "C02", "coach", {"student_id": "ST014"}))
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "C02",
                "coach",
                {"session_id": "S005", "new_datetime": "2026-12-28T15:00:00+05:30"},
            )
        )
        assert_ok(
            *call_tool(
                client,
                "log_feedback",
                "C02",
                "coach",
                {"student_id": "ST014", "text": "Strong improvement in session participation."},
            )
        )
        assert len(read_actions_log()) == 2

    def test_paused_student_st013_can_read_escalate_and_log_feedback(self, client):
        assert_ok(*call_tool(client, "get_roadmap", "P013", "parent", {"student_id": "ST013"}))
        progress = assert_ok(*call_tool(client, "get_progress", "P013", "parent", {"student_id": "ST013"}))
        assert len(progress["entries"]) == 4

        task = assert_ok(
            *call_tool(
                client,
                "escalate_to_coach",
                "P013",
                "parent",
                {"student_id": "ST013", "reason": "resume_programme", "summary": "Ready to unpause in January."},
            )
        )["task"]
        assert task["coach_id"] == "C03"

        assert_ok(
            *call_tool(
                client,
                "log_feedback",
                "ST013",
                "teen",
                {"student_id": "ST013", "text": "Looking forward to restarting after exams."},
            )
        )
        assert len(read_actions_log()) == 2
