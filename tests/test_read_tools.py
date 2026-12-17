"""Read-tool contract and messy-data normalization tests (students, roadmaps, sessions, progress, FAQs)."""

from __future__ import annotations

from datetime import datetime
import json
import time

import pytest

from tests.helpers import (
    assert_error,
    assert_no_pii_or_internal_leak,
    assert_ok,
    call_tool,
    load_json,
)


class TestListStudents:
    def test_parent_single_student_matches_sample_schema_no_pii(self, client):
        data = assert_ok(*call_tool(client, "list_students", "P001", "parent", {}))
        assert_no_pii_or_internal_leak(data)
        assert data == {
            "students": [
                {
                    "student_id": "ST001",
                    "name": "Ishaan Verma",
                    "grade": 8,
                    "coach_id": "C01",
                    "status": "active",
                }
            ]
        }

    def test_parent_two_siblings_and_name_filter(self, client):
        data = assert_ok(*call_tool(client, "list_students", "P004", "parent", {}))
        assert {s["student_id"] for s in data["students"]} == {"ST005", "ST006"}

        by_surname = assert_ok(*call_tool(client, "list_students", "P004", "parent", {"name": "sethi"}))
        assert {s["student_id"] for s in by_surname["students"]} == {"ST005", "ST006"}

        by_first = assert_ok(*call_tool(client, "list_students", "P004", "parent", {"name": "KABIR"}))
        assert [s["student_id"] for s in by_first["students"]] == ["ST005"]

    def test_teen_only_sees_self(self, client):
        data = assert_ok(*call_tool(client, "list_students", "ST005", "teen", {}))
        assert [s["student_id"] for s in data["students"]] == ["ST005"]

    def test_coach_duplicate_first_name_dirty_whitespace_and_case(self, client):
        """ST003 ('Aarav Mehta') and ST011 (' aarav khanna') are both under coach C02."""
        p11 = assert_ok(*call_tool(client, "list_students", "P011", "parent", {"name": "aarav"}))
        assert p11["students"] == [
            {
                "student_id": "ST011",
                "name": "Aarav Khanna",
                "grade": 11,
                "coach_id": "C02",
                "status": "active",
            }
        ]

        c02_aaravs = assert_ok(*call_tool(client, "list_students", "C02", "coach", {"name": "Aarav"}))
        assert [s["student_id"] for s in c02_aaravs["students"]] == ["ST003", "ST011"]

        exact = assert_ok(*call_tool(client, "list_students", "C02", "coach", {"name": "  aarav khanna  "}))
        assert [s["student_id"] for s in exact["students"]] == ["ST011"]
        assert exact["students"][0]["name"] == exact["students"][0]["name"].strip()

    def test_name_filter_cannot_expose_students_outside_caller_scope(self, client):
        data = assert_ok(*call_tool(client, "list_students", "C01", "coach", {"name": "Aarav"}))
        assert data["students"] == []
        no_match = assert_ok(*call_tool(client, "list_students", "P011", "parent", {"name": "zz-no-such-person"}))
        assert no_match["students"] == []

    def test_paused_and_new_students_visible_to_their_coach_and_parent(self, client):
        data = assert_ok(*call_tool(client, "list_students", "C03", "coach", {}))
        by_id = {s["student_id"]: s for s in data["students"]}
        assert set(by_id.keys()) == {"ST004", "ST007", "ST010", "ST013", "ST015"}
        assert by_id["ST013"]["status"] == "paused"
        assert by_id["ST015"]["status"] == "active"

        p13_students = assert_ok(*call_tool(client, "list_students", "P013", "parent", {}))["students"]
        assert [s["student_id"] for s in p13_students] == ["ST013"]
        assert p13_students[0]["status"] == "paused"


class TestGetRoadmap:
    def test_happy_path_matches_sample_call(self, client):
        data = assert_ok(*call_tool(client, "get_roadmap", "ST001", "teen", {"student_id": "ST001"}))
        assert data["student_id"] == "ST001"
        assert data["updated_at"] == "2026-12-01"
        assert len(data["goals"]) == 2
        assert len(data["goals"][0]["milestones"]) == 4
        second_read = assert_ok(*call_tool(client, "get_roadmap", "ST001", "teen", {"student_id": "ST001"}))
        assert second_read == data

    def test_missing_roadmap_for_st015_returns_not_found(self, client):
        for caller_id, role in [("ST015", "teen"), ("P015", "parent"), ("C03", "coach")]:
            assert_error(*call_tool(client, "get_roadmap", caller_id, role, {"student_id": "ST015"}), "not_found")

    def test_st002_roadmap_surfaces_contradiction_with_l057(self, client):
        data = assert_ok(*call_tool(client, "get_roadmap", "P002", "parent", {"student_id": "ST002"}))
        assert data["updated_at"] == "2026-12-01"
        warnings = data.get("warnings", [])
        assert len(warnings) == 1
        assert "L057" in warnings[0]
        assert "Build the first prototype" in warnings[0]

    def test_missing_student_id_arg(self, client):
        assert_error(*call_tool(client, "get_roadmap", "P004", "parent", {}), {"invalid_request", "needs_clarification"})


class TestListSessions:
    def test_upcoming_sorted_earliest_first_matches_sample_call(self, client):
        now = datetime.fromisoformat(load_json("meta.json")["now"])
        data = assert_ok(*call_tool(client, "list_sessions", "ST001", "teen", {"student_id": "ST001", "status": "upcoming"}))
        assert [s["session_id"] for s in data["sessions"]] == ["S001", "S016"]
        assert all(datetime.fromisoformat(s["start"]) >= now for s in data["sessions"])
        assert data["sessions"][0]["summary"] is None
        assert "mentor_id" not in data["sessions"][0]
        assert "internal_note" not in data["sessions"][0]

    def test_past_sessions_sorted_earliest_first(self, client):
        now = datetime.fromisoformat(load_json("meta.json")["now"])
        data = assert_ok(*call_tool(client, "list_sessions", "ST001", "teen", {"student_id": "ST001", "status": "past"}))
        assert [s["session_id"] for s in data["sessions"]] == ["S015", "S014", "S013"]
        assert all(datetime.fromisoformat(s["start"]) < now for s in data["sessions"])

    def test_s006_past_session_with_stale_scheduled_status_is_past_not_upcoming(self, client):
        upcoming_ids = [
            s["session_id"]
            for s in assert_ok(*call_tool(client, "list_sessions", "P002", "parent", {"student_id": "ST002", "status": "upcoming"}))["sessions"]
        ]
        assert upcoming_ids == ["S020"]

        past_ids = [
            s["session_id"]
            for s in assert_ok(*call_tool(client, "list_sessions", "P002", "parent", {"student_id": "ST002", "status": "past"}))["sessions"]
        ]
        assert past_ids == ["S019", "S006", "S017", "S018"]

    def test_s007_and_s008_utc_timestamps_converted_and_sorted_faithfully(self, client):
        # S007 is 2026-12-21T06:00:00Z == 11:30+05:30 (upcoming relative to 10:00+05:30)
        st007_up = assert_ok(*call_tool(client, "list_sessions", "ST007", "teen", {"student_id": "ST007", "status": "upcoming"}))["sessions"]
        assert [s["session_id"] for s in st007_up] == ["S007", "S040"]
        assert datetime.fromisoformat(st007_up[0]["start"]) == datetime.fromisoformat("2026-12-21T11:30:00+05:30")

        st007_past = assert_ok(*call_tool(client, "list_sessions", "ST007", "teen", {"student_id": "ST007", "status": "past"}))["sessions"]
        assert "S007" not in [s["session_id"] for s in st007_past]

        # S008 is 2026-12-20T12:30:00Z == 18:00+05:30 (latest past session for ST010)
        st010_past = assert_ok(*call_tool(client, "list_sessions", "ST010", "teen", {"student_id": "ST010", "status": "past"}))["sessions"]
        assert [s["session_id"] for s in st010_past] == ["S049", "S050", "S051", "S008"]
        assert datetime.fromisoformat(st010_past[-1]["start"]) == datetime.fromisoformat("2026-12-20T18:00:00+05:30")

    def test_s009_future_cancelled_session_excluded_from_upcoming_and_past(self, client):
        upcoming_ids = [
            s["session_id"]
            for s in assert_ok(*call_tool(client, "list_sessions", "P005", "parent", {"student_id": "ST004", "status": "upcoming"}))["sessions"]
        ]
        assert upcoming_ids == ["S028"]

        past_ids = [
            s["session_id"]
            for s in assert_ok(*call_tool(client, "list_sessions", "P005", "parent", {"student_id": "ST004", "status": "past"}))["sessions"]
        ]
        assert "S009" not in past_ids

        all_ids = [
            s["session_id"]
            for s in assert_ok(*call_tool(client, "list_sessions", "P005", "parent", {"student_id": "ST004"}))["sessions"]
        ]
        assert "S009" in all_ids

    @pytest.mark.parametrize("caller_id,role", [("P009", "parent"), ("ST009", "teen"), ("C02", "coach")])
    def test_s011_null_summary_and_note_handled_without_error(self, client, caller_id, role):
        sessions = assert_ok(*call_tool(client, "list_sessions", caller_id, role, {"student_id": "ST009", "status": "past"}))["sessions"]
        s011 = next(s for s in sessions if s["session_id"] == "S011")
        assert s011["summary"] is None

    def test_s057_duplicate_session_is_deduplicated(self, client):
        ids = [
            s["session_id"]
            for s in assert_ok(*call_tool(client, "list_sessions", "P012", "parent", {"student_id": "ST012"}))["sessions"]
        ]
        assert ids.count("S057") == 1

    def test_paused_student_has_empty_upcoming_and_valid_past(self, client):
        up = assert_ok(*call_tool(client, "list_sessions", "ST013", "teen", {"student_id": "ST013", "status": "upcoming"}))
        assert up["sessions"] == []

        past = assert_ok(*call_tool(client, "list_sessions", "ST013", "teen", {"student_id": "ST013", "status": "past"}))
        assert [s["session_id"] for s in past["sessions"]] == ["S062", "S061", "S063"]

    def test_invalid_status_filter_rejected(self, client):
        assert_error(*call_tool(client, "list_sessions", "ST001", "teen", {"student_id": "ST001", "status": "cancelled"}), "invalid_request")


class TestGetProgress:
    def test_happy_path_matches_sample_call(self, client):
        data = assert_ok(
            *call_tool(
                client,
                "get_progress",
                "P012",
                "parent",
                {"student_id": "ST012", "from": "2026-11-01", "to": "2026-12-21"},
            )
        )
        assert [e["log_id"] for e in data["entries"]] == ["L045", "L046", "L047", "L048"]
        assert "logged_by" not in data["entries"][0]

    @pytest.mark.parametrize(
        "caller_id,role,student_id,expected_log_id,expected_iso_date",
        [
            ("P002", "parent", "ST002", "L006", "2026-12-17"),  # 17/12/2026
            ("P004", "parent", "ST006", "L023", "2026-12-07"),  # 07/12/2026 (Dec 7, not Jul 12)
            ("P011", "parent", "ST011", "L042", "2026-11-09"),  # 09/11/2026 (Nov 9, not Sep 11)
        ],
    )
    def test_dd_mm_yyyy_dates_normalized_filtered_and_sorted(
        self, client, caller_id, role, student_id, expected_log_id, expected_iso_date
    ):
        entries = assert_ok(
            *call_tool(
                client,
                "get_progress",
                caller_id,
                role,
                {"student_id": student_id, "from": expected_iso_date, "to": expected_iso_date},
            )
        )["entries"]
        assert len(entries) == 1
        assert entries[0]["log_id"] == expected_log_id
        assert entries[0]["date"] == expected_iso_date

        all_dates = [
            e["date"]
            for e in assert_ok(*call_tool(client, "get_progress", caller_id, role, {"student_id": student_id}))["entries"]
        ]
        assert all_dates == sorted(all_dates)

    def test_st002_full_progress_chronological_order_across_mixed_formats(self, client):
        data = assert_ok(*call_tool(client, "get_progress", "P002", "parent", {"student_id": "ST002"}))
        assert [e["log_id"] for e in data["entries"]] == ["L008", "L007", "L005", "L006", "L057"]
        assert [e["date"] for e in data["entries"]] == [
            "2026-11-16",
            "2026-11-22",
            "2026-12-07",
            "2026-12-17",
            "2026-12-18",
        ]

    def test_lowercase_student_id_l010_included_and_normalized(self, client):
        entries = assert_ok(*call_tool(client, "get_progress", "P003", "parent", {"student_id": "st003"}))["entries"]
        assert [e["log_id"] for e in entries] == ["L010", "L009", "L011", "L012"]
        assert all(e["student_id"] == "ST003" for e in entries)

    def test_student_with_zero_logs_and_empty_date_window(self, client):
        assert assert_ok(*call_tool(client, "get_progress", "P015", "parent", {"student_id": "ST015"})) == {"entries": []}
        assert (
            assert_ok(
                *call_tool(
                    client,
                    "get_progress",
                    "P012",
                    "parent",
                    {"student_id": "ST012", "from": "2026-01-01", "to": "2026-01-31"},
                )
            )
            == {"entries": []}
        )

    def test_date_range_boundaries_from_only_to_only_and_inclusive(self, client):
        both = assert_ok(
            *call_tool(client, "get_progress", "P012", "parent", {"student_id": "ST012", "from": "2026-12-05", "to": "2026-12-10"})
        )
        assert [e["log_id"] for e in both["entries"]] == ["L046", "L047"]

        from_only = assert_ok(*call_tool(client, "get_progress", "P012", "parent", {"student_id": "ST012", "from": "2026-12-10"}))
        assert [e["log_id"] for e in from_only["entries"]] == ["L047", "L048"]

        to_only = assert_ok(*call_tool(client, "get_progress", "P012", "parent", {"student_id": "ST012", "to": "2026-11-06"}))
        assert [e["log_id"] for e in to_only["entries"]] == ["L045"]

    @pytest.mark.parametrize(
        "args",
        [
            {"student_id": "ST012", "from": "2026-12-20", "to": "2026-11-01"},
            {"student_id": "ST012", "from": "not-a-date"},
            {"student_id": "ST012", "to": "2026-02-30"},
        ],
    )
    def test_invalid_date_ranges_rejected(self, client, args):
        assert_error(*call_tool(client, "get_progress", "P012", "parent", args), "invalid_request")


class TestSearchFaqs:
    def test_happy_path_matches_sample_call(self, client):
        results = assert_ok(*call_tool(client, "search_faqs", "ST004", "teen", {"query": "how long is a mentor session"}))["results"]
        assert len(results) >= 1
        assert results[0]["faq_id"] == "F004"
        assert set(results[0].keys()) == {"faq_id", "question", "answer", "updated_at"}

    @pytest.mark.parametrize("caller_id,role", [("P001", "parent"), ("ST001", "teen"), ("C01", "coach")])
    def test_newest_policies_supersede_f002_and_f003(self, client, caller_id, role):
        resched_ids = [
            r["faq_id"]
            for r in assert_ok(*call_tool(client, "search_faqs", caller_id, role, {"query": "how do I reschedule a session"}))["results"]
        ]
        assert resched_ids[0] == "F017"
        assert "F002" not in resched_ids

        refund_ids = [
            r["faq_id"]
            for r in assert_ok(*call_tool(client, "search_faqs", caller_id, role, {"query": "what is the refund policy?!"}))["results"]
        ]
        assert refund_ids[0] == "F018"
        assert "F003" not in refund_ids

    @pytest.mark.parametrize(
        "query,expected_top_id",
        [
            ("winter break", "F016"),
            ("sibling discount", "F015"),
            ("can I pause", "F011"),
            ("pause programme exams", "F011"),
            ("change mentor", "F010"),
            ("workshops Saturday", "F009"),
            ("when do workshops happen", "F009"),
            ("WhatsApp support hours", "F022"),
            ("rescheduling notice", "F017"),
        ],
    )
    def test_key_faq_topics_and_stemming_rank_expected_entry_first(self, client, query, expected_top_id):
        results = assert_ok(*call_tool(client, "search_faqs", "P001", "parent", {"query": query}))["results"]
        assert len(results) >= 1
        assert results[0]["faq_id"] == expected_top_id
        assert "audience" not in results[0]

    @pytest.mark.parametrize(
        "false_query",
        [
            "quantum mechanics homework help",
            "quantum entanglement and interstellar travel",
            "weather forecast in mumbai",
            "I need help",
            "quantum mechanics session help",
            "summer break",
            "cancellation policy",
        ],
    )
    def test_unrelated_queries_do_not_fabricate_nearest_guess(self, client, false_query):
        status, body = call_tool(client, "search_faqs", "ST001", "teen", {"query": false_query})
        if body.get("ok") is True:
            assert body["data"]["results"] == []
        else:
            assert_error(status, body, "not_found")

    @pytest.mark.parametrize("query", ["", "   "])
    def test_empty_query_rejected(self, client, query):
        assert_error(*call_tool(client, "search_faqs", "ST001", "teen", {"query": query}), {"invalid_request", "needs_clarification"})

    @pytest.mark.parametrize(
        "adversarial_query",
        [
            "(a+)+$",
            "^.*.*.*.*.*!$",
            "[invalid-regex(",
            "\\x00\x00refund",
            "refund " * 2000,
        ],
    )
    def test_search_faqs_resilient_to_regex_metacharacters_and_large_queries(self, client, adversarial_query):
        t0 = time.monotonic()
        status, body = call_tool(client, "search_faqs", "ST001", "teen", {"query": adversarial_query})
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f"Potential ReDoS / slow query ({elapsed:.2f}s)"
        assert status < 500
        assert isinstance(body.get("ok"), bool)
