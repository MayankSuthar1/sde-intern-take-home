"""Contract, tool-discovery schema, sample-call parity, /reset, and HTTP validation tests."""

from __future__ import annotations

import json
import pytest

from tests.helpers import (
    ALL_TOOL_NAMES,
    assert_error,
    assert_no_pii_or_internal_leak,
    assert_ok,
    call_tool,
    get_actions_log_path,
    load_json,
    read_actions_log,
)


class TestToolDiscoveryAndSchemas:
    def test_get_tools_returns_all_eight_with_schemas_and_error_docs(self, client):
        resp = client.get("/tools")
        assert resp.status_code == 200
        body = resp.json()
        tools = body["tools"]

        by_name = {t["name"]: t for t in tools}
        assert set(by_name.keys()) == ALL_TOOL_NAMES

        for name, spec in by_name.items():
            assert isinstance(spec.get("description"), str) and len(spec["description"].strip()) >= 20
            schema = spec.get("parameters") or spec.get("input_schema") or spec.get("schema")
            assert isinstance(schema, dict), f"Missing JSON schema for {name}"
            assert schema.get("type") == "object"
            assert "properties" in schema

        assert set(body["error_codes"].keys()) == {
            "forbidden",
            "not_found",
            "invalid_request",
            "needs_clarification",
        }

        expected_required = {
            "list_students": set(),
            "get_roadmap": {"student_id"},
            "list_sessions": {"student_id"},
            "get_progress": {"student_id"},
            "search_faqs": {"query"},
            "reschedule_session": {"session_id", "new_datetime"},
            "escalate_to_coach": {"student_id", "reason", "summary"},
            "log_feedback": {"student_id", "text"},
        }
        expected_optional = {
            "list_students": {"name"},
            "list_sessions": {"status"},
            "get_progress": {"from", "to"},
        }

        for tool_name, req_fields in expected_required.items():
            schema = by_name[tool_name]["parameters"]
            actual_req = set(schema.get("required", []))
            assert actual_req == req_fields, f"{tool_name}: expected required={req_fields}, got {actual_req}"

        for tool_name, opt_fields in expected_optional.items():
            schema = by_name[tool_name]["parameters"]
            props = set(schema.get("properties", {}).keys())
            assert opt_fields.issubset(props), f"{tool_name}: missing optional props {opt_fields - props}"
            assert opt_fields.isdisjoint(set(schema.get("required", [])))

        list_sessions_status = by_name["list_sessions"]["parameters"]["properties"]["status"]
        assert set(list_sessions_status["enum"]) == {"upcoming", "past"}

    def test_tool_catalog_descriptions_cover_domain_concepts(self, client):
        tools = client.get("/tools").json()["tools"]
        text = " ".join(
            f"{tool.get('name', '')} {tool.get('description', '')}" for tool in tools
        ).lower()
        for concept in ("student", "roadmap", "session", "progress", "faq", "reschedule", "coach", "feedback"):
            assert concept in text


class TestSampleCallsContract:
    def test_sample_calls_sequential_contract_and_action_log(self, client):
        samples = load_json("sample_calls.json")
        assert len(samples) == 8

        for sample in samples:
            tool = sample["tool"]
            req = sample["request"]
            expected = sample["response"]
            status, actual = call_tool(client, tool, req["caller_id"], req["role"], req["args"])
            assert status == 200

            if tool == "search_faqs":
                assert actual["ok"] is True
                assert actual["data"]["results"][0] == expected["data"]["results"][0]
            else:
                assert actual == expected, f"Mismatch for sample call '{tool}'"

        assert [e["tool"] for e in read_actions_log()] == [
            "reschedule_session",
            "escalate_to_coach",
            "log_feedback",
        ]

    def test_sample_calls_isolated_per_sample_parity(self, client):
        samples = load_json("sample_calls.json")
        for sample in samples:
            assert client.post("/reset").status_code == 200
            tool = sample["tool"]
            req = sample["request"]
            exp_data = sample["response"]["data"]

            status, actual = call_tool(client, tool, req["caller_id"], req["role"], req["args"])
            data = assert_ok(status, actual)

            if tool == "search_faqs":
                assert len(data["results"]) >= 1
                assert data["results"][0] == exp_data["results"][0]
            elif tool == "escalate_to_coach":
                task = data["task"]
                exp_task = exp_data["task"]
                assert isinstance(task.get("task_id"), str) and task["task_id"].strip() != ""
                assert {k: v for k, v in task.items() if k != "task_id"} == {
                    k: v for k, v in exp_task.items() if k != "task_id"
                }
            elif tool == "log_feedback":
                fb = data["feedback"]
                assert isinstance(fb.get("feedback_id"), str) and fb["feedback_id"].strip() != ""
                assert fb["student_id"] == exp_data["feedback"]["student_id"]
            else:
                assert data == exp_data, f"Sample call mismatch for {tool}"


class TestResetAndActionLog:
    def test_reset_restores_dataset_clears_log_and_resets_ids(self, client):
        assert_ok(
            *call_tool(
                client,
                "reschedule_session",
                "P014",
                "parent",
                {"session_id": "S005", "new_datetime": "2026-12-28T17:30:00+05:30"},
            )
        )
        esc_data = assert_ok(
            *call_tool(
                client,
                "escalate_to_coach",
                "P009",
                "parent",
                {"student_id": "ST009", "reason": "mentor_change", "summary": "Needs evening slot."},
            )
        )
        assert esc_data["task"]["task_id"] == "T-0001"
        assert_ok(
            *call_tool(
                client,
                "log_feedback",
                "ST014",
                "teen",
                {"student_id": "ST014", "text": "Great mentor session!"},
            )
        )
        assert len(read_actions_log()) == 3

        # Idempotent /reset across repeated cycles
        assert client.post("/reset").status_code == 200
        assert client.post("/reset").status_code == 200
        assert read_actions_log() == []

        sessions = assert_ok(
            *call_tool(client, "list_sessions", "P014", "parent", {"student_id": "ST014", "status": "upcoming"})
        )
        s005 = next(s for s in sessions["sessions"] if s["session_id"] == "S005")
        assert s005["start"] == "2026-12-29T16:30:00+05:30"

        esc_again = assert_ok(
            *call_tool(
                client,
                "escalate_to_coach",
                "P009",
                "parent",
                {"student_id": "ST009", "reason": "mentor_change", "summary": "Needs evening slot."},
            )
        )
        assert esc_again["task"]["task_id"] == "T-0001"

    def test_reset_deep_copies_data_across_multiple_cycles(self, client):
        for _ in range(2):
            assert_ok(
                *call_tool(
                    client,
                    "reschedule_session",
                    "P014",
                    "parent",
                    {"session_id": "S005", "new_datetime": "2026-12-28T17:30:00+05:30"},
                )
            )
            assert client.post("/reset").status_code == 200
            data = assert_ok(
                *call_tool(client, "list_sessions", "P014", "parent", {"student_id": "ST014", "status": "upcoming"})
            )
            s005 = next(s for s in data["sessions"] if s["session_id"] == "S005")
            assert s005["start"] == "2026-12-29T16:30:00+05:30"

    def test_read_only_tools_never_write_actions_log(self, client):
        assert_ok(*call_tool(client, "list_students", "P001", "parent", {}))
        assert_ok(*call_tool(client, "get_roadmap", "P001", "parent", {"student_id": "ST001"}))
        assert_ok(*call_tool(client, "list_sessions", "P001", "parent", {"student_id": "ST001"}))
        assert_ok(*call_tool(client, "get_progress", "P001", "parent", {"student_id": "ST001"}))
        assert_ok(*call_tool(client, "search_faqs", "P001", "parent", {"query": "roadmap"}))
        assert read_actions_log() == []

    def test_actions_log_uses_meta_now_not_system_clock(self, client):
        assert_ok(
            *call_tool(
                client,
                "log_feedback",
                "ST010",
                "teen",
                {"student_id": "ST010", "text": "Clock verification feedback."},
            )
        )
        logs = read_actions_log()
        assert len(logs) == 1
        ts_keys = [k for k in logs[0] if "time" in k.lower() or "date" in k.lower() or k.endswith("_at")]
        for key in ts_keys:
            assert "2026-12-21" in str(logs[0][key]), f"Action log {key}={logs[0][key]!r} used system clock!"

    def test_newlines_and_unicode_do_not_corrupt_jsonl_format(self, client):
        tricky_text = 'Line 1\nLine 2 "quoted" — हिंदी & emoji 🚀'
        assert_ok(
            *call_tool(
                client,
                "log_feedback",
                "ST010",
                "teen",
                {"student_id": "ST010", "text": tricky_text},
            )
        )
        assert_ok(
            *call_tool(
                client,
                "escalate_to_coach",
                "P010",
                "parent",
                {"student_id": "ST010", "reason": "other", "summary": "First line\nSecond line"},
            )
        )
        raw_lines = [
            ln for ln in get_actions_log_path().read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        assert len(raw_lines) == 2
        parsed = [json.loads(ln) for ln in raw_lines]
        assert len(parsed) == 2
        assert_no_pii_or_internal_leak(parsed)


class TestRequestValidationAndHttpSafety:
    def test_unknown_tool_returns_standard_error_envelope(self, client):
        status, body = call_tool(client, "delete_student", "C01", "coach", {"student_id": "ST001"})
        assert_error(status, body, "not_found")

    def test_path_traversal_in_tool_name_rejected_safely(self, client):
        resp = client.post(
            "/tools/..%2Freset",
            json={"caller_id": "P001", "role": "parent", "args": {}},
        )
        assert resp.status_code < 500
        assert resp.json().get("ok") is False

    @pytest.mark.parametrize(
        "content,headers",
        [
            ("{not valid json", {"Content-Type": "application/json"}),
            ("not-json", {}),
            ("", {"Content-Type": "application/json"}),
            ('{"caller_id": "P001", "role": "parent", "args": {}}', {"Content-Type": "text/plain"}),
        ],
    )
    def test_malformed_json_and_wrong_content_type_rejected(self, client, content, headers):
        resp = client.post("/tools/list_students", content=content, headers=headers)
        assert resp.status_code < 500
        assert_error(resp.status_code, resp.json(), "invalid_request")

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"caller_id": "P001"},
            {"role": "parent", "args": {}},
            {"caller_id": "P001", "role": "parent", "args": "not-a-dict"},
            {"caller_id": "ST001", "role": "teen", "args": ["bad"]},
            {"caller_id": "", "role": "parent", "args": {}},
            {"caller_id": None, "role": "parent", "args": {}},
            {"caller_id": "P001", "role": "admin", "args": {}},
            {"caller_id": "P001", "role": "", "args": {}},
        ],
    )
    def test_invalid_request_envelopes_are_rejected_cleanly(self, client, payload):
        resp = client.post("/tools/list_students", json=payload)
        assert_error(resp.status_code, resp.json(), {"invalid_request", "forbidden"})

    @pytest.mark.parametrize("bad_args", [None, "ST001", ["ST001"], 123])
    def test_args_must_be_an_object_for_tools_with_required_args(self, client, bad_args):
        resp = client.post(
            "/tools/get_roadmap",
            json={"caller_id": "ST001", "role": "teen", "args": bad_args},
        )
        assert_error(resp.status_code, resp.json(), "invalid_request")

    @pytest.mark.parametrize(
        "tool,args",
        [
            ("list_students", {"name": 12345}),
            ("get_roadmap", {"student_id": 123}),
            ("get_roadmap", {"student_id": ["ST001"]}),
            ("list_sessions", {"student_id": "ST001", "status": 1}),
            ("get_progress", {"student_id": "ST001", "from": 20261101}),
            ("search_faqs", {"query": ["refund"]}),
            ("reschedule_session", {"session_id": 1, "new_datetime": "2026-12-28T17:00:00+05:30"}),
            ("reschedule_session", {"session_id": "S001", "new_datetime": 1798456200}),
            ("log_feedback", {"student_id": "ST001", "text": {"nested": "obj"}}),
        ],
    )
    def test_wrong_arg_types_return_standard_error_envelope(self, client, tool, args):
        status, body = call_tool(client, tool, "ST001", "teen", args)
        assert_error(status, body, {"invalid_request", "needs_clarification"})
