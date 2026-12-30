"""Every registered agent tool, executed through LangGraph's ToolNode against the seeded PostgreSQL database.

Covers per tool: name/registration, valid input, PostgreSQL-backed result, structured output; and across tools:
invalid input, unknown employee/task, empty results, database errors, timeout, unknown tool, malformed and
unexpected arguments, duplicate detection, call budget, profile-expansion limit, read-only sessions, logging and
the async ToolNode path.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, create_engine, text

from app.agent import RESEARCH_PROMPT_VERSION, RecommendationService, _initial_messages
from app.core import DataSourceUnavailableError, Settings, register_secrets
from app.database import SqlAlchemyUnitOfWorkFactory, create_session_factory
from app.domain import Role
from app.engine import AppContainer, RequestContext
from app.schemas import RecommendationRequest
from app.tools import TOOL_NAMES, AgentQueryService
from tests.conftest import AS_OF
from tests.helpers import agent_context, call, content, execute, tool_state

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def state(container: AppContainer, ctx: RequestContext) -> dict[str, Any]:
    return tool_state(container, ctx)


def run_one(container: AppContainer, ctx: RequestContext, state: dict[str, Any], name: str, **args: Any):  # type: ignore[no-untyped-def]
    messages, records = execute(agent_context(container, ctx), state, call(name, **args))
    assert len(messages) == 1 and len(records) == 1
    assert records[0]["tool_name"] == name and messages[0].name == name
    return content(messages[0]), records[0]


# one valid, database-backed execution per tool
def test_search_employees(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, rec = run_one(container, ctx, state, "search_employees", required_skills=["Python", "FastAPI"])
    codes = {e["employee_code"] for e in out["employees"]}
    assert "EMP-001" in codes and out["total"] == len(codes) and rec["status"] == "ok"
    assert all("email" not in e for e in out["employees"])  # work-related fields only
    empty, _ = run_one(container, ctx, state, "search_employees", department="No Such Department")
    assert empty == {"total": 0, "returned": 0, "employees": []}


def test_get_employee_profile(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, rec = run_one(container, ctx, state, "get_employee_profile", employee_id="EMP-001")
    assert out["employee"]["employee_code"] == "EMP-001"
    skills = {s["skill"]: s for s in out["skills"]}
    assert skills["FastAPI"]["declared_level"] == 88 and skills["FastAPI"]["verification"] == "VERIFIED"
    assert out["certifications"][0]["name"] == "PCAP - Python Associate"
    assert (
        out["performance"]["outcomes_reviewed"] > 0 and out["availability_in_window"]["status"] == "AVAILABLE"
    )
    assert out["completed_tasks"] and out["similar_past_tasks"]
    assert rec["result_summary"]["employee_codes"] == ["EMP-001"]


def test_get_employee_past_tasks(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    out, rec = run_one(container, ctx, state, "get_employee_past_tasks", employee_id="EMP-001")
    assert rec["status"] == "ok" and out["employee_code"] == "EMP-001"
    assert out["total_completed_tasks"] == 6 and len(out["completed_tasks"]) == 6
    assert out["similar_to_current_task"]
    assert all(m["similarity_score"] >= 0.5 for m in out["similar_to_current_task"])
    assert all(ct["title"] and ct["task_code"] for ct in out["completed_tasks"])

    filtered, _ = run_one(
        container,
        ctx,
        state,
        "get_employee_past_tasks",
        employee_id="EMP-001",
        task_category="machine_learning",
    )
    assert filtered["total_completed_tasks"] == 6 and filtered["completed_tasks"] == []


def test_get_employee_skills(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, _ = run_one(container, ctx, state, "get_employee_skills", employee_id="EMP-009")
    assert out["employee_code"] == "EMP-009"
    assert any(
        s["stale"] or s["verification"] != "VERIFIED" for s in out["skills"]
    )  # outdated/unverified skills


def test_get_employee_experience(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, _ = run_one(container, ctx, state, "get_employee_experience", employee_id="EMP-001")
    assert out["experiences"] and out["projects"]
    assert any(p["completed_tasks"] > 0 for p in out["projects"])


def test_get_employee_performance(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    out, _ = run_one(container, ctx, state, "get_employee_performance", employee_id="EMP-001")
    assert out["summary"]["outcomes_reviewed"] >= 1 and out["recent_outcomes"]
    assert out["periodic_reviews"], "performance_evaluations seeded for employees with history"
    filtered, _ = run_one(
        container,
        ctx,
        state,
        "get_employee_performance",
        employee_id="EMP-001",
        task_category="machine_learning",
    )
    assert filtered["summary"]["outcomes_reviewed"] == 0 and filtered["summary"]["quality_mean"] is None


def test_get_employee_attendance(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, _ = run_one(container, ctx, state, "get_employee_attendance", employee_id="EMP-005")
    assert out["presence_at_evaluation_time"] == "PRESENT" and out["records"]


def test_get_employee_leave(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, _ = run_one(container, ctx, state, "get_employee_leave", employee_id="EMP-004")
    assert (
        any(lv["status"] == "APPROVED" for lv in out["leaves"]) and out["approved_leave_hours_in_range"] > 0
    )


def test_get_employee_schedule(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, _ = run_one(container, ctx, state, "get_employee_schedule", employee_id="EMP-001")
    assert out["has_schedule"] and out["weekly_schedule"] and out["scheduled_hours_in_range"] > 0
    none, _ = run_one(container, ctx, state, "get_employee_schedule", employee_id="EMP-030")
    assert none["has_schedule"] is False and none["weekly_schedule"] == []  # missing schedule is reported


def test_get_employee_assignments(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    out, _ = run_one(container, ctx, state, "get_employee_assignments", employee_id="EMP-002")
    assert out["assignments"] and all(a["task_code"] for a in out["assignments"])


def test_calculate_employee_workload(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    out, _ = run_one(container, ctx, state, "calculate_employee_workload", employee_id="EMP-014")
    assert out["unknown_remaining_effort_tasks"], "shared task without per-assignee estimate is flagged"
    assert out["workload_certainty"] != "CERTAIN"


def test_calculate_employee_capacity(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    out, _ = run_one(container, ctx, state, "calculate_employee_capacity", employee_id="EMP-002")
    assert (
        out["available_capacity_hours"]
        == max(
            0.0,
            round(
                out["available_working_hours"] - out["committed_work_hours"] - out["other_commitment_hours"],
                2,
            ),
        )
        or out["available_capacity_hours"] == 0
    )
    assert "available_capacity" in out["formula"]


def test_get_employee_availability(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    busy, _ = run_one(container, ctx, state, "get_employee_availability", employee_id="EMP-002")
    assert busy["availability"]["status"] == "BUSY"
    w = state["execution_window"]
    explicit, _ = run_one(
        container,
        ctx,
        state,
        "get_employee_availability",
        employee_id="EMP-001",
        window_start=w["start"],
        window_end=w["end"],
    )
    assert explicit["availability"]["status"] == "AVAILABLE"


def test_get_task_details(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, _ = run_one(container, ctx, state, "get_task_details", task_id="TASK-SCN-02")
    assert out["task_code"] == "TASK-SCN-02" and out["project"]
    assert [d["task_code"] for d in out["dependencies"]] == ["TASK-SCN-01"]
    current, _ = run_one(container, ctx, state, "get_task_details")  # default: the task being researched
    assert current["task_code"] == "TASK-SCN-01"


def test_get_task_required_skills(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    out, _ = run_one(container, ctx, state, "get_task_required_skills", task_id="TASK-SCN-08")
    assert [s["skill"] for s in out["mandatory"]] == ["Python"]
    assert out["required_certifications"] == ["PCAP - Python Associate"]


def test_search_similar_tasks(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, _ = run_one(
        container,
        ctx,
        state,
        "search_similar_tasks",
        skills=["Python", "FastAPI"],
        task_category="backend_development",
    )
    assert out["results"] and out["results"][0]["similarity"] >= out["results"][-1]["similarity"]
    assert any("EMP-001" in r["completed_by"] for r in out["results"])
    assert all(r["title"] for r in out["results"])

    by_query, _ = run_one(
        container,
        ctx,
        state,
        "search_similar_tasks",
        query="payment refund webhook API",
        limit=5,
    )
    assert by_query["results"] and by_query["criteria"]["query"] == "payment refund webhook API"


def test_evaluate_employee_eligibility(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    out, _ = run_one(container, ctx, state, "evaluate_employee_eligibility", employee_id="EMP-003")
    assert out["eligible"] is False
    assert "MANDATORY_SKILL_MISSING" in {r["code"] for r in out["exclusion_reasons"]}


def test_get_candidate_score(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, _ = run_one(container, ctx, state, "get_candidate_score", employee_id="EMP-001")
    assert out["eligible"] and out["suitability_score"] == 85.5  # same as the official recommendation
    assert abs(sum(c["weight"] for c in out["criteria"]) - 1) < 1e-3 and "not a probability" in out["note"]


def test_rank_task_candidates(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, _ = run_one(container, ctx, state, "rank_task_candidates", top_n=3)
    assert out["ranked"][0]["employee_code"] == "EMP-001" and out["ranked"][0]["rank"] == 1
    assert out["exclusion_summary"]["MANDATORY_SKILL_MISSING"] > 0 and len(out["ranked"]) <= 3


def test_get_recommendation_evidence(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    rec = RecommendationService(container).create(
        ctx, RecommendationRequest(task_code="TASK-SCN-01", as_of=AS_OF)
    )
    out, _ = run_one(
        container,
        ctx,
        state,
        "get_recommendation_evidence",
        recommendation_id=str(rec.recommendation_id),
        employee_id="EMP-001",
    )
    assert out["found"] and out["rank"] == 1 and out["score_components"]


def test_explain_exclusion_reason(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    out, _ = run_one(container, ctx, state, "explain_exclusion_reason", employee_id="EMP-004")
    assert not out["eligible"] and out["reasons"][0]["code"] == "ON_LEAVE_DURING_WINDOW"
    assert out["summary"].startswith("Excluded by")


def test_get_team_workload(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, rec = run_one(container, ctx, state, "get_team_workload", team="Mobile Apps")
    assert rec["status"] == "ok" and out["total_teams"] == 1
    mob = out["teams"][0]
    assert mob["team_name"] == "Mobile Apps"
    assert any(m["employee_code"] == "EMP-010" for m in mob["members"])
    assert any(t["task_code"] for m in mob["members"] for t in m["active_tasks"])

    # Does NOT consume max_profile_expansions (max_profile_expansions=1 still allows a subsequent profile call)
    limited_ctx = agent_context(container, ctx, max_profile_expansions=1)
    msgs, recs = execute(
        limited_ctx,
        state,
        call("get_team_workload", "tw1"),
        call("get_employee_profile", "ep1", employee_id="EMP-001"),
    )
    assert [r["status"] for r in recs] == ["ok", "ok"]
    assert content(msgs[0])["total_teams"] >= 1


def test_get_employee_active_tasks(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    out, rec = run_one(container, ctx, state, "get_employee_active_tasks", employee_id="EMP-010")
    assert rec["status"] == "ok" and out["employee_code"] == "EMP-010"
    assert out["active_wip_count"] >= 1 and out["active_tasks"]
    assert all(0 <= t["progress_percent"] <= 100 for t in out["active_tasks"])
    assert out["free_blocks"]

    # Consumes profile expansion budget because it takes employee_id
    limited_ctx = agent_context(container, ctx, max_profile_expansions=1)
    _, recs = execute(
        limited_ctx,
        state,
        call("get_employee_active_tasks", "at1", employee_id="EMP-010"),
        call("get_employee_active_tasks", "at2", employee_id="EMP-002"),
    )
    assert recs[0]["status"] == "ok"
    assert recs[1]["status"] == "rejected" and recs[1]["error_code"] == "PROFILE_EXPANSION_LIMIT"


def test_get_task_progress_history(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    # Seed a progress update on an open task and read its history through the read-only tool
    with container.uow_factory() as uow:
        upd = uow.tasks.update_progress(
            ctx.company.id,
            "TASK-BL-01",
            recorded_by="pytest-tools",
            progress_percent=45,
            note="Initial progress check",
            as_of=AS_OF,
        )
        uow.commit()
        assert upd.new_progress_percent == 45

    out, rec = run_one(container, ctx, state, "get_task_progress_history", task_id="TASK-BL-01", limit=5)
    assert rec["status"] == "ok" and out["task_code"] == "TASK-BL-01"
    assert out["progress_percent"] == 45
    assert out["history"] and out["history"][0]["new_progress_percent"] == 45
    assert out["history"][0]["note"] == "Initial progress check"


def test_inspect_database_schema(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, rec = run_one(container, ctx, state, "inspect_database_schema")
    assert rec["status"] == "ok"
    assert out["adapter_kind"] == "native"
    assert out["dialect"] == "postgresql"
    assert out["read_only"] is True
    assert "public" in out["schemas_scanned"]
    mapped = {m["concept"]: m["table"] for m in out["mapped_concepts"]}
    assert mapped["employees"] == "employees" and mapped["tasks"] == "tasks"
    unmapped_names = [u["table"] for u in out["unmapped_tables"]]
    assert not any(
        n.startswith(("alembic_", "pg_", "sqlite_", "agent_checkpoints."))
        for n in [*mapped.values(), *unmapped_names]
    )

    filtered, _ = run_one(
        container, ctx, state, "inspect_database_schema", table_filter="credential", max_unmapped_tables=10
    )
    assert [u["table"] for u in filtered["unmapped_tables"]] == ["employee_credentials"]
    cred_tbl = filtered["unmapped_tables"][0]
    assert "name" in cred_tbl["columns"]
    assert any("employees.id" in fk for fk in cred_tbl["foreign_keys"])

    no_unmapped, _ = run_one(container, ctx, state, "inspect_database_schema", include_unmapped_tables=False)
    assert no_unmapped["unmapped_tables"] == []

    # Does NOT consume max_profile_expansions budget.
    limited_ctx = agent_context(container, ctx, max_profile_expansions=1)
    _, recs = execute(
        limited_ctx,
        state,
        call("inspect_database_schema", "ds1"),
        call("get_employee_profile", "ep1", employee_id="EMP-001"),
    )
    assert [r["status"] for r in recs] == ["ok", "ok"]


def test_inspect_table_records(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, rec = run_one(
        container,
        ctx,
        state,
        "inspect_table_records",
        table="employees",
        columns=["employee_code", "full_name", "job_title"],
        filters=[{"column": "employee_code", "op": "eq", "value": "EMP-001"}],
        order_by="employee_code",
        order_dir="asc",
        limit=5,
    )
    assert rec["status"] == "ok"
    assert out["table"] == "employees"
    assert out["tenant_scoped"] is True
    assert out["redacted_columns"] == []
    assert out["returned"] == 1 and out["truncated"] is False
    assert out["rows"][0]["employee_code"] == "EMP-001"

    sub, rec2 = run_one(
        container,
        ctx,
        state,
        "inspect_table_records",
        table="employee_credentials",
        columns=["name", "issuer"],
        filters=[{"column": "name", "op": "contains", "value": "python"}],
        order_by="name",
        order_dir="desc",
        limit=5,
    )
    assert rec2["status"] == "ok" and sub["tenant_scoped"] is True
    assert sub["returned"] >= 1 and any("Python" in r["name"] for r in sub["rows"])

    # Does NOT consume max_profile_expansions budget.
    limited_ctx = agent_context(container, ctx, max_profile_expansions=1)
    _, recs = execute(
        limited_ctx,
        state,
        call("inspect_table_records", "tr1", table="employees", columns=["employee_code"], limit=2),
        call("get_employee_profile", "ep2", employee_id="EMP-001"),
    )
    assert [r["status"] for r in recs] == ["ok", "ok"]


def test_get_git_delivery_overview(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, rec = run_one(container, ctx, state, "get_git_delivery_overview", limit=5)
    assert rec["status"] == "ok"
    assert isinstance(out["connected_repos"], int) and isinstance(out["items"], list)
    assert len(out["items"]) <= 5


def test_get_employee_git_activity(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    out, rec = run_one(container, ctx, state, "get_employee_git_activity", employee_id="EMP-001")
    assert rec["status"] == "ok"
    assert out["employee_id"] and out["employee_name"]
    assert isinstance(out["recent_items"], list)


def test_every_registered_tool_was_executed_in_this_module() -> None:
    import sys

    module = sys.modules[__name__]
    tested = {name.removeprefix("test_") for name in dir(module) if name.startswith("test_")}
    assert set(TOOL_NAMES) <= tested


# invalid input, missing records, empty results
def test_invalid_and_missing_inputs(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    agent_ctx = agent_context(container, ctx)
    messages, records = execute(
        agent_ctx,
        state,
        call("get_employee_profile", "missing_arg"),  # employee_id required
        call("get_employee_profile", "extra_arg", employee_id="EMP-001", salary=True),
        call("get_employee_profile", "unknown_emp", employee_id="EMP-999"),
        call("get_task_details", "unknown_task", task_id="TASK-NOPE"),
        call("search_employees", "bad_enum", employment_status="RETIRED"),
        call("get_employee_profile", "malformed", _malformed_arguments="{oops"),
    )
    by_id = {m.tool_call_id: content(m)["error"] for m in messages}
    assert by_id["missing_arg"]["code"] == "INVALID_TOOL_ARGUMENTS"
    assert "salary" in by_id["extra_arg"]["message"]
    assert by_id["unknown_emp"]["code"] == "NOT_FOUND" and by_id["unknown_task"]["code"] == "NOT_FOUND"
    assert (
        by_id["bad_enum"]["code"] == "INVALID_TOOL_ARGUMENTS"
        and by_id["malformed"]["code"] == "INVALID_TOOL_ARGUMENTS"
    )
    status = {r["tool_call_id"]: r["status"] for r in records}
    assert status["missing_arg"] == status["extra_arg"] == status["malformed"] == "rejected"
    assert status["unknown_emp"] == status["unknown_task"] == "error"
    assert all(m.status == "error" for m in messages)


def test_unknown_tool_is_rejected_and_logged(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="app.tools"):
        messages, records = execute(
            agent_context(container, ctx), state, call("execute_sql", query="DROP TABLE x")
        )
    assert content(messages[0])["error"]["code"] == "UNKNOWN_TOOL"
    assert records[0]["status"] == "rejected" and records[0]["error_code"] == "UNKNOWN_TOOL"
    logged = [r for r in caplog.records if r.getMessage() == "agent tool call"]
    assert logged and logged[0].tool == "execute_sql" and logged[0].tool_status == "rejected"  # type: ignore[attr-defined]


def test_database_error_is_structured(test_settings: Any, ctx: RequestContext, state: dict[str, Any]) -> None:
    dead = create_engine("postgresql+psycopg://x:y@127.0.0.1:1/none", connect_args={"connect_timeout": 1})
    broken = AppContainer(test_settings, SqlAlchemyUnitOfWorkFactory(create_session_factory(dead)), None)
    messages, records = execute(
        agent_context(broken, ctx), state, call("get_employee_profile", employee_id="EMP-001")
    )
    err = content(messages[0])["error"]
    assert err["code"] == "DATABASE_UNAVAILABLE" and err["retryable"] and err["category"] == "DATABASE_ERROR"
    assert records[0]["status"] == "error"


def test_timeout(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow(self: AgentQueryService, ref: str) -> Any:
        time.sleep(1.5)
        raise AssertionError("never returned to the model")

    monkeypatch.setattr(AgentQueryService, "employee_skills", slow)
    messages, records = execute(
        agent_context(container, ctx, tool_timeout_seconds=0.3),
        state,
        call("get_employee_skills", employee_id="EMP-001"),
    )
    assert content(messages[0])["error"]["code"] == "TOOL_TIMEOUT"
    assert records[0]["status"] == "timeout" and records[0]["duration_ms"] < 1400


def test_duplicate_budget_and_expansion_limits(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    agent_ctx = agent_context(container, ctx, max_tool_calls=3, max_profile_expansions=2)
    history: list[dict[str, Any]] = []

    def step(*calls: dict[str, Any]) -> tuple[list[Any], dict[str, tuple[str, str | None]]]:
        msgs, recs = execute(agent_ctx, {**state, "agent_tool_results": list(history)}, *calls)
        history.extend(recs)
        return msgs, {r["tool_call_id"]: (r["status"], r["error_code"]) for r in recs}

    first_msgs, s1 = step(call("get_employee_skills", "a", employee_id="EMP-001"))
    msgs, s2 = step(
        call("get_employee_skills", "b", employee_id="EMP-001"),  # identical -> duplicate, not re-executed
        call("get_employee_skills", "c", employee_id="EMP-002"),  # 2nd distinct employee -> allowed
    )
    assert s1["a"] == ("ok", None) and s2["b"] == ("duplicate", None) and s2["c"] == ("ok", None)
    assert msgs[0].content == first_msgs[0].content
    _, s3 = step(call("get_employee_skills", "d", employee_id="EMP-003"))  # 3rd distinct employee
    assert s3["d"] == ("rejected", "PROFILE_EXPANSION_LIMIT")
    _, s4 = step(call("get_task_details", "e"))  # 3rd executed call: within budget (rejections do not count)
    assert s4["e"] == ("ok", None)
    _, s5 = step(call("get_task_required_skills", "f"))  # 4th executed call
    assert s5["f"] == ("rejected", "TOOL_CALL_BUDGET_EXCEEDED")


def test_results_are_size_bounded(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    messages, records = execute(
        agent_context(container, ctx, max_result_items=2),
        state,
        call("search_employees", required_skills=["Python"]),
    )
    out = content(messages[0])
    assert len(out["employees"]) == 2 and out["_truncated"]["original_lengths"]["employees"] > 2
    assert records[0]["result_summary"]["truncated"] is True


def test_async_tool_node_path(container: AppContainer, ctx: RequestContext, state: dict[str, Any]) -> None:
    messages, records = execute(
        agent_context(container, ctx),
        state,
        call("get_employee_availability", "x", employee_id="EMP-001"),
        call("get_employee_availability", "y", employee_id="EMP-002"),
        use_async=True,
    )
    assert [content(m)["availability"]["status"] for m in messages] == ["AVAILABLE", "BUSY"]
    assert [r["status"] for r in records] == ["ok", "ok"]


def test_tool_sessions_are_read_only(container: AppContainer) -> None:
    """Tools run in READ ONLY transactions: PostgreSQL itself rejects any write."""
    with container.uow_factory(read_only=True) as uow:
        with pytest.raises(Exception, match="read-only transaction") as exc:
            uow.session.execute(text("UPDATE employees SET job_title = job_title"))  # type: ignore[attr-defined]
        assert exc.type is not DataSourceUnavailableError


def test_inspect_table_records_security_validation(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any]
) -> None:
    """Rejects SQLi, unknown/system tables, unknown columns, excess limits/filters, and extra args."""
    agent_ctx = agent_context(container, ctx, max_tool_calls=25)
    messages, records = execute(
        agent_ctx,
        state,
        call("inspect_table_records", "sqli_tbl", table="employees; DROP TABLE employees"),
        call("inspect_table_records", "unknown_tbl", table="no_such_table_xyz"),
        call("inspect_table_records", "sys_alembic", table="alembic_version"),
        call("inspect_table_records", "sys_pg", table="pg_catalog.pg_authid"),
        call("inspect_table_records", "sys_info", table="information_schema.tables"),
        call("inspect_table_records", "sys_ckpt", table="agent_checkpoints.checkpoints"),
        call("inspect_table_records", "bad_col", table="employees", columns=["employee_code", "1=1; --"]),
        call(
            "inspect_table_records",
            "bad_flt_col",
            table="employees",
            filters=[{"column": "not_a_column", "op": "eq", "value": "x"}],
        ),
        call("inspect_table_records", "bad_order", table="employees", order_by="id; DROP TABLE employees"),
        call("inspect_table_records", "big_limit", table="employees", limit=26),
        call("inspect_table_records", "zero_limit", table="employees", limit=0),
        call("inspect_table_records", "bad_dir", table="employees", order_dir="sideways"),
        call(
            "inspect_table_records",
            "too_many_flt",
            table="employees",
            filters=[{"column": "employee_code", "op": "eq", "value": f"E{i}"} for i in range(6)],
        ),
        call(
            "inspect_table_records",
            "extra_flt_key",
            table="employees",
            filters=[{"column": "employee_code", "op": "eq", "value": "EMP-001", "sql": "OR 1=1"}],
        ),
        call("inspect_table_records", "raw_sql_arg", table="employees", raw_sql="SELECT * FROM employees"),
    )
    by_id = {m.tool_call_id: content(m)["error"]["code"] for m in messages}
    for cid in (
        "sqli_tbl",
        "unknown_tbl",
        "sys_alembic",
        "sys_pg",
        "sys_info",
        "sys_ckpt",
        "bad_col",
        "bad_flt_col",
        "bad_order",
    ):
        assert by_id[cid] == "INVALID_INPUT", cid
    for cid in ("big_limit", "zero_limit", "bad_dir", "too_many_flt", "extra_flt_key", "raw_sql_arg"):
        assert by_id[cid] == "INVALID_TOOL_ARGUMENTS", cid
    assert all(m.status == "error" for m in messages)
    assert len(records) == len(messages)


def test_inspect_table_records_native_tenant_isolation(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any], pg_engine: Engine
) -> None:
    """In native mode, rows belonging to another company must never leak across tables."""
    other_co_id = uuid.uuid4()
    other_emp_id = uuid.uuid4()
    other_cred_id = uuid.uuid4()
    with pg_engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO companies (id, code, name, timezone, working_weekdays) "
                "VALUES (:id, 'OTH', 'Other Tenant Corp', 'UTC', ARRAY[0,1,2,3,4])"
            ),
            {"id": other_co_id},
        )
        conn.execute(
            text(
                "INSERT INTO employees (id, company_id, employee_code, full_name, job_title, "
                "employment_status, timezone) "
                "VALUES (:id, :cid, 'OTH-999', 'Secret Tenant User', 'Engineer', 'ACTIVE', 'UTC')"
            ),
            {"id": other_emp_id, "cid": other_co_id},
        )
        conn.execute(
            text(
                "INSERT INTO employee_credentials (id, employee_id, name, credential_type, "
                "verification_status) "
                "VALUES (:id, :eid, 'Other Tenant Cert', 'CERTIFICATION', 'VERIFIED')"
            ),
            {"id": other_cred_id, "eid": other_emp_id},
        )
    try:
        co_out, _ = run_one(
            container,
            ctx,
            state,
            "inspect_table_records",
            table="companies",
            columns=["code", "name"],
            limit=25,
        )
        assert co_out["tenant_scoped"] is True
        assert [r["code"] for r in co_out["rows"]] == ["NDS"]

        emp_out, _ = run_one(
            container,
            ctx,
            state,
            "inspect_table_records",
            table="employees",
            columns=["employee_code", "full_name"],
            filters=[{"column": "employee_code", "op": "eq", "value": "OTH-999"}],
            limit=10,
        )
        assert emp_out["tenant_scoped"] is True and emp_out["rows"] == []

        cred_out, _ = run_one(
            container,
            ctx,
            state,
            "inspect_table_records",
            table="employee_credentials",
            columns=["name"],
            filters=[{"column": "name", "op": "contains", "value": "Other Tenant"}],
            limit=10,
        )
        assert cred_out["tenant_scoped"] is True and cred_out["rows"] == []
    finally:
        with pg_engine.begin() as conn:
            conn.execute(text("DELETE FROM companies WHERE id = :id"), {"id": other_co_id})


def test_inspect_adaptive_sqlite_redaction_and_agent_brief(
    test_settings: Settings, tmp_path: Path
) -> None:
    """Adaptive SQLite DB exposes unmapped tables, redacts sensitive columns, blocks filter/sort on them,
    escapes LIKE wildcards, scrubs/truncates cell text, and adds privacy-safe database context to agent brief.
    """
    from app.adaptive import AdaptiveUnitOfWorkFactory
    from app.discovery import SchemaDiscovery

    db_path = tmp_path / "custom_adaptive_tools.db"
    url = f"sqlite:///{db_path}"
    eng = create_engine(url)
    secret_val = "sk-top-secret-db-token-987654"
    register_secrets([secret_val])
    long_note = f"Bearer {secret_val} " + ("A" * 400)
    with eng.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE staff (id INTEGER PRIMARY KEY, full_name TEXT, role TEXT, "
                "email TEXT, active INTEGER)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE staff_certifications ("
                "id INTEGER PRIMARY KEY, "
                "staff_id INTEGER REFERENCES staff(id), "
                "cert_name TEXT, "
                "salary INTEGER, "
                "api_key_hash TEXT, "
                "private_key TEXT, "
                "notes TEXT"
                ")"
            )
        )
        conn.execute(
            text("INSERT INTO staff VALUES (1, 'Nadia Karim', 'Cloud Architect', 'nadia@co.test', 1)")
        )
        conn.execute(
            text(
                "INSERT INTO staff_certifications VALUES "
                "(1, 1, 'AWS Solutions Architect', 155000, 'sha256-deadbeef', 'PEM-PRIVATE', :note1), "
                "(2, 1, '100%_certified!badge', 160000, 'sha256-cafebabe', 'PEM-PRIVATE-2', 'short note')"
            ),
            {"note1": long_note},
        )

    try:
        mapping = SchemaDiscovery(eng).discover(db_url_masked="sqlite:///custom.db")
        uow_factory = AdaptiveUnitOfWorkFactory(eng, mapping)
        adaptive_settings = test_settings.model_copy(update={"database_url": url})
        adaptive_container = AppContainer(
            adaptive_settings,
            uow_factory,
            None,
            adapter_kind="adaptive",
            schema_mapping=mapping,
        )
        with uow_factory(read_only=True) as uow:
            company = uow.companies.get_by_code("DEFAULT")
        assert company is not None
        adaptive_req_ctx = RequestContext(
            company=company, actor="pytest-adaptive", role=Role.MANAGER, request_id="pytest-adaptive"
        )
        from app.domain import (
            ExecutionWindow,
            RequiredSkill,
            RequirementSource,
            TaskCategory,
            TaskComplexity,
            TaskPriority,
            TaskRequirements,
            WindowPreset,
        )

        req_obj = TaskRequirements(
            title="Audit AWS security architecture",
            task_category=TaskCategory.SECURITY,
            required_skills=(
                RequiredSkill(
                    skill_id=uuid.uuid4(),
                    skill_name="AWS",
                    minimum_level=60,
                    mandatory=True,
                    source=RequirementSource.MANAGER,
                ),
            ),
            required_certifications=("AWS Solutions Architect",),
            complexity=TaskComplexity.HIGH,
            complexity_source=RequirementSource.MANAGER,
            estimated_hours=8.0,
            estimated_hours_source=RequirementSource.MANAGER,
            priority=TaskPriority.HIGH,
        )
        win_obj = ExecutionWindow(start=AS_OF, end=AS_OF.replace(day=10), preset=WindowPreset.EXPLICIT)
        adaptive_state: dict[str, Any] = {
            "as_of": AS_OF.isoformat(),
            "requirements": req_obj.model_dump(mode="json"),
            "execution_window": win_obj.model_dump(mode="json"),
            "task_record": None,
            "task_input": {"description": "Check custom certification records."},
            "research_rounds": 1,
            "agent_tool_results": [],
            "messages": [],
        }

        # 1. inspect_database_schema surfaces both mapped concepts and unmapped custom table
        schema_out, schema_rec = run_one(
            adaptive_container, adaptive_req_ctx, adaptive_state, "inspect_database_schema"
        )
        assert schema_rec["status"] == "ok"
        assert schema_out["adapter_kind"] == "adaptive"
        assert schema_out["dialect"] == "sqlite"
        assert schema_out["read_only"] is True
        assert any(m["concept"] == "employees" and m["table"] == "staff" for m in schema_out["mapped_concepts"])
        unmapped = {u["table"]: u for u in schema_out["unmapped_tables"]}
        assert "staff_certifications" in unmapped
        assert "cert_name" in unmapped["staff_certifications"]["columns"]
        assert any("staff.id" in fk for fk in unmapped["staff_certifications"]["foreign_keys"])
        assert not any(t.startswith("sqlite_") for t in unmapped)

        # 2. inspect_table_records returns cert_name, redacts sensitive columns, scrubs secrets & caps length
        rows_out, rows_rec = run_one(
            adaptive_container,
            adaptive_req_ctx,
            adaptive_state,
            "inspect_table_records",
            table="staff_certifications",
            order_by="id",
            order_dir="asc",
            limit=10,
        )
        assert rows_rec["status"] == "ok"
        assert rows_out["tenant_scoped"] is False
        assert rows_out["returned"] == 2 and rows_out["truncated"] is False
        assert rows_out["redacted_columns"] == ["salary", "api_key_hash", "private_key"]
        serialized = json.dumps(rows_out)
        for leaked in ("155000", "160000", "sha256-deadbeef", "PEM-PRIVATE", secret_val):
            assert leaked not in serialized
        first_row = rows_out["rows"][0]
        assert first_row["cert_name"] == "AWS Solutions Architect"
        assert first_row["salary"] == "[REDACTED]"
        assert first_row["api_key_hash"] == "[REDACTED]"
        assert first_row["private_key"] == "[REDACTED]"
        assert len(first_row["notes"]) <= 300 and first_row["notes"].endswith("...")

        # 3. Selecting ONLY a sensitive column never reads/leaks raw value
        only_sens, _ = run_one(
            adaptive_container,
            adaptive_req_ctx,
            adaptive_state,
            "inspect_table_records",
            table="staff_certifications",
            columns=["salary"],
            limit=5,
        )
        assert only_sens["redacted_columns"] == ["salary"]
        assert all(r == {"salary": "[REDACTED]"} for r in only_sens["rows"])

        # 4. LIKE wildcard escaping (%, _, !) matches literal characters only
        wild_out, _ = run_one(
            adaptive_container,
            adaptive_req_ctx,
            adaptive_state,
            "inspect_table_records",
            table="staff_certifications",
            columns=["cert_name"],
            filters=[{"column": "cert_name", "op": "contains", "value": "100%_certified!"}],
        )
        assert [r["cert_name"] for r in wild_out["rows"]] == ["100%_certified!badge"]

        # 5. Filtering or sorting on any sensitive column, or querying sqlite_master, is rejected
        sec_msgs, _ = execute(
            agent_context(adaptive_container, adaptive_req_ctx),
            adaptive_state,
            call(
                "inspect_table_records",
                "flt_salary",
                table="staff_certifications",
                filters=[{"column": "salary", "op": "eq", "value": 155000}],
            ),
            call(
                "inspect_table_records",
                "flt_hash",
                table="staff_certifications",
                filters=[{"column": "api_key_hash", "op": "contains", "value": "dead"}],
            ),
            call("inspect_table_records", "sort_salary", table="staff_certifications", order_by="salary"),
            call("inspect_table_records", "sort_pk", table="staff_certifications", order_by="private_key"),
            call("inspect_table_records", "sqlite_sys", table="sqlite_master"),
        )
        assert all(
            m.status == "error" and content(m)["error"]["code"] == "INVALID_INPUT" for m in sec_msgs
        )

        # 6. Research prompt version bumped and _initial_messages includes compact database brief in adaptive mode
        assert RESEARCH_PROMPT_VERSION == "research-1.3.0"
        msgs = _initial_messages(adaptive_state, agent_context(adaptive_container, adaptive_req_ctx))
        sys_text = str(msgs[0].content)
        human_text = str(msgs[1].content)
        assert "inspect_database_schema" in sys_text and "inspect_table_records" in sys_text
        assert '"adapter": "adaptive"' in human_text
        assert '"unmapped_tables_count":' in human_text
        assert "custom_adaptive_tools.db" not in human_text
    finally:
        eng.dispose()


def test_inspect_multischema_postgresql(
    container: AppContainer, ctx: RequestContext, state: dict[str, Any], pg_engine: Engine
) -> None:
    """Multi-schema PG exposes non-default schema tables as schema.table and redacts sensitive columns."""
    with pg_engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS hr_extra"))
        conn.execute(
            text(
                "CREATE TABLE hr_extra.cert_awards ("
                "id INTEGER PRIMARY KEY, label TEXT, compensation INTEGER"
                ")"
            )
        )
        conn.execute(
            text("INSERT INTO hr_extra.cert_awards VALUES (1, 'CKA Kubernetes', 180000)")
        )
    try:
        schema_out, s_rec = run_one(
            container, ctx, state, "inspect_database_schema", table_filter="hr_extra"
        )
        assert s_rec["status"] == "ok"
        assert "hr_extra" in schema_out["schemas_scanned"]
        assert [u["table"] for u in schema_out["unmapped_tables"]] == ["hr_extra.cert_awards"]

        rec_out, r_rec = run_one(
            container,
            ctx,
            state,
            "inspect_table_records",
            table="hr_extra.cert_awards",
            limit=5,
        )
        assert r_rec["status"] == "ok"
        assert rec_out["table"] == "hr_extra.cert_awards"
        assert rec_out["redacted_columns"] == ["compensation"]
        assert rec_out["rows"] == [{"id": 1, "label": "CKA Kubernetes", "compensation": "[REDACTED]"}]
        assert "180000" not in json.dumps(rec_out)
    finally:
        with pg_engine.begin() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS hr_extra CASCADE"))
