"""Tests for GitHub & GitLab delivery intelligence LangGraph agent tools and schemas."""

from __future__ import annotations

import sys
import types
import uuid
from typing import Any

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from sqlalchemy import Engine, text

from app.agent import RESEARCH_PROMPT, RESEARCH_PROMPT_VERSION, RESEARCH_SYSTEM
from app.engine import AppContainer, RequestContext
from app.schemas import (
    AssignedTaskDetailOut,
    AssignTaskResponse,
    EmployeeGitActivityOut,
    GitDeliveryItemToolOut,
    GitDeliveryOverviewOut,
)
from app.tools import ALL_TOOLS, TOOL_NAMES, build_tools
from tests.helpers import agent_context, call, content, execute, tool_state


def _install_fake_git_snapshot(monkeypatch: pytest.MonkeyPatch, fn: Any) -> None:
    fake_mod = types.ModuleType("app.routes_git")
    fake_mod.get_git_intelligence_snapshot = fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "app.routes_git", fake_mod)


def _sample_items(emp_id: str, emp_name: str, count: int = 30) -> list[dict[str, Any]]:
    providers = ("github", "gitlab")
    states = ("MERGED", "SUBMITTED", "IN_PROGRESS", "NOT_SUBMITTED", "OVERDUE")
    items: list[dict[str, Any]] = []
    for idx in range(count):
        prov = providers[idx % 2]
        st = states[idx % len(states)]
        items.append(
            {
                "task_code": f"SM-{100 + idx}",
                "title": f"Implement service feature #{idx}",
                "provider": prov,
                "repo_name": "sprintmatch-org/core-platform"
                if prov == "github"
                else "sprintmatch-org/erp-and-mobile",
                "branch": f"feat/sm-{100 + idx}",
                "pr_number": 200 + idx if st in ("MERGED", "SUBMITTED") else None,
                "issue_number": 50 + idx,
                "delivery_state": st,
                "assignee_employee_id": emp_id,
                "assignee_name": emp_name,
                "merged_by_name": "Eng. Yasser" if st == "MERGED" else None,
                "comments_count": idx % 4,
                "latest_action": {"action_type": "commit", "summary": f"Updated PR for SM-{100 + idx}"},
                "updated_at": "2026-11-03T09:30:00+00:00",
            }
        )
    return items


@pytest.fixture(scope="module")
def state(container: AppContainer, ctx: RequestContext) -> dict[str, Any]:
    return tool_state(container, ctx)


def test_git_tools_registered_and_documented() -> None:
    tools = build_tools()
    names = {t.name for t in tools}
    assert {"get_git_delivery_overview", "get_employee_git_activity"} <= names
    assert {"get_git_delivery_overview", "get_employee_git_activity"} <= set(TOOL_NAMES)
    assert len(tools) == len(ALL_TOOLS)

    for name in ("get_git_delivery_overview", "get_employee_git_activity"):
        tool_obj = next(t for t in tools if t.name == name)
        schema = convert_to_openai_tool(tool_obj)["function"]
        assert schema["description"] and len(schema["description"]) > 30
        assert "runtime" not in schema["parameters"].get("properties", {})


def test_assign_task_response_git_tracking_and_prompt_guidance() -> None:
    detail = AssignedTaskDetailOut(
        task_id="t-1",
        task_code="SM-101",
        title="Implement webhook",
        employee_id="e-1",
        employee_code="EMP-001",
        employee_name="Sara El-Masry",
        job_title="Senior Backend Engineer",
        assigned_at="2026-11-03T10:00:00Z",
        allocated_hours=8.0,
    )
    default_resp = AssignTaskResponse(message="Assigned", assignment=detail)
    assert default_resp.git_tracking is None

    tracked_resp = AssignTaskResponse(
        message="Assigned",
        assignment=detail,
        git_tracking={"provider": "github", "branch": "feat/sm-101", "issue_number": 42},
    )
    assert tracked_resp.git_tracking == {"provider": "github", "branch": "feat/sm-101", "issue_number": 42}

    assert RESEARCH_PROMPT_VERSION == "research-1.3.0"
    assert RESEARCH_PROMPT == RESEARCH_SYSTEM
    assert "get_git_delivery_overview" in RESEARCH_SYSTEM
    assert "get_employee_git_activity" in RESEARCH_SYSTEM


@pytest.mark.integration
def test_get_git_delivery_overview_clamps_limit_and_filters(
    container: AppContainer,
    ctx: RequestContext,
    state: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_calls: list[dict[str, Any]] = []

    def fake_snapshot(
        _container: Any,
        *,
        company_id: uuid.UUID | None = None,
        employee_id: uuid.UUID | str | None = None,
        provider: str | None = None,
        delivery_state: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        captured_calls.append(
            {
                "company_id": company_id,
                "employee_id": employee_id,
                "provider": provider,
                "delivery_state": delivery_state,
                "limit": limit,
            }
        )
        # Intentionally return 30 unfiltered items so tool-side clamping & filtering are verified too
        items = _sample_items(str(uuid.uuid4()), "Dev One", count=30)
        return {
            "connections": [
                {"id": "c1", "provider": "github", "repo": "sprintmatch-org/core-platform"},
                {"id": "c2", "provider": "gitlab", "repo": "sprintmatch-org/erp-and-mobile"},
            ],
            "kpis": {
                "total_tracked": 30,
                "merged_count": 6,
                "submitted_count": 6,
                "in_progress_count": 6,
                "not_submitted_count": 6,
                "overdue_count": 6,
                "completion_rate_percent": 20.0,
            },
            "items": items,
            "developer_summary": None,
            "developer_matrix": [],
        }

    _install_fake_git_snapshot(monkeypatch, fake_snapshot)

    # 1. Upper clamp (limit=99 -> clamped to 25), lower clamp (limit=0 -> clamped to 1), and negative clamp
    msgs, recs = execute(
        agent_context(container, ctx, max_profile_expansions=1),
        state,
        call("get_git_delivery_overview", "ov_high", limit=99),
        call("get_git_delivery_overview", "ov_low", limit=0),
        call("get_git_delivery_overview", "ov_filter", provider="GitHub", delivery_state="merged", limit=10),
    )
    assert [r["status"] for r in recs] == ["ok", "ok", "ok"]

    high_out = GitDeliveryOverviewOut.model_validate(content(msgs[0]))
    assert high_out.connected_repos == 2
    assert high_out.providers == ["github", "gitlab"]
    assert len(high_out.items) == 25
    assert isinstance(high_out.items[0], GitDeliveryItemToolOut)
    assert high_out.items[0].latest_action_summary == "Updated PR for SM-100"

    low_out = GitDeliveryOverviewOut.model_validate(content(msgs[1]))
    assert len(low_out.items) == 1

    flt_out = GitDeliveryOverviewOut.model_validate(content(msgs[2]))
    assert flt_out.providers == ["github"]
    assert flt_out.items and all(
        it.provider == "github" and it.delivery_state == "MERGED" for it in flt_out.items
    )

    # tool calls run concurrently, so inspect captured snapshot calls order-independently
    assert sorted(c["limit"] for c in captured_calls) == [1, 10, 25]
    assert all(c["company_id"] == ctx.company.id for c in captured_calls)
    assert any(c["provider"] == "github" and c["delivery_state"] == "MERGED" for c in captured_calls)

    # 2. Invalid provider / delivery_state produce structured tool errors
    err_msgs, err_recs = execute(
        agent_context(container, ctx),
        state,
        call("get_git_delivery_overview", "bad_prov", provider="bitbucket"),
        call("get_git_delivery_overview", "bad_state", delivery_state="ARCHIVED"),
    )
    assert all(r["status"] == "error" for r in err_recs)
    assert content(err_msgs[0])["error"]["code"] == "INVALID_INPUT"
    assert content(err_msgs[1])["error"]["code"] == "INVALID_INPUT"


@pytest.mark.integration
def test_get_employee_git_activity_and_tenant_isolation(
    container: AppContainer,
    ctx: RequestContext,
    state: dict[str, Any],
    pg_engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with container.uow_factory(read_only=True) as uow:
        emp1 = uow.employees.get_employee_by_code(ctx.company.id, "EMP-001")
    assert emp1 is not None

    snapshot_employee_ids: list[Any] = []

    def fake_employee_snapshot(
        _container: Any,
        *,
        company_id: uuid.UUID | None = None,
        employee_id: uuid.UUID | str | None = None,
    ) -> dict[str, Any]:
        snapshot_employee_ids.append((company_id, employee_id))
        items = _sample_items(str(emp1.id), emp1.full_name, count=4)
        return {
            "connections": [{"id": "c1", "provider": "github", "repo": "sprintmatch-org/core-platform"}],
            "kpis": {},
            "items": items,
            "developer_summary": {
                "employee_id": str(emp1.id),
                "employee_name": emp1.full_name,
                "git_handle": "emp001-dev",
                "assigned_count": 4,
                "submitted_count": 2,
                "merged_count": 1,
                "not_submitted_count": 1,
                "overdue_count": 1,
                "comments_count": 7,
                "reviews_count": 5,
                "commits_count": 14,
                "delivery_score": 84.5,
                "last_active_at": "2026-11-03T09:45:00+00:00",
                "latest_action_summary": "Merged PR #200 into main",
            },
            "developer_matrix": [],
        }

    _install_fake_git_snapshot(monkeypatch, fake_employee_snapshot)

    # 1. Works with both employee UUID and employee code via ToolNode (async too)
    msgs, recs = execute(
        agent_context(container, ctx),
        state,
        call("get_employee_git_activity", "by_uuid", employee_id=emp1.id),
        call("get_employee_git_activity", "by_code", employee_id="EMP-001"),
        use_async=True,
    )
    assert [r["status"] for r in recs] == ["ok", "ok"]
    out_uuid = EmployeeGitActivityOut.model_validate(content(msgs[0]))
    out_code = EmployeeGitActivityOut.model_validate(content(msgs[1]))
    assert out_uuid.employee_id == str(emp1.id) and out_uuid.employee_name == emp1.full_name
    assert out_uuid.git_handle == "emp001-dev"
    assert out_uuid.merged_count == 1 and out_uuid.delivery_score == 84.5
    assert len(out_uuid.recent_items) == 4
    assert out_code == out_uuid
    assert recs[1]["result_summary"]["employee_codes"] == ["EMP-001"]
    assert snapshot_employee_ids[0] == (ctx.company.id, emp1.id)

    # 2. Cross-tenant employee UUID and code must fail closed with NOT_FOUND before hitting Git snapshot
    other_co_id = uuid.uuid4()
    other_emp_id = uuid.uuid4()
    with pg_engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO companies (id, code, name, timezone, working_weekdays) "
                "VALUES (:id, 'GITOTH', 'Other Git Tenant', 'UTC', ARRAY[0,1,2,3,4])"
            ),
            {"id": other_co_id},
        )
        conn.execute(
            text(
                "INSERT INTO employees (id, company_id, employee_code, full_name, job_title, "
                "employment_status, timezone) "
                "VALUES (:id, :cid, 'OTH-777', 'Cross Tenant Dev', 'Engineer', 'ACTIVE', 'UTC')"
            ),
            {"id": other_emp_id, "cid": other_co_id},
        )
    try:
        snapshot_employee_ids.clear()
        iso_msgs, iso_recs = execute(
            agent_context(container, ctx),
            state,
            call("get_employee_git_activity", "cross_uuid", employee_id=str(other_emp_id)),
            call("get_employee_git_activity", "cross_code", employee_id="OTH-777"),
            call("get_employee_git_activity", "missing_uuid", employee_id=str(uuid.uuid4())),
        )
        assert [r["status"] for r in iso_recs] == ["error", "error", "error"]
        for m in iso_msgs:
            assert content(m)["error"]["code"] == "NOT_FOUND"
        assert snapshot_employee_ids == []  # Snapshot was never called for unauthorized/missing employees
    finally:
        with pg_engine.begin() as conn:
            conn.execute(text("DELETE FROM companies WHERE id = :id"), {"id": other_co_id})


@pytest.mark.integration
def test_git_tools_graceful_fallback_when_routes_git_missing_or_errors(
    container: AppContainer,
    ctx: RequestContext,
    state: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate routes_git unavailable during parallel boot / import failure
    monkeypatch.setitem(sys.modules, "app.routes_git", None)
    msgs_missing, recs_missing = execute(
        agent_context(container, ctx),
        state,
        call("get_git_delivery_overview", "ov_missing"),
        call("get_employee_git_activity", "emp_missing", employee_id="EMP-001"),
    )
    assert [r["status"] for r in recs_missing] == ["ok", "ok"]
    ov_empty = GitDeliveryOverviewOut.model_validate(content(msgs_missing[0]))
    emp_empty = EmployeeGitActivityOut.model_validate(content(msgs_missing[1]))
    assert ov_empty.connected_repos == 0 and ov_empty.items == []
    assert emp_empty.assigned_count == 0 and emp_empty.recent_items == []

    # Simulate unexpected runtime exception inside get_git_intelligence_snapshot
    def broken_snapshot(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("transient git state error")

    _install_fake_git_snapshot(monkeypatch, broken_snapshot)
    msgs_err, recs_err = execute(
        agent_context(container, ctx),
        state,
        call("get_git_delivery_overview", "ov_broken"),
        call("get_employee_git_activity", "emp_broken", employee_id="EMP-001"),
    )
    assert [r["status"] for r in recs_err] == ["ok", "ok"]
    assert GitDeliveryOverviewOut.model_validate(content(msgs_err[0])).total_tracked == 0
    assert EmployeeGitActivityOut.model_validate(content(msgs_err[1])).delivery_score == 0.0
