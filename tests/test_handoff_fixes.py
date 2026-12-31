"""Regression tests for production handoff backend fixes (P0/P1)."""

from __future__ import annotations

import copy
import importlib
import json
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel
from sqlalchemy import create_engine, text

from app.adaptive import AdaptiveUnitOfWorkFactory, _parse_skill_entries
from app.agent import RESEARCH_CORE_TOOL_NAMES, RESEARCH_CORE_TOOLS
from app.core import Settings, get_settings
from app.discovery import ColumnMap, SchemaDiscovery
from app.domain import AttendanceRecord, AttendanceStatus
from app.llm import ChatMessage, LLMConfig, OpenAICompatibleProvider
from app.routes_git import (
    _build_developer_matrix,
    _clean_comment_text,
    _EmployeeMatcher,
    _humanize_delivery_state,
    _provider_display_name,
)
from app.schemas import AttendanceSnapshotOut
from app.tools import ALL_TOOLS

# ===========================================================================
# 1. Eliminate Comma-Split Sentence Fragments in Skills
# ===========================================================================


def test_parse_skill_entries_rejects_prose_fragments_and_keeps_real_skills() -> None:
    prose = "Implement webhook, and dead-letter retry queue for billing webhooks."
    assert _parse_skill_entries(prose) == []

    prose_connectors = (
        "configure Redis cluster, expose GraphQL endpoint, "
        "build microservice, create audit log, to support SSO, with OAuth2."
    )
    assert _parse_skill_entries(prose_connectors) == []

    valid = "Python, PostgreSQL, FastAPI, Docker, Kubernetes"
    names = [name for name, _ in _parse_skill_entries(valid)]
    assert names == ["Python", "PostgreSQL", "FastAPI", "Docker", "Kubernetes"]


def test_prose_task_descriptions_never_leak_into_catalog_or_employee_skills(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "prose_tasks.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False}
    )
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE hr_employee ("
                    "id INTEGER PRIMARY KEY, name TEXT, work_email TEXT, job_title TEXT, active INTEGER)"
                )
            )
            conn.execute(
                text(
                    "CREATE TABLE project_task ("
                    "id INTEGER PRIMARY KEY, name TEXT, description TEXT, "
                    "user_id INTEGER, state TEXT, allocated_hours REAL)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO hr_employee (id, name, work_email, job_title, active) "
                    "VALUES (1, 'Ahmed Farouk', 'ahmed@diwan.dev', 'Principal Backend Engineer', 1)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO project_task (id, name, description, user_id, state, allocated_hours) VALUES "
                    "(1, 'Billing Webhooks', "
                    "'Implement webhook, and dead-letter retry queue for billing webhooks.', 1, 'done', 12.0), "
                    "(2, 'API Gateway', "
                    "'Configure PostgreSQL, Redis, and FastAPI endpoints for invoice sync.', 1, 'in_progress', 8.0)"
                )
            )

        mapping = SchemaDiscovery(engine).discover()
        # Description must NOT be mapped as tasks.skills_text
        assert mapping.tasks.col("description") == "description"
        assert mapping.tasks.col("skills_text") != "description"

        # Verify clean skill catalog & employee skills under discovered mapping
        factory = AdaptiveUnitOfWorkFactory(engine, mapping)
        with factory() as uow:
            company = uow.companies.get_by_code("DEFAULT") or uow.companies.list_all()[0]
            catalog_names = [s.name for s in uow.tasks.get_skill_catalog(company.id)]
            emp_ids = uow.employees.list_employee_ids(company.id)
            profiles = uow.employees.get_profiles(company.id, emp_ids)
            emp_skill_names = [es.skill_name for p in profiles.values() for es in p.skills]

        for bad_fragment in (
            "Implement webhook",
            "and dead-letter retry queue for billing webhooks.",
            "and FastAPI endpoints for invoice sync.",
        ):
            assert bad_fragment not in catalog_names
            assert bad_fragment not in emp_skill_names

        # Even if a persisted mapping explicitly pointed skills_text -> description, adaptive guard blocks it
        forced_mapping = copy.deepcopy(mapping)
        forced_mapping.tasks.columns["skills_text"] = ColumnMap(
            domain_field="skills_text", actual_column="description", confidence=0.75
        )
        factory_forced = AdaptiveUnitOfWorkFactory(engine, forced_mapping)
        with factory_forced() as uow:
            company = uow.companies.get_by_code("DEFAULT") or uow.companies.list_all()[0]
            forced_catalog = [s.name for s in uow.tasks.get_skill_catalog(company.id)]
            emp_ids = uow.employees.list_employee_ids(company.id)
            profiles = uow.employees.get_profiles(company.id, emp_ids)
            forced_emp_skills = [es.skill_name for p in profiles.values() for es in p.skills]

        for bad_fragment in (
            "Implement webhook",
            "and dead-letter retry queue for billing webhooks.",
        ):
            assert bad_fragment not in forced_catalog
            assert bad_fragment not in forced_emp_skills
    finally:
        engine.dispose()


# ===========================================================================
# 2. Recommendation Pipeline Speed & Lean Defaults
# ===========================================================================


class _DummyOut(BaseModel):
    ok: bool


def test_llm_retry_default_and_max_tokens_and_core_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    s = Settings(_env_file=None, api_keys=[])
    assert s.llm_max_retry_wait_seconds == 6.0

    # Verify OpenAICompatibleProvider applies max_tokens defaults: 1024 structured/tool, 600 text
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "llama-3.3-70b-versatile",
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    provider = OpenAICompatibleProvider(
        LLMConfig(
            provider="openai_compatible",
            model="llama-3.3-70b-versatile",
            base_url="https://api.groq.com/openai/v1",
            api_key="test-key",
        ),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    provider.generate_structured(
        [ChatMessage(role="user", content="check")], _DummyOut, schema_name="dummy"
    )
    provider.generate_text([ChatMessage(role="user", content="explain")])
    provider.chat([{"role": "user", "content": "research"}], tools=None)

    assert seen_bodies[0]["max_tokens"] == 1024
    assert seen_bodies[1]["max_tokens"] == 600
    assert seen_bodies[2]["max_tokens"] == 1024

    # Verify RESEARCH_CORE_TOOLS is a focused subset while ALL_TOOLS keeps all 28
    assert len(ALL_TOOLS) == 28
    assert len(RESEARCH_CORE_TOOLS) == len(RESEARCH_CORE_TOOL_NAMES)
    assert len(RESEARCH_CORE_TOOLS) <= 10
    assert {t.name for t in RESEARCH_CORE_TOOLS} < {t.name for t in ALL_TOOLS}

    # Verify Vercel bootstrap applies lean serverless defaults
    db_file = tmp_path / "vercel_defaults.db"
    eng = create_engine(f"sqlite:///{db_file.as_posix()}")
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE employees (id INTEGER PRIMARY KEY, full_name TEXT, email TEXT)"))
        conn.execute(text("INSERT INTO employees (id, full_name, email) VALUES (1, 'Alice', 'a@example.com')"))
    eng.dispose()

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("SCHEMA_MAPPING_PATH", str(tmp_path / "schema_mapping.json"))
    for var in (
        "AGENT_TOOL_MODE",
        "LLM_MAX_RETRY_WAIT_SECONDS",
        "AGENT_MAX_TOOL_CALLS",
        "AGENT_MAX_TOOL_RESULT_CHARS",
        "AGENT_MAX_PROFILE_EXPANSIONS",
    ):
        monkeypatch.delenv(var, raising=False)

    get_settings.cache_clear()
    sys.modules.pop("index", None)
    try:
        importlib.import_module("index")
        assert os.environ["AGENT_TOOL_MODE"] == "native"
        assert os.environ["LLM_MAX_RETRY_WAIT_SECONDS"] == "4.0"
        assert os.environ["AGENT_MAX_TOOL_CALLS"] == "6"
        assert os.environ["AGENT_MAX_TOOL_RESULT_CHARS"] == "4000"
        assert os.environ["AGENT_MAX_PROFILE_EXPANSIONS"] == "4"
    finally:
        sys.modules.pop("index", None)
        get_settings.cache_clear()


# ===========================================================================
# 3. Employee 360 Live Elapsed HOURS TODAY
# ===========================================================================


def test_attendance_snapshot_computes_live_elapsed_hours_when_checked_in() -> None:
    check_in = datetime(2026, 12, 31, 8, 30, tzinfo=UTC)
    as_of = datetime(2026, 12, 31, 14, 0, tzinfo=UTC)
    rec = AttendanceRecord(
        work_date=date(2026, 12, 31),
        check_in=check_in,
        check_out=None,
        status=AttendanceStatus.PRESENT,
    )
    snap_live = AttendanceSnapshotOut.from_record(rec, as_of=as_of)
    assert snap_live.worked_hours == 5.5

    # Without as_of, checked-in open record remains None
    snap_no_as_of = AttendanceSnapshotOut.from_record(rec)
    assert snap_no_as_of.worked_hours is None

    # Clamped at [0.0, 16.0]
    snap_clamped_high = AttendanceSnapshotOut.from_record(
        rec, as_of=check_in + timedelta(hours=24)
    )
    assert snap_clamped_high.worked_hours == 16.0
    snap_clamped_low = AttendanceSnapshotOut.from_record(
        rec, as_of=check_in - timedelta(hours=2)
    )
    assert snap_clamped_low.worked_hours == 0.0


# ===========================================================================
# 4. Employee 360 Git Delivery Coverage & Clean Copy
# ===========================================================================


def test_real_developer_matrix_handles_mapped_and_unmapped_contributors_and_clean_copy() -> None:
    employees = [
        {
            "employee_id": "emp-0",
            "employee_code": "EMP-000",
            "full_name": "Ahmed Farouk",
            "email": "ahmed.farouk@diwan.dev",
            "job_title": "Principal Engineer",
            "department_name": "Engineering",
            "suggested_handle": "ahmed.farouk",
        },
        {
            "employee_id": "emp-1",
            "employee_code": "EMP-001",
            "full_name": "Sara El-Sayed",
            "email": "sara.elsayed@diwan.dev",
            "job_title": "Senior Engineer",
            "department_name": "Engineering",
            "suggested_handle": "sara.elsayed",
        },
    ]
    items = [
        {
            "id": "live-1",
            "provider": "github",
            "delivery_state": "MERGED",
            "assignee_employee_id": "emp-0",
            "assignee_name": "Ahmed Farouk",
            "assignee_git_handle": "ahmed.farouk",
            "reviewer_names": ["sara.elsayed"],
            "comments": [
                {
                    "author_name": "Sara El-Sayed",
                    "author_handle": "sara.elsayed",
                    "body": "LGTM!",
                }
            ],
            "commits_count": 2,
            "updated_at": "2026-12-31T13:00:00+00:00",
            "latest_action": {"summary": "Merged PR #1"},
        }
    ]
    feed = [
        {
            "event_type": "commit",
            "provider": "github",
            "actor_employee_id": "emp-0",
            "actor_name": "Ahmed Farouk",
            "actor_handle": "ahmed.farouk",
            "summary": "feat: upgrade core architecture",
            "created_at": "2026-12-31T12:00:00+00:00",
        },
        {
            "event_type": "commit",
            "provider": "github",
            "actor_employee_id": None,
            "actor_name": "External Dev",
            "actor_handle": "ext-dev",
            "summary": "docs: add deployment notes",
            "created_at": "2026-12-31T12:30:00+00:00",
        },
    ]

    matcher = _EmployeeMatcher(employees, {})
    matrix = _build_developer_matrix(employees, items, feed, matcher)
    ahmed_row = next(r for r in matrix if r["employee_id"] == "emp-0")
    sara_row = next(r for r in matrix if r["employee_id"] == "emp-1")
    ext_row = next(r for r in matrix if r["employee_id"] is None and r["git_handle"] == "ext-dev")

    assert ahmed_row["assigned_count"] == 1
    assert ahmed_row["merged_count"] == 1
    assert ahmed_row["commits_count"] == 2
    assert sara_row["reviews_count"] == 1
    assert sara_row["comments_count"] == 1
    assert ext_row["commits_count"] == 1

    # Clean GitHub / GitLab casing, humanized states, and HTML/bot comment stripping
    assert _provider_display_name("github") == "GitHub"
    assert _provider_display_name("gitlab") == "GitLab"
    assert _humanize_delivery_state("CHANGES_REQUESTED") == "Changes requested"
    assert _humanize_delivery_state("NOT_SUBMITTED") == "Not submitted"
    assert (
        _clean_comment_text(
            "<!-- meta --><strong>Autofix</strong> ready.<details><summary>Share</summary>links</details>"
        )
        == "Autofix ready."
    )
