"""Unit tests for adaptive schema discovery, security redaction/auth/rate-limiting, and tool schema invariants."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from sqlalchemy import create_engine, text

from app.adaptive import _saved_mapping_is_usable, employment_status, resolve
from app.agent import RecommendationService
from app.core import (
    ApiKeyAuthenticator,
    ApiKeyConfig,
    AuthenticationError,
    AuthorizationError,
    DataSourceUnavailableError,
    JsonFormatter,
    NotFoundError,
    RateLimiter,
    RateLimitExceededError,
    Settings,
    categorize,
    hash_api_key,
    redact,
    register_secrets,
)
from app.discovery import SchemaDiscovery
from app.domain import (
    AvailabilityStatus,
    Company,
    EmploymentStatus,
    ErrorCategory,
    RecommendationStatus,
    Role,
)
from app.engine import AppContainer, RequestContext
from app.llm import MockLLMProvider
from app.schemas import ExecutionWindowRequest, RecommendationRequest, TaskSpecification
from app.tools import (
    ALL_TOOLS,
    TOOL_NAMES,
    AgentLimits,
    ToolResultTooLargeError,
    bounded_json,
    format_tool_error,
)

# ===========================================================================
# Adaptive Database Tests
# ===========================================================================

AS_OF = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)


def _foreign_company() -> Company:
    return Company(
        id=uuid.uuid4(),
        code="default",
        name="Foreign Corp",
        timezone="UTC",
        working_weekdays=(0, 1, 2, 3, 4),
    )


def _req_ctx(company: Company) -> RequestContext:
    return RequestContext(company=company, actor="tester", role=Role.MANAGER, request_id="test-adaptive")


def test_arbitrary_foreign_sqlite_schema_end_to_end(tmp_path) -> None:  # type: ignore[no-untyped-def]
    db_file = tmp_path / "foreign_hr.db"
    url = f"sqlite:///{db_file}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE staff_members (
                    emp_no INTEGER PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    role_title TEXT,
                    dept_name TEXT,
                    tech_stack TEXT,
                    yrs_exp REAL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE work_items (
                    code TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    assignee_ref INTEGER,
                    est_hrs REAL,
                    state TEXT,
                    due_date TEXT,
                    FOREIGN KEY(assignee_ref) REFERENCES staff_members(emp_no)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO staff_members (emp_no, full_name, role_title, dept_name, tech_stack, yrs_exp) VALUES
                (101, 'Sara Nabil', 'Senior Backend Engineer', 'Platform', '{"Python": 5, "FastAPI": 5, "SQL": 4}', 6.0),
                (102, 'Karim Adel', 'Backend Developer', 'Platform', '{"Python": 4, "FastAPI": 4, "SQL": 4}', 4.0),
                (103, 'Mona Zaki', 'Frontend Developer', 'Web', 'React, TypeScript, Tailwind', 5.0)
                """
            )
        )
        due = (AS_OF + timedelta(days=7)).isoformat()
        conn.execute(
            text(
                """
                INSERT INTO work_items (code, summary, assignee_ref, est_hrs, state, due_date) VALUES
                ('WI-1', 'Core billing job', 102, 42.0, 'IN_PROGRESS', :due),
                ('WI-2', 'Finished API cleanup', 101, 6.0, 'DONE', :due)
                """
            ),
            {"due": due},
        )

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    assert mapping.is_usable()
    assert mapping.employees.actual_table == "staff_members"
    assert mapping.employees.col("skills_text") == "tech_stack"
    assert mapping.employees.col("department_name") == "dept_name"
    assert mapping.tasks.actual_table == "work_items"
    assert mapping.tasks.col("assignee_id") == "assignee_ref"

    settings = Settings(
        database_url=url,  # type: ignore[arg-type]
        schema_mapping_path=str(tmp_path / "mapping.json"),
        checkpointer="none",
        llm_provider="none",
        agent_tool_mode="disabled",
    )
    resolved = resolve(engine, settings, db_url_masked=url)
    assert resolved.kind == "adaptive"

    container = AppContainer(
        settings,
        resolved.factory,
        None,
        adapter_kind=resolved.kind,
        schema_mapping=resolved.mapping,
    )
    service = RecommendationService(container, persist=False)
    company = _foreign_company()
    ctx = _req_ctx(company)

    # Karim (102) has a 42h active work_item so lacks free sprint hours; Sara (101) has full capacity + 5/5->100 skill
    resp = service.create(
        ctx,
        RecommendationRequest(
            task=TaskSpecification(
                title="",
                description="Build an idempotent payment API with Python and FastAPI",
                auto_complete=True,
            ),
            execution_window=ExecutionWindowRequest(preset="NEXT_WORKING_DAYS", working_days=5),
            as_of=AS_OF,
        ),
    )
    assert resp.status == RecommendationStatus.SUCCESS
    assert resp.primary_candidate is not None
    assert resp.primary_candidate.name == "Sara Nabil"
    # Sara's completed foreign work item ('WI-2: Finished API cleanup') is matched by text/hinted skills
    assert resp.primary_candidate.similar_past_tasks
    assert resp.primary_candidate.similar_past_tasks[0].task_code == "WI-2"
    assert resp.primary_candidate.similar_past_tasks[0].similarity_score >= 0.5
    karim = next(c for c in resp.excluded_candidates if c.name == "Karim Adel")
    assert karim.availability_status in (AvailabilityStatus.BUSY, AvailabilityStatus.PARTIALLY_AVAILABLE)
    engine.dispose()


def test_minimal_hr_schema_synthesizes_skills_from_job_titles(tmp_path) -> None:  # type: ignore[no-untyped-def]
    url = f"sqlite:///{tmp_path / 'minimal.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE people (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    job_title TEXT,
                    department TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO people (id, name, job_title, department) VALUES
                (1, 'Tarek Hassan', 'Senior React & Next.js Frontend Engineer', 'Web'),
                (2, 'Nourhan Ali', 'DevOps & Kubernetes Infrastructure Engineer', 'Cloud')
                """
            )
        )

    settings = Settings(
        database_url=url,  # type: ignore[arg-type]
        schema_mapping_path=str(tmp_path / "min_map.json"),
        checkpointer="none",
        llm_provider="none",
        agent_tool_mode="disabled",
    )
    resolved = resolve(engine, settings, db_url_masked=url)
    service = RecommendationService(AppContainer(settings, resolved.factory, None), persist=False)
    resp = service.create(
        _req_ctx(_foreign_company()),
        RecommendationRequest(
            task=TaskSpecification(
                description="Build responsive React and Next.js analytics dashboard UI",
                auto_complete=True,
            ),
            execution_window=ExecutionWindowRequest(preset="NEXT_WORKING_DAYS", working_days=5),
            as_of=AS_OF,
        ),
    )
    assert resp.status in (RecommendationStatus.SUCCESS, RecommendationStatus.PARTIAL_DATA)
    assert resp.primary_candidate is not None
    assert resp.primary_candidate.name == "Tarek Hassan"
    assert any(c.name == "Nourhan Ali" for c in resp.excluded_candidates)
    engine.dispose()


def test_llm_schema_refinement_and_hallucination_rejection(tmp_path) -> None:  # type: ignore[no-untyped-def]
    url = f"sqlite:///{tmp_path / 'cryptic.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE tbl_roster_x (
                    k_pk INTEGER PRIMARY KEY,
                    c_label TEXT NOT NULL,
                    c_mail TEXT,
                    c_tags TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO tbl_roster_x (k_pk, c_label, c_mail, c_tags) VALUES
                (1, 'Youssef Omar', 'youssef@corp.io', 'Python:90, Docker:80')
                """
            )
        )

    llm_payload = {
        "mappings": [
            {
                "concept": "employees",
                "table": "tbl_roster_x",
                "columns": {
                    "id": "k_pk",
                    "full_name": "c_label",
                    "email": "c_mail",
                    "skills_text": "c_tags",
                    "job_title": "nonexistent_hallucinated_col",
                },
            },
            {
                "concept": "tasks",
                "table": "hallucinated_table",
                "columns": {"id": "id"},
            },
        ]
    }
    mock_llm = MockLLMProvider([json.dumps(llm_payload)])
    mapping = SchemaDiscovery(engine, llm=mock_llm).discover(db_url_masked=url)
    assert mapping.is_usable()
    assert mapping.employees.actual_table == "tbl_roster_x"
    assert mapping.employees.col("full_name") == "c_label"
    assert mapping.employees.col("skills_text") == "c_tags"
    # Hallucinated column & hallucinated table are strictly rejected
    assert mapping.employees.col("job_title") is None
    assert mapping.tasks.actual_table is None
    engine.dispose()


def test_saved_mapping_isolated_across_different_databases(tmp_path) -> None:  # type: ignore[no-untyped-def]
    url_a = f"sqlite:///{tmp_path / 'a.db'}"
    url_b = f"sqlite:///{tmp_path / 'b.db'}"
    for u in (url_a, url_b):
        eng = create_engine(u)
        with eng.begin() as conn:
            conn.execute(text("CREATE TABLE employees (id INTEGER PRIMARY KEY, full_name TEXT);"))
        eng.dispose()

    eng_a = create_engine(url_a)
    mapping_a = SchemaDiscovery(eng_a).discover(db_url_masked=url_a)
    assert _saved_mapping_is_usable(mapping_a, eng_a, db_url_masked=url_a)
    assert not _saved_mapping_is_usable(mapping_a, eng_a, db_url_masked=url_b)
    eng_a.dispose()


def test_employment_status_coercion_handles_missing_and_arabic() -> None:
    assert employment_status(None, default_if_missing=EmploymentStatus.ACTIVE) == EmploymentStatus.ACTIVE
    assert employment_status(None) == EmploymentStatus.INACTIVE
    assert employment_status("نشط") == EmploymentStatus.ACTIVE
    assert employment_status("مستقيل") == EmploymentStatus.INACTIVE

# ===========================================================================
# Security & Tool Schema Tests
# ===========================================================================

def test_redaction_of_secrets() -> None:
    register_secrets(["super-secret-value"])
    text = redact(
        "Authorization: Bearer abc.def api_key=xyz123 password='hunter2' "
        "url=postgresql+psycopg://user:pw123@host/db token=sk-abcdefghijk super-secret-value"
    )
    for leaked in ("abc.def", "xyz123", "hunter2", "pw123", "sk-abcdefghijk", "super-secret-value"):
        assert leaked not in text
    record = logging.makeLogRecord(
        {"msg": "calling with x-api-key: topsecret", "levelname": "INFO", "name": "t"}
    )
    assert "topsecret" not in JsonFormatter().format(record)


def test_api_key_authentication() -> None:
    auth = ApiKeyAuthenticator(
        [ApiKeyConfig(name="m", role=Role.MANAGER, company_code="NDS", key_sha256=hash_api_key("k1"))]
    )
    principal = auth.authenticate("k1")
    assert principal.role == Role.MANAGER and principal.company_code == "NDS"
    for bad in (None, "", "k2"):
        with pytest.raises(AuthenticationError):
            auth.authenticate(bad)
    with pytest.raises(AuthorizationError):
        principal.require(Role.ADMIN)


def test_rate_limiter() -> None:
    limiter = RateLimiter(per_minute=2)
    limiter.check("a")
    limiter.check("a")
    limiter.check("b")
    with pytest.raises(RateLimitExceededError):
        limiter.check("a")


REQUIRED_TOOLS = {
    "search_employees",
    "get_employee_profile",
    "get_employee_skills",
    "get_employee_experience",
    "get_employee_performance",
    "get_employee_past_tasks",
    "get_employee_attendance",
    "get_employee_leave",
    "get_employee_schedule",
    "get_employee_assignments",
    "calculate_employee_workload",
    "calculate_employee_capacity",
    "get_employee_availability",
    "get_team_workload",
    "get_employee_active_tasks",
    "get_task_details",
    "get_task_required_skills",
    "search_similar_tasks",
    "get_task_progress_history",
    "evaluate_employee_eligibility",
    "get_candidate_score",
    "rank_task_candidates",
    "get_recommendation_evidence",
    "explain_exclusion_reason",
    "inspect_database_schema",
    "inspect_table_records",
    "get_git_delivery_overview",
    "get_employee_git_activity",
}


def test_tool_set_is_closed_and_read_only() -> None:
    assert set(TOOL_NAMES) == REQUIRED_TOOLS
    forbidden = ("sql", "exec", "shell", "update", "delete", "create", "assign_", "write", "set_")
    assert not [n for n in TOOL_NAMES if any(f in n for f in forbidden)]


def test_tool_schemas_hide_runtime_and_are_documented() -> None:
    for tool in ALL_TOOLS:
        schema = convert_to_openai_tool(tool)["function"]
        assert schema["description"] and len(schema["description"]) > 30, tool.name
        assert "runtime" not in schema["parameters"].get("properties", {}), tool.name


def test_tool_errors_are_structured_and_redacted() -> None:
    register_secrets(["sk-super-secret-123456"])
    payload = json.loads(format_tool_error(NotFoundError("Employee 'EMP-999' not found")))
    assert payload["error"] == {
        "code": "NOT_FOUND",
        "category": "VALIDATION_ERROR",
        "message": "Employee 'EMP-999' not found",
        "retryable": False,
    }
    leaked = json.loads(format_tool_error(DataSourceUnavailableError("down: sk-super-secret-123456")))
    assert "sk-super-secret" not in leaked["error"]["message"] and leaked["error"]["retryable"]
    assert json.loads(format_tool_error(RuntimeError("boom")))["error"]["code"] == "INTERNAL_ERROR"


def test_tool_results_are_bounded() -> None:
    limits = AgentLimits(max_result_items=3, max_result_chars=400)
    text = bounded_json({"rows": [{"i": i, "pad": "x" * 20} for i in range(50)]}, limits)
    data = json.loads(text)
    assert len(data["rows"]) <= 3 and data["_truncated"]["original_lengths"]["rows"] == 50
    assert len(text) <= 400
    with pytest.raises(ToolResultTooLargeError):
        bounded_json({"blob": "y" * 1000}, limits)


def test_error_categories_cover_standard_set() -> None:
    assert categorize("DATABASE_UNAVAILABLE") == ErrorCategory.DATABASE_ERROR
    assert categorize("PROVIDER_TIMEOUT") == ErrorCategory.TIMEOUT
    assert categorize("LLM_INVALID_OUTPUT") == ErrorCategory.LLM_PROVIDER_ERROR
    assert categorize("UNKNOWN_TOOL") == ErrorCategory.TOOL_EXECUTION_ERROR
    assert categorize("TOOL_CALL_BUDGET_EXCEEDED") == ErrorCategory.TOOL_EXECUTION_ERROR
    assert categorize("FINAL_VALIDATION_FAILED") == ErrorCategory.GRAPH_EXECUTION_ERROR
    assert categorize("something-new") == ErrorCategory.INTERNAL_ERROR


def test_sqlite_fastapi_agent_end_to_end_none_vs_llm(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from fastapi.testclient import TestClient

    from app.llm import calls_turn, final_turn, tool_call
    from app.main import create_app

    db_file = tmp_path / "live_sqlite.db"
    url = f"sqlite:///{db_file}"
    engine = create_engine(url)
    due = (AS_OF + timedelta(days=7)).isoformat()
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE staff_members (
                    emp_no TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    role_title TEXT,
                    dept_name TEXT,
                    tech_stack TEXT,
                    yrs_exp REAL,
                    status TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE work_items (
                    code TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    assignee_ref TEXT,
                    est_hrs REAL,
                    state TEXT,
                    due_date TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO staff_members (emp_no, full_name, role_title, dept_name, tech_stack, yrs_exp, status) VALUES
                ('EMP-101', 'Sara Nabil', 'Senior Backend Engineer', 'Platform', '{"Python": 5, "FastAPI": 5, "PostgreSQL": 4}', 6.0, 'ACTIVE'),
                ('EMP-102', 'Karim Adel', 'Principal Backend Engineer', 'Platform', '{"Python": 5, "FastAPI": 5, "PostgreSQL": 5}', 9.0, 'ACTIVE'),
                ('EMP-103', 'Mona Zaki', 'Mobile Engineer', 'Mobile', '{"Flutter": 5, "Dart": 5}', 5.0, 'ACTIVE'),
                ('EMP-104', 'Hossam Tarek', 'Senior Backend Engineer', 'Platform', '{"Python": 5, "FastAPI": 4, "PostgreSQL": 4}', 7.0, 'SUSPENDED')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO work_items (code, summary, assignee_ref, est_hrs, state, due_date) VALUES
                ('WI-1', 'Core ledger overhaul', 'EMP-102', 45.0, 'IN_PROGRESS', :due)
                """
            ),
            {"due": due},
        )
    engine.dispose()

    headers = {"X-API-Key": "dev-manager-key"}
    payload = {
        "task": {
            "title": "",
            "description": "Implement idempotent merchant webhook receiver with transactional schema locking",
            "auto_complete": True,
        },
        "execution_window": {"preset": "NEXT_WORKING_DAYS", "working_days": 5},
        "as_of": AS_OF.isoformat(),
    }

    # 1. Deterministic mode (LLM_PROVIDER=none) via full FastAPI create_app + dev-manager-key
    det_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="development",
        database_url=url,  # type: ignore[arg-type]
        schema_mapping_path=str(tmp_path / "map_det.json"),
        checkpointer="memory",
        llm_provider="none",
        api_keys=[],
        log_json=False,
    )
    with TestClient(create_app(det_settings)) as det_client:
        assert det_client.get("/health").status_code == 200
        assert det_client.get("/ready").json()["database"] == "ok"
        det_res = det_client.post("/api/v1/agent/recommend", json=payload, headers=headers)
        assert det_res.status_code == 201, det_res.text
        det_body = det_res.json()
        assert det_body["agent_mode"] == "disabled" and det_body["tool_calls"] == 0
        assert det_body["explanation_source"] == "deterministic"
        run_id = det_body["recommendation_id"]
        assert det_client.get(f"/api/v1/agent/runs/{run_id}", headers=headers).status_code == 200
        assert len(det_client.get(f"/api/v1/agent/runs/{run_id}/logs", headers=headers).json()) >= 10
        teams_res = det_client.get(
            "/api/v1/workforce/teams/load", params={"as_of": AS_OF.isoformat()}, headers=headers
        )
        assert teams_res.status_code == 200 and teams_res.json()["total_teams"] >= 1
        ro_res = det_client.patch(
            "/api/v1/tasks/WI-1/progress", json={"progress_percent": 50}, headers=headers
        )
        assert ro_res.status_code == 403 and ro_res.json()["error"]["code"] == "READ_ONLY_SOURCE"

    # 2. LLM-connected mode (TaskAnalyzer + ToolNode research loop + Grounded LLM explanation)
    analysis_json = json.dumps(
        {
            "suggested_title": "Idempotent Merchant Webhook & Schema Locking",
            "task_category": "backend_development",
            "complexity": "high",
            "priority": "high",
            "estimated_hours": 16,
            "analysis_confidence": 0.92,
            "missing_information": [],
            "required_skills": [
                {
                    "skill_name": "FastAPI",
                    "minimum_level": 75,
                    "mandatory": True,
                    "evidence_quote": "webhook",
                },
                {
                    "skill_name": "PostgreSQL",
                    "minimum_level": 60,
                    "mandatory": True,
                    "evidence_quote": "schema",
                },
            ],
        }
    )

    def responder(messages: list, schema_name: str | None) -> str:  # type: ignore[type-arg]
        if schema_name == "task_analysis":
            return analysis_json
        ev = json.loads(messages[-1].content.split("Evidence:\n", 1)[1])
        rec = ev["recommended"]
        return (
            f"- {rec['name']} ({rec['employee_code']}) is recommended at {rec['suitability_score']}/100 "
            f"with {rec['available_capacity_hours']}h free for this {ev['task']['estimated_hours']}h task.\n"
            "- Karim Adel (EMP-102) holds strong backend skills but is excluded due to INSUFFICIENT_AVAILABLE_CAPACITY."
        )

    llm_provider = MockLLMProvider(
        responses=[responder],
        chat_responses=[
            calls_turn(
                tool_call("rank_task_candidates", "tc1", top_n=3),
                tool_call("explain_exclusion_reason", "tc2", employee_id="EMP-102"),
            ),
            final_turn(
                {
                    "relevant_employee_codes": ["EMP-101", "EMP-102"],
                    "findings": [
                        {
                            "employee_code": "EMP-101",
                            "observation": "Available with verified FastAPI and PostgreSQL.",
                            "tools": ["rank_task_candidates"],
                        },
                        {
                            "employee_code": "EMP-102",
                            "observation": "Excluded due to 45h active ledger overhaul.",
                            "tools": ["explain_exclusion_reason"],
                        },
                    ],
                    "missing_information": [],
                    "risks": [],
                }
            ),
        ],
    )
    llm_settings = det_settings.model_copy(
        update={
            "schema_mapping_path": str(tmp_path / "map_llm.json"),
            "llm_provider": "mock",
            "explanation_mode": "llm",
        }
    )
    resolved = resolve(create_engine(url, connect_args={"check_same_thread": False}), llm_settings, db_url_masked=url)
    llm_container = AppContainer(
        llm_settings,
        resolved.factory,
        llm_provider,
        adapter_kind=resolved.kind,
        schema_mapping=resolved.mapping,
    )
    with TestClient(create_app(llm_settings, llm_container)) as llm_client:
        llm_res = llm_client.post("/api/v1/agent/recommend", json=payload, headers=headers)
        assert llm_res.status_code == 201, llm_res.text
        llm_body = llm_res.json()
        assert llm_body["status"] == "SUCCESS"
        assert llm_body["agent_mode"] == "native" and llm_body["tool_calls"] == 2
        assert llm_body["primary_candidate"]["name"] == "Sara Nabil"
        assert llm_body["explanation_source"] == "llm"
        assert "Karim Adel (EMP-102)" in llm_body["explanation"]
        tools = llm_client.get(
            f"/api/v1/agent/runs/{llm_body['recommendation_id']}/tools", headers=headers
        ).json()
        assert [t["tool"] for t in tools] == ["rank_task_candidates", "explain_exclusion_reason"]


def test_odoo_coercions_negative_hours_and_fast_pagination(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from app.adaptive import (
        SYNTHETIC_COMPANY_ID,
        AdaptiveUnitOfWorkFactory,
        as_text,
        task_status,
    )
    from app.domain import TaskStatus

    # JSONB translatable dict extraction and Odoo project_task.state aliases
    assert as_text({"en_US": "Development", "ar_001": "التطوير"}) == "Development"
    assert as_text({"fr_FR": "Produit"}) == "Produit"
    assert task_status("1_done") == TaskStatus.DONE
    assert task_status("01_in_progress") == TaskStatus.IN_PROGRESS
    assert task_status("03_approved") == TaskStatus.IN_REVIEW
    assert task_status("1_canceled") == TaskStatus.CANCELLED

    # Odoo-like schema with wizard/noise tables, date vs text columns, and negative remaining_hours
    url = f"sqlite:///{tmp_path / 'odoo_like.db'}"
    engine = create_engine(url)
    ddl_statements = (
        "CREATE TABLE hr_department (id INTEGER PRIMARY KEY, name TEXT, company_id INTEGER)",
        """CREATE TABLE hr_employee (
            id INTEGER PRIMARY KEY, name TEXT, work_email TEXT, job_title TEXT,
            active INTEGER, department_id INTEGER REFERENCES hr_department(id)
        )""",
        "CREATE TABLE hr_skill (id INTEGER PRIMARY KEY, name TEXT, skill_type_id INTEGER)",
        "CREATE TABLE hr_skill_level (id INTEGER PRIMARY KEY, name TEXT, skill_type_id INTEGER)",
        """CREATE TABLE hr_employee_skill (
            id INTEGER PRIMARY KEY,
            employee_id INTEGER REFERENCES hr_employee(id),
            skill_id INTEGER REFERENCES hr_skill(id),
            skill_level_id INTEGER
        )""",
        """CREATE TABLE hr_leave (
            id INTEGER PRIMARY KEY,
            employee_id INTEGER REFERENCES hr_employee(id),
            state TEXT,
            duration_display TEXT,
            request_date_from_period TEXT,
            date_from TIMESTAMP,
            date_to TIMESTAMP,
            number_of_hours REAL
        )""",
        "CREATE TABLE hr_holidays_cancel_leave (id INTEGER PRIMARY KEY, reason TEXT)",
        "CREATE TABLE hr_timesheet_merge_wizard (id INTEGER PRIMARY KEY, task_id INTEGER, employee_id INTEGER)",
        "CREATE TABLE base_module_install_review (id INTEGER PRIMARY KEY, modules_description TEXT)",
        """CREATE TABLE gamification_challenge (
            id INTEGER PRIMARY KEY, name TEXT, start_date DATE, end_date DATE, state TEXT
        )""",
        "CREATE TABLE project_project (id INTEGER PRIMARY KEY, name TEXT)",
        """CREATE TABLE project_task (
            id INTEGER PRIMARY KEY,
            task_code TEXT,
            name TEXT,
            description TEXT,
            state TEXT,
            allocated_hours REAL,
            remaining_hours REAL,
            planned_date_begin TIMESTAMP,
            date_deadline DATE,
            project_id INTEGER REFERENCES project_project(id)
        )""",
        """CREATE TABLE account_analytic_line (
            id INTEGER PRIMARY KEY,
            task_id INTEGER REFERENCES project_task(id),
            employee_id INTEGER REFERENCES hr_employee(id),
            unit_amount REAL,
            date DATE
        )""",
        "INSERT INTO hr_department (id, name, company_id) VALUES (1, 'Engineering', 1)",
        "INSERT INTO hr_employee (id, name, work_email, job_title, active, department_id) VALUES (1, 'Ali Hassan', 'ali@odoo.local', 'Backend Engineer', 1, 1)",
        "INSERT INTO project_project (id, name) VALUES (10, 'ERP Rollout')",
        """INSERT INTO project_task (id, task_code, name, description, state, allocated_hours, remaining_hours, project_id)
        VALUES
            (1, 'T-001', 'Overspent task', 'Details', '1_done', 8.0, -2.25, 10),
            (2, 'T-002', 'Active task', 'Details', '01_in_progress', -1.0, -5.0, 10),
            (3, 'T-003', 'Canceled task', 'Details', '1_canceled', 4.0, 0.0, 10)""",
    )
    with engine.begin() as conn:
        for stmt in ddl_statements:
            conn.execute(text(stmt))

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    assert mapping.employees.actual_table == "hr_employee"
    assert mapping.skills.actual_table == "hr_skill"
    assert mapping.employee_skills.actual_table == "hr_employee_skill"
    assert mapping.employee_skills.col("employee_id") == "employee_id"
    assert mapping.employee_skills.col("skill_id") == "skill_id"
    assert mapping.leaves.actual_table == "hr_leave"
    assert mapping.leaves.col("start_date") == "date_from"
    assert mapping.leaves.col("end_date") == "date_to"
    assert mapping.leaves.col("hours") == "number_of_hours"
    assert mapping.tasks.actual_table == "project_task"
    assert mapping.tasks.col("estimated_hours") == "allocated_hours"
    assert mapping.tasks.col("planned_start") == "planned_date_begin"
    assert mapping.timesheets.actual_table == "account_analytic_line"
    assert mapping.timesheets.col("hours") == "unit_amount"
    # Noise/wizard/unrelated tables are not falsely claimed
    assert mapping.holidays.actual_table is None
    assert mapping.sprints.actual_table is None
    assert mapping.task_outcomes.actual_table is None

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        # Negative remaining/estimated hours are clamped instead of raising ValidationError
        page = uow.tasks.list_tasks(SYNTHETIC_COMPANY_ID, limit=2, offset=0)
        assert page.total == 3 and len(page.items) == 2
        assert page.items[0].remaining_estimated_hours == 0.0
        assert page.items[0].status == TaskStatus.DONE
        assert page.items[1].estimated_hours == 0.0
        assert page.items[1].status == TaskStatus.IN_PROGRESS

        # Performance outcomes short-circuit cleanly without scanning tasks when unmapped
        emp_ids = uow.employees.list_employee_ids(SYNTHETIC_COMPANY_ID)
        assert uow.performance.get_outcomes(SYNTHETIC_COMPANY_ID, emp_ids) == {}
        assert uow.performance.completed_tasks_by_employee(SYNTHETIC_COMPANY_ID, emp_ids) == {}
    engine.dispose()


def test_connect_database_runs_discovery_only_once(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from fastapi.testclient import TestClient

    from app.main import create_app

    db_a = tmp_path / "initial.db"
    db_b = tmp_path / "target.db"
    for db_path in (db_a, db_b):
        eng = create_engine(f"sqlite:///{db_path}")
        with eng.begin() as conn:
            conn.execute(
                text("CREATE TABLE employees (id INTEGER PRIMARY KEY, full_name TEXT, email TEXT)")
            )
            conn.execute(
                text("INSERT INTO employees (id, full_name, email) VALUES (1, 'Nadia', 'n@corp.io')")
            )
        eng.dispose()

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="development",
        database_url=f"sqlite:///{db_a}",  # type: ignore[arg-type]
        schema_mapping_path=str(tmp_path / "connect_map.json"),
        checkpointer="none",
        llm_provider="none",
        api_keys=[],
        log_json=False,
    )

    monkeypatch.setattr("app.routes_db._persist_database_url_to_env", lambda _url: None)

    with TestClient(create_app(settings)) as client:
        calls = 0
        orig_discover = SchemaDiscovery.discover

        def counting_discover(self: SchemaDiscovery, *, db_url_masked: str = ""):  # type: ignore[no-untyped-def]
            nonlocal calls
            calls += 1
            return orig_discover(self, db_url_masked=db_url_masked)

        monkeypatch.setattr(SchemaDiscovery, "discover", counting_discover)

        res = client.post(
            "/api/v1/database/connect",
            json={"database_url": f"sqlite:///{db_b}"},
            headers={"X-API-Key": "dev-manager-key"},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["ok"] is True
        assert body["schema_status"] == "READY"
        assert body["adapter"]["kind"] == "adaptive"
        assert calls == 1


def test_task_skills_merged_without_duplicating_existing_profile_skills(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from app.adaptive import SYNTHETIC_COMPANY_ID, AdaptiveUnitOfWorkFactory
    from app.domain import SkillVerificationStatus

    url = f"sqlite:///{tmp_path / 'dedup_skills.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE employees (
                    id INTEGER PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    job_title TEXT,
                    status TEXT
                )
                """
            )
        )
        conn.execute(text("CREATE TABLE skills (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(
            text(
                """
                CREATE TABLE employee_skills (
                    employee_id INTEGER REFERENCES employees(id),
                    skill_id INTEGER REFERENCES skills(id),
                    declared_level REAL,
                    verification_status TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE tasks (
                    id INTEGER PRIMARY KEY,
                    task_code TEXT,
                    title TEXT NOT NULL,
                    description TEXT,
                    status TEXT,
                    assignee_id INTEGER REFERENCES employees(id),
                    completed_at TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO employees (id, full_name, job_title, status) VALUES
                (1, 'Nour Adel', 'Software Engineer', 'ACTIVE'),
                (2, 'Omar Tarek', 'Senior Python Developer', 'ACTIVE')
                """
            )
        )
        conn.execute(text("INSERT INTO skills (id, name) VALUES (10, 'Python'), (20, 'FastAPI')"))
        conn.execute(
            text(
                """
                INSERT INTO employee_skills (employee_id, skill_id, declared_level, verification_status)
                VALUES (1, 10, 96, 'VERIFIED')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO tasks (id, task_code, title, description, status, assignee_id, completed_at) VALUES
                (101, 'T-101', 'Optimize Python worker', 'Refactor Python async batch processor', 'DONE', 1, '2026-11-10T12:00:00Z'),
                (102, 'T-102', 'Build FastAPI billing endpoint', 'Expose FastAPI REST endpoint', 'DONE', 1, '2026-11-12T15:00:00Z'),
                (103, 'T-103', 'Tune PostgreSQL indexes', 'Optimize PostgreSQL query plan', 'IN_PROGRESS', 1, NULL),
                (104, 'T-104', 'Python & FastAPI service with PostgreSQL', 'Migrate Python FastAPI storage to PostgreSQL', 'DONE', 2, '2026-11-14T09:00:00Z')
                """
            )
        )

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        emp_ids = uow.employees.list_employee_ids(SYNTHETIC_COMPANY_ID)
        profiles = uow.employees.get_profiles(SYNTHETIC_COMPANY_ID, emp_ids)
        catalog = uow.tasks.get_skill_catalog(SYNTHETIC_COMPANY_ID)
        catalog_by_key = {s.name.casefold(): s for s in catalog}

        nour = next(p for p in profiles.values() if p.employee.full_name == "Nour Adel")
        nour_names_low = [s.skill_name.casefold() for s in nour.skills]
        assert len(nour_names_low) == len(set(nour_names_low))
        assert nour_names_low.count("python") == 1
        assert "fastapi" in nour_names_low
        assert "postgresql" in nour_names_low

        nour_py = next(s for s in nour.skills if s.skill_name.casefold() == "python")
        # Original explicit employee_skills proficiency (96) is preserved untouched!
        assert nour_py.proficiency_level == 96
        assert nour_py.verification_status == SkillVerificationStatus.VERIFIED

        nour_fastapi = next(s for s in nour.skills if s.skill_name.casefold() == "fastapi")
        assert nour_fastapi.verification_status == SkillVerificationStatus.VERIFIED
        assert nour_fastapi.skill_id == catalog_by_key["fastapi"].id

        nour_pg = next(s for s in nour.skills if s.skill_name.casefold() == "postgresql")
        assert nour_pg.verification_status == SkillVerificationStatus.SELF_DECLARED
        assert nour_pg.skill_id == catalog_by_key["postgresql"].id

        # Omar had Python synthesized from job_title ('Senior Python Developer'); not duplicated by T-104!
        omar = next(p for p in profiles.values() if p.employee.full_name == "Omar Tarek")
        omar_names_low = [s.skill_name.casefold() for s in omar.skills]
        assert len(omar_names_low) == len(set(omar_names_low))
        assert omar_names_low.count("python") == 1
        assert "fastapi" in omar_names_low
        assert "postgresql" in omar_names_low
        omar_py = next(s for s in omar.skills if s.skill_name.casefold() == "python")
        assert omar_py.proficiency_level == 84  # job_title synthesis level preserved, not overwritten
    engine.dispose()


def test_live_inserted_task_adds_new_skills_without_duplicating_existing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from app.adaptive import SYNTHETIC_COMPANY_ID, AdaptiveUnitOfWorkFactory

    url = f"sqlite:///{tmp_path / 'live_watermark.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE employees (
                    id INTEGER PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    skills_text TEXT,
                    status TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE tasks (
                    id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT,
                    status TEXT,
                    assignee_id INTEGER,
                    updated_at TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                "INSERT INTO employees (id, full_name, skills_text, status) "
                "VALUES (1, 'Laila Samir', 'Python:92', 'ACTIVE')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO tasks (id, title, description, status, assignee_id, updated_at) "
                "VALUES (1, 'Build FastAPI gateway', 'Implement FastAPI routing', 'DONE', 1, '2026-11-15T10:00:00Z')"
            )
        )

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    company = _foreign_company()

    with factory() as uow:
        emp_id = uow.employees.list_employee_ids(SYNTHETIC_COMPANY_ID)[0]
        svc = AppContainer(
            Settings(_env_file=None, database_url=url, checkpointer="none", llm_provider="none"),  # type: ignore[call-arg,arg-type]
            factory,
            None,
        ).services(uow)
        prof_1 = svc.employees.get_profile(company, emp_id)
        names_1 = [s.skill_name.casefold() for s in prof_1.skills]
        assert "python" in names_1 and "fastapi" in names_1
        assert "redis" not in names_1
        assert len(names_1) == len(set(names_1))

    # Warm cache read before any DB change
    with factory() as uow:
        prof_warm = uow.employees.get_profiles(SYNTHETIC_COMPANY_ID, [emp_id])[emp_id]
        assert [s.skill_name for s in prof_warm.skills] == [s.skill_name for s in prof_1.skills]

    # Insert a new task later in the external DB mentioning new skill Redis + existing skill FastAPI
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO tasks (id, title, description, status, assignee_id, updated_at) "
                "VALUES (2, 'Add Redis cache to FastAPI', 'Configure Redis distributed cache for FastAPI endpoints', 'IN_PROGRESS', 1, '2026-11-16T11:00:00Z')"
            )
        )

    # Next read on the same factory detects watermark change, adds Redis, and does NOT duplicate FastAPI/Python
    with factory() as uow:
        prof_2 = uow.employees.get_profiles(SYNTHETIC_COMPANY_ID, [emp_id])[emp_id]
        catalog_2 = uow.tasks.get_skill_catalog(SYNTHETIC_COMPANY_ID)
        names_2 = [s.skill_name.casefold() for s in prof_2.skills]
        assert "redis" in names_2
        assert names_2.count("redis") == 1
        assert names_2.count("fastapi") == 1
        assert names_2.count("python") == 1
        assert len(names_2) == len(set(names_2))
        py_skill = next(s for s in prof_2.skills if s.skill_name.casefold() == "python")
        assert py_skill.proficiency_level == 92
        cat_redis = next(s for s in catalog_2 if s.name.casefold() == "redis")
        emp_redis = next(s for s in prof_2.skills if s.skill_name.casefold() == "redis")
        assert emp_redis.skill_id == cat_redis.id
    engine.dispose()


def test_odoo_user_id_m2m_task_bridge_and_bilingual_skill_extraction(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from app.adaptive import SYNTHETIC_COMPANY_ID, AdaptiveUnitOfWorkFactory

    url = f"sqlite:///{tmp_path / 'odoo_m2m.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        # Deliberately omit SQL FK constraints and cross-collide hr_employee.id=49 with user_id=49!
        conn.execute(
            text(
                """
                CREATE TABLE hr_employee (
                    id INTEGER PRIMARY KEY,
                    user_id INTEGER,
                    name TEXT NOT NULL,
                    job_title TEXT,
                    active INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE project_task (
                    id INTEGER PRIMARY KEY,
                    task_code TEXT,
                    name TEXT NOT NULL,
                    description TEXT,
                    state TEXT,
                    allocated_hours REAL,
                    remaining_hours REAL,
                    write_date TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE project_task_user_rel (
                    id INTEGER PRIMARY KEY,
                    task_id INTEGER,
                    user_id INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO hr_employee (id, user_id, name, job_title, active) VALUES
                (58, 49, 'Eng.Yasser', NULL, 1),
                (49, 54, 'Ahmed Bayoumi', NULL, 1),
                (12, 10, 'Mohamed Hossam', 'Senior Odoo Developer', 1)
                """
            )
        )
        b64_noise = '<p data-last-history-steps="1234567890">تعديل شاشات المخازن وفواتير الموردين وصلاحيات الصرف</p><img src="data:image/png;base64,' + ("A" * 4000) + '">'
        conn.execute(
            text(
                """
                INSERT INTO project_task (id, task_code, name, description, state, allocated_hours, remaining_hours, write_date) VALUES
                (1, 'OD-1', 'Customize account.move analytic_distribution & QWeb report', '<p>Update payment_state and QWeb printout</p>', '1_done', 0.0, 0.0, '2026-11-18 10:00:00'),
                (2, 'OD-2', 'استيراد شيت اكسل وتقرير المخازن', :ar_html, '1_done', 0.0, 0.0, '2026-11-19 12:00:00'),
                (3, 'OD-3', 'Odoo inpatient clinic form view & Python validation', '<p>Fix form view domain in clinic module</p>', '1_done', 0.0, 0.0, '2026-11-19 14:00:00')
                """
            ),
            {"ar_html": b64_noise},
        )
        # Tasks 1 & 2 belong to user_id=49 (Eng.Yasser, id=58 — NOT Ahmed Bayoumi, id=49!)
        # Task 3 belongs to user_id=10 (Mohamed Hossam, id=12)
        conn.execute(
            text(
                """
                INSERT INTO project_task_user_rel (id, task_id, user_id) VALUES
                (1, 1, 49),
                (2, 2, 49),
                (3, 3, 10)
                """
            )
        )

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    assert mapping.employees.actual_table == "hr_employee"
    assert mapping.employees.col("user_id") == "user_id"
    assert mapping.task_assignments.actual_table == "project_task_user_rel"
    assert mapping.task_assignments.col("task_id") == "task_id"
    assert mapping.task_assignments.col("employee_id") == "user_id"

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        emp_ids = uow.employees.list_employee_ids(SYNTHETIC_COMPANY_ID)
        profiles = uow.employees.get_profiles(SYNTHETIC_COMPANY_ID, emp_ids)
        by_name = {p.employee.full_name: p for p in profiles.values()}

        yasser = by_name["Eng.Yasser"]
        bayoumi = by_name["Ahmed Bayoumi"]
        hossam = by_name["Mohamed Hossam"]

        # Zero ID collision: Ahmed Bayoumi (id=49, user_id=54) did NOT receive user_id=49's tasks!
        assert len(bayoumi.skills) == 0
        assert len(bayoumi.completed_tasks) == 0

        yasser_skills = {s.skill_name for s in yasser.skills}
        assert {
            "Odoo Development",
            "Python",
            "QWeb",
            "ERP Accounting & Inventory",
            "Data Import & Excel",
            "Reporting & BI",
            "ERP Views & UI",
            "API Security",
        } <= yasser_skills
        assert len(yasser.completed_tasks) == 2
        for ct in yasser.completed_tasks:
            assert "base64," not in (ct.description or "")
            assert "<p" not in (ct.description or "")

        # Mohamed Hossam ('Senior Odoo Developer') has role-synthesized Odoo Development + Python
        # merged with task skills (Healthcare & HIS, ERP Views & UI) with ZERO duplicates!
        hossam_low = [s.skill_name.casefold() for s in hossam.skills]
        assert len(hossam_low) == len(set(hossam_low))
        assert hossam_low.count("odoo development") == 1
        assert hossam_low.count("python") == 1
        assert "healthcare & his" in hossam_low
        assert "erp views & ui" in hossam_low

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=url,  # type: ignore[arg-type]
        schema_mapping_path=str(tmp_path / "odoo_m2m_map.json"),
        checkpointer="none",
        llm_provider="none",
        agent_tool_mode="disabled",
    )
    container = AppContainer(
        settings, factory, None, adapter_kind="adaptive", schema_mapping=mapping
    )
    resp = RecommendationService(container, persist=False).create(
        _req_ctx(_foreign_company()),
        RecommendationRequest(
            task=TaskSpecification(
                title="تطوير تقرير QWeb وشاشات فواتير المخازن في اودو",
                description="Customize QWeb invoice report printout and Excel stock import in Odoo",
                auto_complete=True,
            ),
            execution_window=ExecutionWindowRequest(preset="NEXT_WORKING_DAYS", working_days=5),
            as_of=AS_OF,
        ),
    )
    assert resp.status == RecommendationStatus.SUCCESS
    assert resp.primary_candidate is not None
    assert resp.primary_candidate.name == "Eng.Yasser"
    engine.dispose()


def test_odoo_job_id_jsonb_contract_partner_and_grounded_titles(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Employees with NULL job_title resolve titles via hr_job (JSONB), hr_contract, res_partner, or DB role signals."""
    from app.adaptive import SYNTHETIC_COMPANY_ID, AdaptiveUnitOfWorkFactory
    from app.discovery import DISCOVERY_VERSION

    assert DISCOVERY_VERSION == "3.1"
    url = f"sqlite:///{tmp_path / 'odoo_titles.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE hr_job (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(
            text("CREATE TABLE hr_department (id INTEGER PRIMARY KEY, name TEXT, manager_id INTEGER)")
        )
        conn.execute(text("CREATE TABLE res_partner (id INTEGER PRIMARY KEY, function TEXT)"))
        conn.execute(
            text(
                """
                CREATE TABLE hr_employee (
                    id INTEGER PRIMARY KEY,
                    user_id INTEGER,
                    name TEXT,
                    work_email TEXT,
                    job_title TEXT,
                    job_id INTEGER REFERENCES hr_job(id),
                    department_id INTEGER REFERENCES hr_department(id),
                    work_contact_id INTEGER,
                    active INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE hr_contract (
                    id INTEGER PRIMARY KEY,
                    employee_id INTEGER REFERENCES hr_employee(id),
                    job_id INTEGER REFERENCES hr_job(id),
                    state TEXT
                )
                """
            )
        )
        conn.execute(text("CREATE TABLE project_project (id INTEGER PRIMARY KEY, name TEXT, user_id INTEGER)"))
        conn.execute(
            text(
                """
                CREATE TABLE project_task (
                    id INTEGER PRIMARY KEY,
                    task_code TEXT,
                    name TEXT,
                    description TEXT,
                    state TEXT,
                    project_id INTEGER REFERENCES project_project(id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE project_task_user_rel (
                    task_id INTEGER REFERENCES project_task(id),
                    user_id INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO hr_job (id, name) VALUES
                    (1, '{"en_US": "Senior Python Developer", "ar_001": "مطور بايثون"}'),
                    (2, '{"en_US": "DevOps Lead"}')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO hr_department (id, name, manager_id) VALUES
                    (10, '{"en_US": "QA and QC"}', 4),
                    (11, '{"en_US": "Development"}', NULL)
                """
            )
        )
        conn.execute(text("INSERT INTO res_partner (id, function) VALUES (100, 'Solutions Architect')"))
        conn.execute(
            text(
                """
                INSERT INTO hr_employee (id, user_id, name, work_email, job_title, job_id, department_id, work_contact_id, active) VALUES
                    (1, 101, 'Nadia', 'nadia@corp.io', NULL, 1, 11, NULL, 1),
                    (2, 102, 'Karim', 'karim@corp.io', NULL, NULL, 11, NULL, 1),
                    (3, 103, 'Laila', 'laila@corp.io', NULL, NULL, NULL, 100, 1),
                    (4, 104, 'Sanaa', 'sanaa@corp.io', NULL, NULL, NULL, NULL, 1),
                    (5, 105, 'Sherif', 'sherif@corp.io', NULL, NULL, NULL, NULL, 1),
                    (6, 106, 'Empty User', 'empty@corp.io', NULL, NULL, NULL, NULL, 1)
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO hr_contract (id, employee_id, job_id, state) VALUES
                    (1, 2, 1, 'close'),
                    (2, 2, 2, 'open')
                """
            )
        )
        conn.execute(text("INSERT INTO project_project (id, name, user_id) VALUES (50, 'ERP Core', 105)"))
        conn.execute(
            text(
                """
                INSERT INTO project_task (id, task_code, name, description, state, project_id) VALUES
                    (1, 'T-1', 'Build FastAPI Python webhook endpoint', 'Async Python FastAPI service', '1_done', 50)
                """
            )
        )
        conn.execute(text("INSERT INTO project_task_user_rel (task_id, user_id) VALUES (1, 101)"))

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    assert mapping.employees.col("job_id") == "job_id"
    assert mapping.departments.col("manager_id") == "manager_id"
    assert mapping.projects.col("manager_id") == "user_id"

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        emps = list(uow.employees.list_employees(SYNTHETIC_COMPANY_ID, limit=50).items)
        by_name = {e.full_name: e for e in emps}
        assert by_name["Nadia"].job_title == "Senior Python Developer"
        assert by_name["Karim"].job_title == "DevOps Lead"
        assert by_name["Laila"].job_title == "Solutions Architect"
        assert by_name["Sanaa"].job_title == "QA and QC Manager"
        assert by_name["Sanaa"].department_name == "QA and QC"
        assert by_name["Sherif"].job_title == "Project Manager"
        assert by_name["Empty User"].job_title == "Team Member"

        # Real DB job title from hr_job feeds skill synthesis cleanly with zero duplicates!
        profiles = uow.employees.get_profiles(SYNTHETIC_COMPANY_ID, [by_name["Nadia"].id])
        nadia_skills = [s.skill_name.casefold() for s in profiles[by_name["Nadia"].id].skills]
        assert "python" in nadia_skills
        assert len(nadia_skills) == len(set(nadia_skills))
    engine.dispose()


def test_adaptive_workforce_attendance_stats_historical_odoo_and_schedule(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Historical hr_attendance + account_analytic_line + resource_calendar render real stats via API."""
    from fastapi.testclient import TestClient

    from app.main import create_app

    url = f"sqlite:///{tmp_path / 'odoo_workforce.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text("CREATE TABLE resource_calendar (id INTEGER PRIMARY KEY, name TEXT, hours_per_day REAL, tz TEXT)")
        )
        conn.execute(
            text(
                """
                CREATE TABLE resource_calendar_attendance (
                    id INTEGER PRIMARY KEY,
                    calendar_id INTEGER REFERENCES resource_calendar(id),
                    dayofweek TEXT,
                    day_period TEXT,
                    hour_from REAL,
                    hour_to REAL
                )
                """
            )
        )
        conn.execute(text("CREATE TABLE resource_resource (id INTEGER PRIMARY KEY, tz TEXT)"))
        conn.execute(
            text(
                """
                CREATE TABLE hr_employee (
                    id INTEGER PRIMARY KEY,
                    user_id INTEGER,
                    name TEXT,
                    work_email TEXT,
                    job_title TEXT,
                    active INTEGER,
                    resource_id INTEGER,
                    resource_calendar_id INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE hr_attendance (
                    id INTEGER PRIMARY KEY,
                    employee_id INTEGER REFERENCES hr_employee(id),
                    check_in TIMESTAMP,
                    check_out TIMESTAMP,
                    worked_hours REAL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE hr_leave (
                    id INTEGER PRIMARY KEY,
                    employee_id INTEGER REFERENCES hr_employee(id),
                    date_from TIMESTAMP,
                    date_to TIMESTAMP,
                    state TEXT,
                    number_of_hours REAL,
                    number_of_days REAL
                )
                """
            )
        )
        conn.execute(text("CREATE TABLE project_task (id INTEGER PRIMARY KEY, name TEXT, state TEXT, effective_hours REAL)"))
        conn.execute(
            text(
                """
                CREATE TABLE account_analytic_line (
                    id INTEGER PRIMARY KEY,
                    task_id INTEGER REFERENCES project_task(id),
                    employee_id INTEGER REFERENCES hr_employee(id),
                    unit_amount REAL,
                    date DATE,
                    holiday_id INTEGER,
                    global_leave_id INTEGER
                )
                """
            )
        )
        conn.execute(text("INSERT INTO resource_calendar VALUES (1, 'Standard 40h', 8.0, 'Africa/Cairo')"))
        for dow in range(5):
            conn.execute(
                text(
                    "INSERT INTO resource_calendar_attendance (calendar_id, dayofweek, day_period, hour_from, hour_to) VALUES "
                    f"(1, '{dow}', 'morning', 8.0, 12.0), "
                    f"(1, '{dow}', 'lunch', 12.0, 13.0), "
                    f"(1, '{dow}', 'afternoon', 13.0, 17.0)"
                )
            )
        conn.execute(text("INSERT INTO resource_resource VALUES (10, 'Africa/Cairo'), (11, 'Africa/Cairo')"))
        conn.execute(
            text(
                """
                INSERT INTO hr_employee VALUES
                    (1, 101, 'Khaled', 'khaled@corp.io', 'Odoo Developer', 1, 10, 1),
                    (2, 102, 'Omar', 'omar@corp.io', 'Backend Engineer', 1, 11, 1)
                """
            )
        )
        # Attendance from an earlier year (outside last 30 days):
        # - Two check-ins on same date (2025-02-10) -> counts as 1 distinct day, 8.0h total
        # - Forgotten checkout (250.0h) on 2025-02-11 -> capped to 12.0h (1.5 * 8h)
        conn.execute(
            text(
                """
                INSERT INTO hr_attendance VALUES
                    (1, 1, '2025-02-10 08:00:00', '2025-02-10 12:00:00', 4.0),
                    (2, 1, '2025-02-10 13:00:00', '2025-02-10 17:00:00', 4.0),
                    (3, 1, '2025-02-11 08:00:00', '2025-02-21 18:00:00', 250.0)
                """
            )
        )
        conn.execute(text("INSERT INTO project_task VALUES (1, 'API Task', '1_done', 14.5)"))
        # Timesheets:
        # - Khaled logs 3.0h on 2025-02-10 (same day as 8.0h attendance -> NOT double-counted!)
        # - Khaled has an 8.0h Time-Off line (holiday_id=99 -> MUST be excluded!)
        # - Omar logs 6.5h work timesheet on 2025-02-12 (no attendance row -> still counted!)
        conn.execute(
            text(
                """
                INSERT INTO account_analytic_line VALUES
                    (1, 1, 1, 3.0, '2025-02-10', NULL, NULL),
                    (2, 1, 1, 8.0, '2025-02-12', 99, NULL),
                    (3, 1, 2, 6.5, '2025-02-12', NULL, NULL)
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO hr_leave VALUES
                    (1, 1, '2025-02-15 08:00:00', '2025-02-16 17:00:00', 'validate', 16.0, 2.0),
                    (2, 2, '2025-02-14 08:00:00', '2025-02-14 17:00:00', 'confirm', 0.0, 0.0)
                """
            )
        )

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="development",
        database_url=url,  # type: ignore[arg-type]
        schema_mapping_path=str(tmp_path / "wf_map.json"),
        checkpointer="none",
        llm_provider="none",
        api_keys=[],
        log_json=False,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.get(
            "/api/v1/workforce/attendance-stats",
            headers={"X-API-Key": "dev-manager-key"},
        )
        assert resp.status_code == 200, resp.text
        rows = {r["full_name"]: r for r in resp.json()}

        khaled = rows["Khaled"]
        assert khaled["shift_start"] == "08:00"
        assert khaled["shift_end"] == "17:00"
        assert khaled["break_minutes"] == 60
        assert khaled["daily_working_hours"] == 8.0
        assert khaled["weekly_scheduled_hours"] == 40.0
        assert khaled["timezone"] == "Africa/Cairo"
        assert khaled["monthly_days_present"] == 2
        assert khaled["monthly_hours_worked"] == 20.0  # 8.0 (not 11.0!) + 12.0 capped (not 250.0!), Time-Off excluded
        assert khaled["monthly_leave_days"] == 2
        assert khaled["attendance_period"] == "Recorded (2025-02)"

        omar = rows["Omar"]
        assert omar["monthly_days_present"] == 0
        assert omar["monthly_hours_worked"] == 6.5
        assert omar["monthly_leave_days"] == 0
    engine.dispose()


def test_adaptive_workforce_effective_hours_fallback_without_timesheets(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """When no timesheet or attendance records exist, tasks.effective_hours populates logged hours."""
    from app.adaptive import SYNTHETIC_COMPANY_ID, AdaptiveUnitOfWorkFactory

    url = f"sqlite:///{tmp_path / 'eff_hours.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE hr_employee (
                    id INTEGER PRIMARY KEY,
                    user_id INTEGER,
                    name TEXT,
                    job_title TEXT,
                    active INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE project_task (
                    id INTEGER PRIMARY KEY,
                    name TEXT,
                    state TEXT,
                    effective_hours REAL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE project_task_user_rel (
                    task_id INTEGER REFERENCES project_task(id),
                    user_id INTEGER
                )
                """
            )
        )
        conn.execute(text("INSERT INTO hr_employee VALUES (1, 10, 'Mona', 'QA Engineer', 1), (2, 20, 'Tarek', 'Developer', 1)"))
        conn.execute(text("INSERT INTO project_task VALUES (1, 'Regression Suite', '1_done', 10.0)"))
        conn.execute(text("INSERT INTO project_task_user_rel VALUES (1, 10), (1, 20)"))

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    assert mapping.tasks.col("effective_hours") == "effective_hours"

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        emps = list(uow.employees.list_employees(SYNTHETIC_COMPANY_ID, limit=20).items)
        stats = uow.workforce.get_attendance_summary_stats(
            [e.id for e in emps], as_of=datetime.now(UTC)
        )
        by_name = {e.full_name: stats["hours_worked"][e.id] for e in emps}
        assert by_name["Mona"] == 5.0
        assert by_name["Tarek"] == 5.0
    engine.dispose()


