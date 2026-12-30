"""Unit tests covering adaptive persistence, task writes, matching quality, discovery, and presence."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, date, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError, OperationalError

from app.adaptive import AdaptiveUnitOfWorkFactory
from app.agent import AgentContext, RunWorkspace, eligibility_filter, save_recommendation
from app.analyzer import TaskAnalyzer, generate_db_task_template
from app.core import Settings
from app.discovery import (
    _EXCLUDED_PG_SCHEMAS,
    ReadOnlySourceError,
    SchemaDiscovery,
    is_excluded_pg_schema,
)
from app.domain import (
    AgentMode,
    AttendanceRecord,
    AttendanceStatus,
    Company,
    ExecutionWindow,
    PresenceStatus,
    RecommendationRunRecord,
    RecommendationStatus,
    RequiredSkill,
    RequirementSource,
    Role,
    ScoringConfig,
    Skill,
    TaskCategory,
    TaskComplexity,
    TaskInput,
    TaskOutcomeRecord,
    TaskPriority,
    TaskRequirements,
    WindowPreset,
)
from app.engine import (
    AppContainer,
    EmployeeService,
    RecommendationEngine,
    RequestContext,
    Services,
    WorkforceCalculator,
    WorkforceService,
    score_complexity_fit,
)
from app.llm import MockLLMProvider
from app.schemas import RecommendationResponse
from tests.helpers import employee, local, profile, skill, window, workforce

COMPANY_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
AS_OF = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)


def _create_odoo_like_db(tmp_path: Any, name: str = "odoo_like.db") -> Any:
    url = f"sqlite:///{tmp_path / name}"
    engine = create_engine(url, future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE res_company (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE res_users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    login TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE hr_employee (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER REFERENCES res_users(id),
                    name TEXT NOT NULL,
                    job_title TEXT,
                    company_id INTEGER REFERENCES res_company(id),
                    active BOOLEAN DEFAULT 1
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE project_task (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    description TEXT,
                    state TEXT NOT NULL,
                    priority TEXT,
                    allocated_hours REAL,
                    remaining_hours REAL,
                    planned_date_begin TIMESTAMP,
                    date_deadline TIMESTAMP,
                    date_end TIMESTAMP,
                    date_last_stage_update TIMESTAMP,
                    write_date TIMESTAMP,
                    create_date TIMESTAMP,
                    company_id INTEGER REFERENCES res_company(id),
                    active BOOLEAN DEFAULT 1,
                    task_code TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE project_task_user_rel (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id INTEGER NOT NULL REFERENCES project_task(id),
                    user_id INTEGER NOT NULL REFERENCES res_users(id),
                    create_date TIMESTAMP,
                    write_date TIMESTAMP
                )
                """
            )
        )
        conn.execute(text("INSERT INTO res_company (id, name) VALUES (1, 'Diwan ERP')"))
        conn.execute(text("INSERT INTO res_users (id, login) VALUES (76, 'ahmed@diwan.local')"))
        conn.execute(
            text(
                "INSERT INTO hr_employee (id, user_id, name, job_title, company_id, active) VALUES "
                "(50, 76, 'Ahmed Farouk', 'Senior Odoo Developer', 1, 1), "
                "(80, NULL, 'Unlinked Contractor', 'Backend Engineer', 1, 1)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO project_task "
                "(id, name, description, state, priority, allocated_hours, remaining_hours, company_id, active, task_code) "
                "VALUES (10, 'Existing Open Task', 'Initial task', '01_in_progress', '1', 8.0, 4.0, 1, 1, 'TASK-10')"
            )
        )
        conn.execute(
            text("INSERT INTO project_task_user_rel (task_id, user_id) VALUES (10, 76)")
        )
    return engine, url


# ===========================================================================
# Fix 1: Adaptive UoW in-memory recommendations + IntegrityError defense
# ===========================================================================


def test_adaptive_uow_uses_shared_in_memory_recommendations_ignoring_internal_factory(
    tmp_path: Any,
) -> None:
    engine, url = _create_odoo_like_db(tmp_path, "uow_mem.db")
    try:
        mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
        failing_internal = MagicMock(
            side_effect=AssertionError("native internal_factory must not be invoked in adaptive mode")
        )
        factory = AdaptiveUnitOfWorkFactory(engine, mapping, internal_factory=failing_internal)
        rec_id = uuid.uuid4()
        run_record = RecommendationRunRecord(
            id=rec_id,
            company_id=COMPANY_ID,
            request_id="req-1",
            task_id=None,
            status=RecommendationStatus.SUCCESS,
            requested_by="manager",
            as_of=AS_OF,
            window_start=AS_OF,
            window_end=AS_OF + timedelta(days=3),
            task_analysis=None,
            algorithm_version="1.1.0",
            scoring_config_fingerprint="abc",
            prompt_version=None,
            llm_provider=None,
            llm_model=None,
            execution_time_ms=10,
            explanation="ok",
            explanation_source="deterministic",
            warnings=(),
            data_coverage=0.8,
            primary_employee_id=None,
            result_snapshot={"status": "SUCCESS"},
            idempotency_key="idem-1",
        )
        with factory() as uow1:
            uow1.recommendations.save_run(run_record, {"task": {"title": "Test"}})
            uow1.audit.record(COMPANY_ID, "manager", "recommendation.generated", "run", str(rec_id))
            uow1.commit()

        # Subsequent UoW on the same factory reads back the saved run.
        with factory(read_only=True) as uow2:
            loaded = uow2.recommendations.get_run(COMPANY_ID, rec_id)
            by_idem = uow2.recommendations.find_by_idempotency_key(COMPANY_ID, "idem-1")
            assert loaded is not None and loaded.id == rec_id
            assert by_idem is not None and by_idem.id == rec_id
        failing_internal.assert_not_called()
    finally:
        engine.dispose()


def test_save_recommendation_catches_integrity_error() -> None:
    resp = RecommendationResponse(
        recommendation_id=uuid.uuid4(),
        request_id="req-int",
        status=RecommendationStatus.SUCCESS,
        task_id=None,
        task_code=None,
        task_title="Test Task",
        execution_window=None,
        primary_candidate=None,
        alternatives=[],
        excluded_candidates=[],
        explanation="ok",
        explanation_source="deterministic",
        warnings=[],
        missing_information=[],
        task_analysis=None,
        data_quality=None,
        algorithm_version="1.1.0",
        scoring_config_fingerprint=None,
        prompt_version=None,
        llm_provider=None,
        llm_model=None,
        as_of=AS_OF,
        execution_time_ms=5,
        trace=[],
        errors=[],
        persisted=False,
    )
    state: dict[str, Any] = {
        "final_recommendation": resp.model_dump(mode="json"),
        "execution_status": RecommendationStatus.SUCCESS.value,
        "trace": [],
    }
    ctx = MagicMock(spec=AgentContext)
    ctx.persist = True
    ctx.workspace = RunWorkspace()
    runtime = MagicMock()
    runtime.context = ctx

    with patch(
        "app.agent.persist_run",
        side_effect=IntegrityError("INSERT", {}, Exception("FK violation")),
    ):
        out = save_recommendation(state, runtime)  # type: ignore[arg-type]

    assert out["persisted"] is False
    final_rec = out["final_recommendation"]
    assert final_rec["persisted"] is False
    assert any(e["code"] == "PERSISTENCE_FAILED" for e in final_rec["errors"])


# ===========================================================================
# Fix 2: Adaptive PostgreSQL/SQLite task assign, unassign, and listing
# ===========================================================================


def test_adaptive_assign_unassign_and_list_with_user_bridge(tmp_path: Any) -> None:
    engine, url = _create_odoo_like_db(tmp_path, "assign_bridge.db")
    try:
        mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
        factory = AdaptiveUnitOfWorkFactory(engine, mapping)
        with factory() as uow:
            emps = {e.full_name: e for e in uow.employees.list_employees(COMPANY_ID, limit=20).items}
            ahmed = emps["Ahmed Farouk"]
            unlinked = emps["Unlinked Contractor"]

            # Unlinked employee without user_id raises ValueError
            with pytest.raises(ValueError, match="no linked user account"):
                uow.tasks.assign_task_adaptive(  # type: ignore[attr-defined]
                    company_id=COMPANY_ID,
                    employee_id=unlinked.id,
                    title="Blocked Assignment",
                    description=None,
                    estimated_hours=8.0,
                    priority="high",
                    complexity="medium",
                )

            # Assign a brand-new task to Ahmed Farouk (user_id=76)
            deadline = AS_OF + timedelta(days=4)
            created = uow.tasks.assign_task_adaptive(  # type: ignore[attr-defined]
                company_id=COMPANY_ID,
                employee_id=ahmed.id,
                title="Optimize Odoo Invoice Sync",
                description="Batch invoice reconciliation job",
                estimated_hours=12.0,
                priority="high",
                complexity="high",
                deadline=deadline,
                allocated_hours=12.0,
                as_of=AS_OF,
            )
            assert created["title"] == "Optimize Odoo Invoice Sync"
            assert created["status"] == "IN_PROGRESS"
            assert created["employee_id"] == str(ahmed.id)
            assert created["task_id"]
            assert created["task_code"]
            assert created["assigned_at"]

            # List assigned tasks immediately reflects the new assignment
            assigned = uow.tasks.list_assigned_tasks_adaptive(COMPANY_ID, limit=50)  # type: ignore[attr-defined]
            new_row = next((r for r in assigned if r["task_id"] == created["task_id"]), None)
            assert new_row is not None
            required_keys = {
                "assignment_id",
                "task_id",
                "task_code",
                "title",
                "description",
                "priority",
                "complexity",
                "status",
                "estimated_hours",
                "allocated_hours",
                "remaining_hours",
                "progress_percent",
                "deadline",
                "assigned_at",
                "employee_id",
                "employee_code",
                "employee_name",
                "job_title",
            }
            assert required_keys <= set(new_row.keys())
            assert new_row["employee_name"] == "Ahmed Farouk"
            assert new_row["allocated_hours"] == 12.0

            # Unassign removes the link and clears it from list_assigned_tasks_adaptive
            unres = uow.tasks.unassign_task_adaptive(  # type: ignore[attr-defined]
                company_id=COMPANY_ID,
                task_id=uuid.UUID(created["task_id"]),
                employee_id=ahmed.id,
            )
            assert unres == {"status": "unassigned", "task_id": created["task_id"]}
            assigned_after = uow.tasks.list_assigned_tasks_adaptive(COMPANY_ID, limit=50)  # type: ignore[attr-defined]
            assert all(r["task_id"] != created["task_id"] for r in assigned_after)
    finally:
        engine.dispose()


def test_adaptive_assign_rejects_unmapped_not_null_column(tmp_path: Any) -> None:
    url = f"sqlite:///{tmp_path / 'strict_not_null.db'}"
    engine = create_engine(url, future=True)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE employees (id INTEGER PRIMARY KEY, full_name TEXT NOT NULL, job_title TEXT)"
                )
            )
            conn.execute(
                text(
                    "CREATE TABLE tasks ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "title TEXT NOT NULL, "
                    "status TEXT NOT NULL, "
                    "mandatory_custom_tenant_key TEXT NOT NULL, "
                    "assignee_id INTEGER REFERENCES employees(id))"
                )
            )
            conn.execute(text("INSERT INTO employees VALUES (1, 'Nadia Ali', 'Engineer')"))
        mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
        factory = AdaptiveUnitOfWorkFactory(engine, mapping)
        with factory() as uow:
            emp = uow.employees.list_employees(COMPANY_ID, limit=10).items[0]
            with pytest.raises(ReadOnlySourceError, match="mandatory_custom_tenant_key"):
                uow.tasks.assign_task_adaptive(  # type: ignore[attr-defined]
                    company_id=COMPANY_ID,
                    employee_id=emp.id,
                    title="New Task",
                    description=None,
                    estimated_hours=4.0,
                    priority="medium",
                    complexity="low",
                )
    finally:
        engine.dispose()


# ===========================================================================
# Fix 3: Matching quality, LLM mandatory relaxation, autofill, discovery
# ===========================================================================


def test_eligibility_filter_relaxes_only_llm_mandatory_when_zero_eligible() -> None:
    py_skill = skill("Python", 80)
    docker_skill = skill("Docker", 75)
    k8s_skill_id = uuid.uuid5(uuid.NAMESPACE_DNS, "Kubernetes")

    emp = employee("EMP-001", years=5.0)
    emp_profile = profile(emp, (py_skill, docker_skill))
    w = window(local(date(2026, 12, 30), 8), local(date(2027, 1, 2), 17))
    avail = WorkforceCalculator().calculate(workforce(emp.id), w, as_of=AS_OF)

    # Case A: LLM-suggested compound mandatory skills (Docker + Kubernetes) -> 0 eligible -> relaxes!
    llm_req = TaskRequirements(
        title="Harden Docker Kubernetes Cluster",
        task_category=TaskCategory.DEVOPS,
        required_skills=(
            RequiredSkill(
                skill_id=docker_skill.skill_id,
                skill_name="Docker",
                minimum_level=50,
                mandatory=True,
                weight=1.0,
                source=RequirementSource.LLM_SUGGESTED,
            ),
            RequiredSkill(
                skill_id=k8s_skill_id,
                skill_name="Kubernetes",
                minimum_level=50,
                mandatory=True,
                weight=1.0,
                source=RequirementSource.LLM_SUGGESTED,
            ),
        ),
        complexity=TaskComplexity.MEDIUM,
        complexity_source=RequirementSource.LLM_SUGGESTED,
        estimated_hours=8.0,
        estimated_hours_source=RequirementSource.LLM_SUGGESTED,
        priority=TaskPriority.HIGH,
    )

    company = Company(id=COMPANY_ID, code="TST", name="TestCo", timezone="UTC", working_weekdays=(0, 1, 2, 3, 4))
    req_ctx = RequestContext(request_id="r1", actor="mgr", role=Role.MANAGER, company=company)

    fake_uow = MagicMock()
    container = MagicMock(spec=AppContainer)
    container.config = ScoringConfig()
    container.settings = Settings(database_url="sqlite:///:memory:", api_keys=[])
    wf_svc_local = WorkforceService(fake_uow, WorkforceCalculator())
    svc = Services(
        uow=fake_uow,
        workforce=wf_svc_local,
        employees=EmployeeService(fake_uow, wf_svc_local, container.config),
        tasks=MagicMock(),
        engine=RecommendationEngine(container.config),
    )
    ws = RunWorkspace()
    ws.profiles = {emp.id: emp_profile}

    class _CtxMgr:
        def __enter__(self) -> Services:
            return svc

        def __exit__(self, *args: Any) -> None:
            return None

    agent_ctx = AgentContext(
        container=container,
        request=req_ctx,
        workspace=ws,
        agent_mode=AgentMode.DISABLED,
        limits=MagicMock(),
    )
    agent_ctx.services = lambda **_: _CtxMgr()  # type: ignore[method-assign]
    runtime = MagicMock()
    runtime.context = agent_ctx

    state: dict[str, Any] = {
        "as_of": AS_OF.isoformat(),
        "execution_window": w.model_dump(mode="json"),
        "requirements": llm_req.model_dump(mode="json"),
        "employee_ids": [str(emp.id)],
        "availability_results": {str(emp.id): avail.model_dump(mode="json")},
    }
    out = eligibility_filter(state, runtime)  # type: ignore[arg-type]
    assert "LLM_MANDATORY_SKILLS_RELAXED" in out.get("agent_warnings", [])
    assert out["eligibility_results"][str(emp.id)]["eligible"] is True
    assert all(not s["mandatory"] for s in out["requirements"]["required_skills"])

    # Case B: Explicit MANAGER mandatory skill -> strictly preserved, NEVER relaxed!
    mgr_req = llm_req.model_copy(
        update={
            "required_skills": (
                RequiredSkill(
                    skill_id=k8s_skill_id,
                    skill_name="Kubernetes",
                    minimum_level=60,
                    mandatory=True,
                    weight=1.0,
                    source=RequirementSource.MANAGER,
                ),
            )
        }
    )
    state_mgr = {**state, "requirements": mgr_req.model_dump(mode="json")}
    out_mgr = eligibility_filter(state_mgr, runtime)  # type: ignore[arg-type]
    assert "LLM_MANDATORY_SKILLS_RELAXED" not in out_mgr.get("agent_warnings", [])
    assert out_mgr["eligibility_results"][str(emp.id)]["eligible"] is False


def test_analyzer_caps_llm_mandatory_to_one_and_threshold_50() -> None:
    catalog = [
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, "Python"), name="Python", category="language"),
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, "Docker"), name="Docker", category="devops"),
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, "API Security"), name="API Security", category="security"),
    ]
    llm_payload = json.dumps(
        {
            "suggested_title": "Harden Python Docker API Security",
            "task_category": "backend_development",
            "complexity": "high",
            "priority": "high",
            "estimated_hours": 12.0,
            "missing_information": [],
            "analysis_confidence": 0.9,
            "required_skills": [
                {
                    "skill_name": "Python",
                    "minimum_level": 75,
                    "mandatory": True,
                    "evidence_quote": "Python service",
                },
                {
                    "skill_name": "Docker",
                    "minimum_level": 70,
                    "mandatory": True,
                    "evidence_quote": "Docker deployment",
                },
                {
                    "skill_name": "API Security",
                    "minimum_level": 65,
                    "mandatory": True,
                    "evidence_quote": "API Security hardening",
                },
            ],
        }
    )
    analysis = TaskAnalyzer(ScoringConfig(), MockLLMProvider([llm_payload])).analyze(
        TaskInput(
            description="Build Python service with Docker deployment and API Security hardening.",
            auto_complete=True,
        ),
        catalog,
    )
    assert analysis.status == "READY" and analysis.requirements is not None
    mandatory_skills = [s for s in analysis.requirements.required_skills if s.mandatory]
    assert len(mandatory_skills) == 1
    assert mandatory_skills[0].skill_name == "Python"
    assert mandatory_skills[0].minimum_level <= 50


def test_autofill_ranks_by_holder_count_and_cooccurrence() -> None:
    catalog = [
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, "AardvarkDB"), name="AardvarkDB", category="database"),
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, "AlbatrossCI"), name="AlbatrossCI", category="devops"),
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, "Python"), name="Python", category="language"),
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, "Odoo"), name="Odoo", category="erp"),
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, "PostgreSQL"), name="PostgreSQL", category="database"),
    ]
    out = generate_db_task_template(
        source_database="diwan",
        source_adapter="adaptive",
        skill_catalog=catalog,
        departments=["Engineering"],
        skill_holder_counts={
            "AardvarkDB": 1,
            "AlbatrossCI": 1,
            "Python": 18,
            "Odoo": 16,
            "PostgreSQL": 14,
        },
        employee_skill_sets=[
            ("Python", "Odoo", "PostgreSQL"),
            ("Python", "Odoo", "PostgreSQL"),
            ("Python", "Odoo"),
            ("AardvarkDB",),
            ("AlbatrossCI",),
        ],
        reference_date=date(2026, 12, 30),
    )
    names = {s.skill_name for s in out["required_skills"]}
    assert "AardvarkDB" not in names and "AlbatrossCI" not in names
    assert names & {"Python", "Odoo", "PostgreSQL"}


def test_adaptive_snapshot_on_time_complexity_limit_and_experience_years(tmp_path: Any) -> None:
    url = f"sqlite:///{tmp_path / 'evidence.db'}"
    engine = create_engine(url, future=True)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE hr_employee (id INTEGER PRIMARY KEY, name TEXT NOT NULL, job_title TEXT, active BOOLEAN)"
                )
            )
            conn.execute(
                text(
                    "CREATE TABLE project_task ("
                    "id INTEGER PRIMARY KEY, name TEXT NOT NULL, state TEXT NOT NULL, "
                    "allocated_hours REAL, date_deadline TIMESTAMP, date_end TIMESTAMP, "
                    "date_last_stage_update TIMESTAMP, write_date TIMESTAMP)"
                )
            )
            conn.execute(
                text(
                    "CREATE TABLE project_task_user_rel ("
                    "task_id INTEGER REFERENCES project_task(id), "
                    "employee_id INTEGER REFERENCES hr_employee(id))"
                )
            )
            conn.execute(text("INSERT INTO hr_employee VALUES (1, 'Omar Hassan', 'Senior Backend Developer', 1)"))
            for i in range(1, 17):
                # date_end is NULL, date_last_stage_update is before deadline -> on_time=True!
                conn.execute(
                    text(
                        "INSERT INTO project_task VALUES "
                        "(:id, :name, '1_done', 16.0, '2026-12-20 17:00:00', NULL, '2026-12-19 15:00:00', '2026-12-19 15:00:00')"
                    ),
                    {"id": i, "name": f"Python API Task #{i}"},
                )
                conn.execute(
                    text("INSERT INTO project_task_user_rel VALUES (:tid, 1)"),
                    {"tid": i},
                )
        mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
        factory = AdaptiveUnitOfWorkFactory(engine, mapping)
        with factory() as uow:
            emp = uow.employees.list_employees(COMPANY_ID, limit=5).items[0]
            assert emp.experience_years == 5.0  # inferred from 'Senior Backend Developer'
            prof = uow.employees.get_profiles(COMPANY_ID, [emp.id])[emp.id]
            # More than 12 done tasks retained (cap bumped to 40)
            assert len(prof.completed_tasks) == 16
            # on_time populated via date_last_stage_update fallback, complexity inferred from 16h -> HIGH
            assert all(t.on_time is True for t in prof.completed_tasks)
            assert all(t.complexity == TaskComplexity.HIGH for t in prof.completed_tasks)
    finally:
        engine.dispose()


def test_discovery_odoo_public_holidays_and_project_tags_over_helpdesk(tmp_path: Any) -> None:
    url = f"sqlite:///{tmp_path / 'odoo_disc.db'}"
    engine = create_engine(url, future=True)
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE hr_employee (id INTEGER PRIMARY KEY, name TEXT NOT NULL, active BOOLEAN)"))
            conn.execute(text("CREATE TABLE hr_skill (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
            conn.execute(
                text(
                    "CREATE TABLE hr_leave (id INTEGER PRIMARY KEY, employee_id INTEGER REFERENCES hr_employee(id), "
                    "date_from TIMESTAMP, date_to TIMESTAMP, state TEXT)"
                )
            )
            conn.execute(
                text(
                    "CREATE TABLE resource_calendar_leaves ("
                    "id INTEGER PRIMARY KEY, name TEXT, resource_id INTEGER, "
                    "date_from TIMESTAMP, date_to TIMESTAMP)"
                )
            )
            conn.execute(text("CREATE TABLE project_task (id INTEGER PRIMARY KEY, name TEXT NOT NULL, state TEXT)"))
            conn.execute(text("CREATE TABLE project_tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
            conn.execute(
                text(
                    "CREATE TABLE project_tags_project_task_rel ("
                    "project_task_id INTEGER REFERENCES project_task(id), "
                    "project_tags_id INTEGER REFERENCES project_tags(id))"
                )
            )
            conn.execute(text("CREATE TABLE helpdesk_ticket (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
            conn.execute(text("CREATE TABLE helpdesk_tag (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
            conn.execute(
                text(
                    "CREATE TABLE helpdesk_tag_helpdesk_ticket_rel ("
                    "helpdesk_ticket_id INTEGER REFERENCES helpdesk_ticket(id), "
                    "helpdesk_tag_id INTEGER REFERENCES helpdesk_tag(id))"
                )
            )
            conn.execute(text("INSERT INTO hr_employee VALUES (1, 'Mona', 1)"))
            conn.execute(
                text(
                    "INSERT INTO resource_calendar_leaves VALUES "
                    "(1, 'New Year Holiday', NULL, '2027-01-01 00:00:00', '2027-01-01 23:59:59'), "
                    "(2, 'Employee Sick Leave', 10, '2027-01-03 00:00:00', '2027-01-03 23:59:59')"
                )
            )
            conn.execute(text("INSERT INTO project_task VALUES (1, 'Build API', '01_in_progress')"))
            conn.execute(text("INSERT INTO project_tags VALUES (5, 'Python')"))
            conn.execute(text("INSERT INTO project_tags_project_task_rel VALUES (1, 5)"))

        mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
        assert mapping.holidays.actual_table == "resource_calendar_leaves"
        assert mapping.task_required_skills.actual_table == "project_tags_project_task_rel"

        factory = AdaptiveUnitOfWorkFactory(engine, mapping)
        with factory() as uow:
            hols = uow.workforce.get_holidays(COMPANY_ID, date(2026, 12, 30), date(2027, 1, 10))
            assert [(h.holiday_date, h.name) for h in hols] == [
                (date(2027, 1, 1), "New Year Holiday"),
            ]
    finally:
        engine.dispose()


def test_discovery_fkless_project_tags_wins_and_helpdesk_rejected(tmp_path: Any) -> None:
    """Even with zero SQL foreign keys (like live diwan), project_tags_project_task_rel wins."""
    url = f"sqlite:///{tmp_path / 'odoo_fkless.db'}"
    engine = create_engine(url, future=True)
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE hr_employee (id INTEGER PRIMARY KEY, name TEXT NOT NULL, active BOOLEAN)"))
            conn.execute(text("CREATE TABLE hr_skill (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
            conn.execute(text("CREATE TABLE project_task (id INTEGER PRIMARY KEY, name TEXT NOT NULL, state TEXT)"))
            conn.execute(text("CREATE TABLE project_tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
            conn.execute(
                text(
                    "CREATE TABLE project_tags_project_task_rel ("
                    "project_task_id INTEGER, project_tags_id INTEGER)"
                )
            )
            conn.execute(text("CREATE TABLE helpdesk_ticket (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
            conn.execute(text("CREATE TABLE helpdesk_tag (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
            conn.execute(
                text(
                    "CREATE TABLE helpdesk_tag_helpdesk_ticket_rel ("
                    "helpdesk_ticket_id INTEGER, helpdesk_tag_id INTEGER)"
                )
            )
            conn.execute(text("INSERT INTO hr_employee VALUES (1, 'Mona', 1)"))
            conn.execute(text("INSERT INTO project_task VALUES (1, 'Build API', '01_in_progress')"))
            conn.execute(text("INSERT INTO project_tags VALUES (5, 'Python')"))
            conn.execute(text("INSERT INTO project_tags_project_task_rel VALUES (1, 5)"))

        mapping = SchemaDiscovery(engine, llm=None).discover(db_url_masked=url)
        assert mapping.tasks.actual_table == "project_task"
        assert mapping.task_required_skills.actual_table == "project_tags_project_task_rel"
        assert mapping.task_required_skills.col("task_id") == "project_task_id"
        assert mapping.task_required_skills.col("skill_id") == "project_tags_id"
    finally:
        engine.dispose()


# ===========================================================================
# Fix 4: Today's attendance / presence contract & complexity_fit fallback
# ===========================================================================


def test_availability_today_attendance_360_recent_and_complexity_fit_without_quality() -> None:
    emp = employee("EMP-010", years=None)
    emp_prof = profile(emp, (skill("Python", 85),))
    att_today = AttendanceRecord(
        work_date=date(2026, 12, 30),
        check_in=datetime(2026, 12, 30, 8, 30, tzinfo=UTC),
        check_out=None,
        status=AttendanceStatus.PRESENT,
    )
    att_prev = AttendanceRecord(
        work_date=date(2026, 12, 29),
        check_in=datetime(2026, 12, 29, 8, 0, tzinfo=UTC),
        check_out=datetime(2026, 12, 29, 16, 30, tzinfo=UTC),
        status=AttendanceStatus.PRESENT,
    )
    att_old = AttendanceRecord(
        work_date=date(2026, 12, 1),
        check_in=datetime(2026, 12, 1, 8, 0, tzinfo=UTC),
        check_out=datetime(2026, 12, 1, 16, 0, tzinfo=UTC),
        status=AttendanceStatus.PRESENT,
    )
    wf = workforce(emp.id, attendance=(att_old, att_prev, att_today)).model_copy(update={"timezone": "UTC"})
    w = ExecutionWindow(start=AS_OF, end=AS_OF + timedelta(days=2), preset=WindowPreset.EXPLICIT)
    avail = WorkforceCalculator().calculate(wf, w, as_of=AS_OF)
    assert avail.presence == PresenceStatus.PRESENT
    assert avail.today_attendance == att_today

    # Employee360Service.get_360 populates recent_attendance (last 14 days, newest first)
    company = Company(id=COMPANY_ID, code="TST", name="TestCo", timezone="UTC", working_weekdays=(0, 1, 2, 3, 4))
    fake_uow = MagicMock()
    fake_uow.employees.get_profiles.return_value = {emp.id: emp_prof}
    fake_uow.workforce.get_workforce_data.return_value = {emp.id: wf}
    fake_uow.workforce.get_holidays.return_value = []
    fake_uow.performance.get_outcomes.return_value = {emp.id: []}
    fake_uow.performance.get_project_history.return_value = {emp.id: {}}

    wf_svc = WorkforceService(fake_uow, WorkforceCalculator())
    emp_svc = EmployeeService(fake_uow, wf_svc, ScoringConfig())
    view_360 = emp_svc.get_360(company, emp.id, as_of=AS_OF, window=w)
    assert [r.work_date for r in view_360.recent_attendance] == [
        date(2026, 12, 30),
        date(2026, 12, 29),
    ]
    assert view_360.availability.today_attendance == att_today

    # score_complexity_fit counts accepted=True done tasks when no quality_score exists
    req = TaskRequirements(
        title="Complex API",
        task_category=TaskCategory.BACKEND_DEVELOPMENT,
        required_skills=(),
        complexity=TaskComplexity.HIGH,
        complexity_source=RequirementSource.MANAGER,
        estimated_hours=16.0,
        estimated_hours_source=RequirementSource.MANAGER,
        priority=TaskPriority.HIGH,
    )
    unrated_outcome = TaskOutcomeRecord(
        task_id=uuid.uuid4(),
        task_code="T-1",
        complexity=TaskComplexity.HIGH,
        quality_score=None,
        accepted=True,
    )
    score = score_complexity_fit(req, emp_prof, [unrated_outcome], ScoringConfig())
    assert score.has_evidence is True
    assert score.raw_score == 100.0


def test_adaptive_attendance_summary_stats_today_presence_contract(tmp_path: Any) -> None:
    url = f"sqlite:///{tmp_path / 'presence.db'}"
    engine = create_engine(url, future=True)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE hr_employee (id INTEGER PRIMARY KEY, name TEXT NOT NULL, job_title TEXT, active BOOLEAN)"
                )
            )
            conn.execute(
                text(
                    "CREATE TABLE hr_attendance ("
                    "id INTEGER PRIMARY KEY, employee_id INTEGER REFERENCES hr_employee(id), "
                    "check_in TIMESTAMP, check_out TIMESTAMP, worked_hours REAL)"
                )
            )
            conn.execute(
                text(
                    "CREATE TABLE hr_leave ("
                    "id INTEGER PRIMARY KEY, employee_id INTEGER REFERENCES hr_employee(id), "
                    "date_from TIMESTAMP, date_to TIMESTAMP, state TEXT)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO hr_employee VALUES "
                    "(1, 'Present Dev', 'Engineer', 1), "
                    "(2, 'CheckedOut Dev', 'Engineer', 1), "
                    "(3, 'OnLeave Dev', 'Engineer', 1), "
                    "(4, 'NoRecord Dev', 'Engineer', 1)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO hr_attendance VALUES "
                    "(1, 1, '2026-12-30 08:00:00', NULL, NULL), "
                    "(2, 2, '2026-12-30 07:00:00', '2026-12-30 09:30:00', 2.5), "
                    "(3, 4, '2026-12-20 08:00:00', '2026-12-20 16:00:00', 8.0)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO hr_leave VALUES "
                    "(1, 3, '2026-12-29 00:00:00', '2026-12-31 23:59:59', 'validate')"
                )
            )

        mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
        factory = AdaptiveUnitOfWorkFactory(engine, mapping, default_timezone="UTC")
        with factory() as uow:
            emps = {e.full_name: e for e in uow.employees.list_employees(COMPANY_ID, limit=10).items}
            stats = uow.workforce.get_attendance_summary_stats(  # type: ignore[attr-defined]
                [e.id for e in emps.values()], as_of=AS_OF
            )
            assert stats["as_of_date"] == "2026-12-30"
            assert stats["present_today_count"] == 1
            assert stats["checked_out_today_count"] == 1
            assert stats["on_leave_today_count"] == 1
            assert stats["absent_or_unrecorded_today_count"] == 1

            by_emp = stats["by_employee"]
            p = by_emp[emps["Present Dev"].id]
            assert p["present_today"] is True
            assert p["presence_status"] == "PRESENT"
            assert p["today_date"] == "2026-12-30"
            assert p["today_check_in"] is not None
            assert p["today_check_out"] is None
            assert p["today_worked_hours"] == 2.0
            assert p["last_attendance_date"] == "2026-12-30"

            co = by_emp[emps["CheckedOut Dev"].id]
            assert co["present_today"] is False
            assert co["presence_status"] == "CHECKED_OUT"
            assert co["today_check_in"] is not None and co["today_check_out"] is not None
            assert co["today_worked_hours"] == 2.5

            lv = by_emp[emps["OnLeave Dev"].id]
            assert lv["present_today"] is False
            assert lv["presence_status"] == "ON_LEAVE"

            nr = by_emp[emps["NoRecord Dev"].id]
            assert nr["present_today"] is False
            assert nr["presence_status"] == "NO_RECORD"
            assert nr["last_attendance_date"] == "2026-12-20"
    finally:
        engine.dispose()


# ===========================================================================
# Fix 5: Supabase / restricted PG schema exclusion & resilient users bridge
# ===========================================================================


def test_excluded_pg_schemas_blocks_supabase_auth_and_prefers_public_res_users(
    tmp_path: Any,
) -> None:
    # 1. Verify internal/managed cloud PG schemas are excluded
    for schema in ("auth", "storage", "realtime", "vault", "extensions", "pgbouncer", "neon_auth"):
        assert schema in _EXCLUDED_PG_SCHEMAS
        assert is_excluded_pg_schema(schema) is True
        assert is_excluded_pg_schema(f"{schema}.users") is True
    assert is_excluded_pg_schema("public") is False
    assert is_excluded_pg_schema("public.res_users") is False

    # 2. Simulate catalog containing restricted auth.users + another schema's users + public res_users
    engine, url = _create_odoo_like_db(tmp_path, "supabase_auth_filter.db")
    try:
        mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
        factory = AdaptiveUnitOfWorkFactory(engine, mapping)
        with factory() as uow:
            emp_repo = uow.employees
            # Pre-seed catalog & column metadata as if PostgreSQL returned auth.users & extra.users
            emp_repo._schema_meta_cache.catalog_tables = [
                "auth.users",
                "other_schema.users",
                "res_users",
                "hr_employee",
            ]
            emp_repo._schema_meta_cache.table_cols["auth.users"] = {"id": "id", "email": "email"}
            emp_repo._schema_meta_cache.table_cols["other_schema.users"] = {
                "id": "id",
                "email": "email",
            }
            emp_repo._schema_meta_cache.table_cols["res_users"] = {"id": "id", "login": "login"}

            queried_tables: list[str] = []
            orig_run = __import__("app.adaptive", fromlist=["run"]).run

            def _spy_run(conn: Any, sql: str, params: Any = None) -> list[dict[str, Any]]:
                if '"auth"."users"' in sql:
                    queried_tables.append("auth.users")
                    raise AssertionError("auth.users must never be queried")
                if '"other_schema"."users"' in sql:
                    queried_tables.append("other_schema.users")
                    # Simulate InsufficientPrivilege on another unprivileged schema
                    raise OperationalError(sql, params or {}, Exception("permission denied for schema other_schema"))
                if '"res_users"' in sql:
                    queried_tables.append("res_users")
                return orig_run(conn, sql, params)

            with patch("app.adaptive.run", side_effect=_spy_run):
                page = emp_repo.list_employees(COMPANY_ID, limit=20)

            assert len(page.items) == 2
            assert "auth.users" not in queried_tables
            assert "auth.users" not in emp_repo._users_bridge_tables
            assert "other_schema.users" not in emp_repo._users_bridge_tables
            assert "res_users" in emp_repo._users_bridge_tables
            # Same-schema res_users must be queried before other_schema.users
            assert queried_tables.index("res_users") < queried_tables.index("other_schema.users")
    finally:
        engine.dispose()
