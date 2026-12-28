"""Universal adaptive schema discovery and repository tests across diverse foreign schemas."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, text

from app.adaptive import (
    SYNTHETIC_COMPANY_ID,
    AdaptiveUnitOfWorkFactory,
    _parse_skill_entries,
    _parse_weekday,
    as_date,
    as_datetime,
    leave_status,
    leave_type,
    resolve,
    task_complexity,
    task_priority,
    task_status,
)
from app.agent import RecommendationService
from app.core import Settings
from app.discovery import (
    DISCOVERY_VERSION,
    MappingError,
    SchemaDiscovery,
    SchemaMapping,
    quote,
    quote_table,
)
from app.domain import (
    Company,
    LeaveStatus,
    LeaveType,
    RecommendationStatus,
    Role,
    TaskComplexity,
    TaskPriority,
    TaskStatus,
)
from app.engine import AppContainer, RequestContext
from app.llm import MockLLMProvider
from app.schemas import ExecutionWindowRequest, RecommendationRequest, TaskSpecification

AS_OF = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)


def _company() -> Company:
    return Company(
        id=uuid.uuid4(),
        code="default",
        name="Universal Corp",
        timezone="UTC",
        working_weekdays=(0, 1, 2, 3, 4),
    )


def _ctx(company: Company) -> RequestContext:
    return RequestContext(company=company, actor="tester", role=Role.MANAGER, request_id="test-universal")


# ===========================================================================
# 1. Jira / Linear-Style Schema + Users Email Bridge + Coercions
# ===========================================================================


def test_jira_linear_schema_priorities_statuses_epochs_and_worklogs(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Jira/Linear schema (users, issues, issue_assignees, worklogs, labels) works end-to-end."""
    url = f"sqlite:///{tmp_path / 'jira_linear.db'}"
    engine = create_engine(url)
    due_epoch_sec = int((AS_OF + timedelta(days=5)).timestamp())
    completed_epoch_ms = int((AS_OF - timedelta(days=3)).timestamp() * 1000)

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY,
                    username TEXT,
                    display_name TEXT NOT NULL,
                    email TEXT,
                    role_title TEXT,
                    active INTEGER
                )
                """
            )
        )
        conn.execute(text("CREATE TABLE labels (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(
            text(
                """
                CREATE TABLE issues (
                    id INTEGER PRIMARY KEY,
                    issue_key TEXT,
                    summary TEXT NOT NULL,
                    description TEXT,
                    status TEXT,
                    priority TEXT,
                    size TEXT,
                    estimated_hours REAL,
                    due_ts INTEGER,
                    completed_ts INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE issue_assignees (
                    issue_id INTEGER REFERENCES issues(id),
                    user_id INTEGER REFERENCES users(id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE issue_labels (
                    issue_id INTEGER REFERENCES issues(id),
                    label_id INTEGER REFERENCES labels(id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE worklogs (
                    id INTEGER PRIMARY KEY,
                    issue_id INTEGER REFERENCES issues(id),
                    author_id INTEGER REFERENCES users(id),
                    hours_spent REAL,
                    log_date TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO users (id, username, display_name, email, role_title, active) VALUES
                    (1, 'aya', 'Aya Mansour', 'aya@linear.dev', 'Senior Python & FastAPI Engineer', 1),
                    (2, 'ramy', 'Ramy Fouad', 'ramy@linear.dev', 'Frontend React Developer', 1)
                """
            )
        )
        conn.execute(text("INSERT INTO labels (id, name) VALUES (1, 'Python'), (2, 'FastAPI'), (3, 'React')"))
        conn.execute(
            text(
                """
                INSERT INTO issues (id, issue_key, summary, description, status, priority, size, estimated_hours, due_ts, completed_ts) VALUES
                    (10, 'LIN-10', 'OAuth token refresh worker', 'Python FastAPI async worker', 'shipped', 'P0', 'L', 12.0, :due_sec, :comp_ms),
                    (11, 'LIN-11', 'Billing webhook retries', 'Review FastAPI retry middleware', 'code review', 'P1', 'M', 8.0, :due_sec, NULL),
                    (12, 'LIN-12', 'Dashboard charts refactor', 'React hooks cleanup', 'wip', 'SEV1', 'XL', 16.0, :due_sec, NULL),
                    (13, 'LIN-13', 'Legacy IE11 polyfill', 'Obsolete task', 'won''t fix', 'P4', 'XS', 2.0, :due_sec, NULL)
                """
            ),
            {"due_sec": due_epoch_sec, "comp_ms": completed_epoch_ms},
        )
        conn.execute(
            text("INSERT INTO issue_assignees (issue_id, user_id) VALUES (10, 1), (11, 1), (12, 2)")
        )
        conn.execute(
            text("INSERT INTO issue_labels (issue_id, label_id) VALUES (10, 1), (10, 2), (11, 2), (12, 3)")
        )
        conn.execute(
            text(
                """
                INSERT INTO worklogs (id, issue_id, author_id, hours_spent, log_date) VALUES
                    (1, 10, 1, 10.5, '2026-11-15'),
                    (2, 11, 1, 3.5, '2026-11-18'),
                    (3, 12, 2, 6.0, '2026-11-19')
                """
            )
        )

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    assert mapping.discovery_version == DISCOVERY_VERSION == "3.0"
    assert mapping.employees.actual_table == "users"
    assert mapping.tasks.actual_table == "issues"
    assert mapping.task_assignments.actual_table == "issue_assignees"
    # Critical bug fix: worklogs/timesheets must NOT be stolen by attendance!
    assert mapping.timesheets.actual_table == "worklogs"
    assert mapping.attendance.actual_table is None
    assert mapping.skills.actual_table == "labels"
    assert mapping.task_required_skills.actual_table == "issue_labels"

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        tasks_by_code = {t.task_code: t for t in uow.tasks.list_tasks(SYNTHETIC_COMPANY_ID, limit=20).items}
        assert tasks_by_code["LIN-10"].status == TaskStatus.DONE
        assert tasks_by_code["LIN-10"].priority == TaskPriority.URGENT
        assert tasks_by_code["LIN-10"].complexity == TaskComplexity.HIGH
        assert tasks_by_code["LIN-10"].deadline == datetime.fromtimestamp(due_epoch_sec, tz=UTC)
        assert tasks_by_code["LIN-10"].completed_at == datetime.fromtimestamp(completed_epoch_ms / 1000.0, tz=UTC)

        assert tasks_by_code["LIN-11"].status == TaskStatus.IN_REVIEW
        assert tasks_by_code["LIN-11"].priority == TaskPriority.HIGH
        assert tasks_by_code["LIN-11"].complexity == TaskComplexity.MEDIUM

        assert tasks_by_code["LIN-12"].status == TaskStatus.IN_PROGRESS
        assert tasks_by_code["LIN-12"].priority == TaskPriority.HIGH
        assert tasks_by_code["LIN-12"].complexity == TaskComplexity.CRITICAL

        assert tasks_by_code["LIN-13"].status == TaskStatus.CANCELLED
        assert tasks_by_code["LIN-13"].priority == TaskPriority.LOW
        assert tasks_by_code["LIN-13"].complexity == TaskComplexity.LOW

        emps = list(uow.employees.list_employees(SYNTHETIC_COMPANY_ID).items)
        by_name = {e.full_name: e for e in emps}
        wf = uow.workforce.get_workforce_data(
            SYNTHETIC_COMPANY_ID,
            [e.id for e in emps],
            window_start=AS_OF,
            window_end=AS_OF + timedelta(days=7),
            attendance_since=AS_OF - timedelta(days=30),
        )
        aya_assignments = wf[by_name["Aya Mansour"].id].assignments
        assert len(aya_assignments) == 1
        assert aya_assignments[0].task_code == "LIN-11"
        assert aya_assignments[0].logged_hours == 3.5

        stats = uow.workforce.get_attendance_summary_stats([e.id for e in emps], as_of=AS_OF)
        assert stats["hours_worked"][by_name["Aya Mansour"].id] == 14.0
        assert stats["hours_worked"][by_name["Ramy Fouad"].id] == 6.0
    engine.dispose()


def test_users_email_bridge_isolates_user_ids_from_employee_pks(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Separate employees + users tables bridge via LOWER(email) with ZERO numeric PK collision."""
    url = f"sqlite:///{tmp_path / 'users_bridge.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE employees (
                    id INTEGER PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    job_title TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY,
                    email TEXT NOT NULL,
                    login TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE issues (
                    id INTEGER PRIMARY KEY,
                    issue_key TEXT,
                    title TEXT NOT NULL,
                    status TEXT,
                    assignee_id INTEGER REFERENCES users(id),
                    estimated_hours REAL
                )
                """
            )
        )
        # Deliberate numeric collision: employee.id=1 is Salma, but user.id=1 is Tarek (employee.id=2)!
        conn.execute(
            text(
                """
                INSERT INTO employees (id, full_name, email, job_title) VALUES
                    (1, 'Salma Hany', 'SALMA@CORP.IO', 'Backend Engineer'),
                    (2, 'Tarek Amin', 'tarek@corp.io', 'DevOps Engineer')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO users (id, email, login) VALUES
                    (1, 'tarek@corp.io', 'tamin'),
                    (2, 'salma@corp.io', 'shany')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO issues (id, issue_key, title, status, assignee_id, estimated_hours) VALUES
                    (100, 'OPS-1', 'Migrate Kubernetes ingress', 'in development', 1, 12.0),
                    (101, 'BE-1', 'Optimize FastAPI SQL queries', 'done', 2, 6.0)
                """
            )
        )

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    assert mapping.employees.actual_table == "employees"
    assert mapping.tasks.actual_table == "issues"
    assert mapping.tasks.col("assignee_id") == "assignee_id"

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        emps = {e.full_name: e for e in uow.employees.list_employees(SYNTHETIC_COMPANY_ID).items}
        salma_id = emps["Salma Hany"].id
        tarek_id = emps["Tarek Amin"].id

        wf = uow.workforce.get_workforce_data(
            SYNTHETIC_COMPANY_ID,
            [salma_id, tarek_id],
            window_start=AS_OF,
            window_end=AS_OF + timedelta(days=7),
            attendance_since=AS_OF - timedelta(days=30),
        )
        # user.id=1 belongs to Tarek (NOT Salma even though Salma has employee.id=1!)
        assert [a.task_code for a in wf[tarek_id].assignments] == ["OPS-1"]
        assert wf[salma_id].assignments == ()

        profiles = uow.employees.get_profiles(SYNTHETIC_COMPANY_ID, [salma_id, tarek_id])
        assert [ct.task_code for ct in profiles[salma_id].completed_tasks] == ["BE-1"]
        assert profiles[tarek_id].completed_tasks == ()
    engine.dispose()


# ===========================================================================
# 2. Cryptic Custom HR/PM Schema (tbl_* prefixes, split names, inline skills,
#    assignee_email, PTO, punches, string-weekday shifts, designations)
# ===========================================================================


def test_cryptic_custom_hr_pm_schema_end_to_end(tmp_path) -> None:  # type: ignore[no-untyped-def]
    url = f"sqlite:///{tmp_path / 'custom_hr.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE tbl_designations (id INTEGER PRIMARY KEY, title TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE tbl_org_units (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE tbl_squads (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE tbl_competencies (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE tbl_offices (id INTEGER PRIMARY KEY, timezone TEXT NOT NULL)"))
        conn.execute(
            text(
                """
                CREATE TABLE tbl_staff (
                    id INTEGER PRIMARY KEY,
                    emp_code TEXT,
                    first_name TEXT NOT NULL,
                    last_name TEXT NOT NULL,
                    email TEXT,
                    designation_id INTEGER REFERENCES tbl_designations(id),
                    org_unit_id INTEGER REFERENCES tbl_org_units(id),
                    squad_id INTEGER REFERENCES tbl_squads(id),
                    office_id INTEGER REFERENCES tbl_offices(id),
                    skills TEXT,
                    is_active INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE tbl_tickets (
                    id INTEGER PRIMARY KEY,
                    ticket_code TEXT,
                    subject TEXT NOT NULL,
                    description TEXT,
                    assignee_email TEXT,
                    status TEXT,
                    priority TEXT,
                    estimated_hours REAL,
                    due_date TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE tbl_pto (
                    id INTEGER PRIMARY KEY,
                    staff_id INTEGER REFERENCES tbl_staff(id),
                    start_date TEXT,
                    end_date TEXT,
                    leave_type TEXT,
                    status TEXT,
                    duration_days REAL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE tbl_punches (
                    id INTEGER PRIMARY KEY,
                    staff_id INTEGER REFERENCES tbl_staff(id),
                    punch_date TEXT,
                    punch_in TEXT,
                    punch_out TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE tbl_shifts (
                    id INTEGER PRIMARY KEY,
                    staff_id INTEGER REFERENCES tbl_staff(id),
                    day_of_week TEXT,
                    shift_start TEXT,
                    shift_end TEXT,
                    break_minutes INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO tbl_designations VALUES
                    (1, 'Staff Backend Architect'),
                    (2, 'Senior QA Automation Engineer')
                """
            )
        )
        conn.execute(text("INSERT INTO tbl_org_units VALUES (10, 'Core Platform')"))
        conn.execute(text("INSERT INTO tbl_squads VALUES (20, 'Payments Squad')"))
        conn.execute(text("INSERT INTO tbl_competencies VALUES (1, 'Python'), (2, 'PostgreSQL'), (3, 'Playwright')"))
        conn.execute(text("INSERT INTO tbl_offices VALUES (1, 'Asia/Riyadh')"))
        conn.execute(
            text(
                """
                INSERT INTO tbl_staff VALUES
                    (1, 'ST-01', 'Nour', 'El-Din', 'nour@custom.io', 1, 10, 20, 1,
                     '[{"skill": "Python", "proficiency": "expert"}, {"skill_name": "PostgreSQL", "rating": 5}]', 1),
                    (2, 'ST-02', 'Heba', 'Sami', 'heba@custom.io', 2, 10, 20, 1,
                     '{"Playwright": "advanced", "Python": "intermediate"}', 1)
                """
            )
        )
        due_iso = (AS_OF + timedelta(days=4)).isoformat()
        conn.execute(
            text(
                """
                INSERT INTO tbl_tickets VALUES
                    (1, 'TCK-1', 'Design idempotent ledger API', 'Python PostgreSQL transactional ledger',
                     'nour@custom.io', 'deployed', '2', 10.0, :due),
                    (2, 'TCK-2', 'Automate E2E checkout flow', 'Playwright browser regression tests',
                     'heba@custom.io', 'in development', '1', 35.0, :due)
                """
            ),
            {"due": due_iso},
        )
        conn.execute(
            text(
                """
                INSERT INTO tbl_pto VALUES
                    (1, 2, '2026-11-22', '2026-11-23', 'Annual Leave', 'validate1', 2.0),
                    (2, 1, '2026-11-24', '2026-11-25', 'Sick Day', 'refuse', 2.0)
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO tbl_punches VALUES
                    (1, 1, '2026-11-18', '2026-11-18 09:00:00', '2026-11-18 17:00:00'),
                    (2, 1, '2026-11-19', '2026-11-19 09:00:00', '2026-11-19 17:00:00')
                """
            )
        )
        for day_name in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
            conn.execute(
                text(
                    "INSERT INTO tbl_shifts (staff_id, day_of_week, shift_start, shift_end, break_minutes) "
                    "VALUES (1, :d, '09:00', '17:30', 30), (2, :d, '09:00', '17:30', 30)"
                ),
                {"d": day_name},
            )

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    assert mapping.employees.actual_table == "tbl_staff"
    assert mapping.employees.col("first_name") == "first_name"
    assert mapping.employees.col("last_name") == "last_name"
    assert mapping.employees.col("job_id") == "designation_id"
    assert mapping.employees.col("skills_text") == "skills"
    assert mapping.tasks.actual_table == "tbl_tickets"
    assert mapping.tasks.col("assignee_id") == "assignee_email"
    assert mapping.skills.actual_table == "tbl_competencies"
    assert mapping.departments.actual_table == "tbl_org_units"
    assert mapping.teams.actual_table == "tbl_squads"
    assert mapping.leaves.actual_table == "tbl_pto"
    assert mapping.leaves.col("days") == "duration_days"
    assert mapping.attendance.actual_table == "tbl_punches"
    assert mapping.work_schedule.actual_table == "tbl_shifts"

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        emps = {e.full_name: e for e in uow.employees.list_employees(SYNTHETIC_COMPANY_ID).items}
        # Split first_name + last_name combined cleanly, designation FK & office timezone resolved generically!
        assert "Nour El-Din" in emps
        assert "Heba Sami" in emps
        nour = emps["Nour El-Din"]
        heba = emps["Heba Sami"]
        assert nour.job_title == "Staff Backend Architect"
        assert heba.job_title == "Senior QA Automation Engineer"
        assert nour.department_name == "Core Platform"
        assert nour.team_name == "Payments Squad"
        assert nour.timezone == "Asia/Riyadh"

        profiles = uow.employees.get_profiles(SYNTHETIC_COMPANY_ID, [nour.id, heba.id])
        nour_skills = {s.skill_name: s.proficiency_level for s in profiles[nour.id].skills}
        assert nour_skills["Python"] == 92  # qualitative "expert"
        assert nour_skills["PostgreSQL"] == 100  # 5/5 scaled
        assert [ct.task_code for ct in profiles[nour.id].completed_tasks] == ["TCK-1"]

        heba_skills = {s.skill_name: s.proficiency_level for s in profiles[heba.id].skills}
        assert heba_skills["Playwright"] == 84  # qualitative "advanced"
        assert heba_skills["Python"] == 72  # qualitative "intermediate"

        wf = uow.workforce.get_workforce_data(
            SYNTHETIC_COMPANY_ID,
            [nour.id, heba.id],
            window_start=AS_OF,
            window_end=AS_OF + timedelta(days=7),
            attendance_since=AS_OF - timedelta(days=30),
        )
        # String weekdays parsed -> 5 days (0..4), 09:00-17:30, 30m break
        assert [d.weekday for d in wf[nour.id].schedule] == [0, 1, 2, 3, 4]
        assert wf[nour.id].schedule[0].break_minutes == 30
        # Heba's "validate1" Annual Leave is included; Nour's "refuse" Sick Day is excluded!
        assert len(wf[heba.id].leaves) == 1
        assert wf[heba.id].leaves[0].leave_type == LeaveType.ANNUAL
        assert wf[heba.id].leaves[0].status == LeaveStatus.APPROVED
        assert wf[nour.id].leaves == ()
        # Heba's active ticket via assignee_email resolved!
        assert [a.task_code for a in wf[heba.id].assignments] == ["TCK-2"]
        assert wf[heba.id].assignments[0].task_priority == TaskPriority.URGENT
        # Punches attendance counted!
        stats = uow.workforce.get_attendance_summary_stats([nour.id, heba.id], as_of=AS_OF)
        assert stats["days_present"][nour.id] == 2
        assert stats["hours_worked"][nour.id] == 16.0
        assert stats["leave_days"][heba.id] == 2
        assert stats["leave_days"][nour.id] == 0

    # End-to-end recommendation selects Nour El-Din for Python/PostgreSQL API task
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=url,  # type: ignore[arg-type]
        schema_mapping_path=str(tmp_path / "custom_map.json"),
        checkpointer="none",
        llm_provider="none",
        agent_tool_mode="disabled",
    )
    resolved = resolve(engine, settings, db_url_masked=url)
    svc = RecommendationService(
        AppContainer(settings, resolved.factory, None, adapter_kind="adaptive", schema_mapping=resolved.mapping),
        persist=False,
    )
    rec = svc.create(
        _ctx(_company()),
        RecommendationRequest(
            task=TaskSpecification(
                title="Build Python PostgreSQL reconciliation worker",
                description="Write transactional PostgreSQL reconciliation job in Python",
                auto_complete=True,
            ),
            execution_window=ExecutionWindowRequest(preset="NEXT_WORKING_DAYS", working_days=5),
            as_of=AS_OF,
        ),
    )
    assert rec.status == RecommendationStatus.SUCCESS
    assert rec.primary_candidate is not None
    assert rec.primary_candidate.name == "Nour El-Din"
    engine.dispose()


# ===========================================================================
# 3. FK-less M2M, PG Array Literal, FK-Backed Lookups, Wild-FK Guard,
#    Job-Table Guard, Generic Calendar Schedules, and quote_table()
# ===========================================================================


def test_fk_less_m2m_pg_array_fk_lookups_and_guards(tmp_path) -> None:  # type: ignore[no-untyped-def]
    url = f"sqlite:///{tmp_path / 'fk_lookups.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        # Lookup tables with non-Odoo names
        conn.execute(text("CREATE TABLE jobs (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE workflow_stages (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE ticket_priorities (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE pto_categories (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE proficiency_tiers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, score INTEGER)"))
        conn.execute(text("CREATE TABLE audit_actors (id INTEGER PRIMARY KEY, actor_name TEXT)"))
        conn.execute(text("CREATE TABLE shift_templates (id INTEGER PRIMARY KEY, title TEXT, timezone TEXT)"))
        conn.execute(
            text(
                """
                CREATE TABLE shift_template_slots (
                    id INTEGER PRIMARY KEY,
                    calendar_id INTEGER REFERENCES shift_templates(id),
                    weekday TEXT,
                    hour_from REAL,
                    hour_to REAL,
                    period TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE developers (
                    id INTEGER PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    job_id INTEGER REFERENCES jobs(id),
                    shift_plan_id INTEGER REFERENCES shift_templates(id),
                    tech_tags TEXT
                )
                """
            )
        )
        conn.execute(text("CREATE TABLE technologies (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"))
        conn.execute(
            text(
                """
                CREATE TABLE developer_skills (
                    employee_id INTEGER REFERENCES developers(id),
                    skill_id INTEGER REFERENCES technologies(id),
                    skill_level_id INTEGER REFERENCES proficiency_tiers(id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE stories (
                    id INTEGER PRIMARY KEY,
                    story_key TEXT,
                    title TEXT NOT NULL,
                    stage_id INTEGER REFERENCES workflow_stages(id),
                    priority_id INTEGER REFERENCES ticket_priorities(id),
                    created_by_id INTEGER REFERENCES audit_actors(id),
                    estimated_hours REAL
                )
                """
            )
        )
        # Deliberately FK-less M2M junction table!
        conn.execute(
            text(
                """
                CREATE TABLE dev_work_map (
                    story_id INTEGER,
                    dev_id INTEGER
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE absences (
                    id INTEGER PRIMARY KEY,
                    dev_id INTEGER REFERENCES developers(id),
                    start_date TEXT,
                    end_date TEXT,
                    leave_type_id INTEGER REFERENCES pto_categories(id),
                    status TEXT
                )
                """
            )
        )
        conn.execute(text("INSERT INTO jobs VALUES (1, 'Principal Platform Engineer')"))
        conn.execute(text("INSERT INTO workflow_stages VALUES (1, 'Code Review'), (2, 'Shipped')"))
        conn.execute(text("INSERT INTO ticket_priorities VALUES (1, 'P0'), (2, 'P3')"))
        conn.execute(text("INSERT INTO pto_categories VALUES (1, 'Paid Time Off'), (2, 'Medical Leave')"))
        conn.execute(text("INSERT INTO proficiency_tiers VALUES (1, 'Expert', 90), (2, 'Intermediate', 70)"))
        conn.execute(text("INSERT INTO audit_actors VALUES (99, 'system-bot')"))
        conn.execute(text("INSERT INTO shift_templates VALUES (5, 'EU Standard', 'Europe/Berlin')"))
        for wd in ("Mon", "Tue", "Wed", "Thu", "Fri"):
            conn.execute(
                text(
                    "INSERT INTO shift_template_slots (calendar_id, weekday, hour_from, hour_to, period) VALUES "
                    "(5, :wd, 9.0, 12.5, 'morning'), (5, :wd, 12.5, 13.5, 'break'), (5, :wd, 13.5, 18.0, 'afternoon')"
                ),
                {"wd": wd},
            )
        conn.execute(
            text(
                """
                INSERT INTO developers VALUES
                    (1, 'Dina Khaled', 1, 5, '{Python,"Node.js","C++"}'),
                    (2, 'Ziad Nader', 1, 5, '{React,"TypeScript"}')
                """
            )
        )
        conn.execute(text("INSERT INTO technologies VALUES (1, 'Rust'), (2, 'Kafka')"))
        conn.execute(text("INSERT INTO developer_skills VALUES (2, 1, 1), (2, 2, 2)"))
        conn.execute(
            text(
                """
                INSERT INTO stories VALUES
                    (10, 'ST-10', 'Optimize Node.js gateway', 1, 1, 99, 12.0),
                    (11, 'ST-11', 'Ship Rust Kafka consumer', 2, 2, 99, 8.0)
                """
            )
        )
        conn.execute(text("INSERT INTO dev_work_map VALUES (10, 1), (11, 2)"))
        conn.execute(
            text("INSERT INTO absences VALUES (1, 1, '2026-11-23', '2026-11-24', 2, 'approved')")
        )

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    assert mapping.employees.actual_table == "developers"
    # jobs(id, name) referenced by developers.job_id is NOT claimed as tasks!
    assert mapping.tasks.actual_table == "stories"
    # Wild-FK guard: created_by_id -> audit_actors MUST NOT be mapped as tasks.project_id!
    assert mapping.tasks.col("project_id") is None
    # FK-less M2M junction dev_work_map(story_id, dev_id) IS discovered cleanly!
    assert mapping.task_assignments.actual_table == "dev_work_map"
    assert mapping.task_assignments.col("task_id") == "story_id"
    assert mapping.task_assignments.col("employee_id") == "dev_id"
    assert mapping.skills.actual_table == "technologies"
    assert mapping.employee_skills.actual_table == "developer_skills"
    assert mapping.employee_skills.col("declared_level") == "skill_level_id"
    assert mapping.leaves.actual_table == "absences"
    assert mapping.leaves.col("leave_type") == "leave_type_id"

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        # FK-backed task status and priority resolve from lookup tables!
        tasks_by_code = {t.task_code: t for t in uow.tasks.list_tasks(SYNTHETIC_COMPANY_ID).items}
        assert tasks_by_code["ST-10"].status == TaskStatus.IN_REVIEW
        assert tasks_by_code["ST-10"].priority == TaskPriority.URGENT
        assert tasks_by_code["ST-11"].status == TaskStatus.DONE
        assert tasks_by_code["ST-11"].priority == TaskPriority.LOW

        emps = {e.full_name: e for e in uow.employees.list_employees(SYNTHETIC_COMPANY_ID).items}
        dina = emps["Dina Khaled"]
        ziad = emps["Ziad Nader"]
        assert dina.job_title == "Principal Platform Engineer"
        assert dina.timezone == "Europe/Berlin"

        profiles = uow.employees.get_profiles(SYNTHETIC_COMPANY_ID, [dina.id, ziad.id])
        # PG array literal "{Python,\"Node.js\",\"C++\"}" parsed cleanly!
        dina_skill_names = {s.skill_name for s in profiles[dina.id].skills}
        assert {"Python", "Node.js", "C++"} <= dina_skill_names
        # FK-backed skill_level_id -> proficiency_tiers.score resolved!
        ziad_skills = {s.skill_name: s.proficiency_level for s in profiles[ziad.id].skills}
        assert ziad_skills["Rust"] == 90
        assert ziad_skills["Kafka"] == 70
        assert [ct.task_code for ct in profiles[ziad.id].completed_tasks] == ["ST-11"]

        wf = uow.workforce.get_workforce_data(
            SYNTHETIC_COMPANY_ID,
            [dina.id, ziad.id],
            window_start=AS_OF,
            window_end=AS_OF + timedelta(days=7),
            attendance_since=AS_OF - timedelta(days=30),
        )
        # FK-less M2M assignment resolved!
        assert [a.task_code for a in wf[dina.id].assignments] == ["ST-10"]
        assert wf[dina.id].assignments[0].task_status == TaskStatus.IN_REVIEW
        # FK-backed leave_type resolved to LeaveType.SICK!
        assert len(wf[dina.id].leaves) == 1
        assert wf[dina.id].leaves[0].leave_type == LeaveType.SICK
        # Generic calendar schedule (shift_templates + shift_template_slots) merged morning+afternoon!
        assert len(wf[dina.id].schedule) == 5
        assert wf[dina.id].schedule[0].start_time.strftime("%H:%M") == "09:00"
        assert wf[dina.id].schedule[0].end_time.strftime("%H:%M") == "18:00"
        assert wf[dina.id].schedule[0].break_minutes == 60
    engine.dispose()


def test_quote_table_coercions_and_parsers_unit() -> None:
    """Verify multi-schema quote_table, dialect quoting, epochs, weekdays, PG arrays, and coercions."""
    assert quote("employees") == '"employees"'
    assert quote("employees", dialect="mysql") == "`employees`"
    assert quote_table("employees") == '"employees"'
    assert quote_table("hr.employees") == '"hr"."employees"'
    assert quote_table("hr.employees", dialect="postgresql") == '"hr"."employees"'
    assert quote_table("hr.employees", dialect="mysql") == "`hr`.`employees`"
    assert quote_table("hr.employees", dialect="mariadb") == "`hr`.`employees`"

    for bad in ("", "a.b.c", "hr.emp; DROP TABLE x", "123bad", ".tbl", "sch.", "hr.emp name"):
        with pytest.raises(MappingError):
            quote_table(bad)

    # Unix epoch seconds & milliseconds while keeping 8-digit %Y%m%d safe!
    assert as_datetime(1763632800) == datetime(2025, 11, 20, 10, 0, tzinfo=UTC)
    assert as_datetime("1763632800000") == datetime(2025, 11, 20, 10, 0, tzinfo=UTC)
    assert as_date(1763632800) == datetime(2025, 11, 20, tzinfo=UTC).date()
    assert as_date("20261120") == datetime(2026, 11, 20, tzinfo=UTC).date()
    assert as_date(20261120) == datetime(2026, 11, 20, tzinfo=UTC).date()

    # Priorities, statuses, complexities, leaves, weekdays
    assert task_priority("P0") == TaskPriority.URGENT
    assert task_priority("P1") == TaskPriority.HIGH
    assert task_priority("P2") == TaskPriority.MEDIUM
    assert task_priority("P3") == TaskPriority.LOW
    assert task_priority("SEV-0") == TaskPriority.URGENT
    assert task_priority("1") == TaskPriority.URGENT
    assert task_priority("3") == TaskPriority.MEDIUM
    assert task_priority("5") == TaskPriority.LOW

    assert task_status("code review") == TaskStatus.IN_REVIEW
    assert task_status("wip") == TaskStatus.IN_PROGRESS
    assert task_status("shipped") == TaskStatus.DONE
    assert task_status("won't fix") == TaskStatus.CANCELLED
    assert task_status("Ready for UAT verification") == TaskStatus.IN_REVIEW

    assert task_complexity("xs") == TaskComplexity.LOW
    assert task_complexity("M") == TaskComplexity.MEDIUM
    assert task_complexity("L") == TaskComplexity.HIGH
    assert task_complexity("XXL") == TaskComplexity.CRITICAL

    assert leave_status("refuse") == LeaveStatus.REJECTED
    assert leave_status("validate1") == LeaveStatus.APPROVED
    assert leave_type("Annual Leave") == LeaveType.ANNUAL
    assert leave_type("Paid Time Off") == LeaveType.ANNUAL
    assert leave_type("Medical Leave") == LeaveType.SICK
    assert leave_type("Unpaid Leave") == LeaveType.OTHER

    assert _parse_weekday("Monday") == 0
    assert _parse_weekday("Mon") == 0
    assert _parse_weekday("SUN") == 6
    assert _parse_weekday("الأحد") == 6
    assert _parse_weekday(7) == 6

    # Raw PG list, PG array literal, qualitative dict, alternate JSON keys
    assert dict(_parse_skill_entries(["Python", "Node.js"])) == {"Python": 70, "Node.js": 70}
    assert dict(_parse_skill_entries('{Python,"Node.js","C++"}')) == {"Python": 70, "Node.js": 70, "C++": 70}
    assert dict(_parse_skill_entries({"Python": "expert", "SQL": "intermediate"})) == {"Python": 92, "SQL": 72}
    assert dict(_parse_skill_entries([{"tech": "Go", "mastery": 4}, {"title": "Docker", "score": 5}])) == {
        "Go": 80,
        "Docker": 100,
    }


def test_base_table_preferred_over_view_and_ambiguous_names_guarded(tmp_path) -> None:  # type: ignore[no-untyped-def]
    url = f"sqlite:///{tmp_path / 'views_and_names.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE employees (
                    id INTEGER PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT
                )
                """
            )
        )
        conn.execute(text("CREATE VIEW v_employees AS SELECT id, full_name, email FROM employees"))
        conn.execute(
            text(
                """
                CREATE TABLE tasks (
                    id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    assignee_name TEXT,
                    status TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO employees VALUES
                    (1, 'Ahmed Ali', 'a1@corp.io'),
                    (2, 'Ahmed Ali', 'a2@corp.io'),
                    (3, 'Maha Nabil', 'maha@corp.io')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO tasks VALUES
                    (10, 'Ambiguous task', 'Ahmed Ali', 'IN_PROGRESS'),
                    (11, 'Unique assignee task', 'Maha Nabil', 'IN_PROGRESS')
                """
            )
        )

    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    # Base table strictly preferred over view
    assert mapping.employees.actual_table == "employees"

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow:
        emps = list(uow.employees.list_employees(SYNTHETIC_COMPANY_ID).items)
        wf = uow.workforce.get_workforce_data(
            SYNTHETIC_COMPANY_ID,
            [e.id for e in emps],
            window_start=AS_OF,
            window_end=AS_OF + timedelta(days=5),
            attendance_since=AS_OF - timedelta(days=30),
        )
        by_email = {e.email: e.id for e in emps}
        # Unique name resolves cleanly
        assert len(wf[by_email["maha@corp.io"]].assignments) == 1
        # Duplicate name 'Ahmed Ali' is NOT mis-attributed to either employee!
        assert wf[by_email["a1@corp.io"]].assignments == ()
        assert wf[by_email["a2@corp.io"]].assignments == ()
    engine.dispose()


# ===========================================================================
# 4. Enhanced _refine_with_llm() + Hallucination / 0-Valid-Column Rejection
#    + describe_data_source() Coverage Metadata & Backward Compatibility
# ===========================================================================


def test_enhanced_llm_refinement_maps_cryptic_secondary_and_rejects_empty_proposals(tmp_path) -> None:  # type: ignore[no-untyped-def]
    url = f"sqlite:///{tmp_path / 'llm_secondary.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE employees (
                    id INTEGER PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT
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
                    assignee_id INTEGER REFERENCES employees(id),
                    status TEXT
                )
                """
            )
        )
        # Cryptic unmapped tables that heuristics cannot name-match or FK-match
        conn.execute(
            text(
                """
                CREATE TABLE x_effort_ledger (
                    id INTEGER PRIMARY KEY,
                    t_ref INTEGER,
                    p_ref INTEGER,
                    hrs REAL,
                    dt TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE x_misc_blob (
                    id INTEGER PRIMARY KEY,
                    payload TEXT
                )
                """
            )
        )
        conn.execute(text("INSERT INTO employees VALUES (1, 'Rana Adel', 'rana@corp.io')"))
        conn.execute(text("INSERT INTO tasks VALUES (1, 'Build sync job', 1, 'IN_PROGRESS')"))
        conn.execute(text("INSERT INTO x_effort_ledger VALUES (1, 1, 1, 4.5, '2026-11-18')"))

    captured_prompts: list[dict] = []  # type: ignore[type-arg]

    def responder(messages: list, schema_name: str | None) -> str:  # type: ignore[type-arg]
        assert schema_name == "schema_refinement"
        captured_prompts.append(json.loads(messages[-1].content))
        return json.dumps(
            {
                "mappings": [
                    {
                        "concept": "timesheets",
                        "table": "x_effort_ledger",
                        "columns": {
                            "task_id": "t_ref",
                            "employee_id": "p_ref",
                            "hours": "hrs",
                            "work_date": "dt",
                            "nonexistent": "fake_col",
                        },
                    },
                    # Real table, but 100% hallucinated columns -> MUST be rejected (0 valid cols)!
                    {
                        "concept": "leaves",
                        "table": "x_misc_blob",
                        "columns": {
                            "employee_id": "fake_emp",
                            "start_date": "fake_start",
                        },
                    },
                    # Hallucinated table -> MUST be rejected!
                    {
                        "concept": "attendance",
                        "table": "ghost_table",
                        "columns": {"employee_id": "emp_id"},
                    },
                ]
            }
        )

    mock_llm = MockLLMProvider([responder])
    mapping = SchemaDiscovery(engine, llm=mock_llm).discover(db_url_masked=url)

    assert len(captured_prompts) == 1
    prompt_payload = captured_prompts[0]
    assert "already_mapped" in prompt_payload
    assert "employees" in prompt_payload["already_mapped"]
    assert "timesheets" in prompt_payload["unmapped_concepts"]
    # Unclaimed cryptic tables appear BEFORE already-claimed tables so they are never truncated
    schema_tables = [entry["table"] for entry in prompt_payload["schema"]]
    assert schema_tables.index("x_effort_ledger") < schema_tables.index("employees")
    effort_entry = next(e for e in prompt_payload["schema"] if e["table"] == "x_effort_ledger")
    assert effort_entry["pk"] == ["id"]
    tasks_entry = next(e for e in prompt_payload["schema"] if e["table"] == "tasks")
    assert any(fk.get("ref_cols") == ["id"] for fk in tasks_entry["fks"])

    # Valid cryptic table mapped!
    assert mapping.timesheets.actual_table == "x_effort_ledger"
    assert mapping.timesheets.col("task_id") == "t_ref"
    assert mapping.timesheets.col("employee_id") == "p_ref"
    assert mapping.timesheets.col("hours") == "hrs"
    assert mapping.timesheets.notes == "llm_refined"
    # 0-valid-column proposal & hallucinated table strictly rejected!
    assert mapping.leaves.actual_table is None
    assert mapping.attendance.actual_table is None
    assert "x_misc_blob" in mapping.unmapped_tables

    # Coverage metadata contract on SchemaMapping, AdaptiveUnitOfWork, Factory, and ResolvedDataSource
    cov = mapping.coverage_summary()
    assert cov["discovery_version"] == "3.0"
    assert cov["dialect"] == "sqlite"
    assert "timesheets" in cov["mapped_concepts"]
    assert "leaves" in cov["missing_concepts"]
    assert "x_misc_blob" in cov["unmapped_tables"]

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    fac_ds = factory.describe_data_source()
    assert fac_ds["adapter_kind"] == "adaptive"
    assert fac_ds["read_only"] is True
    assert fac_ds["dialect"] == "sqlite"
    assert any("Default schedule fallback" in n for n in fac_ds["fallback_notes"])

    with factory() as uow:
        uow_ds = uow.describe_data_source()
        assert uow_ds == fac_ds
        emps = list(uow.employees.list_employees(SYNTHETIC_COMPANY_ID).items)
        stats = uow.workforce.get_attendance_summary_stats([emps[0].id], as_of=AS_OF)
        assert stats["hours_worked"][emps[0].id] == 4.5

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=url,  # type: ignore[arg-type]
        schema_mapping_path=str(tmp_path / "llm_map.json"),
        checkpointer="none",
        llm_provider="none",
        agent_tool_mode="disabled",
    )
    resolved = resolve(engine, settings, db_url_masked=url)
    desc = resolved.describe()
    assert desc["kind"] == "adaptive"
    assert desc["dialect"] == "sqlite"
    assert "schemas_scanned" in desc
    assert "missing_concepts" in desc
    assert desc["unmapped_tables_count"] >= 1
    assert isinstance(desc["fallback_notes"], list)

    # Backward-compatible SchemaMapping.from_dict() loads legacy dicts missing v3 metadata keys
    legacy_dict = mapping.to_dict()
    for k in ("dialect", "schemas_scanned", "unmapped_tables", "aux_lookups"):
        legacy_dict.pop(k, None)
    reloaded = SchemaMapping.from_dict(legacy_dict)
    assert reloaded.employees.actual_table == "employees"
    assert reloaded.dialect == ""
    assert reloaded.unmapped_tables == []
    engine.dispose()


def test_well_mapped_db_skips_llm_refinement_completely(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """When all tables are claimed cleanly with high confidence, 0 LLM calls are made."""
    url = f"sqlite:///{tmp_path / 'clean_two_tables.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE employees (
                    id INTEGER PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT,
                    skills TEXT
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
                    assignee_id INTEGER REFERENCES employees(id),
                    status TEXT
                )
                """
            )
        )

    def fail_if_called(messages: list, schema_name: str | None) -> str:  # type: ignore[type-arg]
        pytest.fail(f"LLM should not be called on well-mapped DB (schema_name={schema_name})")

    mapping = SchemaDiscovery(engine, llm=MockLLMProvider([fail_if_called])).discover(db_url_masked=url)
    assert mapping.employees.actual_table == "employees"
    assert mapping.tasks.actual_table == "tasks"
    assert mapping.unmapped_tables == []
    engine.dispose()


def test_erp_false_positive_guards_factory_cache_and_title_name_lookup(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Regression test for verifier findings: analytic_account_id, helpdesk_rel, LLM gating, cache, title_name."""
    url = f"sqlite:///{tmp_path / 'erp_guards.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE res_company (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(text("CREATE TABLE hr_department (id INTEGER PRIMARY KEY, name TEXT, company_id INTEGER)"))
        conn.execute(text("CREATE TABLE crm_team (id INTEGER PRIMARY KEY, name TEXT, company_id INTEGER)"))
        conn.execute(text("CREATE TABLE tbl_designations (desig_id INTEGER PRIMARY KEY, title_name TEXT NOT NULL)"))
        conn.execute(
            text(
                """
                CREATE TABLE hr_employee (
                    id INTEGER PRIMARY KEY,
                    user_id INTEGER,
                    name TEXT NOT NULL,
                    work_email TEXT,
                    designation_id INTEGER REFERENCES tbl_designations(desig_id),
                    department_id INTEGER REFERENCES hr_department(id),
                    active INTEGER
                )
                """
            )
        )
        conn.execute(text("CREATE TABLE hr_skill (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(
            text(
                """
                CREATE TABLE hr_employee_skill (
                    employee_id INTEGER REFERENCES hr_employee(id),
                    skill_id INTEGER REFERENCES hr_skill(id),
                    level INTEGER
                )
                """
            )
        )
        conn.execute(text("CREATE TABLE project_project (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(text("CREATE TABLE account_analytic_account (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(
            text(
                """
                CREATE TABLE project_task (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    state TEXT,
                    analytic_account_id INTEGER REFERENCES account_analytic_account(id),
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
        conn.execute(text("CREATE TABLE helpdesk_ticket (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(text("CREATE TABLE helpdesk_tag (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(
            text(
                """
                CREATE TABLE helpdesk_tag_helpdesk_ticket_rel (
                    helpdesk_ticket_id INTEGER REFERENCES helpdesk_ticket(id),
                    helpdesk_tag_id INTEGER REFERENCES helpdesk_tag(id)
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
                    date_from TEXT,
                    date_to TEXT,
                    state TEXT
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
                    check_in TEXT,
                    check_out TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE account_analytic_line (
                    id INTEGER PRIMARY KEY,
                    task_id INTEGER REFERENCES project_task(id),
                    employee_id INTEGER REFERENCES hr_employee(id),
                    unit_amount REAL,
                    date TEXT
                )
                """
            )
        )
        conn.execute(text("INSERT INTO tbl_designations VALUES (7, 'Senior Rust & Distributed Systems Engineer')"))
        conn.execute(text("INSERT INTO hr_department VALUES (1, 'Platform', 1)"))
        conn.execute(text("INSERT INTO hr_employee VALUES (1, 10, 'Alice Vance', 'alice@corp.io', 7, 1, 1)"))

    def fail_if_llm_called(messages: list, schema_name: str | None) -> str:  # type: ignore[type-arg]
        pytest.fail(f"Well-mapped ERP schema should not call LLM refinement ({schema_name})")

    mapping = SchemaDiscovery(engine, llm=MockLLMProvider([fail_if_llm_called])).discover(db_url_masked=url)
    assert mapping.tasks.actual_table == "project_task"
    # analytic_account_id -> account_analytic_account MUST NOT be mapped as tasks.assignee_id!
    assert mapping.tasks.col("assignee_id") is None
    # helpdesk_tag_helpdesk_ticket_rel MUST NOT be mapped as task_required_skills!
    assert mapping.task_required_skills.actual_table is None

    factory = AdaptiveUnitOfWorkFactory(engine, mapping)
    with factory() as uow1:
        alice = uow1.employees.list_employees(SYNTHETIC_COMPANY_ID).items[0]
        assert alice.job_title == "Senior Rust & Distributed Systems Engineer"
        assert factory.schema_meta_cache.table_cols

    # Second UoW reuses factory-scoped schema metadata cache cleanly
    with factory() as uow2:
        assert uow2.employees._schema_meta_cache is factory.schema_meta_cache  # type: ignore[attr-defined]
        alice2 = uow2.employees.list_employees(SYNTHETIC_COMPANY_ID).items[0]
        assert alice2.job_title == "Senior Rust & Distributed Systems Engineer"
    engine.dispose()
