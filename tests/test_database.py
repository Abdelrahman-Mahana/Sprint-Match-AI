"""Integration tests for Alembic migrations, reproducible demo seeding, and SQLAlchemy repositories."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, timedelta

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import Engine, create_engine, func, inspect, select, text
from sqlalchemy.engine import make_url

from app.core import ConflictError, DataSourceUnavailableError, NotFoundError
from app.database import (
    Base,
    CompanyModel,
    EmployeeModel,
    SqlAlchemyUnitOfWorkFactory,
    create_session_factory,
)
from app.domain import (
    AssignmentStatus,
    AvailabilityStatus,
    PresenceStatus,
    RemainingEffortBasis,
    ScoringConfig,
    SkillVerificationStatus,
    TaskInput,
    TaskStatus,
    WindowPreset,
    WorkloadPolicy,
)
from app.engine import AppContainer, RecommendationPipeline, RequestContext, task_input_from_record
from app.schemas import ExecutionWindowRequest
from scripts.cli import ROOT, upgrade
from scripts.demo_data import SeedRefusedError, generate_demo_dataset, seed_demo_data, validate_dataset
from tests.conftest import AS_OF, REFERENCE_DATE, SEED, reset_schema

# ===========================================================================
# Migrations & Seeding Integration Tests
# ===========================================================================

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def scratch_engine(database_url: str) -> Iterator[Engine]:
    """A separate, disposable database for destructive migration tests."""
    url = make_url(database_url)
    name = f"{url.database}_migrations"
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        if not conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}).scalar():
            conn.execute(text(f'CREATE DATABASE "{name}"'))
    admin.dispose()
    engine = create_engine(url.set(database=name))
    yield engine
    engine.dispose()


def test_migrations_build_schema_from_empty_and_match_models(scratch_engine: Engine) -> None:
    reset_schema(scratch_engine)
    url = scratch_engine.url.render_as_string(hide_password=False)
    upgrade(url)
    tables = set(inspect(scratch_engine).get_table_names())
    assert {t.name for t in Base.metadata.sorted_tables} <= tables
    with scratch_engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn, opts={"compare_type": True}), Base.metadata)
    assert diff == [], f"models and migrations drifted: {diff}"


def test_downgrade_to_base_and_upgrade_again(scratch_engine: Engine) -> None:
    url = scratch_engine.url.render_as_string(hide_password=False)
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.attributes["database_url"] = url
    cfg.attributes["configure_logger"] = False
    command.downgrade(cfg, "base")
    assert set(inspect(scratch_engine).get_table_names()) <= {"alembic_version"}
    command.upgrade(cfg, "head")
    assert "employees" in inspect(scratch_engine).get_table_names()


def test_seed_refuses_non_empty_database_and_production(scratch_engine: Engine) -> None:
    seed_demo_data(scratch_engine, environment="test", reference_date=REFERENCE_DATE, seed=SEED, reset=True)
    with pytest.raises(ConflictError):
        seed_demo_data(scratch_engine, environment="test", reference_date=REFERENCE_DATE, seed=SEED)
    with pytest.raises(SeedRefusedError):
        seed_demo_data(scratch_engine, environment="production", reference_date=REFERENCE_DATE, seed=SEED)


def test_reseeding_is_reproducible(scratch_engine: Engine) -> None:
    def snapshot() -> list[tuple]:
        with scratch_engine.connect() as conn:
            return [
                tuple(r)
                for r in conn.execute(
                    select(EmployeeModel.id, EmployeeModel.employee_code).order_by(
                        EmployeeModel.employee_code
                    )
                )
            ]

    seed_demo_data(scratch_engine, environment="test", reference_date=REFERENCE_DATE, seed=SEED, reset=True)
    first = snapshot()
    seed_demo_data(scratch_engine, environment="test", reference_date=REFERENCE_DATE, seed=SEED, reset=True)
    assert snapshot() == first


def test_generator_is_deterministic_and_relative_to_reference_date() -> None:
    a = generate_demo_dataset(REFERENCE_DATE, SEED)
    b = generate_demo_dataset(REFERENCE_DATE, SEED)
    assert a.rows == b.rows
    later = generate_demo_dataset(date(2027, 3, 10), SEED)
    shift = later.reference_date - a.reference_date
    first_a = min(r["start_date"] for r in a.rows["sprints"])
    first_later = min(r["start_date"] for r in later.rows["sprints"])
    assert first_later - first_a == shift


def test_demo_dataset_meets_targets(pg_engine: Engine) -> None:
    with pg_engine.connect() as conn:
        nds = conn.execute(select(CompanyModel.id).where(CompanyModel.code == "NDS")).scalar_one()

        def count(sql: str) -> int:
            return int(conn.execute(text(sql), {"c": nds}).scalar_one())

        assert count("SELECT count(*) FROM employees WHERE company_id = :c") == 34
        assert count("SELECT count(*) FROM departments WHERE company_id = :c") >= 5
        assert count("SELECT count(*) FROM skills WHERE company_id = :c") >= 18
        assert count("SELECT count(*) FROM projects WHERE company_id = :c") == 7
        assert (
            10
            <= count(
                "SELECT count(*) FROM sprints s JOIN projects p ON p.id = s.project_id "
                "WHERE p.company_id = :c"
            )
            <= 14
        )
        assert count("SELECT count(*) FROM tasks WHERE company_id = :c") >= 70
        assert (
            count(
                "SELECT count(*) FROM task_assignments a JOIN tasks t ON t.id = a.task_id "
                "WHERE t.company_id = :c"
            )
            >= 100
        )
        for table in (
            "attendance_records",
            "leave_records",
            "work_schedule_days",
            "timesheet_entries",
            "task_outcomes",
            "employee_skill_evidence",
        ):
            assert count(f"SELECT count(*) FROM {table}") > 0
        assert count("SELECT count(*) FROM leave_records WHERE status = 'REQUESTED'") >= 1
        assert count("SELECT count(*) FROM leave_records WHERE status = 'APPROVED'") >= 3
        assert conn.execute(select(func.count()).select_from(CompanyModel)).scalar_one() == 2


def test_dataset_passes_all_consistency_checks(pg_engine: Engine) -> None:
    failed = [r for r in validate_dataset(pg_engine) if not r.passed]
    assert failed == []

# ===========================================================================
# Repository & Tenant Isolation Integration Tests
# ===========================================================================

def _emp(container: AppContainer, ctx: RequestContext, code: str):  # type: ignore[no-untyped-def]
    with container.uow_factory() as uow:
        page = uow.employees.list_employees(ctx.company.id, limit=200)
    return next(e for e in page.items if e.employee_code == code)


def _window(container: AppContainer, ctx: RequestContext, days: int = 3):  # type: ignore[no-untyped-def]
    with container.uow_factory() as uow:
        w, _ = container.services(uow).workforce.resolve_window(
            ctx.company,
            AS_OF,
            ExecutionWindowRequest(preset=WindowPreset.NEXT_WORKING_DAYS, working_days=days),
        )
    return w


def test_employee_360_profile(container: AppContainer, ctx: RequestContext) -> None:
    ahmed = _emp(container, ctx, "EMP-001")
    with container.uow_factory() as uow:
        view = container.services(uow).employees.get_360(
            ctx.company, ahmed.id, as_of=AS_OF, window=_window(container, ctx)
        )
    p = view.profile
    assert p.employee.department_name == "Backend Engineering" and p.employee.team_name == "Payments Core"
    assert {s.skill_name for s in p.skills} >= {"Python", "FastAPI", "PostgreSQL"}
    statuses = {s.skill_name: s.verification_status for s in p.skills}
    assert statuses["Python"] == SkillVerificationStatus.VERIFIED
    assert statuses["Docker"] == SkillVerificationStatus.SELF_DECLARED  # verified vs self-declared kept apart
    assert any(e.evidence_type.value == "TASK_OUTCOME" for e in p.evidence)
    assert p.experiences and p.credentials and p.memberships
    assert len(p.completed_tasks) == 6
    assert all(ct.title and ct.task_code.startswith("H-") for ct in p.completed_tasks)
    assert view.performance.outcome_count == 6 and view.performance.excused_delays == 1
    assert view.weekly_scheduled_hours == 35.0
    assert view.availability.status == AvailabilityStatus.AVAILABLE
    assert len(view.current_assignments) == 1


def test_profiles_have_no_sensitive_personal_fields(container: AppContainer, ctx: RequestContext) -> None:
    fields = set(_emp(container, ctx, "EMP-001").model_dump())
    for forbidden in ("gender", "religion", "ethnicity", "age", "birth_date", "marital_status", "salary"):
        assert forbidden not in fields


def test_workforce_data_includes_logged_hours_and_assignee_counts(
    container: AppContainer, ctx: RequestContext
) -> None:
    window = _window(container, ctx)
    ids = [_emp(container, ctx, c).id for c in ("EMP-014", "EMP-016", "EMP-005")]
    with container.uow_factory() as uow:
        results = container.services(uow).workforce.availability(ctx.company, ids, window, AS_OF)
    pair, estimated, busy = (results[i] for i in ids)
    assert pair.items[0].basis == RemainingEffortBasis.UNKNOWN  # two assignees, no per-employee split
    assert pair.status == AvailabilityStatus.UNKNOWN
    assert estimated.items[0].basis == RemainingEffortBasis.ALLOCATION_MINUS_LOGGED
    assert estimated.items[0].remaining_hours == 10  # 16 allocated - 6 logged
    assert busy.presence == PresenceStatus.PRESENT and busy.status == AvailabilityStatus.BUSY


def test_tenant_isolation(container: AppContainer, ctx: RequestContext) -> None:
    with container.uow_factory() as uow:
        ids = uow.employees.list_employee_ids(ctx.company.id)
        codes = {p.employee.employee_code for p in uow.employees.get_profiles(ctx.company.id, ids).values()}
        other = uow.companies.get_by_code("DLT")
        assert other is not None
        foreign = uow.employees.list_employee_ids(other.id)
        # Asking for another tenant's employees through this tenant returns nothing.
        assert uow.employees.get_profiles(ctx.company.id, foreign) == {}
        assert uow.tasks.get_task_by_code(ctx.company.id, "DLT-T-1") is None
    assert all(c.startswith("EMP-") for c in codes) and len(codes) == 34


def test_unit_of_work_rolls_back_without_commit(container: AppContainer, ctx: RequestContext) -> None:
    with container.uow_factory() as uow:
        container.services(uow).tasks.create(
            ctx.company, "TMP-ROLLBACK", TaskInput(title="Temporary", estimated_hours=4)
        )
        assert uow.tasks.get_task_by_code(ctx.company.id, "TMP-ROLLBACK") is not None
    with container.uow_factory() as uow:
        assert uow.tasks.get_task_by_code(ctx.company.id, "TMP-ROLLBACK") is None
        with pytest.raises(NotFoundError):
            container.services(uow).tasks.get(ctx.company, task_code="TMP-ROLLBACK")


def test_database_unavailable_is_translated(test_settings, ctx: RequestContext) -> None:  # type: ignore[no-untyped-def]
    dead: Engine = create_engine(
        "postgresql+psycopg://nobody:nopw@127.0.0.1:1/none", connect_args={"connect_timeout": 1}
    )
    factory = SqlAlchemyUnitOfWorkFactory(create_session_factory(dead))
    with factory() as uow, pytest.raises(DataSourceUnavailableError):
        uow.employees.list_employee_ids(ctx.company.id)


def test_window_resolution_uses_company_calendar(container: AppContainer, ctx: RequestContext) -> None:
    window = _window(container, ctx, days=1)
    assert window.start.date() == (AS_OF + timedelta(days=1)).date()  # Wed after Tue reference day


def test_task_progress_update_history_and_team_workload_hydration(
    container: AppContainer, ctx: RequestContext
) -> None:
    window = _window(container, ctx, days=3)
    with container.uow_factory() as uow:
        teams = uow.workforce.list_teams(ctx.company.id)
        mobile_team = next(t for t in teams if t.team_name == "Mobile Apps")
        assert len(mobile_team.member_ids) == 2
        odoo_team = next(t for t in teams if t.team_name == "Odoo ERP Implementation")
        assert len(odoo_team.member_ids) == 4

        scn_09 = uow.tasks.get_task_by_code(ctx.company.id, "TASK-SCN-09")
        assert scn_09 is not None and scn_09.title.startswith("Fix biometric checkout crash")

        # Create a disposable sprint task & assignment, update 50% -> 100%, then roll back so session fixtures stay pure.
        created = container.services(uow).tasks.create(
            ctx.company,
            "TMP-PROG-01",
            TaskInput(title="Temporary progress task", estimated_hours=10),
        )
        upd_50 = uow.tasks.update_progress(
            ctx.company.id,
            "TMP-PROG-01",
            recorded_by="pytest-manager",
            progress_percent=50,
            note="Halfway there",
            as_of=AS_OF,
        )
        assert upd_50.new_status == TaskStatus.IN_PROGRESS
        assert upd_50.new_progress_percent == 50
        assert upd_50.remaining_estimated_hours == pytest.approx(5.0)

        upd_100 = uow.tasks.update_progress(
            ctx.company.id,
            created.id,
            recorded_by="pytest-manager",
            progress_percent=100,
            note="Completed",
            as_of=AS_OF + timedelta(hours=2),
        )
        assert upd_100.new_status == TaskStatus.DONE
        assert upd_100.new_progress_percent == 100
        assert upd_100.remaining_estimated_hours == 0.0

        rec, history = uow.tasks.get_progress_history(ctx.company.id, "TMP-PROG-01", limit=10)
        assert rec.status == TaskStatus.DONE and rec.progress_percent == 100
        assert [h.new_progress_percent for h in history] == [100, 50]

        wf_data = uow.workforce.get_workforce_data(
            ctx.company.id,
            list(mobile_team.member_ids),
            window_start=window.start,
            window_end=window.end,
            attendance_since=AS_OF - timedelta(days=14),
        )
        assert all(
            a.task_status is not None and a.progress_percent is not None
            for d in wf_data.values()
            for a in d.assignments
            if a.assignment_status == AssignmentStatus.ACTIVE
        )

        # Evaluate TASK-SCN-09 with workload tracking enabled on real seeded Mobile Apps team.
        enabled_cfg = ScoringConfig(workload=WorkloadPolicy(enabled=True))
        enabled_container = AppContainer(container.settings, container.uow_factory, None, config=enabled_cfg)
        services = enabled_container.services(uow)
        analysis = services.tasks.analyze(ctx.company, task_input_from_record(scn_09), persist=False)
        assert analysis.requirements is not None
        result = RecommendationPipeline(services, ctx.company).evaluate(analysis.requirements, window, AS_OF)
        assert result.primary is not None
        assert result.primary.employee_code == "EMP-010"
        assert result.primary.proposed_schedule is not None
        assert result.primary.proposed_schedule.feasible is True
        assert result.primary.similar_past_tasks
        uow.rollback()


def test_task_completion_auto_records_on_profile_and_allows_formal_review(
    container: AppContainer, ctx: RequestContext
) -> None:
    from app.database import TaskAssignmentModel
    from app.domain import (
        NewTaskOutcome,
        SkillRequirementInput,
        TaskCategory,
        TaskComplexity,
        TaskInput,
    )

    ahmed = _emp(container, ctx, "EMP-001")
    with container.uow_factory() as uow:
        before_prof = uow.employees.get_profiles(ctx.company.id, [ahmed.id])[ahmed.id]
        before_count = len(before_prof.completed_tasks)
        assert before_count == 6

        created = container.services(uow).tasks.create(
            ctx.company,
            "TMP-AUTO-DONE-1",
            TaskInput(
                title="Implement idempotent refund webhook retry",
                description="FastAPI refund webhook retry handler with PostgreSQL persistence",
                estimated_hours=8,
                complexity=TaskComplexity.MEDIUM,
                task_category=TaskCategory.BACKEND_DEVELOPMENT,
                required_skills=(
                    SkillRequirementInput(skill_name="Python", minimum_level=70, mandatory=True),
                    SkillRequirementInput(skill_name="FastAPI", minimum_level=65, mandatory=True),
                ),
            ),
        )
        uow.session.add(  # type: ignore[attr-defined]
            TaskAssignmentModel(
                task_id=created.id,
                employee_id=ahmed.id,
                assignment_status=AssignmentStatus.ACTIVE,
                allocated_hours=8.0,
                remaining_estimated_hours=8.0,
                assigned_at=AS_OF,
                started_at=AS_OF,
                progress_percent=0,
            )
        )
        uow.session.flush()  # type: ignore[attr-defined]

        # 1. Completing the task immediately populates profile.completed_tasks with an unreviewed outcome
        uow.tasks.update_progress(
            ctx.company.id,
            created.id,
            recorded_by="pytest-manager",
            status=TaskStatus.DONE,
            as_of=AS_OF + timedelta(hours=4),
        )
        done_prof = uow.employees.get_profiles(ctx.company.id, [ahmed.id])[ahmed.id]
        assert len(done_prof.completed_tasks) == before_count + 1
        auto_ct = next(ct for ct in done_prof.completed_tasks if ct.task_code == "TMP-AUTO-DONE-1")
        assert auto_ct.quality_score is None and auto_ct.on_time is True
        assert set(auto_ct.required_skills) == {"Python", "FastAPI"}

        # 2. Reopening DONE -> IN_PROGRESS cleans up the unreviewed auto-outcome
        uow.tasks.update_progress(
            ctx.company.id,
            created.id,
            recorded_by="pytest-manager",
            progress_percent=60,
            status=TaskStatus.IN_PROGRESS,
            as_of=AS_OF + timedelta(hours=5),
        )
        reopened_prof = uow.employees.get_profiles(ctx.company.id, [ahmed.id])[ahmed.id]
        assert len(reopened_prof.completed_tasks) == before_count

        # 3. Completing again and recording a formal manager review upgrades the auto-outcome in place
        uow.tasks.update_progress(
            ctx.company.id,
            created.id,
            recorded_by="pytest-manager",
            progress_percent=100,
            as_of=AS_OF + timedelta(hours=6),
        )
        reviewer = _emp(container, ctx, "EMP-002")
        outcome_id = uow.performance.record_outcome(
            ctx.company.id,
            NewTaskOutcome(
                task_id=created.id,
                employee_id=ahmed.id,
                quality_score=94.0,
                accepted=True,
                rework_count=0,
                on_time=True,
                reviewer_id=reviewer.id,
                reviewed_at=AS_OF + timedelta(hours=7),
            ),
        )
        assert outcome_id is not None
        reviewed_prof = uow.employees.get_profiles(ctx.company.id, [ahmed.id])[ahmed.id]
        reviewed_ct = next(ct for ct in reviewed_prof.completed_tasks if ct.task_code == "TMP-AUTO-DONE-1")
        assert reviewed_ct.quality_score == 94.0
        uow.rollback()


def test_bulk_pg_metadata_matches_sqlalchemy_inspector(pg_engine: Engine) -> None:
    from app.discovery import bulk_pg_foreign_key_graph, bulk_pg_metadata, bulk_pg_table_counts

    inspector = inspect(pg_engine)
    tables = {
        t
        for t in inspector.get_table_names()
        if not t.startswith(("alembic_", "pg_", "sqlite_", "information_schema"))
    }
    with pg_engine.connect() as conn:
        col_info, fk_info, pk_info = bulk_pg_metadata(conn, tables)
        row_counts, col_counts = bulk_pg_table_counts(conn)
        fk_graph = bulk_pg_foreign_key_graph(conn, tables)

    for table in ("employees", "tasks", "task_assignments", "departments"):
        assert table in tables
        expected_cols = [c["name"] for c in inspector.get_columns(table)]
        actual_cols = [c["name"] for c in col_info[table]]
        assert actual_cols == expected_cols
        assert col_counts[table] == len(expected_cols)

        expected_pk = inspector.get_pk_constraint(table).get("constrained_columns", [])
        assert pk_info.get(table, []) == expected_pk

        expected_fk_refs = sorted(
            {fk["referred_table"] for fk in inspector.get_foreign_keys(table) if fk.get("referred_table") in tables}
        )
        assert sorted(fk_graph[table]) == expected_fk_refs
        actual_fk_refs = sorted({fk["referred_table"] for fk in fk_info.get(table, []) if fk["referred_table"] in tables})
        assert actual_fk_refs == expected_fk_refs
        assert table in row_counts


def test_list_database_tables_uses_bulk_pg_path_for_raw_connection(
    pg_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    from pydantic import SecretStr

    import app.routes_db as routes_db

    saw_non_callable_connection_attr = False

    class _RawConnectionUoW:
        def __init__(self, conn):  # type: ignore[no-untyped-def]
            self.connection = conn
            self.engine = pg_engine

    @contextmanager
    def _uow_factory():  # type: ignore[no-untyped-def]
        nonlocal saw_non_callable_connection_attr
        with pg_engine.connect() as conn:
            saw_non_callable_connection_attr = hasattr(conn, "connection") and not callable(
                getattr(conn, "connection", None)
            )
            yield _RawConnectionUoW(conn)

    real_inspect = routes_db.inspect

    class _NoPerTableFallbackInspector:
        def __init__(self, inner):  # type: ignore[no-untyped-def]
            self._inner = inner

        def get_foreign_keys(self, table_name: str, **kwargs):  # type: ignore[no-untyped-def]
            pytest.fail(f"Unexpected per-table get_foreign_keys fallback for {table_name}")

        def get_columns(self, table_name: str, **kwargs):  # type: ignore[no-untyped-def]
            pytest.fail(f"Unexpected per-table get_columns fallback for {table_name}")

        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return getattr(self._inner, name)

    monkeypatch.setattr(routes_db, "inspect", lambda bind: _NoPerTableFallbackInspector(real_inspect(bind)))

    fake_container = SimpleNamespace(
        uow_factory=_uow_factory,
        settings=SimpleNamespace(database_url=SecretStr(pg_engine.url.render_as_string(hide_password=False))),
        adapter_kind="adaptive",
        schema_mapping=None,
    )

    result = routes_db.list_database_tables(fake_container)  # type: ignore[arg-type]

    assert saw_non_callable_connection_attr is True
    assert result["read_only"] is True
    assert result["total_tables"] > 0
    employees_entry = next(t for t in result["tables"] if t["table_name"] == "employees")
    assert employees_entry["columns_count"] > 0
