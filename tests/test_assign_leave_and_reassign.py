"""Focused tests for partial-window leave Rule 7 consistency and task assign/reassign flows."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime, time, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.adaptive import AdaptiveUnitOfWorkFactory
from app.core import ApiKeyAuthenticator, RateLimiter, Settings
from app.database import (
    EmployeeCommitmentModel,
    EmployeeModel,
    SqlAlchemyUnitOfWork,
    TaskAssignmentModel,
    TaskModel,
    TaskScheduleSlotModel,
)
from app.discovery import SchemaDiscovery
from app.domain import (
    AssignmentStatus,
    Company,
    EmployeeWorkforceData,
    EmploymentStatus,
    LeaveRecord,
    LeaveStatus,
    LeaveType,
    Role,
    ScheduleDay,
    ScoringConfig,
)
from app.engine import (
    AppContainer,
    EmployeeService,
    RecommendationEngine,
    RequestContext,
    Services,
    WorkforceCalculator,
    WorkforceService,
)
from app.routes import (
    TaskAssignRequest,
    assign_task_to_employee,
    employees_router,
    tasks_router,
)
from app.schemas import ScheduleSlotInput

COMPANY_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
# Wed Dec 30, 2026 10:00 UTC -> Thu Dec 31 is working day; Jan 1-3 is Fri/Sat/Sun (if Mon-Fri, Fri Jan 1 is working, Sat-Sun off)
# Use Mon-Fri default schedule (0..4):
# Dec 30 (Wed), Dec 31 (Thu) -> employee on approved leave
# Jan 1 (Fri), Jan 4 (Mon), Jan 5 (Tue), Jan 6 (Wed), Jan 7 (Thu) -> non-leave working days
AS_OF = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)


def _create_odoo_leave_db(tmp_path: Any, name: str = "diwan_assign.db") -> tuple[Any, str]:
    url = f"sqlite:///{tmp_path / name}"
    engine = create_engine(url, future=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE res_company (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL)"))
        conn.execute(text("CREATE TABLE res_users (id INTEGER PRIMARY KEY AUTOINCREMENT, login TEXT NOT NULL)"))
        conn.execute(
            text(
                "CREATE TABLE hr_employee ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "user_id INTEGER REFERENCES res_users(id), "
                "name TEXT NOT NULL, "
                "job_title TEXT, "
                "company_id INTEGER REFERENCES res_company(id), "
                "active BOOLEAN DEFAULT 1)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE hr_leave ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "employee_id INTEGER NOT NULL REFERENCES hr_employee(id), "
                "leave_type TEXT, "
                "date_from TIMESTAMP NOT NULL, "
                "date_to TIMESTAMP NOT NULL, "
                "state TEXT NOT NULL)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE project_task ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "name TEXT NOT NULL, "
                "description TEXT, "
                "state TEXT NOT NULL, "
                "priority TEXT, "
                "allocated_hours REAL, "
                "remaining_hours REAL, "
                "planned_date_begin TIMESTAMP, "
                "date_deadline TIMESTAMP, "
                "date_assign TIMESTAMP, "
                "write_date TIMESTAMP, "
                "create_date TIMESTAMP, "
                "company_id INTEGER REFERENCES res_company(id), "
                "active BOOLEAN DEFAULT 1, "
                "task_code TEXT)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE project_task_user_rel ("
                "task_id INTEGER NOT NULL REFERENCES project_task(id), "
                "user_id INTEGER NOT NULL REFERENCES res_users(id), "
                "create_date TIMESTAMP, "
                "write_date TIMESTAMP, "
                "PRIMARY KEY (task_id, user_id))"
            )
        )
        conn.execute(text("INSERT INTO res_company (id, name) VALUES (1, 'Diwan ERP')"))
        conn.execute(
            text(
                "INSERT INTO res_users (id, login) VALUES "
                "(101, 'hassan@diwan.local'), "
                "(102, 'sara@diwan.local'), "
                "(103, 'khaled@diwan.local')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO hr_employee (id, user_id, name, job_title, company_id, active) VALUES "
                "(10, 101, 'Hassan Gaber', 'Senior Backend Developer', 1, 1), "
                "(11, 102, 'Sara Adel', 'Full Stack Engineer', 1, 1), "
                "(12, 103, 'Khaled Nabil', 'DevOps Engineer', 1, 1)"
            )
        )
        # Hassan Gaber: partial-window approved leave Dec 30-31 (leaving Jan 1, Jan 4-7 free!)
        conn.execute(
            text(
                "INSERT INTO hr_leave (employee_id, leave_type, date_from, date_to, state) VALUES "
                "(10, 'ANNUAL', '2026-12-30 00:00:00', '2026-12-31 23:59:59', 'validate')"
            )
        )
        # Khaled Nabil: full-window approved leave Dec 29 - Jan 12
        conn.execute(
            text(
                "INSERT INTO hr_leave (employee_id, leave_type, date_from, date_to, state) VALUES "
                "(12, 'SICK', '2026-12-29 00:00:00', '2027-01-12 23:59:59', 'validate')"
            )
        )
        # Seed one existing Odoo-style task so _detect_open_task_state observes '01_in_progress'
        conn.execute(
            text(
                "INSERT INTO project_task "
                "(id, name, state, priority, allocated_hours, remaining_hours, company_id, active, task_code) "
                "VALUES (1, 'Seeded Odoo Task', '01_in_progress', '1', 4.0, 2.0, 1, 1, 'TASK-1')"
            )
        )
    return engine, url


def _build_adaptive_test_client(engine: Any, url: str) -> TestClient:
    mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
    factory = AdaptiveUnitOfWorkFactory(engine, mapping, default_timezone="UTC")
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="test",
        database_url=url,
        llm_provider="none",
        api_keys=[
            {
                "key_sha256": hashlib.sha256(b"mgr-key").hexdigest(),
                "name": "mgr",
                "role": "manager",
                "company_code": "default",
            }
        ],
    )
    container = AppContainer(settings, factory, llm=None)
    app = FastAPI()
    app.state.container = container
    app.state.authenticator = ApiKeyAuthenticator(settings.api_keys)
    app.state.rate_limiter = RateLimiter(1000)
    app.include_router(employees_router, prefix="/api/v1")
    app.include_router(tasks_router, prefix="/api/v1")
    return TestClient(app)


# ===========================================================================
# Adaptive: Partial-window leave ALLOWED, Full-window / overlapping slot REJECTED
# ===========================================================================


def test_adaptive_partial_leave_allowed_shifts_planned_start_and_full_leave_rejected(
    tmp_path: Any,
) -> None:
    engine, url = _create_odoo_leave_db(tmp_path, "leave_adaptive.db")
    headers = {"X-API-Key": "mgr-key"}
    try:
        client = _build_adaptive_test_client(engine, url)
        emps = {e["full_name"]: e for e in client.get("/api/v1/employees", headers=headers).json()["items"]}
        hassan = emps["Hassan Gaber"]
        khaled = emps["Khaled Nabil"]

        # 1. Full-window leave (Khaled Nabil) -> REJECTED 409 naming leave type & dates
        r_full = client.post(
            "/api/v1/tasks/assign",
            headers=headers,
            json={
                "employee_id": khaled["id"],
                "task_code": "SM-FULL-LEAVE",
                "title": "Blocked Full Leave Task",
                "estimated_hours": 8.0,
                "planned_start": "2026-12-30T10:00:00Z",
                "deadline": "2027-01-08T17:00:00Z",
                "as_of": AS_OF.isoformat(),
            },
        )
        assert r_full.status_code == 409, r_full.text
        detail_full = r_full.json()["detail"]
        assert "SICK" in detail_full
        assert "2026-12-29" in detail_full and "2027-01-12" in detail_full

        # 2. Partial-window leave (Hassan Gaber) with proposed slot ON a leave day -> REJECTED 409
        r_bad_slot = client.post(
            "/api/v1/tasks/assign",
            headers=headers,
            json={
                "employee_id": hassan["id"],
                "task_code": "SM-BAD-SLOT",
                "title": "Slot On Leave Day",
                "estimated_hours": 8.0,
                "planned_start": "2026-12-30T10:00:00Z",
                "deadline": "2027-01-08T17:00:00Z",
                "as_of": AS_OF.isoformat(),
                "proposed_slots": [
                    {
                        "slot_index": 0,
                        "start": "2026-12-31T09:00:00Z",
                        "end": "2026-12-31T17:00:00Z",
                        "net_hours": 8.0,
                    }
                ],
            },
        )
        assert r_bad_slot.status_code == 409, r_bad_slot.text
        assert "ANNUAL" in r_bad_slot.json()["detail"]

        # 3. Partial-window leave (Hassan Gaber) requiring MORE hours than non-leave free hours -> REJECTED 409
        # Window Dec 30 - Jan 2 17:00 only has Fri Jan 1 (8h) free after Dec 30-31 leave.
        r_insuff = client.post(
            "/api/v1/tasks/assign",
            headers=headers,
            json={
                "employee_id": hassan["id"],
                "task_code": "SM-TOO-BIG",
                "title": "Too Big For Non-Leave Capacity",
                "estimated_hours": 16.0,
                "planned_start": "2026-12-30T10:00:00Z",
                "deadline": "2027-01-02T17:00:00Z",
                "as_of": AS_OF.isoformat(),
            },
        )
        assert r_insuff.status_code == 409, r_insuff.text
        assert "ANNUAL" in r_insuff.json()["detail"]

        # 4. Partial-window leave (Hassan Gaber) with ample non-leave free capacity (Dec 30 -> Jan 8 = 40h free) -> ALLOWED!
        r_ok = client.post(
            "/api/v1/tasks/assign",
            headers=headers,
            json={
                "employee_id": hassan["id"],
                "task_code": "SM-PARTIAL-OK",
                "title": "Invoice API Refactor",
                "estimated_hours": 16.0,
                "planned_start": "2026-12-30T10:00:00Z",
                "deadline": "2027-01-08T17:00:00Z",
                "as_of": AS_OF.isoformat(),
            },
        )
        assert r_ok.status_code == 200, r_ok.text
        body = r_ok.json()
        assert body["status"] == "success"
        assert body["assignment"]["task_code"] == "SM-PARTIAL-OK"
        assert body["reassigned_from_employee_id"] is None

        # Verify planned_date_begin was shifted off the Dec 30-31 leave days onto Jan 1 (first free working day)!
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT planned_date_begin, state, active, company_id, allocated_hours, remaining_hours "
                    "FROM project_task WHERE task_code = 'SM-PARTIAL-OK'"
                )
            ).mappings().first()
        assert row is not None
        assert str(row["planned_date_begin"]).startswith("2027-01-01")
        assert row["state"] == "01_in_progress"
        assert bool(row["active"]) is True
        assert row["company_id"] == 1
        assert float(row["allocated_hours"]) == 16.0
        assert float(row["remaining_hours"]) == 16.0
    finally:
        engine.dispose()


# ===========================================================================
# Adaptive: Assign -> /360 immediately shows task -> Reassign Dev A -> Dev B
# ===========================================================================


def test_adaptive_assign_visible_in_360_and_reassign_moves_dev_a_to_dev_b(tmp_path: Any) -> None:
    engine, url = _create_odoo_leave_db(tmp_path, "reassign_adaptive.db")
    headers = {"X-API-Key": "mgr-key"}
    try:
        client = _build_adaptive_test_client(engine, url)
        emps = {e["full_name"]: e for e in client.get("/api/v1/employees", headers=headers).json()["items"]}
        sara = emps["Sara Adel"]
        hassan = emps["Hassan Gaber"]

        # 1. Assign new task to Dev A (Sara Adel)
        r_assign = client.post(
            "/api/v1/tasks/assign",
            headers=headers,
            json={
                "employee_id": sara["id"],
                "task_code": "SM-XFER-1",
                "title": "Build Reconciliation Worker",
                "description": "Async worker for ERP reconciliation",
                "estimated_hours": 12.0,
                "planned_start": "2027-01-04T09:00:00Z",
                "deadline": "2027-01-08T17:00:00Z",
                "as_of": AS_OF.isoformat(),
            },
        )
        assert r_assign.status_code == 200, r_assign.text
        assigned_body = r_assign.json()
        task_id = assigned_body["assignment"]["task_id"]
        assert assigned_body["assignment"]["task_code"] == "SM-XFER-1"
        assert assigned_body["reassigned_from_employee_id"] is None

        # 2. Immediately check Sara's /360 -> task MUST appear under current_assignments
        sara_360 = client.get(
            f"/api/v1/employees/{sara['id']}/360",
            headers=headers,
            params={"as_of": AS_OF.isoformat(), "working_days": 5},
        )
        assert sara_360.status_code == 200, sara_360.text
        sara_codes = [a["task_code"] for a in sara_360.json()["data"]["current_assignments"]]
        assert "SM-XFER-1" in sara_codes

        # 3. Reassign same task (via task_code, with partial-window leave on Hassan!) from Sara -> Hassan
        r_reassign = client.post(
            "/api/v1/tasks/assign",
            headers=headers,
            json={
                "employee_id": hassan["id"],
                "task_code": "SM-XFER-1",
                "title": "Build Reconciliation Worker",
                "estimated_hours": 12.0,
                "planned_start": "2026-12-30T10:00:00Z",
                "deadline": "2027-01-08T17:00:00Z",
                "as_of": AS_OF.isoformat(),
                "proposed_slots": [
                    {
                        "slot_index": 0,
                        "start": "2027-01-04T09:00:00Z",
                        "end": "2027-01-04T17:00:00Z",
                        "net_hours": 8.0,
                    },
                    {
                        "slot_index": 1,
                        "start": "2027-01-05T09:00:00Z",
                        "end": "2027-01-05T13:00:00Z",
                        "net_hours": 4.0,
                    },
                ],
            },
        )
        assert r_reassign.status_code == 200, r_reassign.text
        re_body = r_reassign.json()
        assert re_body["assignment"]["task_id"] == task_id
        assert re_body["assignment"]["employee_id"] == hassan["id"]
        assert re_body["reassigned_from_employee_id"] == sara["id"]
        assert re_body["reassigned_from_employee_name"] == "Sara Adel"
        assert "reassigned" in re_body["message"].lower()

        # 4. Verify Sara's /360 immediately DROPS SM-XFER-1 and Hassan's /360 immediately SHOWS it
        sara_360_after = client.get(
            f"/api/v1/employees/{sara['id']}/360",
            headers=headers,
            params={"as_of": AS_OF.isoformat(), "working_days": 5},
        )
        assert sara_360_after.status_code == 200
        assert "SM-XFER-1" not in [
            a["task_code"] for a in sara_360_after.json()["data"]["current_assignments"]
        ]

        hassan_360_after = client.get(
            f"/api/v1/employees/{hassan['id']}/360",
            headers=headers,
            params={"as_of": AS_OF.isoformat(), "working_days": 5},
        )
        assert hassan_360_after.status_code == 200
        hassan_assigns = hassan_360_after.json()["data"]["current_assignments"]
        assert "SM-XFER-1" in [a["task_code"] for a in hassan_assigns]

        # And planned_date_begin was shifted to first proposed slot (2027-01-04)!
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT planned_date_begin FROM project_task WHERE task_code = 'SM-XFER-1'")
            ).mappings().first()
            rel_rows = conn.execute(
                text("SELECT user_id FROM project_task_user_rel WHERE task_id = (SELECT id FROM project_task WHERE task_code = 'SM-XFER-1')")
            ).scalars().all()
        assert row is not None and str(row["planned_date_begin"]).startswith("2027-01-04")
        assert rel_rows == [101]  # Only Hassan (user_id=101), Sara (102) removed!
    finally:
        engine.dispose()


def test_adaptive_flat_schema_reassign_replaces_direct_assignee_fk(tmp_path: Any) -> None:
    """Flat Jira/Linear-like schema with tasks.assignee_id transfers cleanly Dev A -> Dev B."""
    url = f"sqlite:///{tmp_path / 'flat_reassign.db'}"
    engine = create_engine(url, future=True)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE employees (id INTEGER PRIMARY KEY, full_name TEXT NOT NULL, job_title TEXT, status TEXT)"
                )
            )
            conn.execute(
                text(
                    "CREATE TABLE tasks ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "task_code TEXT, "
                    "title TEXT NOT NULL, "
                    "status TEXT NOT NULL, "
                    "estimated_hours REAL, "
                    "remaining_hours REAL, "
                    "planned_start TIMESTAMP, "
                    "deadline TIMESTAMP, "
                    "assignee_id INTEGER REFERENCES employees(id))"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO employees VALUES "
                    "(1, 'Dev Alpha', 'Backend Dev', 'ACTIVE'), "
                    "(2, 'Dev Beta', 'Backend Dev', 'ACTIVE')"
                )
            )

        mapping = SchemaDiscovery(engine).discover(db_url_masked=url)
        factory = AdaptiveUnitOfWorkFactory(engine, mapping, default_timezone="UTC")
        with factory() as uow:
            emps = {e.full_name: e for e in uow.employees.list_employees(COMPANY_ID, limit=10).items}
            dev_a = emps["Dev Alpha"]
            dev_b = emps["Dev Beta"]

            res1 = uow.tasks.assign_task_adaptive(  # type: ignore[attr-defined]
                company_id=COMPANY_ID,
                employee_id=dev_a.id,
                task_code="FLAT-100",
                title="Migrate Auth Tokens",
                description=None,
                estimated_hours=8.0,
                priority="high",
                complexity="medium",
                planned_start=AS_OF,
                deadline=AS_OF + timedelta(days=4),
                as_of=AS_OF,
            )
            assert res1["reassigned_from_employee_id"] is None

            res2 = uow.tasks.assign_task_adaptive(  # type: ignore[attr-defined]
                company_id=COMPANY_ID,
                employee_id=dev_b.id,
                task_id=uuid.UUID(res1["task_id"]),
                task_code="FLAT-100",
                title="Migrate Auth Tokens",
                description=None,
                estimated_hours=8.0,
                priority="high",
                complexity="medium",
                planned_start=AS_OF,
                deadline=AS_OF + timedelta(days=4),
                as_of=AS_OF,
            )
            assert res2["task_id"] == res1["task_id"]
            assert res2["reassigned_from_employee_id"] == str(dev_a.id)
            assert res2["reassigned_from_employee_name"] == "Dev Alpha"

        # Fresh UoW verifies Dev A has 0 assignments and Dev B has FLAT-100
        with factory() as uow2:
            wf = uow2.workforce.get_workforce_data(
                COMPANY_ID,
                [dev_a.id, dev_b.id],
                window_start=AS_OF,
                window_end=AS_OF + timedelta(days=5),
                attendance_since=AS_OF - timedelta(days=7),
            )
            assert [a.task_code for a in wf[dev_a.id].assignments] == []
            assert [a.task_code for a in wf[dev_b.id].assignments] == ["FLAT-100"]
    finally:
        engine.dispose()


# ===========================================================================
# Native SQLAlchemy unit tests: Partial-window leave + Full-window leave + Reassign
# ===========================================================================


def _make_native_schedule() -> tuple[ScheduleDay, ...]:
    return tuple(
        ScheduleDay(weekday=wd, start_time=time(9, 0), end_time=time(17, 0), break_minutes=0)
        for wd in range(5)
    )


def _mock_native_services(
    *,
    employees_by_id: dict[uuid.UUID, Any],
    workforce_by_id: dict[uuid.UUID, EmployeeWorkforceData],
    tasks_store: list[Any],
    assignments_store: list[Any],
    deleted_slot_assignment_ids: list[uuid.UUID],
) -> tuple[RequestContext, Services]:
    company = Company(
        id=COMPANY_ID, code="NDS", name="Native Co", timezone="UTC", working_weekdays=(0, 1, 2, 3, 4)
    )
    ctx = RequestContext(company=company, actor="mgr", role=Role.MANAGER, request_id="req-native")

    class _FakeQuery:
        def __init__(self, model: Any) -> None:
            self.model = model
            self._filters: list[Any] = []

        def filter(self, *conds: Any) -> _FakeQuery:
            self._filters.extend(conds)
            return self

        def order_by(self, *args: Any) -> _FakeQuery:
            return self

        def join(self, *args: Any) -> _FakeQuery:
            return self

        def _matched_assignments(self) -> list[Any]:
            out = list(assignments_store)
            for c in self._filters:
                left = getattr(c, "left", None)
                right = getattr(c, "right", None)
                col_name = getattr(left, "name", None)
                val = getattr(right, "value", None)
                op_name = getattr(getattr(c, "operator", None), "__name__", "")
                if col_name == "task_id":
                    out = [a for a in out if a.task_id == val]
                elif col_name == "employee_id":
                    if op_name == "ne":
                        out = [a for a in out if a.employee_id != val]
                    else:
                        out = [a for a in out if a.employee_id == val]
                elif col_name == "assignment_status" and isinstance(val, (list, tuple, set)):
                    out = [a for a in out if a.assignment_status in val]
            return out

        def first(self) -> Any:
            if self.model is EmployeeModel:
                for c in self._filters:
                    if getattr(getattr(c, "left", None), "name", None) == "id":
                        return employees_by_id.get(getattr(c.right, "value", None))
                return None
            if self.model is TaskModel:
                for c in self._filters:
                    col = getattr(getattr(c, "left", None), "name", None)
                    val = getattr(c.right, "value", None)
                    if col == "id":
                        hit = next((t for t in tasks_store if t.id == val), None)
                        if hit is not None:
                            return hit
                    elif col == "task_code":
                        hit = next((t for t in tasks_store if t.task_code == val), None)
                        if hit is not None:
                            return hit
                return None
            if self.model is TaskAssignmentModel:
                matched = self._matched_assignments()
                return matched[0] if matched else None
            return None

        def all(self) -> list[Any]:
            if self.model is EmployeeCommitmentModel:
                return []
            if self.model is TaskAssignmentModel:
                return self._matched_assignments()
            return []

        def delete(self, synchronize_session: bool = False) -> int:
            if self.model is TaskScheduleSlotModel:
                for c in self._filters:
                    if getattr(getattr(c, "left", None), "name", None) == "assignment_id":
                        val = getattr(c.right, "value", None)
                        if isinstance(val, (list, tuple, set)):
                            deleted_slot_assignment_ids.extend(val)
                        elif val is not None:
                            deleted_slot_assignment_ids.append(val)
            return 0

    session = MagicMock()
    session.query.side_effect = lambda *models: _FakeQuery(models[0])

    def _add(obj: Any) -> None:
        if isinstance(obj, TaskModel):
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            tasks_store.append(obj)
        elif isinstance(obj, TaskAssignmentModel):
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            assignments_store.append(obj)

    session.add.side_effect = _add
    session.flush.return_value = None

    uow = MagicMock(spec=SqlAlchemyUnitOfWork)
    uow.session = session
    uow.workforce = MagicMock()
    uow.workforce.get_workforce_data.side_effect = (
        lambda cid, eids, **kw: {eid: workforce_by_id[eid] for eid in eids if eid in workforce_by_id}
    )
    uow.workforce.get_holidays.return_value = []
    uow.audit = MagicMock()
    uow.commit = MagicMock()

    wf_svc = WorkforceService(uow, WorkforceCalculator())
    cfg = ScoringConfig()
    svc = Services(
        uow=uow,
        workforce=wf_svc,
        employees=EmployeeService(uow, wf_svc, cfg),
        tasks=MagicMock(),
        engine=RecommendationEngine(cfg),
    )
    return ctx, svc


def test_native_assign_partial_leave_allowed_full_leave_rejected_and_reassign_transfers() -> None:
    dev_a_id = uuid.uuid4()
    dev_b_id = uuid.uuid4()
    dev_c_id = uuid.uuid4()

    dev_a = MagicMock(
        id=dev_a_id,
        company_id=COMPANY_ID,
        employee_code="EMP-A",
        full_name="Alice Dev",
        job_title="Senior Engineer",
        employment_status=EmploymentStatus.ACTIVE,
        timezone="UTC",
    )
    dev_b = MagicMock(
        id=dev_b_id,
        company_id=COMPANY_ID,
        employee_code="EMP-B",
        full_name="Bob PartialLeave",
        job_title="Backend Engineer",
        employment_status=EmploymentStatus.ACTIVE,
        timezone="UTC",
    )
    dev_c = MagicMock(
        id=dev_c_id,
        company_id=COMPANY_ID,
        employee_code="EMP-C",
        full_name="Charlie FullLeave",
        job_title="Backend Engineer",
        employment_status=EmploymentStatus.ACTIVE,
        timezone="UTC",
    )

    sched = _make_native_schedule()
    wf_map = {
        dev_a_id: EmployeeWorkforceData(
            employee_id=dev_a_id,
            timezone="UTC",
            employment_status=EmploymentStatus.ACTIVE,
            schedule=sched,
        ),
        dev_b_id: EmployeeWorkforceData(
            employee_id=dev_b_id,
            timezone="UTC",
            employment_status=EmploymentStatus.ACTIVE,
            schedule=sched,
            leaves=(
                LeaveRecord(
                    id=uuid.uuid4(),
                    leave_type=LeaveType.ANNUAL,
                    start_at=datetime(2026, 12, 30, 0, 0, tzinfo=UTC),
                    end_at=datetime(2026, 12, 31, 23, 59, tzinfo=UTC),
                    status=LeaveStatus.APPROVED,
                ),
            ),
        ),
        dev_c_id: EmployeeWorkforceData(
            employee_id=dev_c_id,
            timezone="UTC",
            employment_status=EmploymentStatus.ACTIVE,
            schedule=sched,
            leaves=(
                LeaveRecord(
                    id=uuid.uuid4(),
                    leave_type=LeaveType.ANNUAL,
                    start_at=datetime(2026, 12, 29, 0, 0, tzinfo=UTC),
                    end_at=datetime(2027, 1, 10, 23, 59, tzinfo=UTC),
                    status=LeaveStatus.APPROVED,
                ),
            ),
        ),
    }
    tasks_store: list[Any] = []
    assignments_store: list[Any] = []
    deleted_slot_aids: list[uuid.UUID] = []

    ctx, svc = _mock_native_services(
        employees_by_id={dev_a_id: dev_a, dev_b_id: dev_b, dev_c_id: dev_c},
        workforce_by_id=wf_map,
        tasks_store=tasks_store,
        assignments_store=assignments_store,
        deleted_slot_assignment_ids=deleted_slot_aids,
    )

    # 1. Full-window leave (Charlie) -> REJECTED 409 naming leave type & dates
    with pytest.raises(HTTPException) as exc_full:
        assign_task_to_employee(
            TaskAssignRequest(
                employee_id=dev_c_id,
                task_code="NAT-1",
                title="Native Task",
                estimated_hours=8.0,
                planned_start=AS_OF,
                deadline=datetime(2027, 1, 8, 17, 0, tzinfo=UTC),
                as_of=AS_OF,
            ),
            ctx,
            svc,
        )
    assert exc_full.value.status_code == 409
    assert "ANNUAL" in str(exc_full.value.detail)
    assert "2026-12-29" in str(exc_full.value.detail)

    # 2. Assign NAT-1 to Alice (Dev A)
    res_a = assign_task_to_employee(
        TaskAssignRequest(
            employee_id=dev_a_id,
            task_code="NAT-1",
            title="Native Task",
            estimated_hours=12.0,
            planned_start=datetime(2027, 1, 4, 9, 0, tzinfo=UTC),
            deadline=datetime(2027, 1, 8, 17, 0, tzinfo=UTC),
            as_of=AS_OF,
        ),
        ctx,
        svc,
    )
    assert res_a.reassigned_from_employee_id is None
    assert len(assignments_store) == 1
    alice_assign = assignments_store[0]
    assert alice_assign.assignment_status == AssignmentStatus.ACTIVE

    # 3. Reassign NAT-1 from Alice -> Bob (who has partial-window leave Dec 30-31, 40h free Jan 1-8)
    res_b = assign_task_to_employee(
        TaskAssignRequest(
            employee_id=dev_b_id,
            task_id=tasks_store[0].id,
            task_code="NAT-1",
            title="Native Task",
            estimated_hours=12.0,
            planned_start=AS_OF,
            deadline=datetime(2027, 1, 8, 17, 0, tzinfo=UTC),
            as_of=AS_OF,
            proposed_slots=[
                ScheduleSlotInput(
                    slot_index=0,
                    start=datetime(2027, 1, 4, 9, 0, tzinfo=UTC),
                    end=datetime(2027, 1, 4, 17, 0, tzinfo=UTC),
                    net_hours=8.0,
                ),
                ScheduleSlotInput(
                    slot_index=1,
                    start=datetime(2027, 1, 5, 9, 0, tzinfo=UTC),
                    end=datetime(2027, 1, 5, 13, 0, tzinfo=UTC),
                    net_hours=4.0,
                ),
            ],
        ),
        ctx,
        svc,
    )
    assert res_b.reassigned_from_employee_id == str(dev_a_id)
    assert res_b.reassigned_from_employee_name == "Alice Dev"
    assert alice_assign.assignment_status == AssignmentStatus.CANCELLED
    assert alice_assign.remaining_estimated_hours == 0.0
    assert alice_assign.id in deleted_slot_aids

    bob_assign = next(a for a in assignments_store if a.employee_id == dev_b_id)
    assert bob_assign.assignment_status == AssignmentStatus.ACTIVE
    # Planned start shifted off Dec 30 leave day onto first proposed slot (Jan 4 09:00 UTC)
    assert bob_assign.planned_start == datetime(2027, 1, 4, 9, 0, tzinfo=UTC)
    assert tasks_store[0].planned_start == datetime(2027, 1, 4, 9, 0, tzinfo=UTC)


def test_default_horizon_uses_working_days_when_deadline_omitted_across_weekend_leave(
    tmp_path: Any,
) -> None:
    """Regression: partial leave Dec 28–Jan 1 + weekend Sat/Sun leaves <12h in 5 calendar days
    but >=24h in the recommendation engine's 5-working-days horizon (both adaptive & native)."""
    engine, url = _create_odoo_leave_db(tmp_path, "weekend_horizon.db")
    headers = {"X-API-Key": "mgr-key"}
    as_of_afternoon = datetime(2026, 12, 30, 13, 41, tzinfo=UTC)
    try:
        # Extend Hassan Gaber's approved leave through Thu/Fri Jan 1 (just like live diwan)
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE hr_leave SET date_from = '2026-12-28 00:00:00', "
                    "date_to = '2027-01-01 23:59:59' WHERE employee_id = 10"
                )
            )
        client = _build_adaptive_test_client(engine, url)
        emps = {e["full_name"]: e for e in client.get("/api/v1/employees", headers=headers).json()["items"]}
        hassan = emps["Hassan Gaber"]

        # Adaptive: no deadline / no planned_start -> uses NEXT_WORKING_DAYS(5) -> 200 OK
        r_adapt = client.post(
            "/api/v1/tasks/assign",
            headers=headers,
            json={
                "employee_id": hassan["id"],
                "task_code": "SM-WKND-1",
                "title": "Smoke Test Partial Leave Assign",
                "estimated_hours": 12.0,
                "priority": "HIGH",
                "complexity": "MEDIUM",
                "as_of": as_of_afternoon.isoformat(),
            },
        )
        assert r_adapt.status_code == 200, r_adapt.text
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT planned_date_begin, date_deadline FROM project_task WHERE task_code = 'SM-WKND-1'")
            ).mappings().first()
        assert row is not None
        assert str(row["planned_date_begin"]).startswith("2027-01-04")
        assert str(row["date_deadline"]).startswith("2027-01-07")
    finally:
        engine.dispose()

    # Native: identical leave Dec 28–Jan 1, no deadline/planned_start -> uses NEXT_WORKING_DAYS(5) -> succeeds
    emp_id = uuid.uuid4()
    emp = MagicMock(
        id=emp_id,
        company_id=COMPANY_ID,
        employee_code="EMP-WK",
        full_name="Hassan Native",
        job_title="Senior Engineer",
        employment_status=EmploymentStatus.ACTIVE,
        timezone="UTC",
    )
    wf_map = {
        emp_id: EmployeeWorkforceData(
            employee_id=emp_id,
            timezone="UTC",
            employment_status=EmploymentStatus.ACTIVE,
            schedule=_make_native_schedule(),
            leaves=(
                LeaveRecord(
                    id=uuid.uuid4(),
                    leave_type=LeaveType.ANNUAL,
                    start_at=datetime(2026, 12, 28, 0, 0, tzinfo=UTC),
                    end_at=datetime(2027, 1, 1, 23, 59, tzinfo=UTC),
                    status=LeaveStatus.APPROVED,
                ),
            ),
        )
    }
    tasks_store: list[Any] = []
    assignments_store: list[Any] = []
    ctx, svc = _mock_native_services(
        employees_by_id={emp_id: emp},
        workforce_by_id=wf_map,
        tasks_store=tasks_store,
        assignments_store=assignments_store,
        deleted_slot_assignment_ids=[],
    )
    res_nat = assign_task_to_employee(
        TaskAssignRequest(
            employee_id=emp_id,
            task_code="NAT-WKND-1",
            title="Native Weekend Horizon Task",
            estimated_hours=12.0,
            as_of=as_of_afternoon,
        ),
        ctx,
        svc,
    )
    assert res_nat.status == "success"
    assert assignments_store[0].planned_start == datetime(2027, 1, 4, 9, 0, tzinfo=UTC)
    assert assignments_store[0].planned_end == datetime(2027, 1, 7, 0, 0, tzinfo=UTC)
