from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, insert, select

from app.core import ApiKeyConfig, Settings, hash_api_key
from app.database import EmployeeCommitmentModel, TaskAssignmentModel, TaskScheduleSlotModel
from app.domain import Role
from app.engine import AppContainer
from app.main import create_app
from tests.conftest import AS_OF

pytestmark = pytest.mark.integration

MANAGER = {"X-API-Key": "test-manager-key"}
VIEWER = {"X-API-Key": "test-viewer-key"}
AS_OF_Q = {"as_of": AS_OF.isoformat()}


@pytest.fixture(scope="module")
def client(test_settings: Settings, container: AppContainer) -> Iterator[TestClient]:
    settings = test_settings.model_copy(
        update={
            "api_keys": [
                ApiKeyConfig(
                    name="mgr",
                    role=Role.MANAGER,
                    company_code="NDS",
                    key_sha256=hash_api_key("test-manager-key"),
                ),
                ApiKeyConfig(
                    name="view",
                    role=Role.VIEWER,
                    company_code="NDS",
                    key_sha256=hash_api_key("test-viewer-key"),
                ),
            ],
            "rate_limit_per_minute": 1000,
        }
    )
    with TestClient(create_app(settings, container)) as c:
        yield c


def employee_id(client: TestClient, code: str) -> str:
    items = client.get("/api/v1/employees", params={"limit": 200}, headers=VIEWER).json()["items"]
    return next(e["id"] for e in items if e["employee_code"] == code)


def test_health_and_ready(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200 and ready.json()["database"] == "ok"
    assert ready.json()["llm"] == {"configured": False}
    assert "X-Request-ID" in ready.headers


def test_authentication_and_authorization(client: TestClient) -> None:
    assert client.get("/api/v1/employees").status_code == 401
    assert client.get("/api/v1/employees", headers={"X-API-Key": "wrong"}).status_code == 401
    r = client.post("/api/v1/recommendations", json={"task_code": "TASK-SCN-01"}, headers=VIEWER)
    assert r.status_code == 403 and r.json()["error"]["code"] == "FORBIDDEN"


def test_employee_endpoints(client: TestClient) -> None:
    page = client.get("/api/v1/employees", params={"limit": 5, "offset": 0}, headers=VIEWER).json()
    assert page["total"] == 34 and len(page["items"]) == 5
    filtered = client.get("/api/v1/employees", params={"skill": "flutter"}, headers=VIEWER).json()
    assert {e["employee_code"] for e in filtered["items"]} == {"EMP-010", "EMP-019"}
    eid = employee_id(client, "EMP-001")
    assert client.get(f"/api/v1/employees/{eid}", headers=VIEWER).json()["full_name"] == "Ahmed Hassan"
    view = client.get(f"/api/v1/employees/{eid}/360", params={**AS_OF_Q, "working_days": 3}, headers=VIEWER)
    assert view.status_code == 200
    data = view.json()["data"]
    assert data["profile"]["employee"]["employee_code"] == "EMP-001" and data["skill_assessments"]
    assert len(data["profile"]["completed_tasks"]) == 6
    assert all(ct["task_code"] and ct["title"] for ct in data["profile"]["completed_tasks"])
    prof_r = client.get(f"/api/v1/employees/{eid}/profile", headers=VIEWER)
    assert prof_r.status_code == 200 and len(prof_r.json()["completed_tasks"]) == 6
    avail = client.get(
        f"/api/v1/employees/{eid}/availability",
        params={**AS_OF_Q, "preset": "NEXT_WORKING_DAYS", "working_days": 3},
        headers=VIEWER,
    )
    assert avail.json()["availability"]["status"] == "AVAILABLE"
    perf = client.get(f"/api/v1/employees/{eid}/performance", headers=VIEWER).json()
    assert perf["outcome_count"] == 6
    missing = client.get("/api/v1/employees/00000000-0000-0000-0000-000000000000", headers=VIEWER)
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "NOT_FOUND"


def test_workforce_endpoints(client: TestClient) -> None:
    r = client.get("/api/v1/workforce/availability", params={**AS_OF_Q, "working_days": 3}, headers=VIEWER)
    body = r.json()
    assert r.status_code == 200 and len(body["employees"]) == 33
    assert {"AVAILABLE", "BUSY", "UNAVAILABLE", "UNKNOWN"} <= set(body["status_counts"])
    eid = employee_id(client, "EMP-002")
    r = client.post(
        "/api/v1/workforce/analyze",
        json={"employee_ids": [eid], "as_of": AS_OF.isoformat(), "working_days": 3},
        headers=VIEWER,
    )
    assert r.json()["employees"][0]["availability"]["status"] == "BUSY"


def test_task_endpoints(client: TestClient) -> None:
    tasks = client.get("/api/v1/tasks", params={"status": "TODO", "limit": 50}, headers=VIEWER).json()
    assert any(t["task_code"] == "TASK-SCN-01" for t in tasks["items"])
    spec = {
        "title": "API created task",
        "estimated_hours": 6,
        "complexity": "low",
        "required_skills": [{"skill_name": "Python", "minimum_level": 60, "mandatory": True}],
    }
    created = client.post("/api/v1/tasks", params={"task_code": "API-T-1"}, json=spec, headers=MANAGER)
    assert created.status_code == 201
    assert (
        client.get(f"/api/v1/tasks/{created.json()['id']}", headers=VIEWER).json()["task_code"] == "API-T-1"
    )
    dup = client.post("/api/v1/tasks", params={"task_code": "API-T-1"}, json=spec, headers=MANAGER)
    assert dup.status_code == 409
    bad = client.post(
        "/api/v1/tasks",
        params={"task_code": "API-T-2"},
        json={**spec, "required_skills": [{"skill_name": "Fortran", "minimum_level": 60}]},
        headers=MANAGER,
    )
    assert bad.status_code == 422
    analysis = client.post(
        "/api/v1/tasks/analyze",
        json={"title": "Refactor the FastAPI app", "estimated_hours": 4},
        headers=MANAGER,
    ).json()
    assert (
        analysis["status"] == "READY"
        and analysis["requirements"]["required_skills"][0]["skill_name"] == "FastAPI"
    )


def test_recommendation_lifecycle(client: TestClient) -> None:
    r = client.post(
        "/api/v1/recommendations",
        json={"task_code": "TASK-SCN-01", "as_of": AS_OF.isoformat()},
        headers=MANAGER,
    )
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "SUCCESS" and body["primary_candidate"]["employee_code"] == "EMP-001"
    assert body["auto_assigned"] is False and body["persisted"] is True
    rid = body["recommendation_id"]
    assert client.get(f"/api/v1/recommendations/{rid}", headers=VIEWER).json()["recommendation_id"] == rid
    candidates = client.get(f"/api/v1/recommendations/{rid}/candidates", headers=VIEWER).json()
    assert candidates[0]["employee_code"] == "EMP-001" and len(candidates) == 33
    re = client.post(f"/api/v1/recommendations/{rid}/revalidate", params=AS_OF_Q, headers=MANAGER)
    assert re.status_code == 201 and re.json()["revalidation"]["still_valid"] is True


def test_recommendation_with_structured_task_and_errors(client: TestClient) -> None:
    payload = {
        "task": {
            "title": "Fix payout rounding",
            "estimated_hours": 4,
            "complexity": "low",
            "required_skills": [{"skill_name": "Python", "minimum_level": 70}],
        },
        "execution_window": {"preset": "NEXT_WORKING_DAYS", "working_days": 2},
        "as_of": AS_OF.isoformat(),
        "include_alternatives": False,
    }
    r = client.post("/api/v1/recommendations", json=payload, headers=MANAGER)
    assert r.status_code == 201 and r.json()["alternatives"] == []
    needs = client.post(
        "/api/v1/recommendations",
        json={"task_code": "TASK-SCN-06", "as_of": AS_OF.isoformat()},
        headers=MANAGER,
    )
    assert needs.status_code == 201 and needs.json()["status"] == "NEEDS_INPUT"
    missing = client.post(
        "/api/v1/recommendations", json={"task_code": "NOPE", "as_of": AS_OF.isoformat()}, headers=MANAGER
    )
    assert missing.status_code == 404 and missing.json()["status"] == "FAILED"
    invalid = client.post(
        "/api/v1/recommendations", json={"task_code": "A", "task_id": AS_OF.isoformat()}, headers=MANAGER
    )
    assert invalid.status_code == 422 and invalid.json()["error"]["code"] == "INVALID_INPUT"
    naive = client.post(
        "/api/v1/recommendations",
        json={"task_code": "TASK-SCN-01", "as_of": "2026-11-03T10:00:00"},
        headers=MANAGER,
    )
    assert naive.status_code == 422


def test_outcomes_and_evaluation_summary(client: TestClient, pg_engine) -> None:  # type: ignore[no-untyped-def]
    task = client.get("/api/v1/tasks", params={"status": "DONE", "limit": 1}, headers=VIEWER).json()["items"][
        0
    ]
    laila = employee_id(client, "EMP-008")
    body = {
        "task_id": task["id"],
        "employee_id": laila,
        "quality_score": 80,
        "accepted": True,
        "on_time": True,
    }
    # Not assigned to the task -> rejected (outcomes are evidence of the assignee's own work).
    assert client.post("/api/v1/task-outcomes", json=body, headers=MANAGER).status_code == 422
    with pg_engine.begin() as conn:
        conn.execute(
            insert(TaskAssignmentModel).values(
                id=uuid.uuid4(),
                task_id=task["id"],
                employee_id=laila,
                assignment_status="COMPLETED",
                allocated_hours=2,
                remaining_estimated_hours=0,
            )
        )
    created = client.post("/api/v1/task-outcomes", json=body, headers=MANAGER)
    assert created.status_code == 201
    assert client.post("/api/v1/task-outcomes", json=body, headers=MANAGER).status_code == 409
    open_task = client.get("/api/v1/tasks", params={"status": "TODO", "limit": 1}, headers=VIEWER).json()[
        "items"
    ][0]
    assert (
        client.post(
            "/api/v1/task-outcomes", json={**body, "task_id": open_task["id"]}, headers=MANAGER
        ).status_code
        == 422
    )
    summary = client.get("/api/v1/evaluation/summary", headers=VIEWER).json()
    assert summary["outcomes_recorded"] >= 99 and "SUCCESS" in summary["recommendations_by_status"]


def test_openapi_documents_routes(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    for p in (
        "/api/v1/recommendations",
        "/api/v1/employees/{employee_id}/360",
        "/api/v1/tasks/analyze",
        "/api/v1/tasks/{task_id}/progress",
        "/api/v1/workforce/analyze",
        "/api/v1/workforce/teams/load",
        "/api/v1/workforce/teams/{team_id}/load",
        "/api/v1/evaluation/summary",
        "/api/v1/task-outcomes",
    ):
        assert p in paths


def test_task_progress_team_load_and_assign_slots(client: TestClient, pg_engine) -> None:  # type: ignore[no-untyped-def]
    # 1. Team load endpoints
    teams_r = client.get(
        "/api/v1/workforce/teams/load", params={**AS_OF_Q, "working_days": 3}, headers=VIEWER
    )
    assert teams_r.status_code == 200
    teams_body = teams_r.json()
    assert teams_body["total_teams"] >= 1 and teams_body["teams"]
    mob = next(t for t in teams_body["teams"] if t["team_name"] == "Mobile Apps")
    assert mob["team_id"] is not None
    detail_r = client.get(
        f"/api/v1/workforce/teams/{mob['team_id']}/load",
        params={**AS_OF_Q, "working_days": 3},
        headers=VIEWER,
    )
    assert detail_r.status_code == 200
    assert detail_r.json()["team_name"] == "Mobile Apps" and detail_r.json()["members"]
    assert client.get("/api/v1/workforce/teams/NO-SUCH-TEAM/load", headers=VIEWER).status_code == 404

    # 2. Create task, assign with proposed_slots, verify NO duplicate EmployeeCommitmentModel
    emp_id = employee_id(client, "EMP-001")
    created = client.post(
        "/api/v1/tasks",
        params={"task_code": "API-SLOT-1"},
        json={
            "title": "Slotted task",
            "estimated_hours": 6,
            "complexity": "low",
            "required_skills": [{"skill_name": "Python", "minimum_level": 60, "mandatory": True}],
        },
        headers=MANAGER,
    )
    assert created.status_code == 201

    slot_start = "2026-11-04T07:00:00Z"
    slot_end = "2026-11-04T13:00:00Z"
    try:
        assign_r = client.post(
            "/api/v1/tasks/assign",
            json={
                "employee_id": emp_id,
                "task_code": "API-SLOT-1",
                "title": "Slotted task",
                "estimated_hours": 6.0,
                "planned_start": "2026-11-04T07:00:00Z",
                "deadline": "2026-11-06T15:00:00Z",
                "proposed_slots": [
                    {"slot_index": 0, "start": slot_start, "end": slot_end, "net_hours": 6.0}
                ],
            },
            headers=MANAGER,
        )
        assert assign_r.status_code == 200, assign_r.text
        assert len(assign_r.json()["assignment"]["scheduled_slots"]) == 1

        with pg_engine.connect() as conn:
            dup_commits = conn.execute(
                select(func.count()).where(EmployeeCommitmentModel.title == "Assigned: API-SLOT-1")
            ).scalar_one()
            slot_count = conn.execute(
                select(func.count()).where(TaskScheduleSlotModel.task_id == created.json()["id"])
            ).scalar_one()
        assert dup_commits == 0, "assign must not double-count via duplicate EmployeeCommitmentModel"
        assert slot_count == 1

        assigned_list = client.get("/api/v1/tasks/assigned", headers=VIEWER).json()
        row = next(r for r in assigned_list if r["task_code"] == "API-SLOT-1")
        assert row["progress_percent"] == 0
        assert row["is_blocked"] is False
        assert len(row["scheduled_slots"]) == 1

        # 3. PATCH /tasks/{task_id}/progress (VIEWER 403, MANAGER 200, case-insensitive status)
        assert (
            client.patch(
                "/api/v1/tasks/API-SLOT-1/progress", json={"progress_percent": 50}, headers=VIEWER
            ).status_code
            == 403
        )
        p50 = client.patch(
            "/api/v1/tasks/API-SLOT-1/progress",
            json={"progress_percent": 50, "is_blocked": True, "blocker_reason": "Waiting on QA env"},
            headers=MANAGER,
        )
        assert p50.status_code == 200, p50.text
        assert p50.json()["new_progress_percent"] == 50
        assert p50.json()["remaining_estimated_hours"] == 3.0
        assert p50.json()["is_blocked"] is True

        p100 = client.patch(
            f"/api/v1/tasks/{created.json()['id']}/progress",
            json={"status": "done", "is_blocked": False, "note": "Completed"},
            headers=MANAGER,
        )
        assert p100.status_code == 200, p100.text
        assert p100.json()["new_progress_percent"] == 100
        assert p100.json()["new_status"] == "DONE"
        assert p100.json()["remaining_estimated_hours"] == 0.0

        # Auto-recorded on the employee's profile as soon as the task reaches DONE
        prof_after_done = client.get(f"/api/v1/employees/{emp_id}/profile", headers=VIEWER).json()
        done_codes = [ct["task_code"] for ct in prof_after_done["completed_tasks"]]
        assert "API-SLOT-1" in done_codes
    finally:
        client.post(
            "/api/v1/tasks/unassign",
            json={"task_code": "API-SLOT-1", "employee_id": emp_id},
            headers=MANAGER,
        )
    # Unassigning cleans up the unreviewed auto-outcome so baseline seeded counts remain intact
    prof_after_unassign = client.get(f"/api/v1/employees/{emp_id}/profile", headers=VIEWER).json()
    assert "API-SLOT-1" not in {ct["task_code"] for ct in prof_after_unassign["completed_tasks"]}
