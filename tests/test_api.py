"""Integration tests for REST API routes, authentication, and streaming agent endpoints."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, insert

from app.config import ApiKeyConfig, Role, Settings, hash_api_key
from app.engine import AppContainer
from app.llm import MockLLMProvider, calls_turn, final_turn, tool_call
from app.main import create_app
from app.models import TaskAssignmentModel
from tests.conftest import AS_OF, make_container

# --- Core API Routes ---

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
    assert page["total"] == 30 and len(page["items"]) == 5
    filtered = client.get("/api/v1/employees", params={"skill": "flutter"}, headers=VIEWER).json()
    assert {e["employee_code"] for e in filtered["items"]} == {"EMP-010", "EMP-019"}
    eid = employee_id(client, "EMP-001")
    assert client.get(f"/api/v1/employees/{eid}", headers=VIEWER).json()["full_name"] == "Ahmed Hassan"
    view = client.get(f"/api/v1/employees/{eid}/360", params={**AS_OF_Q, "working_days": 3}, headers=VIEWER)
    assert view.status_code == 200
    data = view.json()["data"]
    assert data["profile"]["employee"]["employee_code"] == "EMP-001" and data["skill_assessments"]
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
    assert r.status_code == 200 and len(body["employees"]) == 29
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
    assert candidates[0]["employee_code"] == "EMP-001" and len(candidates) == 29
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
        "/api/v1/workforce/analyze",
        "/api/v1/evaluation/summary",
        "/api/v1/task-outcomes",
    ):
        assert p in paths


# --- Agent & Streaming API Routes ---

AGENT_MANAGER = {"X-API-Key": "agent-manager-key"}
AGENT_VIEWER = {"X-API-Key": "agent-viewer-key"}
BODY = {"task_code": "TASK-SCN-01", "as_of": AS_OF.isoformat()}


@pytest.fixture(scope="module")
def agent_client(test_settings: Settings, pg_engine: Engine) -> Iterator[TestClient]:
    settings = test_settings.model_copy(
        update={
            "api_keys": [
                ApiKeyConfig(
                    name="mgr",
                    role=Role.MANAGER,
                    company_code="NDS",
                    key_sha256=hash_api_key("agent-manager-key"),
                ),
                ApiKeyConfig(
                    name="view",
                    role=Role.VIEWER,
                    company_code="NDS",
                    key_sha256=hash_api_key("agent-viewer-key"),
                ),
            ],
            "rate_limit_per_minute": 1000,
        }
    )
    provider = MockLLMProvider(
        chat_responses=[
            calls_turn(
                tool_call("rank_task_candidates", "r1"),
                tool_call("get_employee_availability", "r2", employee_id="EMP-001"),
            ),
            final_turn({"relevant_employee_codes": ["EMP-001"], "findings": []}),
            # later runs repeat the last item: an immediate final answer
        ]
    )
    with TestClient(create_app(settings, make_container(settings, pg_engine, provider))) as c:
        yield c


def test_agent_recommend_and_run_inspection(agent_client: TestClient) -> None:
    r = agent_client.post("/api/v1/agent/recommend", json=BODY, headers=AGENT_MANAGER)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["status"] == "SUCCESS" and body["agent_mode"] == "native" and body["auto_assigned"] is False
    assert body["primary_candidate"]["employee_code"] == "EMP-001" and body["tool_calls"] == 2
    run_id = body["recommendation_id"]

    run = agent_client.get(f"/api/v1/agent/runs/{run_id}", headers=AGENT_VIEWER).json()
    assert run["status"] == "SUCCESS" and run["thread_id"] == run_id and run["tool_calls"] == 2
    assert run["primary_employee_code"] == "EMP-001" and run["llm_usage"]["calls"] == 2

    logs = agent_client.get(f"/api/v1/agent/runs/{run_id}/logs", headers=AGENT_VIEWER).json()
    assert logs[0]["node"] == "validate_request" and logs[-1]["node"] == "save_recommendation"
    assert all(entry["started_at"] for entry in logs if entry["node"] != "tool_execution")

    tools = agent_client.get(f"/api/v1/agent/runs/{run_id}/tools", headers=AGENT_VIEWER).json()
    assert [t["tool"] for t in tools] == ["rank_task_candidates", "get_employee_availability"]
    assert all(t["status"] == "ok" for t in tools)

    cands = agent_client.get(f"/api/v1/agent/runs/{run_id}/candidates", headers=AGENT_VIEWER).json()
    assert cands[0]["employee_code"] == "EMP-001"
    checkpoints = agent_client.get(f"/api/v1/agent/runs/{run_id}/checkpoints", headers=AGENT_VIEWER).json()
    assert checkpoints and checkpoints[0]["next"] == []
    assert agent_client.get(f"/api/v1/agent/runs/{run_id}/errors", headers=AGENT_VIEWER).json() == []

    # A completed successful run cannot be "retried".
    retry = agent_client.post(f"/api/v1/agent/runs/{run_id}/retry", headers=AGENT_MANAGER)
    assert retry.status_code == 409 and retry.json()["error"]["code"] == "RUN_NOT_RESUMABLE"


def test_idempotency_key_prevents_duplicate_runs(agent_client: TestClient) -> None:
    headers = {**AGENT_MANAGER, "Idempotency-Key": "pytest-key-1"}
    first = agent_client.post("/api/v1/recommendations", json=BODY, headers=headers)
    second = agent_client.post("/api/v1/recommendations", json=BODY, headers=headers)
    assert first.status_code == 201 and second.status_code == 200
    assert first.json()["recommendation_id"] == second.json()["recommendation_id"]
    assert second.json()["idempotent_replay"] is True


def test_stream_endpoint_emits_server_sent_events(agent_client: TestClient) -> None:
    with agent_client.stream("POST", "/api/v1/agent/recommend/stream", json=BODY, headers=AGENT_MANAGER) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[0]["event"] == "started" and events[-1]["event"] == "result"
    assert events[-1]["recommendation"]["status"] == "SUCCESS"


def test_failed_run_maps_to_http_and_can_be_retried_as_new_run(agent_client: TestClient) -> None:
    r = agent_client.post("/api/v1/agent/recommend", json={**BODY, "task_code": "TASK-NOPE"}, headers=AGENT_MANAGER)
    assert r.status_code == 404 and r.json()["status"] == "FAILED"
    assert r.json()["errors"][0]["category"] == "VALIDATION_ERROR"
    run_id = r.json()["recommendation_id"]
    errors = agent_client.get(f"/api/v1/agent/runs/{run_id}/errors", headers=AGENT_VIEWER).json()
    assert errors[0]["code"] == "NOT_FOUND" and errors[0]["category"] == "VALIDATION_ERROR"
    retry = agent_client.post(f"/api/v1/agent/runs/{run_id}/retry", headers=AGENT_MANAGER)
    assert retry.status_code == 404 and retry.json()["retry_of_id"] == run_id


def test_health_endpoints(agent_client: TestClient) -> None:
    agent = agent_client.get("/api/v1/health/agent", headers=AGENT_VIEWER).json()
    assert agent["agent_mode"] == "native" and len(agent["tools"]) == 20
    assert "tool_execution" in agent["graph"]["nodes"] and agent["checkpointer"]["backend"] == "memory"
    llm = agent_client.get("/api/v1/health/llm", headers=AGENT_VIEWER).json()
    assert llm["configured"] and llm["capabilities"]["tool_calling"] is True
    assert agent_client.get("/api/v1/health/agent").status_code == 401  # authenticated


def test_permissions_and_metrics(agent_client: TestClient) -> None:
    assert agent_client.post("/api/v1/agent/recommend", json=BODY, headers=AGENT_VIEWER).status_code == 403
    assert agent_client.get("/api/v1/evaluation/metrics", headers=AGENT_VIEWER).status_code == 200
    assert "/api/v1/agent/recommend" in agent_client.get("/openapi.json").json()["paths"]
