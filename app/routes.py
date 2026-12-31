"""Core HTTP API routers and FastAPI dependencies: health/readiness, agent & recommendations, evaluation, employees, tasks, and workforce endpoints."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import inspect
import logging
import uuid
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Iterator
from dataclasses import asdict
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.agent import RecommendationService, runtime_for, sse
from app.analyzer import enhance_voice_task, generate_db_task_template
from app.core import (
    ApiKeyAuthenticator,
    AuthenticationError,
    DataSourceUnavailableError,
    InputValidationError,
    NotFoundError,
    Principal,
    RateLimiter,
    get_settings,
    request_id_var,
)
from app.database import (
    AttendanceRecordModel,
    DepartmentModel,
    EmployeeCommitmentModel,
    EmployeeModel,
    EmployeeSkillEvidenceModel,
    EmployeeSkillModel,
    LeaveRecordModel,
    ProjectModel,
    SkillModel,
    SqlAlchemyUnitOfWork,
    TaskAssignmentModel,
    TaskModel,
    TaskOutcomeModel,
    TaskRequiredSkillModel,
    TaskScheduleSlotModel,
    TeamModel,
    TimesheetEntryModel,
    WorkScheduleDayModel,
    create_db_engine,
    create_session_factory,
)
from app.discovery import ReadOnlySourceError
from app.domain import (
    AssignmentStatus,
    AttendanceStatus,
    AvailabilityStatus,
    Employee,
    EmployeeProfile,
    EmploymentStatus,
    EvaluationSummary,
    EvidenceType,
    ExecutionWindow,
    LeaveStatus,
    LeaveType,
    NewTaskOutcome,
    PresenceStatus,
    RecommendationStatus,
    Role,
    SkillVerificationStatus,
    TaskAnalysis,
    TaskCategory,
    TaskComplexity,
    TaskPriority,
    TaskRecord,
    TaskStatus,
    WindowPreset,
)
from app.engine import AppContainer, RequestContext, Services
from app.llm import LLMError, LLMUnavailableError, ProviderCapabilities
from app.schemas import (
    AgentHealthOut,
    AgentRunOut,
    AssignedTaskDetailOut,
    AssignTaskResponse,
    AttendanceSnapshotOut,
    AvailabilityOut,
    CandidateOut,
    CheckpointOut,
    CreatedOut,
    Employee360Out,
    EmployeePage,
    ErrorResponse,
    ExecutionWindowOut,
    ExecutionWindowRequest,
    FreeBlockApiOut,
    LLMHealthOut,
    NodeLogOut,
    PerformanceOut,
    RecommendationRequest,
    RecommendationResponse,
    RunErrorOut,
    ScheduleSlotInput,
    TaskAutofillRequest,
    TaskAutofillResponse,
    TaskOutcomeRequest,
    TaskPage,
    TaskProgressOut,
    TaskProgressUpdateRequest,
    TaskSpecification,
    TeamWorkloadDetailOut,
    TeamWorkloadListOut,
    TeamWorkloadMemberOut,
    TeamWorkloadMemberTaskOut,
    ToolExecutionOut,
    VoiceTaskIntakeRequest,
    VoiceTaskIntakeResponse,
    WorkforceAnalysisOut,
    WorkforceAnalysisRequest,
)
from app.tools import TOOL_NAMES

logger = logging.getLogger(__name__)


def now_utc() -> datetime:
    return datetime.now(UTC)


def _attendance_snapshot(
    rec: Any, *, as_of: datetime | None = None
) -> AttendanceSnapshotOut | None:
    if rec is None:
        return None
    if isinstance(rec, AttendanceSnapshotOut):
        return rec
    if isinstance(rec, dict):
        return AttendanceSnapshotOut(**rec)
    return AttendanceSnapshotOut.from_record(rec, as_of=as_of)


def _safe_zoneinfo(tz_name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name or "UTC")
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        return ZoneInfo("UTC")


def _summarize_presence_rows(rows: list[dict[str, Any]], as_of_date: str) -> dict[str, Any]:
    present_cnt = sum(1 for r in rows if r.get("presence_status") == "PRESENT")
    checked_out_cnt = sum(1 for r in rows if r.get("presence_status") == "CHECKED_OUT")
    on_leave_cnt = sum(1 for r in rows if r.get("presence_status") == "ON_LEAVE")
    absent_or_unrec_cnt = sum(
        1 for r in rows if r.get("presence_status") in ("ABSENT", "NO_RECORD")
    )
    return {
        "as_of_date": as_of_date,
        "present_today_count": present_cnt,
        "checked_out_today_count": checked_out_cnt,
        "on_leave_today_count": on_leave_cnt,
        "absent_or_unrecorded_today_count": absent_or_unrec_cnt,
        "by_employee": {str(r["employee_id"]): r for r in rows},
        "employees": rows,
    }


# ===========================================================================
# Auth, Rate Limit & Container Dependencies
# ===========================================================================

def get_container(request: Request) -> AppContainer:
    container: AppContainer = request.app.state.container
    return container


def get_principal(
    request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None
) -> Principal:
    authenticator: ApiKeyAuthenticator = request.app.state.authenticator
    return authenticator.authenticate(x_api_key)


def _context(principal: Principal, container: AppContainer) -> RequestContext:
    with container.uow_factory() as uow:
        company = uow.companies.get_by_code(principal.company_code)
    if company is None:
        raise AuthenticationError("API key is bound to an unknown company")
    return RequestContext(
        company=company, actor=principal.name, role=principal.role, request_id=request_id_var.get() or "n/a"
    )


def require_role(role: Role):  # type: ignore[no-untyped-def]
    def dependency(
        principal: Annotated[Principal, Depends(get_principal)],
        container: Annotated[AppContainer, Depends(get_container)],
    ) -> RequestContext:
        principal.require(role)
        return _context(principal, container)

    return dependency


def rate_limited(request: Request, principal: Annotated[Principal, Depends(get_principal)]) -> None:
    limiter: RateLimiter = request.app.state.rate_limiter
    limiter.check(principal.name)


def services(container: Annotated[AppContainer, Depends(get_container)]) -> Iterator[Services]:
    """One unit of work per request; routes commit explicitly when they write."""
    with container.uow_factory() as uow:
        yield container.services(uow)


Viewer = Annotated[RequestContext, Depends(require_role(Role.VIEWER))]
Manager = Annotated[RequestContext, Depends(require_role(Role.MANAGER))]
ServicesDep = Annotated[Services, Depends(services)]
ContainerDep = Annotated[AppContainer, Depends(get_container)]


def window_query(
    preset: Annotated[WindowPreset | None, Query(description="Execution window preset")] = None,
    start: Annotated[datetime | None, Query(description="Window start (ISO-8601 with offset)")] = None,
    deadline: Annotated[datetime | None, Query(description="Window end (ISO-8601 with offset)")] = None,
    working_days: Annotated[int | None, Query(ge=1, le=60)] = None,
) -> ExecutionWindowRequest | None:
    if preset is None and start is None and deadline is None:
        return ExecutionWindowRequest(preset=WindowPreset.NEXT_WORKING_DAYS, working_days=working_days)
    return ExecutionWindowRequest(preset=preset, start=start, deadline=deadline, working_days=working_days)


def as_of_query(
    as_of: Annotated[datetime | None, Query(description="Evaluation instant; defaults to now")] = None,
) -> datetime:
    if as_of is None:
        return datetime.now(UTC)
    if as_of.tzinfo is None:
        raise InputValidationError("as_of must include a timezone offset")
    return as_of


WindowDep = Annotated[ExecutionWindowRequest | None, Depends(window_query)]
AsOfDep = Annotated[datetime, Depends(as_of_query)]

# ===========================================================================
# Health & Readiness Routers
# ===========================================================================

health_router = APIRouter(tags=["health"])


@health_router.get("/health")
def health() -> dict[str, str]:
    """Liveness: the process is up. Does not touch dependencies."""
    return {"status": "ok"}


@health_router.get("/ready")
def ready(container: ContainerDep, check_llm: bool = False) -> JSONResponse:
    """Readiness: the database is reachable. The LLM is optional and only reported (never required)."""
    body: dict[str, Any] = {"database": "ok"}
    code = 200
    try:
        with container.uow_factory() as uow:
            uow.ping()
    except DataSourceUnavailableError:
        body["database"] = "unavailable"
        code = 503
    if container.llm is None:
        body["llm"] = {"configured": False}
    elif check_llm:
        h = container.llm.health_check()
        body["llm"] = {
            "configured": True,
            "provider": h.provider,
            "model": h.model,
            "ok": h.ok,
            "latency_ms": h.latency_ms,
            "detail": h.detail,
        }
    else:
        body["llm"] = {"configured": True, "provider": container.llm.name, "model": container.llm.model}
    body["status"] = "ready" if code == 200 else "not_ready"
    return JSONResponse(status_code=code, content=body)


# /api/v1/health/* (authenticated: these may call the LLM provider)
health_v1_router = APIRouter(prefix="/health", tags=["health"])


def _caps(c: ProviderCapabilities | None) -> dict[str, Any] | None:
    return asdict(c) if c is not None else None


@health_v1_router.get("/llm", response_model=LLMHealthOut)
async def llm_health(_: Viewer, container: ContainerDep, probe: bool = True) -> LLMHealthOut:
    """Provider reachability, configured model and capabilities (tool calling probed once and cached)."""
    llm = container.llm
    if llm is None:
        return LLMHealthOut(configured=False)
    h = await asyncio.to_thread(llm.health_check)
    caps = await asyncio.to_thread(llm.capabilities, probe=probe) if h.ok else llm.capabilities()
    return LLMHealthOut(
        configured=True,
        provider=h.provider,
        model=h.model,
        ok=h.ok,
        latency_ms=h.latency_ms,
        detail=h.detail,
        capabilities=_caps(caps),
    )


@health_v1_router.get("/agent", response_model=AgentHealthOut)
async def agent_health(_: Viewer, container: ContainerDep) -> AgentHealthOut:
    """Compiled graph, registered tools, resolved agent mode and checkpointer readiness."""
    runtime = runtime_for(container)
    decision = await asyncio.to_thread(runtime.mode)
    graph = runtime.graph_for(None).get_graph()
    store = runtime.checkpoints
    try:
        checkpoint_ok = bool(await store.async_saver()) if store.enabled else False
        checkpoint_detail = None
    except Exception as exc:  # report, never crash the health endpoint
        checkpoint_ok, checkpoint_detail = False, type(exc).__name__
    ok = checkpoint_ok or not store.enabled
    return AgentHealthOut(
        status="ok" if ok else "degraded",
        graph={
            "name": "sprintmatch_agent",
            "nodes": sorted(n for n in graph.nodes if not n.startswith("__")),
            "edges": len(graph.edges),
        },
        tools=list(TOOL_NAMES),
        agent_mode=decision.mode.value,
        agent_mode_reason=decision.reason,
        capabilities=_caps(decision.capabilities),
        checkpointer={
            "backend": store.backend,
            "schema": store.schema if store.backend == "postgres" else None,
            "ok": checkpoint_ok,
            "detail": checkpoint_detail,
            "retention_days": store.retention_days,
        },
        limits=asdict(runtime.limits),
    )


# ===========================================================================
# Agent Endpoints (/agent/*)
# ===========================================================================

agent_router = APIRouter(prefix="/agent", tags=["agent"])

_ERROR_STATUS = {
    "NOT_FOUND": 404,
    "INVALID_INPUT": 422,
    "DATABASE_UNAVAILABLE": 503,
    "CHECKPOINT_UNAVAILABLE": 503,
    "PROVIDER_UNAVAILABLE": 503,
    "TIMEOUT": 504,
}
IdempotencyKey = Annotated[
    str | None,
    Header(
        alias="Idempotency-Key",
        max_length=120,
        description="Repeat-safe key: a second request with the same key returns the stored result",
    ),
]


def recommendation_http(response: RecommendationResponse, success_code: int) -> JSONResponse:
    """Business outcomes (NEEDS_INPUT, NO_SUITABLE_CANDIDATE ...) are successful requests; FAILED maps by cause."""
    code = 200 if response.idempotent_replay else success_code
    if response.status == RecommendationStatus.FAILED:
        code = next((_ERROR_STATUS[e.code] for e in response.errors if e.code in _ERROR_STATUS), 500)
    return JSONResponse(status_code=code, content=response.model_dump(mode="json"))


_RESPONSES: dict[int | str, dict[str, object]] = {
    404: {"model": RecommendationResponse},
    422: {"model": ErrorResponse},
    503: {"model": RecommendationResponse},
}


@agent_router.post(
    "/recommend",
    response_model=RecommendationResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limited)],
    responses=_RESPONSES,
    summary="Run the LangGraph recommendation agent (async; never assigns automatically)",
)
async def recommend(
    body: RecommendationRequest, ctx: Manager, container: ContainerDep, idempotency_key: IdempotencyKey = None
) -> JSONResponse:
    result = await RecommendationService(container).acreate(ctx, body, idempotency_key=idempotency_key)
    return recommendation_http(result, status.HTTP_201_CREATED)


@agent_router.post(
    "/recommend/stream",
    dependencies=[Depends(rate_limited)],
    summary="Run the agent and stream node/tool progress as Server-Sent Events (graph.astream)",
    response_class=StreamingResponse,
)
async def recommend_stream(
    body: RecommendationRequest, ctx: Manager, container: ContainerDep
) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        async for event in RecommendationService(container).astream(ctx, body):
            yield sse(event)

    return StreamingResponse(events(), media_type="text/event-stream")


@agent_router.get("/runs/{run_id}", response_model=AgentRunOut)
def get_run(run_id: UUID, ctx: Viewer, container: ContainerDep) -> AgentRunOut:
    return AgentRunOut.from_stored(RecommendationService(container).get_run(ctx, run_id))


@agent_router.get("/runs/{run_id}/logs", response_model=list[NodeLogOut], summary="Node-level execution log")
def run_logs(run_id: UUID, ctx: Viewer, container: ContainerDep) -> list[NodeLogOut]:
    logs = RecommendationService(container).node_logs(ctx, run_id)
    return [NodeLogOut.from_entry(i, e) for i, e in enumerate(logs, start=1)]


@agent_router.get("/runs/{run_id}/tools", response_model=list[ToolExecutionOut], summary="Tool calls of the agent")
def run_tools(run_id: UUID, ctx: Viewer, container: ContainerDep) -> list[ToolExecutionOut]:
    return [
        ToolExecutionOut.from_record(r) for r in RecommendationService(container).tool_executions(ctx, run_id)
    ]


@agent_router.get("/runs/{run_id}/errors", response_model=list[RunErrorOut])
def run_errors(run_id: UUID, ctx: Viewer, container: ContainerDep) -> list[RunErrorOut]:
    return [RunErrorOut.from_record(r) for r in RecommendationService(container).run_errors(ctx, run_id)]


@agent_router.get("/runs/{run_id}/candidates", response_model=list[CandidateOut])
def run_candidates(run_id: UUID, ctx: Viewer, container: ContainerDep) -> list[CandidateOut]:
    return RecommendationService(container).candidates(ctx, run_id)


@agent_router.get(
    "/runs/{run_id}/checkpoints",
    response_model=list[CheckpointOut],
    summary="Sanitized LangGraph checkpoint history (no state values)",
)
def run_checkpoints(run_id: UUID, ctx: Viewer, container: ContainerDep) -> list[CheckpointOut]:
    return [CheckpointOut(**c) for c in RecommendationService(container).checkpoints(ctx, run_id)]


@agent_router.post(
    "/runs/{run_id}/retry",
    response_model=RecommendationResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limited)],
    responses={**_RESPONSES, 409: {"model": ErrorResponse}},
    summary="Resume a run from its checkpoint (or re-run a completed FAILED run as a new linked run)",
)
async def retry_run(run_id: UUID, ctx: Manager, container: ContainerDep) -> JSONResponse:
    result = await RecommendationService(container).aresume(ctx, run_id)
    return recommendation_http(result, status.HTTP_201_CREATED)

# ===========================================================================
# Recommendation Endpoints (/recommendations/*)
# ===========================================================================

recommendations_router = APIRouter(prefix="/recommendations", tags=["recommendations"])


@recommendations_router.post(
    "",
    response_model=RecommendationResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limited)],
    responses={
        404: {"model": RecommendationResponse},
        503: {"model": RecommendationResponse},
        422: {"model": ErrorResponse},
    },
    summary="Recommend an employee for a task via the LangGraph agent (never assigns automatically)",
)
async def create_recommendation(
    body: RecommendationRequest, ctx: Manager, container: ContainerDep, idempotency_key: IdempotencyKey = None
) -> JSONResponse:
    result = await RecommendationService(container).acreate(ctx, body, idempotency_key=idempotency_key)
    return recommendation_http(result, status.HTTP_201_CREATED)


@recommendations_router.get("/{recommendation_id}", response_model=RecommendationResponse)
def get_recommendation(
    recommendation_id: UUID, ctx: Viewer, container: ContainerDep
) -> RecommendationResponse:
    return RecommendationService(container).get(ctx, recommendation_id)


@recommendations_router.post(
    "/{recommendation_id}/revalidate",
    response_model=RecommendationResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limited)],
    summary="Re-evaluate the same task and window against current workforce data",
)
async def revalidate_recommendation(
    recommendation_id: UUID, ctx: Manager, container: ContainerDep, as_of: AsOfDep
) -> JSONResponse:
    result = await RecommendationService(container).arevalidate(ctx, recommendation_id, as_of=as_of)
    return recommendation_http(result, status.HTTP_201_CREATED)


@recommendations_router.get("/{recommendation_id}/candidates", response_model=list[CandidateOut])
def list_candidates(recommendation_id: UUID, ctx: Viewer, container: ContainerDep) -> list[CandidateOut]:
    return RecommendationService(container).candidates(ctx, recommendation_id)

# ===========================================================================
# Evaluation & Outcome Endpoints (/evaluation/*)
# ===========================================================================

evaluation_router = APIRouter(tags=["evaluation"])


@evaluation_router.post("/task-outcomes", response_model=CreatedOut, status_code=status.HTTP_201_CREATED)
def record_task_outcome(body: TaskOutcomeRequest, ctx: Manager, svc: ServicesDep) -> CreatedOut:
    outcome_id = svc.uow.performance.record_outcome(
        ctx.company.id,
        NewTaskOutcome(
            **body.model_dump(exclude={"reviewed_at"}), reviewed_at=body.reviewed_at or datetime.now(UTC)
        ),
    )
    svc.uow.audit.record(ctx.company.id, ctx.actor, "task_outcome.recorded", "task_outcome", str(outcome_id))
    svc.uow.commit()
    return CreatedOut(id=outcome_id)


@evaluation_router.get("/evaluation/metrics", response_model=EvaluationSummary)
@evaluation_router.get("/evaluation/summary", response_model=EvaluationSummary)
def evaluation_summary(ctx: Viewer, svc: ServicesDep) -> EvaluationSummary:
    return svc.uow.performance.evaluation_summary(ctx.company.id)

# ===========================================================================
# Employee Endpoints (/employees/*)
# ===========================================================================

employees_router = APIRouter(prefix="/employees", tags=["employees"])


class EmployeeUpdate(BaseModel):
    full_name: str | None = Field(default=None, max_length=200)
    job_title: str | None = Field(default=None, max_length=120)
    experience_years: float | None = Field(default=None, ge=0, le=50)
    employment_status: EmploymentStatus | None = None
    email: str | None = Field(default=None, max_length=254)


@employees_router.get("", response_model=EmployeePage)
def list_employees(
    ctx: Viewer,
    svc: ServicesDep,
    status: EmploymentStatus | None = None,
    department_id: UUID | None = None,
    skill: Annotated[str | None, Query(max_length=100)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> EmployeePage:
    page = svc.employees.list_employees(
        ctx.company, status=status, department_id=department_id, skill=skill, limit=limit, offset=offset
    )
    return EmployeePage(items=list(page.items), total=page.total, limit=page.limit, offset=page.offset)


@employees_router.get("/{employee_id}", response_model=Employee)
def get_employee(employee_id: UUID, ctx: Viewer, svc: ServicesDep) -> Employee:
    return svc.employees.get(ctx.company, employee_id)


@employees_router.get("/{employee_id}/profile", response_model=EmployeeProfile)
def get_employee_profile_endpoint(
    employee_id: UUID, ctx: Viewer, svc: ServicesDep
) -> EmployeeProfile:
    return svc.employees.get_profile(ctx.company, employee_id)


@employees_router.get("/{employee_id}/360", response_model=Employee360Out)
def get_employee_360(
    employee_id: UUID, ctx: Viewer, svc: ServicesDep, window: WindowDep, as_of: AsOfDep
) -> Employee360Out:
    resolved, _ = svc.workforce.resolve_window(ctx.company, as_of, window)
    data = svc.employees.get_360(ctx.company, employee_id, as_of=as_of, window=resolved)
    today_att = _attendance_snapshot(
        getattr(data.availability, "today_attendance", None), as_of=as_of
    )
    raw_recent = getattr(data, "recent_attendance", ()) or ()
    today_date = today_att.work_date if today_att is not None else as_of.date()
    recent_att = [
        snap
        for r in raw_recent
        if (
            snap := _attendance_snapshot(
                r, as_of=as_of if getattr(r, "work_date", None) == today_date else None
            )
        )
        is not None
    ]
    return Employee360Out(
        data=data,
        window=resolved,
        today_attendance=today_att,
        recent_attendance=recent_att,
    )


@employees_router.get("/{employee_id}/availability", response_model=AvailabilityOut)
def get_employee_availability(
    employee_id: UUID, ctx: Viewer, svc: ServicesDep, window: WindowDep, as_of: AsOfDep
) -> AvailabilityOut:
    resolved, _ = svc.workforce.resolve_window(ctx.company, as_of, window)
    employee = svc.employees.get(ctx.company, employee_id)
    avail = svc.employees.availability(ctx.company, employee_id, resolved, as_of)
    return AvailabilityOut(
        employee_id=employee_id,
        employee_code=employee.employee_code,
        full_name=employee.full_name,
        availability=avail,
        today_attendance=_attendance_snapshot(
            getattr(avail, "today_attendance", None), as_of=as_of
        ),
    )


@employees_router.get("/{employee_id}/performance", response_model=PerformanceOut)
def get_employee_performance(employee_id: UUID, ctx: Viewer, svc: ServicesDep) -> PerformanceOut:
    perf = svc.employees.performance(ctx.company, employee_id)
    return PerformanceOut(summary=perf.summary, outcome_count=len(perf.outcomes))


@employees_router.patch("/{employee_id}", response_model=Employee)
def update_employee(
    employee_id: UUID,
    body: EmployeeUpdate,
    ctx: Manager,
    svc: ServicesDep,
) -> Employee:
    return svc.employees.update_employee(
        ctx.company,
        employee_id,
        full_name=body.full_name,
        job_title=body.job_title,
        experience_years=body.experience_years,
        employment_status=body.employment_status,
        email=body.email,
    )

# ===========================================================================
# Task Endpoints (/tasks/*)
# ===========================================================================

tasks_router = APIRouter(prefix="/tasks", tags=["tasks"])


def _db_session(svc: Services) -> Session:
    if not isinstance(svc.uow, SqlAlchemyUnitOfWork):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Task write operations require the native SQLAlchemy database adapter.",
        )
    return svc.uow.session


class TaskAssignRequest(BaseModel):
    employee_id: UUID
    task_code: str
    title: str
    description: str | None = None
    estimated_hours: float = 16.0
    allocated_hours: float | None = None
    priority: str = "high"
    complexity: str = "medium"
    task_id: UUID | None = None
    previous_employee_id: UUID | None = None
    planned_start: datetime | None = None
    deadline: datetime | None = None
    as_of: datetime | None = None
    required_skills: list[str] = Field(default_factory=list)
    project_id: UUID | None = None
    sprint_id: UUID | None = None
    proposed_slots: list[ScheduleSlotInput] | None = None


class TaskUnassignRequest(BaseModel):
    task_code: str | None = None
    task_id: UUID | None = None
    employee_id: UUID | None = None


@tasks_router.get("/assigned")
def list_assigned_tasks(
    ctx: Viewer,
    svc: ServicesDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> list[dict[str, Any]]:
    """Return tasks that have an active, planned or completed employee assignment."""
    if not isinstance(svc.uow, SqlAlchemyUnitOfWork):
        list_fn = getattr(svc.uow.tasks, "list_assigned_tasks_adaptive", None)
        if not callable(list_fn):
            return []
        adaptive_rows = list_fn(ctx.company.id, limit=limit)
        normalized: list[dict[str, Any]] = []
        for raw in adaptive_rows or []:
            row = dict(raw)
            row.setdefault("task_status", row.get("status") or "IN_PROGRESS")
            row.setdefault("assignment_status", "ACTIVE")
            row.setdefault("remaining_estimated_hours", row.get("remaining_hours"))
            row.setdefault("is_blocked", False)
            row.setdefault("progress_percent", 0)
            row.setdefault("scheduled_slots", [])
            normalized.append(row)
        return normalized
    session = _db_session(svc)
    query = text("""
        SELECT
            a.id AS assignment_id,
            t.id AS task_id,
            t.task_code,
            t.title,
            t.description,
            t.status AS task_status,
            t.priority,
            t.estimated_hours,
            COALESCE(a.progress_percent, t.progress_percent, 0) AS progress_percent,
            COALESCE(a.remaining_estimated_hours, t.remaining_estimated_hours) AS remaining_estimated_hours,
            t.is_blocked,
            t.blocker_reason,
            t.deadline,
            a.planned_start,
            a.planned_end,
            p.name AS project_name,
            a.assignment_status,
            a.allocated_hours,
            e.id AS employee_id,
            e.employee_code,
            e.full_name AS employee_name,
            e.job_title,
            d.name AS department_name,
            tm.name AS team_name
        FROM task_assignments a
        JOIN tasks t ON t.id = a.task_id
        JOIN employees e ON e.id = a.employee_id
        LEFT JOIN departments d ON d.id = e.department_id
        LEFT JOIN teams tm ON tm.id = e.team_id
        LEFT JOIN projects p ON p.id = t.project_id
        WHERE t.company_id = :company_id
          AND a.assignment_status != 'CANCELLED'
        ORDER BY a.assigned_at DESC
        LIMIT :limit;
    """)
    rows = session.execute(query, {"company_id": ctx.company.id, "limit": limit}).mappings().all()
    assignment_ids = [r["assignment_id"] for r in rows]
    slots_by_assign: dict[UUID, list[dict[str, Any]]] = defaultdict(list)
    if assignment_ids:
        slot_rows = session.execute(
            select(TaskScheduleSlotModel)
            .where(TaskScheduleSlotModel.assignment_id.in_(assignment_ids))
            .order_by(TaskScheduleSlotModel.assignment_id, TaskScheduleSlotModel.slot_index)
        ).scalars()
        for sl in slot_rows:
            slots_by_assign[sl.assignment_id].append(
                {
                    "slot_index": sl.slot_index,
                    "start": sl.slot_start.isoformat(),
                    "end": sl.slot_end.isoformat(),
                    "net_hours": float(sl.net_hours),
                    "slot_status": sl.slot_status,
                }
            )
    results = []
    for r in rows:
        d = dict(r)
        aid = d.pop("assignment_id")
        d["task_id"] = str(d["task_id"])
        d["employee_id"] = str(d["employee_id"])
        d["progress_percent"] = int(d.get("progress_percent") or 0)
        d["is_blocked"] = bool(d.get("is_blocked") or False)
        for num_key in ("estimated_hours", "remaining_estimated_hours", "allocated_hours"):
            if d.get(num_key) is not None:
                d[num_key] = float(d[num_key])
        d["scheduled_slots"] = slots_by_assign.get(aid, [])
        results.append(d)
    return results


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _resolve_assign_window(
    body: TaskAssignRequest,
    ctx: RequestContext,
    svc: Services,
    now: datetime,
) -> tuple[datetime, datetime, ExecutionWindow]:
    """Resolve the evaluation window for assignment, matching the recommendation engine's default horizon."""
    if body.deadline is not None:
        task_start = _as_utc(body.planned_start) if body.planned_start is not None else now
        task_end = _as_utc(body.deadline)
        if task_end <= task_start:
            task_end = task_start + timedelta(days=1)
        return task_start, task_end, ExecutionWindow(start=task_start, end=task_end, preset=WindowPreset.EXPLICIT)

    anchor = (
        max(now, _as_utc(body.planned_start)) if body.planned_start is not None else now
    )
    default_win, _ = svc.workforce.resolve_window(
        ctx.company,
        anchor,
        sprint_id=body.sprint_id,
    )
    task_start = (
        _as_utc(body.planned_start) if body.planned_start is not None else _as_utc(default_win.start)
    )
    task_end = _as_utc(default_win.end)
    if body.proposed_slots:
        slot_min = min(_as_utc(s.start) for s in body.proposed_slots)
        slot_max = max(_as_utc(s.end) for s in body.proposed_slots)
        if body.planned_start is None:
            task_start = min(task_start, slot_min)
        task_end = max(task_end, slot_max)
    if task_end <= task_start:
        task_end = task_start + timedelta(days=1)
    preset = (
        default_win.preset
        if (body.planned_start is None and not body.proposed_slots)
        else WindowPreset.EXPLICIT
    )
    return task_start, task_end, ExecutionWindow(start=task_start, end=task_end, preset=preset)


def _format_leave_window(leave: Any) -> str:
    start_d = _as_utc(leave.start_at).date().isoformat()
    end_d = _as_utc(leave.end_at).date().isoformat()
    return f"{start_d} to {end_d}" if end_d != start_d else start_d


def _validate_leave_and_capacity(
    *,
    employee_name: str,
    employee_tz: str,
    task_start: datetime,
    task_end: datetime,
    estimated_hours: float,
    avail: Any,
    approved_leaves: list[Any],
    proposed_slots: list[ScheduleSlotInput] | None,
) -> datetime:
    """Validate Rule 7 (leave + capacity) consistently with WorkforceCalculator.

    Allows partial-window approved leave when the employee remains available with enough
    non-leave free capacity (or non-leave proposed slots), shifting ``planned_start`` off
    the leave day onto the first proposed slot or first free working block.
    """
    start_utc = _as_utc(task_start)
    end_utc = _as_utc(task_end)
    overlapping_leaves = sorted(
        (
            lv
            for lv in approved_leaves
            if _as_utc(lv.start_at) < end_utc and _as_utc(lv.end_at) > start_utc
        ),
        key=lambda lv: _as_utc(lv.start_at),
    )

    if avail is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Assignment rejected: Unable to verify availability for {employee_name}.",
        )

    if proposed_slots:
        for slot in proposed_slots:
            s_start = _as_utc(slot.start)
            s_end = _as_utc(slot.end)
            hit = next(
                (
                    lv
                    for lv in approved_leaves
                    if _as_utc(lv.start_at) < s_end and _as_utc(lv.end_at) > s_start
                ),
                None,
            )
            if hit is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=(
                        f"Assignment rejected: Proposed schedule slot overlaps Employee {employee_name}'s "
                        f"approved leave ({hit.leave_type.value}, {_format_leave_window(hit)})."
                    ),
                )

    if avail.fully_on_leave or avail.status == AvailabilityStatus.UNAVAILABLE:
        if overlapping_leaves:
            lv = overlapping_leaves[0]
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Assignment rejected: Employee {employee_name} is on approved leave "
                    f"({lv.leave_type.value}, {_format_leave_window(lv)}) during this task window "
                    f"and is unavailable."
                ),
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Assignment rejected: Employee {employee_name} is unavailable during this task window.",
        )

    free_capacity = avail.available_capacity_hours
    if proposed_slots:
        slotted_hours = sum(s.net_hours for s in proposed_slots)
        if slotted_hours + 1e-6 < estimated_hours:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Assignment rejected: Proposed schedule slots provide {slotted_hours:.1f}h, "
                    f"less than required {estimated_hours:.1f}h."
                ),
            )
        if (
            avail.has_schedule
            and overlapping_leaves
            and avail.available_working_hours + 1e-6 < estimated_hours
        ):
            lv = overlapping_leaves[0]
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Assignment rejected: Employee {employee_name} is on approved leave "
                    f"({lv.leave_type.value}, {_format_leave_window(lv)}) leaving insufficient "
                    f"working hours ({avail.available_working_hours:.1f}h available, task requires {estimated_hours:.1f}h)."
                ),
            )
    elif free_capacity + 1e-6 < estimated_hours:
        if overlapping_leaves and avail.leave_hours > 0:
            lv = overlapping_leaves[0]
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Assignment rejected: Employee {employee_name} is on approved leave "
                    f"({lv.leave_type.value}, {_format_leave_window(lv)}) leaving insufficient "
                    f"available capacity ({free_capacity:.1f}h free in window, task requires {estimated_hours:.1f}h)."
                ),
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Assignment rejected: Employee {employee_name} has insufficient available capacity "
                f"({free_capacity:.1f}h free in window, task requires {estimated_hours:.1f}h)."
            ),
        )

    if not overlapping_leaves:
        return task_start

    tz = _safe_zoneinfo(employee_tz)
    start_local_date = start_utc.astimezone(tz).date()
    leave_hits_start = any(
        _as_utc(lv.start_at) <= start_utc < _as_utc(lv.end_at)
        or (
            _as_utc(lv.start_at).astimezone(tz).date()
            <= start_local_date
            <= (_as_utc(lv.end_at) - timedelta(microseconds=1)).astimezone(tz).date()
        )
        for lv in overlapping_leaves
    )
    if not leave_hits_start:
        return task_start
    if proposed_slots:
        return min(_as_utc(s.start) for s in proposed_slots)
    if avail.free_blocks:
        return _as_utc(avail.free_blocks[0].start)
    covering_ends = [
        _as_utc(lv.end_at)
        for lv in overlapping_leaves
        if _as_utc(lv.start_at) <= start_utc < _as_utc(lv.end_at)
    ]
    return max(covering_ends) if covering_ends else task_start


def _assign_task_adaptive(
    body: TaskAssignRequest,
    ctx: RequestContext,
    svc: Services,
    container: AppContainer | None = None,
) -> AssignTaskResponse:
    """Adapter-agnostic Rule 7 validation + adaptive PostgreSQL task assignment."""
    now = _as_utc(body.as_of or now_utc())
    task_start, task_end, eval_window = _resolve_assign_window(body, ctx, svc, now)

    profiles = svc.uow.employees.get_profiles(ctx.company.id, [body.employee_id])
    profile = profiles.get(body.employee_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Employee record not found in database.")
    employee = profile.employee

    if employee.employment_status != EmploymentStatus.ACTIVE:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Assignment rejected: Employee {employee.full_name} is inactive ({employee.employment_status.value}).",
        )

    wf_data, holidays = svc.workforce.workforce_data(ctx.company, [body.employee_id], eval_window, now)
    avail = svc.workforce.calculate(wf_data, eval_window, now, holidays).get(body.employee_id)
    emp_wf = wf_data.get(body.employee_id)
    approved_leaves = [
        lv for lv in (emp_wf.leaves if emp_wf is not None else ()) if lv.status == LeaveStatus.APPROVED
    ]
    effective_planned_start = _validate_leave_and_capacity(
        employee_name=employee.full_name,
        employee_tz=employee.timezone or ctx.company.timezone,
        task_start=task_start,
        task_end=task_end,
        estimated_hours=body.estimated_hours,
        avail=avail,
        approved_leaves=approved_leaves,
        proposed_slots=body.proposed_slots,
    )

    assign_fn = getattr(svc.uow.tasks, "assign_task_adaptive", None)
    if not callable(assign_fn):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Connected database adapter does not support task assignment writes.",
        )

    alloc_hours = float(body.allocated_hours if body.allocated_hours is not None else body.estimated_hours)
    try:
        persisted = assign_fn(
            company_id=ctx.company.id,
            employee_id=body.employee_id,
            title=body.title,
            description=body.description,
            estimated_hours=body.estimated_hours,
            priority=body.priority,
            complexity=body.complexity,
            task_id=body.task_id,
            task_code=body.task_code,
            previous_employee_id=body.previous_employee_id,
            planned_start=effective_planned_start,
            deadline=task_end,
            allocated_hours=alloc_hours,
            as_of=now,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ReadOnlySourceError as exc:
        raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=str(exc)) from exc

    persisted_code = str(persisted.get("task_code") or body.task_code)
    persisted_id = str(persisted.get("task_id") or (body.task_id or ""))
    persisted_title = str(persisted.get("title") or body.title)
    assigned_at_iso = str(persisted.get("assigned_at") or now.isoformat())
    reassigned_from_id = persisted.get("reassigned_from_employee_id")
    reassigned_from_name = persisted.get("reassigned_from_employee_name")
    persisted_slots = [
        {
            "slot_index": idx,
            "start": (slot.start if slot.start.tzinfo else slot.start.replace(tzinfo=UTC)).isoformat(),
            "end": (slot.end if slot.end.tzinfo else slot.end.replace(tzinfo=UTC)).isoformat(),
            "net_hours": round(float(slot.net_hours), 2),
            "slot_status": "PLANNED",
        }
        for idx, slot in enumerate(
            sorted(body.proposed_slots or [], key=lambda s: (s.slot_index, s.start))
        )
    ]

    with contextlib.suppress(Exception):
        svc.uow.audit.record(
            ctx.company.id,
            ctx.actor,
            "task.reassigned" if reassigned_from_id else "task.assigned",
            "task",
            persisted_id or persisted_code,
            {
                "employee_id": str(body.employee_id),
                "reassigned_from_employee_id": reassigned_from_id,
                "task_code": persisted_code,
                "adapter": "adaptive",
            },
        )

    git_tracking: dict[str, Any] | None = None
    try:
        from app.routes_git import record_agent_assignment

        git_tracking = record_agent_assignment(
            container,
            task_id=persisted_id or None,
            task_code=persisted_code,
            title=persisted_title,
            description=body.description,
            employee_id=employee.id,
            employee_name=employee.full_name,
            priority=body.priority,
            complexity=body.complexity,
            estimated_hours=body.estimated_hours,
            deadline=task_end,
            reassigned_from_employee_id=reassigned_from_id,
            reassigned_from_employee_name=reassigned_from_name,
        )
    except Exception as exc:
        logger.warning("Git assignment hook skipped for %s: %s", persisted_code, exc)

    msg = (
        f"Task {persisted_code} reassigned from {reassigned_from_name or reassigned_from_id} to {employee.full_name}"
        if reassigned_from_id
        else f"Task {persisted_code} successfully assigned to {employee.full_name}"
    )
    return AssignTaskResponse(
        status="success",
        message=msg,
        assignment=AssignedTaskDetailOut(
            task_id=persisted_id,
            task_code=persisted_code,
            title=persisted_title,
            employee_id=str(employee.id),
            employee_code=employee.employee_code,
            employee_name=employee.full_name,
            job_title=employee.job_title,
            assigned_at=assigned_at_iso,
            allocated_hours=alloc_hours,
            assignment_status="ACTIVE",
            scheduled_slots=persisted_slots,
        ),
        reassigned_from_employee_id=reassigned_from_id,
        reassigned_from_employee_name=reassigned_from_name,
        git_tracking=git_tracking,
    )


@tasks_router.post("/assign", response_model=AssignTaskResponse, status_code=status.HTTP_200_OK)
def assign_task_to_employee(
    body: TaskAssignRequest,
    ctx: Manager,
    svc: ServicesDep,
    container: ContainerDep = None,  # type: ignore[assignment]
) -> AssignTaskResponse:
    """Validate employment status, leave, capacity, and skills before persisting a task assignment."""
    if not isinstance(svc.uow, SqlAlchemyUnitOfWork):
        return _assign_task_adaptive(body, ctx, svc, container=container)
    session = _db_session(svc)
    now = _as_utc(body.as_of or now_utc())
    task_start, task_end, eval_window = _resolve_assign_window(body, ctx, svc, now)

    # Re-fetch employee from real database
    employee = (
        session.query(EmployeeModel)
        .filter(
            EmployeeModel.id == body.employee_id,
            EmployeeModel.company_id == ctx.company.id,
        )
        .first()
    )
    if not employee:
        raise HTTPException(status_code=404, detail="Employee record not found in database.")

    if employee.employment_status != EmploymentStatus.ACTIVE:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Assignment rejected: Employee {employee.full_name} is inactive ({employee.employment_status.value}).",
        )

    commitments = (
        session.query(EmployeeCommitmentModel)
        .filter(
            EmployeeCommitmentModel.employee_id == body.employee_id,
            EmployeeCommitmentModel.start_at < task_end,
            EmployeeCommitmentModel.end_at > task_start,
        )
        .all()
    )
    comm_hours = sum(float(c.hours or 0.0) for c in commitments)

    if comm_hours >= 100.0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Assignment rejected: Employee {employee.full_name} is currently BUSY and fully committed "
                f"({comm_hours:.1f}h total commitments). Available capacity is 0.0h."
            ),
        )

    wf_data, holidays = svc.workforce.workforce_data(ctx.company, [body.employee_id], eval_window, now)
    avail = svc.workforce.calculate(wf_data, eval_window, now, holidays).get(body.employee_id)
    emp_wf = wf_data.get(body.employee_id)
    approved_leaves = [
        lv for lv in (emp_wf.leaves if emp_wf is not None else ()) if lv.status == LeaveStatus.APPROVED
    ]
    effective_planned_start = _validate_leave_and_capacity(
        employee_name=employee.full_name,
        employee_tz=employee.timezone or ctx.company.timezone,
        task_start=task_start,
        task_end=task_end,
        estimated_hours=body.estimated_hours,
        avail=avail,
        approved_leaves=approved_leaves,
        proposed_slots=body.proposed_slots,
    )

    if body.required_skills:
        emp_skills = (
            session.query(EmployeeSkillModel, SkillModel)
            .join(SkillModel, SkillModel.id == EmployeeSkillModel.skill_id)
            .filter(EmployeeSkillModel.employee_id == body.employee_id)
            .all()
        )
        emp_skill_names = {s.name.lower() for _, s in emp_skills}
        missing = [r for r in body.required_skills if r.lower() not in emp_skill_names]
        if missing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Assignment rejected: Employee {employee.full_name} lacks required skill(s): {', '.join(missing)}.",
            )

    task = None
    if body.task_id is not None:
        task = (
            session.query(TaskModel)
            .filter(
                TaskModel.company_id == ctx.company.id,
                TaskModel.id == body.task_id,
            )
            .first()
        )
    if task is None and body.task_code:
        task = (
            session.query(TaskModel)
            .filter(
                TaskModel.company_id == ctx.company.id,
                TaskModel.task_code == body.task_code,
            )
            .first()
        )

    try:
        priority_enum = TaskPriority(body.priority.lower())
    except (ValueError, AttributeError):
        priority_enum = TaskPriority.HIGH

    try:
        complexity_enum = TaskComplexity(body.complexity.lower())
    except (ValueError, AttributeError):
        complexity_enum = TaskComplexity.MEDIUM

    alloc_hours = float(body.allocated_hours if body.allocated_hours is not None else body.estimated_hours)
    reassigned_from_id: str | None = None
    reassigned_from_name: str | None = None

    if not task:
        task = TaskModel(
            company_id=ctx.company.id,
            task_code=body.task_code,
            title=body.title,
            description=body.description,
            complexity=complexity_enum,
            priority=priority_enum,
            status=TaskStatus.IN_PROGRESS,
            estimated_hours=body.estimated_hours,
            remaining_estimated_hours=alloc_hours,
            planned_start=effective_planned_start,
            deadline=task_end,
            project_id=body.project_id,
            sprint_id=body.sprint_id,
            started_at=now,
            last_progress_at=now,
        )
        session.add(task)
        session.flush()
    else:
        task.status = TaskStatus.IN_PROGRESS
        task.remaining_estimated_hours = alloc_hours
        task.planned_start = effective_planned_start
        task.deadline = task_end
        task.started_at = task.started_at or now
        task.last_progress_at = now

        prev_q = (
            session.query(TaskAssignmentModel)
            .filter(
                TaskAssignmentModel.task_id == task.id,
                TaskAssignmentModel.employee_id != body.employee_id,
                TaskAssignmentModel.assignment_status.in_(
                    (AssignmentStatus.ACTIVE, AssignmentStatus.PLANNED)
                ),
            )
            .order_by(TaskAssignmentModel.assigned_at.desc())
        )
        if body.previous_employee_id is not None and body.previous_employee_id != body.employee_id:
            prev_q = prev_q.filter(TaskAssignmentModel.employee_id == body.previous_employee_id)
        prev_assignments = prev_q.all()
        if prev_assignments:
            first_prev = prev_assignments[0]
            reassigned_from_id = str(first_prev.employee_id)
            prev_emp = (
                session.query(EmployeeModel)
                .filter(
                    EmployeeModel.id == first_prev.employee_id,
                    EmployeeModel.company_id == ctx.company.id,
                )
                .first()
            )
            reassigned_from_name = prev_emp.full_name if prev_emp is not None else None
            prev_assign_ids = [pa.id for pa in prev_assignments]
            prev_emp_ids = [pa.employee_id for pa in prev_assignments]
            for pa in prev_assignments:
                pa.assignment_status = AssignmentStatus.CANCELLED
                pa.remaining_estimated_hours = 0.0
            session.query(TaskScheduleSlotModel).filter(
                TaskScheduleSlotModel.assignment_id.in_(prev_assign_ids)
            ).delete(synchronize_session=False)
            session.query(EmployeeCommitmentModel).filter(
                EmployeeCommitmentModel.employee_id.in_(prev_emp_ids),
                EmployeeCommitmentModel.title == f"Assigned: {task.task_code}",
            ).delete(synchronize_session=False)

    assignment = (
        session.query(TaskAssignmentModel)
        .filter(
            TaskAssignmentModel.task_id == task.id,
            TaskAssignmentModel.employee_id == body.employee_id,
        )
        .first()
    )

    if not assignment:
        assignment = TaskAssignmentModel(
            task_id=task.id,
            employee_id=body.employee_id,
            assignment_status=AssignmentStatus.ACTIVE,
            planned_start=effective_planned_start,
            planned_end=task_end,
            allocated_hours=alloc_hours,
            remaining_estimated_hours=alloc_hours,
            assigned_at=now,
            started_at=now,
            last_progress_at=now,
        )
        session.add(assignment)
    else:
        assignment.assignment_status = AssignmentStatus.ACTIVE
        assignment.planned_start = effective_planned_start
        assignment.planned_end = task_end
        assignment.allocated_hours = alloc_hours
        assignment.remaining_estimated_hours = alloc_hours
        assignment.assigned_at = now
        assignment.started_at = assignment.started_at or now
        assignment.last_progress_at = now
    session.flush()

    session.query(TaskScheduleSlotModel).filter(
        TaskScheduleSlotModel.assignment_id == assignment.id
    ).delete(synchronize_session=False)

    persisted_slots: list[dict[str, Any]] = []
    if body.proposed_slots:
        for idx, slot in enumerate(sorted(body.proposed_slots, key=lambda s: (s.slot_index, s.start))):
            slot_start = slot.start if slot.start.tzinfo else slot.start.replace(tzinfo=UTC)
            slot_end = slot.end if slot.end.tzinfo else slot.end.replace(tzinfo=UTC)
            row = TaskScheduleSlotModel(
                assignment_id=assignment.id,
                task_id=task.id,
                employee_id=body.employee_id,
                slot_index=idx,
                slot_start=slot_start,
                slot_end=slot_end,
                net_hours=Decimal(str(round(slot.net_hours, 2))),
                slot_status="PLANNED",
            )
            session.add(row)
            persisted_slots.append(
                {
                    "slot_index": idx,
                    "start": slot_start.isoformat(),
                    "end": slot_end.isoformat(),
                    "net_hours": round(float(slot.net_hours), 2),
                    "slot_status": "PLANNED",
                }
            )

    svc.uow.audit.record(
        ctx.company.id,
        ctx.actor,
        "task.reassigned" if reassigned_from_id else "task.assigned",
        "task",
        str(task.id),
        {
            "employee_id": str(body.employee_id),
            "reassigned_from_employee_id": reassigned_from_id,
            "task_code": task.task_code,
            "scheduled_slots": len(persisted_slots),
        },
    )
    svc.uow.commit()

    git_tracking: dict[str, Any] | None = None
    try:
        from app.routes_git import record_agent_assignment

        git_tracking = record_agent_assignment(
            container,
            task_id=task.id,
            task_code=task.task_code,
            title=task.title,
            description=task.description,
            employee_id=employee.id,
            employee_name=employee.full_name,
            priority=body.priority,
            complexity=body.complexity,
            estimated_hours=body.estimated_hours,
            deadline=task_end,
            reassigned_from_employee_id=reassigned_from_id,
            reassigned_from_employee_name=reassigned_from_name,
        )
    except Exception as exc:
        logger.warning("Git assignment hook skipped for %s: %s", task.task_code, exc)

    msg = (
        f"Task {task.task_code} reassigned from {reassigned_from_name or reassigned_from_id} to {employee.full_name}"
        if reassigned_from_id
        else f"Task {task.task_code} successfully assigned to {employee.full_name}"
    )
    return AssignTaskResponse(
        status="success",
        message=msg,
        assignment=AssignedTaskDetailOut(
            task_id=str(task.id),
            task_code=task.task_code,
            title=task.title,
            employee_id=str(employee.id),
            employee_code=employee.employee_code,
            employee_name=employee.full_name,
            job_title=employee.job_title,
            assigned_at=now.isoformat(),
            allocated_hours=alloc_hours,
            assignment_status="ACTIVE",
            scheduled_slots=persisted_slots,
        ),
        reassigned_from_employee_id=reassigned_from_id,
        reassigned_from_employee_name=reassigned_from_name,
        git_tracking=git_tracking,
    )


@tasks_router.post("/unassign", status_code=status.HTTP_200_OK)
def unassign_task_from_employee(
    body: TaskUnassignRequest,
    ctx: Manager,
    svc: ServicesDep,
    container: ContainerDep = None,  # type: ignore[assignment]
) -> dict[str, Any]:
    if not isinstance(svc.uow, SqlAlchemyUnitOfWork):
        unassign_fn = getattr(svc.uow.tasks, "unassign_task_adaptive", None)
        if not callable(unassign_fn):
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Connected database adapter does not support task unassignment writes.",
            )
        resolved_task_id: UUID | None = body.task_id
        if resolved_task_id is None and body.task_code:
            with contextlib.suppress(ValueError):
                resolved_task_id = UUID(body.task_code)
            if resolved_task_id is None:
                found_task = svc.uow.tasks.get_task_by_code(ctx.company.id, body.task_code)
                if found_task is not None:
                    resolved_task_id = found_task.id
            if resolved_task_id is None:
                list_fn = getattr(svc.uow.tasks, "list_assigned_tasks_adaptive", None)
                if callable(list_fn):
                    for item in list_fn(ctx.company.id, limit=200) or []:
                        if str(item.get("task_code") or "") == body.task_code:
                            with contextlib.suppress(ValueError, TypeError):
                                resolved_task_id = UUID(str(item["task_id"]))
                            break
        if resolved_task_id is None:
            raise HTTPException(status_code=404, detail="Task not found")
        try:
            res = unassign_fn(
                company_id=ctx.company.id,
                task_id=resolved_task_id,
                employee_id=body.employee_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ReadOnlySourceError as exc:
            raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=str(exc)) from exc
        label = body.task_code or str(resolved_task_id)
        payload: dict[str, Any] = {
            "status": "success",
            "message": f"Task {label} unassigned successfully",
            "task_id": str(resolved_task_id),
        }
        if isinstance(res, dict):
            payload.update({k: v for k, v in res.items() if k != "status"})
        try:
            from app.routes_git import record_agent_unassignment

            record_agent_unassignment(
                container,
                task_id=resolved_task_id,
                task_code=body.task_code,
            )
        except Exception as exc:
            logger.warning("Git unassign hook skipped for %s: %s", label, exc)
        return payload

    session = _db_session(svc)
    task = None
    if body.task_id is not None:
        task = (
            session.query(TaskModel)
            .filter(
                TaskModel.company_id == ctx.company.id,
                TaskModel.id == body.task_id,
            )
            .first()
        )
    if task is None and body.task_code:
        task = (
            session.query(TaskModel)
            .filter(
                TaskModel.company_id == ctx.company.id,
                TaskModel.task_code == body.task_code,
            )
            .first()
        )
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    assignments = session.query(TaskAssignmentModel).filter(TaskAssignmentModel.task_id == task.id)
    if body.employee_id:
        assignments = assignments.filter(TaskAssignmentModel.employee_id == body.employee_id)
    assignment_rows = assignments.all()
    emp_ids = [body.employee_id] if body.employee_id else [a.employee_id for a in assignment_rows]
    for a in assignment_rows:
        session.delete(a)

    if emp_ids:
        session.query(EmployeeCommitmentModel).filter(
            EmployeeCommitmentModel.employee_id.in_(emp_ids),
            EmployeeCommitmentModel.title == f"Assigned: {task.task_code}",
        ).delete(synchronize_session=False)
        auto_emps = [
            row[0]
            for row in session.query(TaskOutcomeModel.employee_id)
            .filter(
                TaskOutcomeModel.task_id == task.id,
                TaskOutcomeModel.employee_id.in_(emp_ids),
                TaskOutcomeModel.quality_score.is_(None),
                TaskOutcomeModel.reviewer_id.is_(None),
            )
            .all()
        ]
        if auto_emps:
            session.query(TaskOutcomeModel).filter(
                TaskOutcomeModel.task_id == task.id,
                TaskOutcomeModel.employee_id.in_(auto_emps),
                TaskOutcomeModel.quality_score.is_(None),
                TaskOutcomeModel.reviewer_id.is_(None),
            ).delete(synchronize_session=False)
            es_ids = [
                row[0]
                for row in session.query(EmployeeSkillModel.id)
                .filter(EmployeeSkillModel.employee_id.in_(auto_emps))
                .all()
            ]
            if es_ids:
                session.query(EmployeeSkillEvidenceModel).filter(
                    EmployeeSkillEvidenceModel.task_id == task.id,
                    EmployeeSkillEvidenceModel.employee_skill_id.in_(es_ids),
                    EmployeeSkillEvidenceModel.evidence_type == EvidenceType.TASK_OUTCOME,
                ).delete(synchronize_session=False)

    task.status = TaskStatus.TODO
    svc.uow.audit.record(
        ctx.company.id,
        ctx.actor,
        "task.unassigned",
        "task",
        str(task.id),
        {"task_code": body.task_code},
    )
    svc.uow.commit()
    try:
        from app.routes_git import record_agent_unassignment

        record_agent_unassignment(
            container,
            task_id=task.id,
            task_code=task.task_code or body.task_code,
        )
    except Exception as exc:
        logger.warning("Git unassign hook skipped for %s: %s", task.task_code, exc)
    return {"status": "success", "message": f"Task {body.task_code} unassigned successfully"}


@tasks_router.post("", response_model=TaskRecord, status_code=status.HTTP_201_CREATED)
def create_task(
    body: TaskSpecification,
    task_code: Annotated[str, Query(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")],
    ctx: Manager,
    svc: ServicesDep,
) -> TaskRecord:
    task_input = body.to_task_input()
    if not task_input.title.strip():
        derived = ((task_input.description or "").strip().splitlines()[0] if task_input.description else "Untitled Task")[:120]
        task_input = task_input.model_copy(update={"title": derived or "Untitled Task"})
    task = svc.tasks.create(ctx.company, task_code, task_input)
    svc.uow.audit.record(
        ctx.company.id, ctx.actor, "task.created", "task", str(task.id), {"task_code": task_code}
    )
    svc.uow.commit()
    return task


@tasks_router.get("", response_model=TaskPage)
def list_tasks(
    ctx: Viewer,
    svc: ServicesDep,
    task_status: Annotated[TaskStatus | None, Query(alias="status")] = None,
    project_id: UUID | None = None,
    sprint_id: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TaskPage:
    page = svc.tasks.list(
        ctx.company,
        status=task_status,
        project_id=project_id,
        sprint_id=sprint_id,
        limit=limit,
        offset=offset,
    )
    return TaskPage(items=list(page.items), total=page.total, limit=page.limit, offset=page.offset)


_MAX_VOICE_AUDIO_BYTES = 8 * 1024 * 1024


def _decode_voice_audio_base64(audio_base64: str | None) -> bytes | None:
    if audio_base64 is None:
        return None
    raw = audio_base64.strip()
    if not raw:
        return None
    if raw.startswith("data:"):
        header_end = raw.find(",")
        if header_end == -1:
            raise InputValidationError("Malformed data URI in audio_base64")
        raw = raw[header_end + 1 :].strip()
    if not raw:
        return None
    compact = "".join(raw.split())
    padded = compact + ("=" * (-len(compact) % 4))
    try:
        decoded = base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InputValidationError("Invalid base64 audio payload") from exc
    if len(decoded) > _MAX_VOICE_AUDIO_BYTES:
        raise InputValidationError("Decoded audio exceeds maximum allowed size of 8 MB")
    return decoded or None


@tasks_router.post(
    "/voice-intake",
    response_model=VoiceTaskIntakeResponse,
    dependencies=[Depends(rate_limited)],
    summary="Transcribe spoken Arabic/English voice audio or transcript and draft an English task specification",
)
def voice_task_intake(
    body: VoiceTaskIntakeRequest,
    ctx: Viewer,
    svc: ServicesDep,
    container: ContainerDep,
) -> VoiceTaskIntakeResponse:
    audio_bytes = _decode_voice_audio_base64(body.audio_base64)
    fallback_transcript = (body.transcript or "").strip()

    if audio_bytes is None and not fallback_transcript:
        raise InputValidationError("Provide audio_base64 or transcript")

    resolved_transcript = ""
    transcription_source: Any = "browser"

    if audio_bytes is not None:
        stt_error: LLMError | None = None
        if container.llm is not None:
            try:
                stt_text = container.llm.transcribe_audio(
                    audio_bytes,
                    mime_type=body.audio_mime_type,
                    language_hint=body.language_hint,
                )
                resolved_transcript = stt_text.strip()
                if resolved_transcript:
                    transcription_source = "whisper"
            except LLMError as exc:
                stt_error = exc

        if not resolved_transcript:
            if fallback_transcript:
                resolved_transcript = fallback_transcript
                transcription_source = "browser"
            elif container.llm is None:
                raise LLMUnavailableError(
                    "Speech-to-text provider is not configured and no fallback transcript was supplied"
                )
            elif stt_error is not None:
                raise LLMUnavailableError(
                    f"Audio transcription failed ({stt_error.code}) and no fallback transcript was supplied"
                ) from stt_error
            else:
                raise InputValidationError("No speech could be transcribed from the provided audio")
    else:
        resolved_transcript = fallback_transcript
        transcription_source = "browser"

    skill_catalog = svc.uow.tasks.get_skill_catalog(ctx.company.id)
    enhanced = enhance_voice_task(
        resolved_transcript,
        skill_catalog=skill_catalog,
        scoring_config=container.config,
        llm=container.llm,
        reference_date=body.reference_date,
    )
    return VoiceTaskIntakeResponse(
        transcription_source=transcription_source,
        **enhanced,
    )


def _resolve_source_database_name(container: AppContainer, fallback_name: str) -> str:
    with contextlib.suppress(Exception):
        url_str = container.settings.database_url.get_secret_value()
        url_obj = make_url(url_str)
        raw_db = (url_obj.database or "").strip()
        if raw_db and raw_db != ":memory:":
            if url_obj.get_backend_name() == "sqlite":
                return Path(raw_db).stem or raw_db
            return raw_db
    return fallback_name or "sprintmatch"


@tasks_router.post(
    "/autofill",
    response_model=TaskAutofillResponse,
    dependencies=[Depends(rate_limited)],
    summary="Auto-fill a realistic English task template from the connected database or complete missing fields",
)
def autofill_task(
    body: TaskAutofillRequest,
    ctx: Viewer,
    svc: ServicesDep,
    container: ContainerDep,
) -> TaskAutofillResponse:
    source_adapter: Literal["native", "adaptive"] = (
        "adaptive" if getattr(container, "adapter_kind", "native") == "adaptive" else "native"
    )
    source_database = _resolve_source_database_name(container, ctx.company.name)

    skill_catalog = svc.uow.tasks.get_skill_catalog(ctx.company.id)
    has_partial_text = bool((body.title or "").strip() or (body.description or "").strip())

    sample_tasks: tuple[TaskRecord, ...] = ()
    departments: list[str] = []
    job_titles: list[str] = []
    skill_holder_counts: dict[str, int] = {}
    employee_skill_sets: list[tuple[str, ...]] = []
    ordered_skill_catalog = list(skill_catalog)

    if not has_partial_text:
        tasks_page = svc.uow.tasks.list_tasks(ctx.company.id, limit=25)
        sample_tasks = tasks_page.items
        employees_page = svc.uow.employees.list_employees(ctx.company.id, limit=80)
        departments = list(
            dict.fromkeys(
                e.department_name.strip()
                for e in employees_page.items
                if e.department_name and e.department_name.strip()
            )
        )
        job_titles = list(
            dict.fromkeys(
                e.job_title.strip()
                for e in employees_page.items
                if e.job_title and e.job_title.strip()
            )
        )
        active_emp_ids = [
            e.id for e in employees_page.items if e.employment_status == EmploymentStatus.ACTIVE
        ]
        if active_emp_ids:
            with contextlib.suppress(Exception):
                profiles_map = svc.uow.employees.get_profiles(ctx.company.id, active_emp_ids)
                holder_counter: Counter[str] = Counter()
                for prof in profiles_map.values():
                    emp_skills = tuple(
                        dict.fromkeys(
                            sk.skill_name.strip()
                            for sk in prof.skills
                            if sk.skill_name and sk.skill_name.strip()
                        )
                    )
                    if emp_skills:
                        employee_skill_sets.append(emp_skills)
                        for s_name in emp_skills:
                            holder_counter[s_name.lower()] += 1
                if holder_counter:
                    skill_holder_counts = {
                        sk.name: holder_counter.get(sk.name.lower(), 0)
                        for sk in skill_catalog
                    }
                    ordered_skill_catalog = sorted(
                        skill_catalog,
                        key=lambda sk: (-holder_counter.get(sk.name.lower(), 0), sk.name.lower()),
                    )

    autofill_kwargs: dict[str, Any] = {
        "source_database": source_database,
        "source_adapter": source_adapter,
        "skill_catalog": ordered_skill_catalog,
        "sample_tasks": sample_tasks,
        "departments": departments,
        "job_titles": job_titles,
        "title": body.title,
        "description": body.description,
        "estimated_hours": body.estimated_hours,
        "complexity": body.complexity,
        "priority": body.priority,
        "exclude_titles": body.exclude_titles,
        "reference_date": body.reference_date,
        "scoring_config": container.config,
        "llm": container.llm,
    }
    sig_params = inspect.signature(generate_db_task_template).parameters
    if "skill_holder_counts" in sig_params:
        autofill_kwargs["skill_holder_counts"] = skill_holder_counts
    if "employee_skill_sets" in sig_params:
        autofill_kwargs["employee_skill_sets"] = employee_skill_sets

    result = generate_db_task_template(**autofill_kwargs)
    return TaskAutofillResponse(**result)


@tasks_router.post("/analyze", response_model=TaskAnalysis, dependencies=[Depends(rate_limited)])
def analyze_task(body: TaskSpecification, ctx: Manager, svc: ServicesDep) -> TaskAnalysis:
    analysis = svc.tasks.analyze(ctx.company, body.to_task_input(), persist=True)
    svc.uow.commit()
    return analysis


@tasks_router.get("/{task_id}", response_model=TaskRecord)
def get_task(task_id: UUID, ctx: Viewer, svc: ServicesDep) -> TaskRecord:
    return svc.tasks.get(ctx.company, task_id=task_id)


@tasks_router.patch("/{task_id}/progress", response_model=TaskProgressOut)
def update_task_progress(
    task_id: str,
    body: TaskProgressUpdateRequest,
    ctx: Manager,
    svc: ServicesDep,
) -> TaskProgressOut:
    """Update task progress percentage, status, blocker state, and optional timesheet hours atomically."""
    res = svc.uow.tasks.update_progress(
        ctx.company.id,
        task_id,
        recorded_by=ctx.actor,
        progress_percent=body.progress_percent,
        status=body.status,
        remaining_estimated_hours=body.remaining_estimated_hours,
        employee_id=body.employee_id,
        logged_hours_delta=body.logged_hours_delta,
        entry_date=body.entry_date,
        is_blocked=body.is_blocked,
        blocker_reason=body.blocker_reason,
        note=body.note,
    )
    svc.uow.audit.record(
        ctx.company.id,
        ctx.actor,
        "task.progress_updated",
        "task",
        str(res.task.id),
        {
            "task_code": res.task.task_code,
            "previous_progress_percent": res.previous_progress_percent,
            "new_progress_percent": res.new_progress_percent,
            "new_status": res.new_status.value,
        },
    )
    svc.uow.commit()
    return TaskProgressOut(
        task_id=res.task.id,
        task_code=res.task.task_code,
        assignment_id=res.assignment_id,
        employee_id=res.employee_id,
        previous_status=res.previous_status,
        new_status=res.new_status,
        previous_progress_percent=res.previous_progress_percent,
        new_progress_percent=res.new_progress_percent,
        remaining_estimated_hours=res.remaining_estimated_hours,
        logged_hours_delta=res.logged_hours_delta,
        is_blocked=res.is_blocked,
        blocker_reason=res.blocker_reason,
        last_progress_at=res.last_progress_at,
        history_entry_id=res.history_entry_id,
    )

# ===========================================================================
# Workforce Endpoints (/workforce/*)
# ===========================================================================

workforce_router = APIRouter(prefix="/workforce", tags=["workforce"])


class EmployeeAttendanceUpdate(BaseModel):
    full_name: str | None = None
    job_title: str | None = None
    email: str | None = None
    experience_years: float | None = None
    employment_status: str | None = None
    timezone: str | None = None
    shift_start: str | None = None
    shift_end: str | None = None
    break_minutes: int | None = None
    weekly_scheduled_hours: float | None = None
    availability_status: str | None = None
    monthly_days_present: int | None = None
    monthly_hours_worked: float | None = None
    monthly_leave_days: int | None = None


class EmployeeCreateRequest(BaseModel):
    full_name: str
    employee_code: str | None = None
    job_title: str
    department: str | None = "Backend Engineering"
    team: str | None = "Platform Core"
    email: str | None = None
    experience_years: float = 3.5
    timezone: str = "Africa/Cairo"
    employment_status: str = "ACTIVE"
    availability_status: str = "AVAILABLE"
    shift_start: str = "09:00"
    shift_end: str = "17:00"
    break_minutes: int = 60
    working_days_per_week: int = 5
    monthly_days_present: int = 21
    monthly_hours_worked: float = 154.0
    skills: list[str] = Field(default_factory=list)
    skill_proficiency: int = 85
    create_sample_tasks: bool = True


def _analyze(
    ctx: RequestContext,
    svc: Services,
    window_req: ExecutionWindowRequest | None,
    as_of: datetime,
    employee_ids: list | None,
) -> WorkforceAnalysisOut:
    window, warnings = svc.workforce.resolve_window(ctx.company, as_of, window_req)
    ids = employee_ids or svc.uow.employees.list_employee_ids(ctx.company.id, active_only=True)
    profiles = svc.uow.employees.get_profiles(ctx.company.id, ids)
    results = svc.workforce.availability(ctx.company, list(profiles), window, as_of)
    rows = sorted(
        (
            AvailabilityOut(
                employee_id=eid,
                employee_code=profiles[eid].employee.employee_code,
                full_name=profiles[eid].employee.full_name,
                availability=a,
                today_attendance=_attendance_snapshot(
                    getattr(a, "today_attendance", None), as_of=as_of
                ),
            )
            for eid, a in results.items()
        ),
        key=lambda r: r.employee_code or "",
    )
    return WorkforceAnalysisOut(
        window=window,
        warnings=warnings,
        employees=rows,
        status_counts=dict(Counter(r.availability.status.value for r in rows)),
    )


@workforce_router.post("/analyze", response_model=WorkforceAnalysisOut)
def analyze_workforce(body: WorkforceAnalysisRequest, ctx: Viewer, svc: ServicesDep) -> WorkforceAnalysisOut:
    window = (
        ExecutionWindowRequest(start=body.window_start, deadline=body.window_deadline)
        if body.window_deadline
        else ExecutionWindowRequest(preset="NEXT_WORKING_DAYS", working_days=body.working_days)
    )
    return _analyze(ctx, svc, window, body.as_of or datetime.now(UTC), body.employee_ids)


@workforce_router.get("/availability", response_model=WorkforceAnalysisOut)
def workforce_availability(
    ctx: Viewer, svc: ServicesDep, window: WindowDep, as_of: AsOfDep
) -> WorkforceAnalysisOut:
    return _analyze(ctx, svc, window, as_of, None)


def _build_team_workload_detail(
    summary: Any,
    profiles: dict[UUID, Any],
    avail: dict[UUID, Any],
    snapshots: dict[UUID, Any],
    resolved_window: ExecutionWindow,
) -> TeamWorkloadDetailOut:
    members: list[TeamWorkloadMemberOut] = []
    ordered_ids = sorted(
        summary.member_ids,
        key=lambda u: profiles[u].employee.employee_code if u in profiles else str(u),
    )
    for eid in ordered_ids:
        prof = profiles.get(eid)
        av = avail.get(eid)
        snap = snapshots.get(eid)
        if prof is None or av is None:
            continue
        members.append(
            TeamWorkloadMemberOut(
                employee_id=eid,
                employee_code=prof.employee.employee_code,
                full_name=prof.employee.full_name,
                job_title=prof.employee.job_title,
                availability_status=av.status,
                available_capacity_hours=av.available_capacity_hours,
                committed_hours=round(av.committed_work_hours + av.other_commitment_hours, 2),
                active_wip_count=snap.active_wip_count if snap else 0,
                free_slot_hours=snap.free_slot_hours if snap else 0.0,
                active_tasks=[
                    TeamWorkloadMemberTaskOut(
                        task_id=t.task_id,
                        task_code=t.task_code,
                        title=t.title,
                        task_status=t.task_status,
                        priority=t.priority,
                        progress_percent=t.progress_percent,
                        remaining_hours=t.remaining_hours,
                        is_blocked=t.is_blocked,
                        is_stale=t.is_stale,
                        is_at_risk=t.is_at_risk,
                    )
                    for t in (snap.active_tasks if snap else ())
                ],
                free_blocks=[
                    FreeBlockApiOut(
                        start=b.start,
                        end=b.end,
                        local_date=b.local_date,
                        net_hours=b.net_hours,
                    )
                    for b in (snap.free_blocks if snap else ())
                ],
            )
        )
    return TeamWorkloadDetailOut(
        team_id=summary.team_id,
        team_name=summary.team_name,
        department_name=summary.department_name,
        member_count=summary.member_count,
        available_count=summary.available_count,
        partially_available_count=summary.partially_available_count,
        busy_count=summary.busy_count,
        unavailable_count=summary.unavailable_count,
        available_work_hours=summary.available_work_hours,
        committed_hours=summary.committed_hours,
        free_capacity_hours=summary.free_capacity_hours,
        utilization=summary.utilization,
        is_saturated=summary.is_saturated,
        earliest_free_slot_start=summary.earliest_free_slot_start,
        active_tasks_count=summary.active_tasks_count,
        window=ExecutionWindowOut(
            start=resolved_window.start,
            end=resolved_window.end,
            preset=resolved_window.preset,
        ),
        members=members,
    )


@workforce_router.get("/teams/load", response_model=TeamWorkloadListOut)
def get_teams_workload(
    ctx: Viewer,
    svc: ServicesDep,
    window: WindowDep,
    as_of: AsOfDep,
    department: Annotated[str | None, Query(max_length=120)] = None,
) -> TeamWorkloadListOut:
    """Return per-team capacity, saturation status, earliest free slot, and member active task progress."""
    resolved, _ = svc.workforce.resolve_window(ctx.company, as_of, window)
    summaries, snapshots, avail, profiles = svc.workforce.team_workloads(
        ctx.company,
        resolved,
        as_of,
        department_filter=department,
        min_slot_hours=svc.engine.config.workload.min_slot_hours,
        workload_policy=svc.engine.config.workload,
    )
    teams_out = [
        _build_team_workload_detail(s, profiles, avail, snapshots, resolved) for s in summaries
    ]
    return TeamWorkloadListOut(
        window=ExecutionWindowOut(start=resolved.start, end=resolved.end, preset=resolved.preset),
        as_of=as_of,
        total_teams=len(teams_out),
        saturated_teams=sum(1 for t in teams_out if t.is_saturated),
        teams=teams_out,
    )


@workforce_router.get("/teams/{team_id}/load", response_model=TeamWorkloadDetailOut)
def get_team_workload_detail(
    team_id: str,
    ctx: Viewer,
    svc: ServicesDep,
    window: WindowDep,
    as_of: AsOfDep,
) -> TeamWorkloadDetailOut:
    """Return detailed workload, saturation status, and member tasks for one team (UUID or name)."""
    resolved, _ = svc.workforce.resolve_window(ctx.company, as_of, window)
    summaries, snapshots, avail, profiles = svc.workforce.team_workloads(
        ctx.company,
        resolved,
        as_of,
        team_filter=team_id,
        min_slot_hours=svc.engine.config.workload.min_slot_hours,
        workload_policy=svc.engine.config.workload,
    )
    if not summaries:
        raise NotFoundError(f"Team {team_id!r} not found")
    return _build_team_workload_detail(summaries[0], profiles, avail, snapshots, resolved)


def _adaptive_workforce_attendance_stats(
    ctx: RequestContext,
    svc: Services,
    *,
    as_of: datetime | None = None,
    include_summary: bool = False,
) -> list[dict[str, Any]] | dict[str, Any]:
    now = as_of or now_utc()
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    window, _ = svc.workforce.resolve_window(ctx.company, now, None)
    page = svc.uow.employees.list_employees(ctx.company.id, limit=200, offset=0)
    employees = list(page.items)
    if not employees:
        return _summarize_presence_rows([], now.date().isoformat()) if include_summary else []
    emp_ids = [e.id for e in employees]
    attendance_since = now - timedelta(days=30)
    workforce_map = svc.uow.workforce.get_workforce_data(
        ctx.company.id,
        emp_ids,
        window_start=window.start,
        window_end=window.end,
        attendance_since=attendance_since,
    )
    horizon = max(
        [window.end, *(a.planned_end for d in workforce_map.values() for a in d.assignments if a.planned_end)]
    )
    holidays = svc.workforce.holidays(
        ctx.company, attendance_since.date(), horizon.date() + timedelta(days=1)
    )
    avail_map = svc.workforce.calculate(workforce_map, window, now, holidays)
    outcomes_map = svc.uow.performance.get_outcomes(ctx.company.id, emp_ids)

    sched_summary: dict[UUID, tuple[str, str, int, float, int, float]] = {}
    daily_hours_map: dict[UUID, float] = {}
    for emp in employees:
        wf = workforce_map.get(emp.id)
        sched = wf.schedule if wf else ()
        if sched:
            sample = sched[0]
            st = sample.start_time.strftime("%H:%M")
            et = sample.end_time.strftime("%H:%M")
            brk = sample.break_minutes
            workdays_count = len(sched)
            daily_hours = round(
                max(
                    0.0,
                    (
                        sample.end_time.hour * 60
                        + sample.end_time.minute
                        - sample.start_time.hour * 60
                        - sample.start_time.minute
                        - brk
                    )
                    / 60.0,
                ),
                1,
            )
            weekly_hours = round(daily_hours * workdays_count, 1)
        else:
            st, et, brk, daily_hours, workdays_count, weekly_hours = "09:00", "17:00", 60, 7.0, 5, 35.0
        sched_summary[emp.id] = (st, et, brk, daily_hours, workdays_count, weekly_hours)
        daily_hours_map[emp.id] = daily_hours

    summary_fn = getattr(svc.uow.workforce, "get_attendance_summary_stats", None)
    att_summary = (
        summary_fn(emp_ids, as_of=now, daily_hours_by_emp=daily_hours_map)
        if callable(summary_fn)
        else None
    )
    days_present_map: dict[UUID, int] = att_summary["days_present"] if isinstance(att_summary, dict) else {}
    hours_worked_map: dict[UUID, float] = att_summary["hours_worked"] if isinstance(att_summary, dict) else {}
    leave_days_map: dict[UUID, int] = att_summary["leave_days"] if isinstance(att_summary, dict) else {}
    by_employee_map: dict[Any, dict[str, Any]] = (
        att_summary.get("by_employee") or {} if isinstance(att_summary, dict) else {}
    )
    attendance_period: str = (
        str(att_summary["attendance_period"])
        if isinstance(att_summary, dict) and att_summary.get("attendance_period")
        else "Last 30 days"
    )
    as_of_date_str = str(
        (att_summary.get("as_of_date") if isinstance(att_summary, dict) else None)
        or now.date().isoformat()
    )

    out: list[dict[str, Any]] = []
    for emp in employees:
        wf = workforce_map.get(emp.id)
        avail = avail_map.get(emp.id)
        st, et, brk, daily_hours, workdays_count, weekly_hours = sched_summary[emp.id]

        if isinstance(att_summary, dict):
            days_present = int(days_present_map.get(emp.id, 0))
            hours_worked = round(float(hours_worked_map.get(emp.id, 0.0)), 1)
            leaves_count = int(leave_days_map.get(emp.id, 0))
        else:
            days_present = len({a.work_date for a in wf.attendance}) if wf else 0
            hours_worked = round(days_present * daily_hours, 1)
            leaves_count = len(wf.leaves) if wf else 0

        committed = round((avail.committed_work_hours + avail.other_commitment_hours) if avail else 0.0, 1)
        avail_cap = round(avail.available_capacity_hours if avail else weekly_hours, 1)
        status_val = avail.status.value if avail else "AVAILABLE"
        if emp.employment_status != EmploymentStatus.ACTIVE:
            status_val = "INACTIVE"
        elif avail and avail.fully_on_leave:
            status_val = "ON_LEAVE"

        emp_today = by_employee_map.get(emp.id) or by_employee_map.get(str(emp.id)) or {}
        today_rec = getattr(avail, "today_attendance", None) if avail else None
        fallback_presence = avail.presence.value if avail else PresenceStatus.NO_RECORD.value
        presence_status = str(emp_today.get("presence_status") or fallback_presence)
        present_today = (
            bool(emp_today["present_today"])
            if "present_today" in emp_today
            else (presence_status == PresenceStatus.PRESENT.value)
        )
        emp_today_date = str(
            emp_today.get("today_date")
            or (today_rec.work_date.isoformat() if today_rec else None)
            or now.astimezone(_safe_zoneinfo(emp.timezone)).date().isoformat()
        )
        today_check_in = emp_today.get("today_check_in")
        if today_check_in is None and today_rec and today_rec.check_in:
            today_check_in = today_rec.check_in.isoformat()
        today_check_out = emp_today.get("today_check_out")
        if today_check_out is None and today_rec and today_rec.check_out:
            today_check_out = today_rec.check_out.isoformat()
        today_worked_hours = emp_today.get("today_worked_hours")
        if today_worked_hours is None and today_rec and today_rec.check_in:
            if today_rec.check_out:
                today_worked_hours = round(
                    max(0.0, (today_rec.check_out - today_rec.check_in).total_seconds() / 3600.0), 2
                )
            elif presence_status == PresenceStatus.PRESENT.value and now > today_rec.check_in:
                today_worked_hours = round(
                    max(0.0, (now - today_rec.check_in).total_seconds() / 3600.0), 2
                )
        last_attendance_date = emp_today.get("last_attendance_date")
        if last_attendance_date is None and wf and wf.attendance:
            present_dates = [
                a.work_date
                for a in wf.attendance
                if a.status in (AttendanceStatus.PRESENT, AttendanceStatus.REMOTE)
            ]
            if present_dates:
                last_attendance_date = max(present_dates).isoformat()

        emp_outcomes = outcomes_map.get(emp.id, [])
        scores = [o.quality_score for o in emp_outcomes if o.quality_score is not None]
        avg_quality = round(sum(scores) / len(scores), 1) if scores else None
        out.append(
            {
                "employee_id": str(emp.id),
                "employee_code": emp.employee_code,
                "full_name": emp.full_name,
                "email": emp.email or f"{emp.employee_code.lower()}@external.local",
                "job_title": emp.job_title,
                "department_name": emp.department_name or "General",
                "team_name": emp.team_name or "Core Team",
                "experience_years": float(emp.experience_years or 0.0),
                "employment_status": emp.employment_status.value,
                "timezone": emp.timezone or "UTC",
                "shift_start": st,
                "shift_end": et,
                "break_minutes": brk,
                "daily_working_hours": daily_hours,
                "weekly_working_days": workdays_count,
                "weekly_scheduled_hours": weekly_hours,
                "availability_status": status_val,
                "available_capacity_hours": avail_cap,
                "committed_work_hours": committed,
                "utilization_rate": round(committed / weekly_hours, 2) if weekly_hours > 0 else 0.0,
                "monthly_days_present": days_present,
                "monthly_total_working_days": 22,
                "monthly_hours_worked": hours_worked,
                "monthly_expected_hours": round(22 * daily_hours, 1),
                "monthly_leave_days": leaves_count,
                "attendance_rate": round(min(1.0, days_present / 22), 2),
                "attendance_period": attendance_period,
                "present_today": present_today,
                "presence_status": presence_status,
                "today_date": emp_today_date,
                "today_check_in": today_check_in,
                "today_check_out": today_check_out,
                "today_worked_hours": today_worked_hours,
                "last_attendance_date": last_attendance_date,
                "completed_tasks_count": len(emp_outcomes),
                "average_quality_score": avg_quality,
            }
        )
    if include_summary:
        summary = _summarize_presence_rows(out, as_of_date_str)
        if isinstance(att_summary, dict):
            for key in (
                "as_of_date",
                "present_today_count",
                "checked_out_today_count",
                "on_leave_today_count",
                "absent_or_unrecorded_today_count",
            ):
                if att_summary.get(key) is not None:
                    summary[key] = att_summary[key]
        return summary
    return out


@workforce_router.get("/attendance-stats")
def get_workforce_attendance_stats(
    ctx: Viewer,
    svc: ServicesDep,
    as_of: datetime | None = None,
    include_summary: bool = False,
) -> list[dict[str, Any]] | dict[str, Any]:
    if not isinstance(svc.uow, SqlAlchemyUnitOfWork):
        return _adaptive_workforce_attendance_stats(
            ctx, svc, as_of=as_of, include_summary=include_summary
        )
    s = svc.uow.session
    emp_rows = s.execute(
        select(
            EmployeeModel,
            DepartmentModel.name.label("dept_name"),
            TeamModel.name.label("team_name"),
        )
        .outerjoin(DepartmentModel, DepartmentModel.id == EmployeeModel.department_id)
        .outerjoin(TeamModel, TeamModel.id == EmployeeModel.team_id)
        .where(EmployeeModel.company_id == ctx.company.id)
        .order_by(EmployeeModel.employee_code)
    ).all()

    now = as_of or now_utc()
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    today_utc = now.date()
    since_30d = today_utc - timedelta(days=30)

    emp_ids = [e.id for e, _, _ in emp_rows]
    if not emp_ids:
        return _summarize_presence_rows([], today_utc.isoformat()) if include_summary else []

    sched_map: dict[UUID, list[WorkScheduleDayModel]] = defaultdict(list)
    for sc in s.execute(
        select(WorkScheduleDayModel).where(WorkScheduleDayModel.employee_id.in_(emp_ids))
    ).scalars():
        sched_map[sc.employee_id].append(sc)

    att_map = dict(
        s.execute(
            select(
                AttendanceRecordModel.employee_id,
                func.count(func.distinct(AttendanceRecordModel.work_date)).label("cnt"),
            )
            .where(
                AttendanceRecordModel.employee_id.in_(emp_ids),
                AttendanceRecordModel.work_date >= since_30d,
                AttendanceRecordModel.work_date <= today_utc,
                AttendanceRecordModel.attendance_status.in_(
                    [AttendanceStatus.PRESENT, AttendanceStatus.REMOTE]
                ),
            )
            .group_by(AttendanceRecordModel.employee_id)
        ).all()
    )

    last_att_map: dict[UUID, date] = dict(
        s.execute(
            select(
                AttendanceRecordModel.employee_id,
                func.max(AttendanceRecordModel.work_date).label("last_d"),
            )
            .where(
                AttendanceRecordModel.employee_id.in_(emp_ids),
                AttendanceRecordModel.attendance_status.in_(
                    [AttendanceStatus.PRESENT, AttendanceStatus.REMOTE]
                ),
            )
            .group_by(AttendanceRecordModel.employee_id)
        ).all()
    )

    today_att_by_emp_date: dict[tuple[UUID, date], AttendanceRecordModel] = {}
    for rec in s.execute(
        select(AttendanceRecordModel).where(
            AttendanceRecordModel.employee_id.in_(emp_ids),
            AttendanceRecordModel.work_date >= today_utc - timedelta(days=1),
            AttendanceRecordModel.work_date <= today_utc + timedelta(days=1),
        )
    ).scalars():
        today_att_by_emp_date[(rec.employee_id, rec.work_date)] = rec

    holidays_around_today = svc.workforce.holidays(
        ctx.company, today_utc - timedelta(days=1), today_utc + timedelta(days=1)
    )

    today_leaves_set = set(
        s.execute(
            select(LeaveRecordModel.employee_id).where(
                LeaveRecordModel.employee_id.in_(emp_ids),
                LeaveRecordModel.status == LeaveStatus.APPROVED,
                LeaveRecordModel.start_at <= now,
                LeaveRecordModel.end_at > now,
            )
        )
        .scalars()
        .all()
    )

    ts_map = dict(
        s.execute(
            select(
                TimesheetEntryModel.employee_id,
                func.sum(TimesheetEntryModel.hours).label("hrs"),
            )
            .where(TimesheetEntryModel.employee_id.in_(emp_ids))
            .group_by(TimesheetEntryModel.employee_id)
        ).all()
    )

    leave_map = dict(
        s.execute(
            select(
                LeaveRecordModel.employee_id,
                func.count(LeaveRecordModel.id).label("l_cnt"),
            )
            .where(LeaveRecordModel.employee_id.in_(emp_ids))
            .group_by(LeaveRecordModel.employee_id)
        ).all()
    )

    active_leaves_set = set(
        s.execute(
            select(LeaveRecordModel.employee_id).where(
                LeaveRecordModel.employee_id.in_(emp_ids),
                LeaveRecordModel.status == LeaveStatus.APPROVED,
                LeaveRecordModel.end_at >= now,
                LeaveRecordModel.start_at <= now + timedelta(days=30),
            )
        )
        .scalars()
        .all()
    )

    commit_map = dict(
        s.execute(
            select(
                TaskAssignmentModel.employee_id,
                func.coalesce(func.sum(TaskAssignmentModel.remaining_estimated_hours), 0.0).label("comm"),
            )
            .where(
                TaskAssignmentModel.employee_id.in_(emp_ids),
                TaskAssignmentModel.assignment_status.in_(
                    [AssignmentStatus.ACTIVE, AssignmentStatus.PLANNED]
                ),
            )
            .group_by(TaskAssignmentModel.employee_id)
        ).all()
    )

    extra_commit_map = dict(
        s.execute(
            select(
                EmployeeCommitmentModel.employee_id,
                func.coalesce(func.sum(EmployeeCommitmentModel.hours), 0.0).label("extra_comm"),
            )
            .where(
                EmployeeCommitmentModel.employee_id.in_(emp_ids),
                EmployeeCommitmentModel.end_at >= now,
            )
            .group_by(EmployeeCommitmentModel.employee_id)
        ).all()
    )

    outcomes_map = dict(
        s.execute(
            select(
                TaskOutcomeModel.employee_id,
                func.count(TaskOutcomeModel.id).label("task_cnt"),
            )
            .where(TaskOutcomeModel.employee_id.in_(emp_ids))
            .group_by(TaskOutcomeModel.employee_id)
        ).all()
    )

    quality_map: dict[UUID, Any] = dict(
        s.execute(
            select(
                TaskOutcomeModel.employee_id,
                func.round(func.avg(TaskOutcomeModel.quality_score), 1).label("qual"),
            )
            .where(
                TaskOutcomeModel.employee_id.in_(emp_ids),
                TaskOutcomeModel.quality_score.isnot(None),
            )
            .group_by(TaskOutcomeModel.employee_id)
        ).all()
    )

    out: list[dict[str, Any]] = []
    total_workdays_month = 22
    for emp, dept_name, team_name in emp_rows:
        sc_list = sched_map.get(emp.id, [])
        if sc_list:
            sample_sc = sc_list[0]
            st = sample_sc.start_time.strftime("%H:%M")
            et = sample_sc.end_time.strftime("%H:%M")
            brk = sample_sc.break_minutes
            workdays_count = len(sc_list)
            st_minutes = sample_sc.start_time.hour * 60 + sample_sc.start_time.minute
            et_minutes = sample_sc.end_time.hour * 60 + sample_sc.end_time.minute
            shift_duration = max(0.0, float((et_minutes - st_minutes) - brk) / 60.0)
            weekly_hours = round(shift_duration * workdays_count, 1)
        else:
            st = "09:00"
            et = "17:00"
            brk = 60
            shift_duration = 7.0
            workdays_count = 5
            weekly_hours = 35.0

        days_present = int(att_map.get(emp.id, 0))
        hours_worked = round(float(ts_map.get(emp.id, 0.0) or 0.0), 1)

        expected_monthly_hours = round(total_workdays_month * shift_duration, 1)
        leaves_count = leave_map.get(emp.id, 0)
        task_committed = float(commit_map.get(emp.id, 0.0) or 0.0)
        extra_committed = float(extra_commit_map.get(emp.id, 0.0) or 0.0)
        total_committed = round(task_committed + extra_committed, 1)

        if emp.employment_status.value in ("INACTIVE", "SUSPENDED"):
            status_val = "INACTIVE"
            available_capacity = 0.0
        elif emp.id in active_leaves_set:
            status_val = "ON_LEAVE"
            available_capacity = 0.0
        elif total_committed >= weekly_hours * 0.8:
            status_val = "BUSY"
            available_capacity = 0.0
        elif total_committed > 0:
            status_val = "PARTIALLY_AVAILABLE"
            available_capacity = max(0.0, round(weekly_hours - total_committed, 1))
        else:
            status_val = "AVAILABLE"
            available_capacity = weekly_hours

        # Compute Today's Presence + Check-in / Check-out (matching determine_presence)
        emp_tz = _safe_zoneinfo(emp.timezone or "Africa/Cairo")
        emp_today = now.astimezone(emp_tz).date()
        today_rec = today_att_by_emp_date.get((emp.id, emp_today)) or today_att_by_emp_date.get(
            (emp.id, today_utc)
        )
        scheduled_today = any(sc.weekday == emp_today.weekday() for sc in sc_list)

        if emp.id in today_leaves_set:
            presence_status = PresenceStatus.ON_LEAVE.value
        elif today_rec is not None:
            if today_rec.attendance_status == AttendanceStatus.ON_LEAVE:
                presence_status = PresenceStatus.ON_LEAVE.value
            elif today_rec.attendance_status == AttendanceStatus.ABSENT:
                presence_status = PresenceStatus.ABSENT.value
            elif today_rec.check_out is not None:
                presence_status = PresenceStatus.CHECKED_OUT.value
            elif today_rec.check_in is not None or today_rec.attendance_status in (
                AttendanceStatus.PRESENT,
                AttendanceStatus.REMOTE,
            ):
                presence_status = PresenceStatus.PRESENT.value
            else:
                presence_status = PresenceStatus.NO_RECORD.value
        elif not scheduled_today or emp_today in holidays_around_today:
            presence_status = PresenceStatus.NOT_SCHEDULED.value
        else:
            presence_status = PresenceStatus.NO_RECORD.value

        present_today = presence_status == PresenceStatus.PRESENT.value
        today_check_in_dt = today_rec.check_in if today_rec else None
        today_check_out_dt = today_rec.check_out if today_rec else None
        if today_check_in_dt is not None and today_check_in_dt.tzinfo is None:
            today_check_in_dt = today_check_in_dt.replace(tzinfo=UTC)
        if today_check_out_dt is not None and today_check_out_dt.tzinfo is None:
            today_check_out_dt = today_check_out_dt.replace(tzinfo=UTC)

        today_worked_hours: float | None = None
        if today_check_in_dt is not None and today_check_out_dt is not None:
            today_worked_hours = round(
                max(0.0, (today_check_out_dt - today_check_in_dt).total_seconds() / 3600.0), 2
            )
        elif today_check_in_dt is not None and present_today and now > today_check_in_dt:
            today_worked_hours = round(
                max(0.0, (now - today_check_in_dt).total_seconds() / 3600.0), 2
            )

        last_att_date = last_att_map.get(emp.id)

        out.append(
            {
                "employee_id": str(emp.id),
                "employee_code": emp.employee_code,
                "full_name": emp.full_name,
                "email": emp.email or f"{emp.employee_code.lower()}@nds.example",
                "job_title": emp.job_title,
                "department_name": dept_name or "Engineering",
                "team_name": team_name or "Core Team",
                "experience_years": float(emp.experience_years or 5.0),
                "employment_status": emp.employment_status.value,
                "timezone": emp.timezone or "Africa/Cairo",
                "shift_start": st,
                "shift_end": et,
                "break_minutes": brk,
                "daily_working_hours": shift_duration,
                "weekly_working_days": workdays_count,
                "weekly_scheduled_hours": weekly_hours,
                "availability_status": status_val,
                "available_capacity_hours": available_capacity,
                "committed_work_hours": total_committed,
                "utilization_rate": round(total_committed / weekly_hours, 2) if weekly_hours > 0 else 0.0,
                "monthly_days_present": days_present,
                "monthly_total_working_days": total_workdays_month,
                "monthly_hours_worked": hours_worked,
                "monthly_expected_hours": expected_monthly_hours,
                "monthly_leave_days": leaves_count,
                "attendance_rate": round(min(1.0, days_present / total_workdays_month), 2),
                "attendance_period": "Last 30 days",
                "present_today": present_today,
                "presence_status": presence_status,
                "today_date": emp_today.isoformat(),
                "today_check_in": today_check_in_dt.isoformat() if today_check_in_dt else None,
                "today_check_out": today_check_out_dt.isoformat() if today_check_out_dt else None,
                "today_worked_hours": today_worked_hours,
                "last_attendance_date": last_att_date.isoformat() if last_att_date else None,
                "completed_tasks_count": int(outcomes_map.get(emp.id, 0)),
                "average_quality_score": float(quality_map[emp.id])
                if emp.id in quality_map and quality_map[emp.id] is not None
                else None,
            }
        )

    if include_summary:
        return _summarize_presence_rows(out, today_utc.isoformat())
    return out


@workforce_router.put("/employees/{employee_id}/attendance-profile")
def update_employee_attendance_profile(
    employee_id: UUID,
    body: EmployeeAttendanceUpdate,
    ctx: Manager,
    svc: ServicesDep,
) -> dict:
    settings = get_settings()
    engine = create_db_engine(settings)
    SessionLocal = create_session_factory(engine)
    with SessionLocal() as s:
        emp = s.query(EmployeeModel).filter_by(id=employee_id, company_id=ctx.company.id).first()
        if not emp:
            raise HTTPException(status_code=404, detail="Employee not found")

        if body.full_name is not None and body.full_name.strip():
            emp.full_name = body.full_name.strip()
        if body.job_title is not None and body.job_title.strip():
            emp.job_title = body.job_title.strip()
        if body.email is not None and body.email.strip():
            emp.email = body.email.strip()
        if body.experience_years is not None:
            emp.experience_years = body.experience_years
        if body.timezone is not None and body.timezone.strip():
            emp.timezone = body.timezone.strip()

        now = datetime.now(UTC)
        today = now.date()

        # 2. Employment status update
        if body.employment_status is not None and body.employment_status.strip():
            with contextlib.suppress(ValueError):
                emp.employment_status = EmploymentStatus(body.employment_status.upper().strip())

        # 3. Determine target availability and today's status
        target_status = (body.availability_status or "").upper().strip()
        today_att_status = AttendanceStatus.PRESENT
        today_check_in: datetime | None = now.replace(hour=9, minute=0, second=0)

        if target_status == "INACTIVE" or emp.employment_status == EmploymentStatus.INACTIVE:
            emp.employment_status = EmploymentStatus.INACTIVE
            today_att_status = AttendanceStatus.ABSENT
            today_check_in = None
        elif target_status == "ON_LEAVE":
            emp.employment_status = EmploymentStatus.ACTIVE
            today_att_status = AttendanceStatus.ON_LEAVE
            today_check_in = None
            # Clear busy commitments
            s.query(EmployeeCommitmentModel).filter(
                EmployeeCommitmentModel.employee_id == employee_id,
            ).delete()
            # Ensure active approved leave record covering the current and upcoming window
            s.query(LeaveRecordModel).filter(
                LeaveRecordModel.employee_id == employee_id,
                LeaveRecordModel.end_at >= now,
            ).delete()
            s.add(
                LeaveRecordModel(
                    id=uuid.uuid4(),
                    employee_id=employee_id,
                    leave_type=LeaveType.ANNUAL,
                    start_at=now - timedelta(days=2),
                    end_at=now + timedelta(days=60),
                    status=LeaveStatus.APPROVED,
                )
            )
        elif target_status == "BUSY":
            emp.employment_status = EmploymentStatus.ACTIVE
            today_att_status = AttendanceStatus.PRESENT
            s.query(LeaveRecordModel).filter(LeaveRecordModel.employee_id == employee_id).delete()
            s.query(EmployeeCommitmentModel).filter(EmployeeCommitmentModel.employee_id == employee_id).delete()
            s.add(
                EmployeeCommitmentModel(
                    id=uuid.uuid4(),
                    employee_id=employee_id,
                    title="Sprint Overload & Dedicated Engagements",
                    start_at=now_utc(),
                    end_at=now + timedelta(days=90),
                    hours=1200.0,
                )
            )
        elif target_status == "PARTIALLY_AVAILABLE":
            emp.employment_status = EmploymentStatus.ACTIVE
            today_att_status = AttendanceStatus.PRESENT
            s.query(LeaveRecordModel).filter(LeaveRecordModel.employee_id == employee_id).delete()
            s.query(EmployeeCommitmentModel).filter(EmployeeCommitmentModel.employee_id == employee_id).delete()
            s.add(
                EmployeeCommitmentModel(
                    id=uuid.uuid4(),
                    employee_id=employee_id,
                    title="Core Architecture Maintenance & Support",
                    start_at=now_utc(),
                    end_at=now + timedelta(days=90),
                    hours=220.0,
                )
            )
        elif target_status == "AVAILABLE":
            emp.employment_status = EmploymentStatus.ACTIVE
            today_att_status = AttendanceStatus.PRESENT
            # Clear all blocking leaves and commitments
            s.query(LeaveRecordModel).filter(LeaveRecordModel.employee_id == employee_id).delete()
            s.query(EmployeeCommitmentModel).filter(EmployeeCommitmentModel.employee_id == employee_id).delete()

        # 4. Handle Attendance Records cleanly without duplicate keys
        start_month = today.replace(day=1)
        if body.monthly_days_present is not None and body.monthly_days_present >= 0:
            target_days = min(31, int(body.monthly_days_present))
            s.query(AttendanceRecordModel).filter(
                AttendanceRecordModel.employee_id == employee_id,
                AttendanceRecordModel.work_date >= start_month,
            ).delete()

            added_dates: set[date] = set()
            cur_day = start_month
            # Generate records across working days / month days up to target_days
            while len(added_dates) < target_days and cur_day.month == start_month.month:
                is_today = (cur_day == today)
                if is_today:
                    st = today_att_status
                    cin = today_check_in
                    cout = datetime.combine(cur_day, datetime.min.time(), tzinfo=UTC).replace(hour=17) if cin else None
                else:
                    st = AttendanceStatus.PRESENT
                    cin = datetime.combine(cur_day, datetime.min.time(), tzinfo=UTC).replace(hour=9)
                    cout = datetime.combine(cur_day, datetime.min.time(), tzinfo=UTC).replace(hour=17)

                s.add(
                    AttendanceRecordModel(
                        id=uuid.uuid4(),
                        employee_id=employee_id,
                        work_date=cur_day,
                        check_in=cin,
                        check_out=cout,
                        attendance_status=st,
                    )
                )
                added_dates.add(cur_day)
                cur_day += timedelta(days=1)

            # Ensure today is guaranteed recorded if it wasn't already in the loop
            if today not in added_dates:
                cout = datetime.combine(today, datetime.min.time(), tzinfo=UTC).replace(hour=17) if today_check_in else None
                s.add(
                    AttendanceRecordModel(
                        id=uuid.uuid4(),
                        employee_id=employee_id,
                        work_date=today,
                        check_in=today_check_in,
                        check_out=cout,
                        attendance_status=today_att_status,
                    )
                )
        else:
            # Only update or insert today's attendance record
            att = s.query(AttendanceRecordModel).filter_by(employee_id=employee_id, work_date=today).first()
            if att:
                att.attendance_status = today_att_status
                att.check_in = today_check_in
                if not today_check_in:
                    att.check_out = None
            else:
                cout = datetime.combine(today, datetime.min.time(), tzinfo=UTC).replace(hour=17) if today_check_in else None
                s.add(
                    AttendanceRecordModel(
                        id=uuid.uuid4(),
                        employee_id=employee_id,
                        work_date=today,
                        check_in=today_check_in,
                        check_out=cout,
                        attendance_status=today_att_status,
                    )
                )

        # 5. Handle Monthly Hours Worked Update in timesheet_entries
        if body.monthly_hours_worked is not None and body.monthly_hours_worked >= 0:
            target_hours = float(body.monthly_hours_worked)
            sample_task = s.execute(select(TaskModel)).scalars().first()
            if sample_task:
                s.query(TimesheetEntryModel).filter(
                    TimesheetEntryModel.employee_id == employee_id,
                    TimesheetEntryModel.entry_date >= start_month,
                ).delete()
                remaining = target_hours
                cur_day = today
                while remaining > 0 and cur_day >= start_month:
                    chunk = min(8.0, remaining)
                    s.add(
                        TimesheetEntryModel(
                            id=uuid.uuid4(),
                            task_id=sample_task.id,
                            employee_id=employee_id,
                            entry_date=cur_day,
                            hours=chunk,
                            description="Monthly timesheet record",
                        )
                    )
                    remaining -= chunk
                    cur_day -= timedelta(days=1)

        # 6. Handle Work Schedule (shift_start, shift_end, break_minutes)
        if body.shift_start and body.shift_end:
            try:
                def parse_time_str(val: str) -> time:
                    val = val.strip()
                    for fmt in ("%H:%M:%S", "%H:%M", "%I:%M %p", "%I:%M%p"):
                        try:
                            return datetime.strptime(val, fmt).replace(tzinfo=UTC).time()
                        except ValueError:
                            pass
                    return time.fromisoformat(val[:5])

                shift_start_time = parse_time_str(body.shift_start)
                shift_end_time = parse_time_str(body.shift_end)
                brk = body.break_minutes if body.break_minutes is not None else 60

                schedules = s.query(WorkScheduleDayModel).filter_by(employee_id=employee_id).all()
                if schedules:
                    for sc in schedules:
                        sc.start_time = shift_start_time
                        sc.end_time = shift_end_time
                        sc.break_minutes = brk
                else:
                    for wd in [0, 1, 2, 3, 6]:
                        s.add(
                            WorkScheduleDayModel(
                                employee_id=employee_id,
                                weekday=wd,
                                start_time=shift_start_time,
                                end_time=shift_end_time,
                                break_minutes=brk,
                            )
                        )
            except Exception as e:
                logger.warning("Failed to parse or update schedule: %s", e)

        s.commit()
        s.refresh(emp)

        return {
            "status": "success",
            "message": f"Updated attendance and profile for {emp.full_name}",
            "employee_id": str(emp.id),
            "full_name": emp.full_name,
            "job_title": emp.job_title,
            "employment_status": emp.employment_status.value,
        }


@workforce_router.post("/employees", summary="Create a new employee with attendance, skills, schedule, and tasks")
def create_employee_profile(
    body: EmployeeCreateRequest,
    services: ServicesDep,
    ctx: Manager,
) -> dict:
    now = datetime.now(UTC)
    today = now.date()
    company_id = ctx.company.id

    engine = create_db_engine(get_settings())
    session_factory = create_session_factory(engine)

    with session_factory() as s:
        # 1. Determine employee_code if not supplied
        code = (body.employee_code or "").strip().upper()
        if not code:
            existing_codes = (
                s.execute(
                    select(EmployeeModel.employee_code).where(
                        EmployeeModel.company_id == company_id,
                        EmployeeModel.employee_code.like("EMP-%"),
                    )
                )
                .scalars()
                .all()
            )
            max_num = 0
            for c in existing_codes:
                try:
                    num = int(c.split("-")[-1])
                    if num > max_num:
                        max_num = num
                except ValueError:
                    pass
            code = f"EMP-{max_num + 1:03d}"
        else:
            exists = (
                s.execute(
                    select(EmployeeModel).where(
                        EmployeeModel.company_id == company_id,
                        EmployeeModel.employee_code == code,
                    )
                )
                .scalars()
                .first()
            )
            if exists:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Employee code {code} already exists.",
                )

        # 2. Email
        emp_email = (body.email or "").strip().lower()
        if not emp_email:
            clean_name = "".join(ch.lower() if ch.isalnum() else "." for ch in body.full_name)
            while ".." in clean_name:
                clean_name = clean_name.replace("..", ".")
            clean_name = clean_name.strip(".")
            emp_email = f"{clean_name}@nds.example"

        existing_email = (
            s.execute(
                select(EmployeeModel).where(
                    EmployeeModel.company_id == company_id,
                    EmployeeModel.email == emp_email,
                )
            )
            .scalars()
            .first()
        )
        if existing_email:
            emp_email = f"{code.lower()}@{emp_email.split('@')[-1]}"

        # 3. Department & Team
        dept = None
        dept_name = (body.department or "Backend Engineering").strip()
        if dept_name:
            dept = (
                s.execute(
                    select(DepartmentModel).where(
                        DepartmentModel.company_id == company_id,
                        DepartmentModel.name == dept_name,
                    )
                )
                .scalars()
                .first()
            )
            if not dept:
                dept = DepartmentModel(
                    id=uuid.uuid4(),
                    company_id=company_id,
                    name=dept_name,
                )
                s.add(dept)
                s.flush()

        team = None
        team_name = (body.team or "Platform Core").strip()
        if team_name and dept:
            team = (
                s.execute(
                    select(TeamModel).where(
                        TeamModel.department_id == dept.id,
                        TeamModel.name == team_name,
                    )
                )
                .scalars()
                .first()
            )
            if not team:
                team = TeamModel(
                    id=uuid.uuid4(),
                    department_id=dept.id,
                    name=team_name,
                )
                s.add(team)
                s.flush()

        # 4. Create EmployeeModel
        emp_id = uuid.uuid4()
        emp_status = EmploymentStatus.ACTIVE
        if body.employment_status.upper() in [e.value for e in EmploymentStatus]:
            emp_status = EmploymentStatus(body.employment_status.upper())

        emp = EmployeeModel(
            id=emp_id,
            company_id=company_id,
            employee_code=code,
            full_name=body.full_name.strip(),
            email=emp_email,
            job_title=body.job_title.strip(),
            department_id=dept.id if dept else None,
            team_id=team.id if team else None,
            hire_date=today - timedelta(days=int(max(0.5, body.experience_years) * 365)),
            experience_years=Decimal(str(round(body.experience_years, 1))),
            employment_status=emp_status,
            timezone=body.timezone or "Africa/Cairo",
        )
        s.add(emp)
        s.flush()

        # 5. Work Schedule
        try:
            st = time.fromisoformat((body.shift_start or "09:00")[:5])
            et = time.fromisoformat((body.shift_end or "17:00")[:5])
        except Exception:
            st = time(9, 0)
            et = time(17, 0)
        brk = int(body.break_minutes if body.break_minutes is not None else 60)

        workdays = [0, 1, 2, 3, 4] if body.working_days_per_week >= 5 else [0, 1, 2, 3]
        for wd in workdays:
            s.add(
                WorkScheduleDayModel(
                    id=uuid.uuid4(),
                    employee_id=emp.id,
                    weekday=wd,
                    start_time=st,
                    end_time=et,
                    break_minutes=brk,
                )
            )

        # 6. Skills
        skill_names = body.skills or ["Python", "FastAPI", "PostgreSQL"]
        created_skills = []
        for sk_name in skill_names:
            sk_name_clean = sk_name.strip()
            if not sk_name_clean:
                continue
            sk = (
                s.execute(
                    select(SkillModel).where(
                        SkillModel.company_id == company_id,
                        SkillModel.name.ilike(sk_name_clean),
                    )
                )
                .scalars()
                .first()
            )
            if not sk:
                sk = SkillModel(
                    id=uuid.uuid4(),
                    company_id=company_id,
                    name=sk_name_clean,
                    category="Engineering",
                    description=f"{sk_name_clean} technical competency",
                    aliases=[],
                )
                s.add(sk)
                s.flush()
            created_skills.append(sk)

            s.add(
                EmployeeSkillModel(
                    id=uuid.uuid4(),
                    employee_id=emp.id,
                    skill_id=sk.id,
                    proficiency_level=min(100, max(1, body.skill_proficiency)),
                    verification_status=SkillVerificationStatus.VERIFIED,
                    verified_at=now,
                    last_assessed_at=now,
                )
            )

        # 7. Availability / Commitments / Leave
        avail = (body.availability_status or "AVAILABLE").upper()
        if avail == "BUSY":
            s.add(
                EmployeeCommitmentModel(
                    id=uuid.uuid4(),
                    employee_id=emp.id,
                    title="Critical Sprint Milestone Allocation",
                    start_at=now_utc(),
                    end_at=now + timedelta(days=90),
                    hours=Decimal("1200.0"),
                )
            )
        elif avail == "PARTIALLY_AVAILABLE":
            s.add(
                EmployeeCommitmentModel(
                    id=uuid.uuid4(),
                    employee_id=emp.id,
                    title="Core Architecture Maintenance & Support",
                    start_at=now_utc(),
                    end_at=now + timedelta(days=90),
                    hours=Decimal("220.0"),
                )
            )
        elif avail == "ON_LEAVE":
            s.add(
                LeaveRecordModel(
                    id=uuid.uuid4(),
                    employee_id=emp.id,
                    leave_type=LeaveType.ANNUAL,
                    start_at=now_utc(),
                    end_at=now + timedelta(days=60),
                    status=LeaveStatus.APPROVED,
                )
            )

        # 8. Completed Past Tasks & Outcomes (for AI readiness scoring in Task Studio!)
        project = (
            s.execute(select(ProjectModel).where(ProjectModel.company_id == company_id)).scalars().first()
        )

        sample_task_id = None
        task_count = 0
        if body.create_sample_tasks and project and created_skills:
            task_titles = [
                f"Implement {created_skills[0].name} Service Layer",
                f"Optimize Database Architecture in {created_skills[-1].name}",
                f"Deploy Resilient API Gateway for {body.job_title}",
            ]
            for idx, t_title in enumerate(task_titles):
                t_code = f"TSK-ADD-{emp.employee_code}-{idx + 1}"
                tsk = TaskModel(
                    id=uuid.uuid4(),
                    company_id=company_id,
                    task_code=t_code,
                    project_id=project.id,
                    title=t_title,
                    description=f"Production milestone validating {created_skills[0].name} execution competency.",
                    complexity=TaskComplexity.MEDIUM,
                    priority=TaskPriority.HIGH,
                    status=TaskStatus.DONE,
                    estimated_hours=Decimal("24.0"),
                    remaining_estimated_hours=Decimal("0.0"),
                    task_category=TaskCategory.BACKEND_DEVELOPMENT,
                )
                s.add(tsk)
                s.flush()
                task_count += 1
                if not sample_task_id:
                    sample_task_id = tsk.id

                target_sk = created_skills[idx % len(created_skills)]
                s.add(
                    TaskRequiredSkillModel(
                        id=uuid.uuid4(),
                        task_id=tsk.id,
                        skill_id=target_sk.id,
                        minimum_level=70,
                        is_mandatory=True,
                        requires_verification=False,
                        weight=Decimal("1.0"),
                    )
                )

                s.add(
                    TaskAssignmentModel(
                        id=uuid.uuid4(),
                        task_id=tsk.id,
                        employee_id=emp.id,
                        assignment_status=AssignmentStatus.COMPLETED,
                        allocated_hours=Decimal("22.5"),
                        remaining_estimated_hours=Decimal("0.0"),
                    )
                )

                q_score = Decimal(str(round(88.0 + (idx * 3.5), 1)))
                s.add(
                    TaskOutcomeModel(
                        id=uuid.uuid4(),
                        task_id=tsk.id,
                        employee_id=emp.id,
                        quality_score=q_score,
                        accepted=True,
                        rework_count=0,
                        on_time=True,
                        reviewed_at=now - timedelta(days=idx * 7 + 2),
                    )
                )

        # 9. Attendance records
        days_present = int(body.monthly_days_present if body.monthly_days_present is not None else 21)
        start_month = today.replace(day=1)
        cur_day = today
        added_days = 0
        while cur_day >= start_month and added_days < days_present:
            if cur_day.weekday() not in (5, 6):
                cin = datetime.combine(cur_day, time(9, 0), tzinfo=UTC)
                cout = datetime.combine(cur_day, time(17, 0), tzinfo=UTC)
                s.add(
                    AttendanceRecordModel(
                        id=uuid.uuid4(),
                        employee_id=emp.id,
                        work_date=cur_day,
                        check_in=cin,
                        check_out=cout,
                        attendance_status=AttendanceStatus.PRESENT,
                    )
                )
                added_days += 1
            cur_day -= timedelta(days=1)

        # 10. Timesheet entries
        if not sample_task_id:
            sample_t = s.execute(select(TaskModel)).scalars().first()
            if sample_t:
                sample_task_id = sample_t.id

        logged_hours = 0.0
        if sample_task_id and body.monthly_hours_worked is not None and body.monthly_hours_worked > 0:
            remaining = float(body.monthly_hours_worked)
            cur_ts_day = today
            while remaining > 0 and cur_ts_day >= start_month:
                if cur_ts_day.weekday() not in (5, 6):
                    chunk = min(7.5, remaining)
                    s.add(
                        TimesheetEntryModel(
                            id=uuid.uuid4(),
                            task_id=sample_task_id,
                            employee_id=emp.id,
                            entry_date=cur_ts_day,
                            hours=Decimal(str(round(chunk, 2))),
                            description="Production development sprint hours",
                        )
                    )
                    remaining -= chunk
                    logged_hours += chunk
                cur_ts_day -= timedelta(days=1)

        s.commit()
        s.refresh(emp)

        # 11. Build workforce response object
        st_str = st.strftime("%H:%M")
        et_str = et.strftime("%H:%M")
        st_minutes = st.hour * 60 + st.minute
        et_minutes = et.hour * 60 + et.minute
        shift_duration = max(0.0, float((et_minutes - st_minutes) - brk) / 60.0)
        weekly_hours = round(shift_duration * len(workdays), 1)

        if avail == "BUSY":
            avail_cap = 0.0
            comm_hrs = 36.0
        elif avail == "PARTIALLY_AVAILABLE":
            avail_cap = max(0.0, round(weekly_hours - 18.0, 1))
            comm_hrs = 18.0
        elif avail == "ON_LEAVE":
            avail_cap = 0.0
            comm_hrs = 0.0
        else:
            avail_cap = weekly_hours
            comm_hrs = 0.0

        emp_dict = {
            "employee_id": str(emp.id),
            "employee_code": emp.employee_code,
            "full_name": emp.full_name,
            "email": emp.email,
            "job_title": emp.job_title,
            "department_name": dept_name,
            "team_name": team_name,
            "experience_years": float(emp.experience_years or 0.0),
            "employment_status": emp.employment_status.value,
            "timezone": emp.timezone,
            "shift_start": st_str,
            "shift_end": et_str,
            "break_minutes": brk,
            "daily_working_hours": shift_duration,
            "weekly_working_days": len(workdays),
            "weekly_scheduled_hours": weekly_hours,
            "availability_status": avail,
            "available_capacity_hours": avail_cap,
            "committed_work_hours": comm_hrs,
            "utilization_rate": round(comm_hrs / weekly_hours, 2) if weekly_hours > 0 else 0.0,
            "monthly_days_present": added_days,
            "monthly_total_working_days": 22,
            "monthly_hours_worked": round(logged_hours, 1),
            "monthly_expected_hours": round(22 * shift_duration, 1),
            "monthly_leave_days": 1 if avail == "ON_LEAVE" else 0,
            "attendance_rate": round(added_days / 22, 2),
            "completed_tasks_count": task_count,
            "average_quality_score": 91.5 if task_count > 0 else None,
        }

        return {
            "status": "success",
            "message": f"Successfully created employee {emp.full_name} ({emp.employee_code})",
            "employee": emp_dict,
        }


# ===========================================================================
# Aggregated v1 Router
# ===========================================================================

v1_router = APIRouter()
for _router in (
    health_v1_router,
    agent_router,
    recommendations_router,
    evaluation_router,
    employees_router,
    tasks_router,
    workforce_router,
):
    v1_router.include_router(_router)
