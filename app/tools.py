"""Agent tool plane: run workspace context/limits, tenant-scoped read-only query service, 7-step ToolCallPolicy guardrails, and 28 LangGraph @tool definitions."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import math
import re
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from decimal import Decimal
from typing import Annotated, Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolNode, ToolRuntime
from langgraph.prebuilt.tool_node import ToolCallRequest, ToolInvocationError
from langgraph.types import Command
from pydantic import BaseModel, BeforeValidator, Field, ValidationError
from sqlalchemy import exc as sa_exc
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text
from sqlalchemy.engine import Connection

from app.analyzer import TaskAnalyzer
from app.core import (
    DataSourceUnavailableError,
    IncompleteDataError,
    InputValidationError,
    NotFoundError,
    Settings,
    SprintMatchError,
    categorize,
    redact,
)
from app.domain import (
    ALGORITHM_VERSION,
    ActiveTaskSummary,
    AgentMode,
    AvailabilityResult,
    CandidateEvaluation,
    Company,
    Credential,
    Employee,
    EmployeeProfile,
    EmployeeWorkforceData,
    EmploymentStatus,
    ExclusionDetail,
    ExecutionWindow,
    LeaveStatus,
    PerformanceSummary,
    RemainingEffortBasis,
    RequiredSkill,
    RequirementSource,
    Role,
    ScoringConfig,
    SkillVerificationStatus,
    TaskCategory,
    TaskComplexity,
    TaskPriority,
    TaskRecord,
    TaskRequirements,
    TaskStatus,
    ToolExecutionStatus,
    UnitOfWork,
    WindowPreset,
)
from app.engine import (
    AppContainer,
    CandidateInput,
    PerformanceData,
    RecommendationPipeline,
    RequestContext,
    Services,
    SlotScheduler,
    assess_skill,
    match_past_task,
    merge_past_tasks,
    rank_similar_past_tasks,
    summarize_performance,
    task_similarity,
)
from app.llm import MALFORMED_ARGUMENTS_KEY
from app.schemas import (
    ActiveTaskToolOut,
    AssignmentOut,
    AssignmentsOut,
    AttendanceOut,
    AttendanceRecordOut,
    CandidateScoreOut,
    CapacityOut,
    CompletedTaskToolOut,
    CredentialOut,
    CriterionOut,
    DatabaseSchemaOut,
    DependencyOut,
    EligibilityOut,
    EmployeeActiveTasksOut,
    EmployeeAvailabilityOut,
    EmployeeExperienceOut,
    EmployeeGitActivityOut,
    EmployeePastTasksOut,
    EmployeePerformanceOut,
    EmployeeProfileOut,
    EmployeeSkillsOut,
    EmployeeSummaryOut,
    EvaluationOut,
    ExclusionExplanationOut,
    ExclusionOut,
    ExperienceEntryOut,
    FreeBlockOut,
    GitDeliveryItemToolOut,
    GitDeliveryOverviewOut,
    LeaveOut,
    LeavesOut,
    MappedConceptSchemaOut,
    MatchedPastTaskToolOut,
    OutcomeOut,
    ProjectRoleOut,
    RankedCandidateOut,
    RankingOut,
    RecommendationEvidenceOut,
    RequiredSkillOut,
    ScheduleDayOut,
    ScheduleOut,
    SearchEmployeesOut,
    SimilarTaskOut,
    SimilarTasksOut,
    SkillOut,
    SprintOut,
    TableFilter,
    TableRecordsOut,
    TaskDetailsOut,
    TaskProgressHistoryItemOut,
    TaskProgressHistoryOut,
    TaskSkillsOut,
    TeamMemberLoadOut,
    TeamMemberTaskOut,
    TeamWorkloadItemOut,
    TeamWorkloadOut,
    ToolAvailabilityOut,
    ToolPerformanceOut,
    UnmappedTableSchemaOut,
    WorkloadItemOut,
    WorkloadOut,
)

# ===========================================================================
# Agent Runtime Context & Workspace
# ===========================================================================

EXECUTED = {ToolExecutionStatus.OK.value, ToolExecutionStatus.ERROR.value, ToolExecutionStatus.TIMEOUT.value}


@dataclass(frozen=True)
class AgentLimits:
    max_tool_rounds: int = 5
    max_tool_calls: int = 20
    tool_timeout_seconds: float = 10.0
    max_result_items: int = 25
    max_result_chars: int = 12_000
    max_profile_expansions: int = 10

    @classmethod
    def from_settings(cls, s: Settings) -> AgentLimits:
        return cls(
            max_tool_rounds=s.agent_max_tool_rounds,
            max_tool_calls=s.agent_max_tool_calls,
            tool_timeout_seconds=s.agent_tool_timeout_seconds,
            max_result_items=s.agent_max_tool_result_items,
            max_result_chars=s.agent_max_tool_result_chars,
            max_profile_expansions=s.agent_max_profile_expansions,
        )


def call_signature(name: str, args: dict[str, Any]) -> str:
    normalized = json.dumps(args, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(f"{name}:{normalized}".encode()).hexdigest()[:24]


class RunWorkspace:
    """Per-invocation scratch space, never checkpointed.

    Heavy domain objects (full profiles, raw workforce records, outcomes) live here; the checkpointed graph
    state only holds identifiers and computed summaries. After a resume in another process the workspace is
    empty and nodes reload the authoritative data from PostgreSQL. Tool-policy bookkeeping (budget, duplicate
    detection, profile expansion) is rebuilt from the checkpointed tool records on first use.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.profiles: dict[UUID, EmployeeProfile] | None = None
        self.workforce: dict[UUID, EmployeeWorkforceData] | None = None
        self.holidays: set[date] | None = None
        self.performance: PerformanceData | None = None
        self._results: dict[str, Future[str]] = {}
        self._calls_used: int | None = None
        self._expanded: set[str] = set()
        self._attempts: dict[str, int] = {}

    def count_attempt(self, node: str) -> int:
        """Attempt number of ``node`` in this invocation (LangGraph's RetryPolicy re-runs the node)."""
        with self.lock:
            self._attempts[node] = self._attempts.get(node, 0) + 1
            return self._attempts[node]

    # tool policy
    def sync_tool_state(self, records: list[dict[str, Any]], messages: list[Any]) -> None:
        with self.lock:
            if self._calls_used is not None:
                return
            self._calls_used = sum(1 for r in records if r.get("status") in EXECUTED)
            contents = {getattr(m, "tool_call_id", None): m.content for m in messages}
            for r in records:
                args = r.get("arguments_summary") or {}
                ref = args.get("employee_id")
                if isinstance(ref, str | UUID) and r.get("status") in EXECUTED:
                    self._expanded.add(str(ref).strip().upper())
                sig = args.get("_signature")
                content = contents.get(r.get("tool_call_id"))
                if r.get("status") == ToolExecutionStatus.OK.value and sig and isinstance(content, str):
                    fut: Future[str] = Future()
                    fut.set_result(content)
                    self._results.setdefault(sig, fut)

    def claim(self, signature: str) -> tuple[bool, Future[str]]:
        """(True, future) for the first call with this signature; (False, future of the first) otherwise."""
        with self.lock:
            if signature in self._results:
                return False, self._results[signature]
            fut: Future[str] = Future()
            self._results[signature] = fut
            return True, fut

    def acquire_call(self, limit: int) -> bool:
        with self.lock:
            used = self._calls_used or 0
            if used >= limit:
                return False
            self._calls_used = used + 1
            return True

    def expand_employee(self, ref: str, limit: int) -> bool:
        key = ref.strip().upper()
        with self.lock:
            if key in self._expanded:
                return True
            if len(self._expanded) >= limit:
                return False
            self._expanded.add(key)
            return True


@dataclass
class AgentContext:
    container: AppContainer
    request: RequestContext
    agent_mode: AgentMode = AgentMode.DISABLED
    agent_mode_reason: str | None = None
    chat_model: BaseChatModel | None = None
    limits: AgentLimits = field(default_factory=AgentLimits)
    workspace: RunWorkspace = field(default_factory=RunWorkspace)
    explanation_mode: str = "deterministic"
    persist: bool = True

    @property
    def llm_provider(self) -> str | None:
        return self.container.llm.name if self.container.llm else None

    @property
    def llm_model(self) -> str | None:
        return self.container.llm.model if self.container.llm else None

    @contextmanager
    def services(
        self, *, read_only: bool = False, statement_timeout_ms: int | None = None
    ) -> Iterator[Services]:
        """A short-lived unit of work per node/tool (thread-safe: nothing is shared between calls)."""
        with self.container.uow_factory(
            read_only=read_only, statement_timeout_ms=statement_timeout_ms
        ) as uow:
            yield self.container.services(uow)

# ===========================================================================
# Tenant-Scoped Read-Only Agent Query Service
# ===========================================================================

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MAX_RANGE_DAYS = 62
_SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]{0,127}$")
_SENSITIVE_COLUMN_RE = re.compile(
    r"(?:password|passwd|secret|token|api_key|hash|salt|ssn|salary|compensation|bank|iban|card|cvv|private_key)",
    re.IGNORECASE,
)
_MAX_CELL_CHARS = 300
_MAX_DEFAULT_COLUMNS = 30
_EXCLUDED_SCHEMAS = frozenset({"pg_catalog", "information_schema", "pg_toast", "agent_checkpoints"})
_EXCLUDED_TABLES = frozenset({"spatial_ref_sys", "information_schema"})
_EXCLUDED_TABLE_PREFIXES = ("alembic_", "pg_", "sqlite_", "agent_checkpoints.")

_NATIVE_CONCEPT_TABLES: tuple[tuple[str, str], ...] = (
    ("employees", "employees"),
    ("skills", "skills"),
    ("employee_skills", "employee_skills"),
    ("departments", "departments"),
    ("teams", "teams"),
    ("tasks", "tasks"),
    ("task_assignments", "task_assignments"),
    ("projects", "projects"),
    ("companies", "companies"),
    ("leaves", "leave_records"),
    ("attendance", "attendance_records"),
    ("work_schedule", "work_schedule_days"),
    ("holidays", "calendar_holidays"),
    ("project_members", "project_members"),
    ("task_required_skills", "task_required_skills"),
    ("sprints", "sprints"),
    ("task_outcomes", "task_outcomes"),
    ("timesheets", "timesheet_entries"),
)

# Indirect tenant scoping predicates for native SprintMatch child tables that lack a direct company_id column.
_NATIVE_INDIRECT_TENANT_SCOPE: dict[str, tuple[str, str]] = {
    "employee_skills": ("employee_id", 'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id'),
    "employee_experiences": (
        "employee_id",
        'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id',
    ),
    "employee_credentials": (
        "employee_id",
        'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id',
    ),
    "work_schedule_days": (
        "employee_id",
        'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id',
    ),
    "attendance_records": (
        "employee_id",
        'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id',
    ),
    "leave_records": ("employee_id", 'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id'),
    "task_assignments": (
        "employee_id",
        'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id',
    ),
    "task_schedule_slots": (
        "employee_id",
        'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id',
    ),
    "timesheet_entries": (
        "employee_id",
        'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id',
    ),
    "employee_commitments": (
        "employee_id",
        'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id',
    ),
    "task_outcomes": ("employee_id", 'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id'),
    "project_members": ("employee_id", 'SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id'),
    "task_required_skills": ("task_id", 'SELECT "id" FROM "tasks" WHERE "company_id" = :_tenant_company_id'),
    "task_dependencies": ("task_id", 'SELECT "id" FROM "tasks" WHERE "company_id" = :_tenant_company_id'),
    "teams": ("department_id", 'SELECT "id" FROM "departments" WHERE "company_id" = :_tenant_company_id'),
    "sprints": ("project_id", 'SELECT "id" FROM "projects" WHERE "company_id" = :_tenant_company_id'),
    "agent_execution_logs": (
        "recommendation_id",
        'SELECT "id" FROM "recommendation_runs" WHERE "company_id" = :_tenant_company_id',
    ),
    "agent_tool_executions": (
        "recommendation_id",
        'SELECT "id" FROM "recommendation_runs" WHERE "company_id" = :_tenant_company_id',
    ),
    "agent_run_errors": (
        "recommendation_id",
        'SELECT "id" FROM "recommendation_runs" WHERE "company_id" = :_tenant_company_id',
    ),
    "recommendation_candidates": (
        "recommendation_id",
        'SELECT "id" FROM "recommendation_runs" WHERE "company_id" = :_tenant_company_id',
    ),
    "employee_skill_evidence": (
        "employee_skill_id",
        'SELECT "id" FROM "employee_skills" WHERE "employee_id" IN '
        '(SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id)',
    ),
    "employee_experience_skills": (
        "experience_id",
        'SELECT "id" FROM "employee_experiences" WHERE "employee_id" IN '
        '(SELECT "id" FROM "employees" WHERE "company_id" = :_tenant_company_id)',
    ),
}


def _is_excluded_table(schema_name: str | None, table_name: str) -> bool:
    sch = (schema_name or "").strip().lower()
    if sch and (sch in _EXCLUDED_SCHEMAS or sch.startswith("pg_")):
        return True
    tbl = table_name.strip().lower()
    if not tbl or tbl in _EXCLUDED_TABLES:
        return True
    return tbl.startswith(_EXCLUDED_TABLE_PREFIXES)


def _quote_ident_safe(identifier: str, dialect: str | None = None) -> str:
    if not _SAFE_IDENT.match(identifier):
        raise InputValidationError(f"Invalid SQL identifier: {identifier[:60]!r}")
    if (dialect or "").lower().startswith(("mysql", "mariadb")):
        return f"`{identifier}`"
    return f'"{identifier}"'


def _quote_table_safe(table_ref: str, dialect: str | None = None) -> str:
    import app.discovery as discovery_mod

    fn = getattr(discovery_mod, "quote_table", None)
    if callable(fn):
        try:
            return str(fn(table_ref, dialect))
        except Exception as exc:
            raise InputValidationError(f"Invalid table name: {table_ref[:80]!r}") from exc
    parts = table_ref.split(".")
    if not 1 <= len(parts) <= 2 or not all(_SAFE_IDENT.match(p) for p in parts):
        raise InputValidationError(f"Invalid table name: {table_ref[:80]!r}")
    return ".".join(_quote_ident_safe(p, dialect) for p in parts)


def _truncate_text(value: str) -> str:
    cleaned = redact(value)
    if len(cleaned) > _MAX_CELL_CHARS:
        return cleaned[: _MAX_CELL_CHARS - 3] + "..."
    return cleaned


def _sanitize_cell(value: Any) -> Any:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, datetime | date | dt_time):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return f"<binary:{len(value)} bytes>"
    if isinstance(value, str):
        return _truncate_text(value)
    if isinstance(value, list | tuple):
        sanitized = [_sanitize_cell(v) for v in value[:25]]
        serialized = json.dumps(sanitized, ensure_ascii=False, default=str)
        if len(serialized) > _MAX_CELL_CHARS:
            return _truncate_text(serialized)
        return sanitized
    if isinstance(value, dict):
        sanitized_dict = {
            _truncate_text(str(k)): _sanitize_cell(v) for k, v in list(value.items())[:25]
        }
        serialized = json.dumps(sanitized_dict, ensure_ascii=False, default=str)
        if len(serialized) > _MAX_CELL_CHARS:
            return _truncate_text(serialized)
        return sanitized_dict
    return _truncate_text(str(value))


def _summary(e: Employee) -> EmployeeSummaryOut:
    return EmployeeSummaryOut(
        employee_code=e.employee_code,
        name=e.full_name,
        job_title=e.job_title,
        department=e.department_name,
        team=e.team_name,
        employment_status=e.employment_status.value,
        experience_years=e.experience_years,
    )


def _performance(p: PerformanceSummary) -> ToolPerformanceOut:
    return ToolPerformanceOut(
        outcomes_reviewed=p.outcome_count,
        quality_samples=p.quality_sample_count,
        quality_mean=p.raw_quality_mean,
        acceptance_rate=p.acceptance_rate,
        average_rework=p.average_rework,
        reliability_samples=p.reliability_sample_count,
        on_time_rate=p.on_time_rate,
        attributable_delays=p.attributable_delays,
        excused_delays=p.excused_delays,
    )


def _availability(a: AvailabilityResult) -> ToolAvailabilityOut:
    return ToolAvailabilityOut(
        window_start=a.window.start,
        window_end=a.window.end,
        status=a.status.value,
        presence=a.presence.value,
        scheduled_hours=a.scheduled_hours,
        holiday_hours=a.holiday_hours,
        leave_hours=a.leave_hours,
        pending_leave_hours=a.pending_leave_hours,
        available_working_hours=a.available_working_hours,
        committed_work_hours=a.committed_work_hours,
        other_commitment_hours=a.other_commitment_hours,
        available_capacity_hours=a.available_capacity_hours,
        overcommitted_hours=a.overcommitted_hours,
        workload_certainty=a.workload_certainty.value,
        has_schedule=a.has_schedule,
        warnings=list(a.warnings),
    )


def _required_skill(s: RequiredSkill) -> RequiredSkillOut:
    return RequiredSkillOut(
        skill=s.skill_name,
        minimum_level=s.minimum_level,
        mandatory=s.mandatory,
        weight=s.weight,
        requires_verification=s.requires_verification,
        source=s.source.value,
    )


def _exclusions(reasons: tuple[ExclusionDetail, ...]) -> list[ExclusionOut]:
    return [ExclusionOut(code=r.code.value, message=r.message, details=dict(r.details)) for r in reasons]


_VALID_GIT_PROVIDERS = frozenset({"github", "gitlab"})
_VALID_GIT_DELIVERY_STATES = frozenset(
    {"MERGED", "SUBMITTED", "CHANGES_REQUESTED", "IN_PROGRESS", "NOT_SUBMITTED", "OVERDUE"}
)


def _empty_git_snapshot() -> dict[str, Any]:
    return {
        "connections": [],
        "kpis": {
            "total_tracked": 0,
            "merged_count": 0,
            "submitted_count": 0,
            "changes_requested_count": 0,
            "in_progress_count": 0,
            "not_submitted_count": 0,
            "overdue_count": 0,
            "total_comments": 0,
            "total_commits": 0,
            "completion_rate_percent": 0.0,
        },
        "items": [],
        "developer_summary": None,
        "developer_matrix": [],
    }


def _optional_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        cleaned = val.strip().lstrip("#!")
        if cleaned.isdigit():
            return int(cleaned)
    return None


def _git_item_to_tool_out(raw: Mapping[str, Any]) -> GitDeliveryItemToolOut:
    action_summary: str | None = None
    raw_summary = raw.get("latest_action_summary")
    if isinstance(raw_summary, str) and raw_summary.strip():
        action_summary = _truncate_text(raw_summary.strip())
    else:
        latest_action = raw.get("latest_action")
        if isinstance(latest_action, Mapping):
            cand = latest_action.get("summary") or latest_action.get("message") or latest_action.get("text")
            if isinstance(cand, str) and cand.strip():
                action_summary = _truncate_text(cand.strip())
        elif isinstance(latest_action, str) and latest_action.strip():
            action_summary = _truncate_text(latest_action.strip())

    updated_raw = raw.get("updated_at")
    if isinstance(updated_raw, datetime | date):
        updated_str: str | None = updated_raw.isoformat()
    elif updated_raw is not None and str(updated_raw).strip():
        updated_str = _truncate_text(str(updated_raw).strip())
    else:
        updated_str = None

    task_code_raw = raw.get("task_code")
    branch_raw = raw.get("branch")
    assignee_raw = raw.get("assignee_name")
    merged_by_raw = raw.get("merged_by_name")
    return GitDeliveryItemToolOut(
        task_code=_truncate_text(str(task_code_raw).strip())
        if task_code_raw is not None and str(task_code_raw).strip()
        else None,
        title=_truncate_text(str(raw.get("title") or raw.get("pr_title") or "").strip()),
        provider=str(raw.get("provider") or "").strip().lower(),
        repo_name=_truncate_text(str(raw.get("repo_name") or raw.get("repo") or "").strip()),
        branch=_truncate_text(str(branch_raw).strip())
        if branch_raw is not None and str(branch_raw).strip()
        else None,
        pr_number=_optional_int(raw.get("pr_number")),
        issue_number=_optional_int(raw.get("issue_number")),
        delivery_state=str(raw.get("delivery_state") or "NOT_SUBMITTED").strip().upper(),
        assignee_name=_truncate_text(str(assignee_raw).strip())
        if assignee_raw is not None and str(assignee_raw).strip()
        else None,
        merged_by_name=_truncate_text(str(merged_by_raw).strip())
        if merged_by_raw is not None and str(merged_by_raw).strip()
        else None,
        comments_count=max(0, int(raw.get("comments_count") or 0)),
        latest_action_summary=action_summary,
        updated_at=updated_str,
    )


class AgentQueryService:
    def __init__(
        self,
        services: Services,
        company: Company,
        *,
        as_of: datetime,
        config: ScoringConfig,
        analyzer: TaskAnalyzer,
        current_requirements: TaskRequirements | None = None,
        current_task_code: str | None = None,
        current_window: ExecutionWindow | None = None,
        adapter_kind: str = "native",
        schema_mapping: Any | None = None,
        container: AppContainer | None = None,
    ) -> None:
        if analyzer.llm is not None:  # pragma: no cover - guarded by the container
            raise ValueError("tool queries must use the deterministic analyzer (no nested LLM calls)")
        self.s = services
        self.uow: UnitOfWork = services.uow
        self.company = company
        self.as_of = as_of
        self.config = config
        self.analyzer = analyzer
        self.current_requirements = current_requirements
        self.current_task_code = current_task_code
        self.current_window = current_window
        self.container = container
        uow_mapping = getattr(self.uow, "mapping", None)
        if schema_mapping is None and uow_mapping is not None:
            schema_mapping = uow_mapping
        if adapter_kind == "native" and (
            hasattr(self.uow, "describe_data_source") or uow_mapping is not None
        ):
            adapter_kind = "adaptive"
        self.adapter_kind = adapter_kind
        self.schema_mapping = schema_mapping
        self.pipeline = RecommendationPipeline(services, company)
        self.tz = ZoneInfo(company.timezone)

    # resolution helpers
    def employee(self, ref: str) -> Employee:
        ref = ref.strip()
        try:
            found = self.uow.employees.get_employee(self.company.id, uuid.UUID(ref))
        except ValueError:
            found = self.uow.employees.get_employee_by_code(self.company.id, ref)
        if found is None:
            raise NotFoundError(f"Employee {ref!r} not found", details={"employee_id": ref})
        return found

    def profile(self, ref: str) -> EmployeeProfile:
        e = self.employee(ref)
        profile = self.uow.employees.get_profiles(self.company.id, [e.id]).get(e.id)
        if profile is None:  # pragma: no cover - same transaction
            raise NotFoundError(f"Employee {ref!r} not found")
        return profile

    def task(self, ref: str) -> TaskRecord:
        ref = ref.strip()
        try:
            found = self.uow.tasks.get_task(self.company.id, uuid.UUID(ref))
        except ValueError:
            found = self.uow.tasks.get_task_by_code(self.company.id, ref)
        if found is None:
            raise NotFoundError(f"Task {ref!r} not found", details={"task_id": ref})
        return found

    def requirements(self, task_ref: str | None) -> tuple[TaskRequirements, str | None]:
        """Requirements of ``task_ref``, or of the task under analysis in this run when omitted."""
        if task_ref is None or (self.current_task_code and task_ref.strip() == self.current_task_code):
            if self.current_requirements is None:
                raise IncompleteDataError("The task under analysis has no validated requirements yet")
            return self.current_requirements, self.current_task_code
        from app.engine import task_input_from_record

        record = self.task(task_ref)
        catalog = self.uow.tasks.get_skill_catalog(self.company.id)
        analysis = self.analyzer.analyze(task_input_from_record(record), catalog)
        if analysis.requirements is None:
            raise IncompleteDataError(
                f"Task {record.task_code} lacks critical information",
                details={"missing_information": list(analysis.missing_information)},
            )
        return analysis.requirements, record.task_code

    def window(self, start: datetime | None, end: datetime | None) -> ExecutionWindow:
        if start is None and end is None:
            if self.current_window is None:
                raise InputValidationError("window_start and window_end are required")
            return self.current_window
        if start is None or end is None:
            raise InputValidationError("Provide both window_start and window_end, or neither")
        start = start if start.tzinfo else start.replace(tzinfo=self.tz)
        end = end if end.tzinfo else end.replace(tzinfo=self.tz)
        if end - start > timedelta(days=_MAX_RANGE_DAYS):
            raise InputValidationError(f"Execution windows are limited to {_MAX_RANGE_DAYS} days")
        return ExecutionWindow(start=start, end=end, preset=WindowPreset.EXPLICIT)

    def date_range(
        self, start: date | None, end: date | None, *, offset_days: int, length_days: int
    ) -> tuple[date, date]:
        """Defaults: [today + offset, today + offset + length]; one given bound anchors the other."""
        today = self.as_of.astimezone(self.tz).date()
        if start is None and end is None:
            start = today + timedelta(days=offset_days)
        if start is None:
            assert end is not None
            start = end - timedelta(days=length_days)
        if end is None:
            end = start + timedelta(days=length_days)
        if end < start:
            raise InputValidationError("end_date must not be before start_date")
        if (end - start).days > _MAX_RANGE_DAYS:
            raise InputValidationError(f"Date ranges are limited to {_MAX_RANGE_DAYS} days")
        return start, end

    def _range_window(self, start: date, end: date) -> ExecutionWindow:
        return ExecutionWindow(
            start=datetime.combine(start, dt_time.min, tzinfo=self.tz),
            end=datetime.combine(end + timedelta(days=1), dt_time.min, tzinfo=self.tz),
        )

    def _workforce(
        self, e: Employee, window: ExecutionWindow, *, attendance_since: datetime | None = None
    ) -> tuple[EmployeeWorkforceData, AvailabilityResult]:
        if attendance_since is None:
            data, holidays = self.s.workforce.workforce_data(self.company, [e.id], window, self.as_of)
        else:
            data = self.uow.workforce.get_workforce_data(
                self.company.id,
                [e.id],
                window_start=window.start,
                window_end=window.end,
                attendance_since=attendance_since,
            )
            holidays = self.s.workforce.holidays(
                self.company, attendance_since.date(), window.end.date() + timedelta(days=1)
            )
        wf = data[e.id]
        return wf, self.s.workforce.calculate(data, window, self.as_of, holidays)[e.id]

    def _credential(self, c: Credential) -> CredentialOut:
        valid = c.verification_status != SkillVerificationStatus.REJECTED and (
            c.expires_at is None or c.expires_at >= self.as_of.date()
        )
        return CredentialOut(
            name=c.name,
            credential_type=c.credential_type.value,
            issuer=c.issuer,
            verification=c.verification_status.value,
            issued_at=c.issued_at,
            expires_at=c.expires_at,
            valid_on_evaluation_date=valid,
        )

    def _skills(self, profile: EmployeeProfile) -> list[SkillOut]:
        evidence: dict[uuid.UUID, list[str]] = defaultdict(list)
        for ev in profile.evidence:
            evidence[ev.skill_id].append(ev.evidence_type.value)
        out = []
        for s in profile.skills:
            a = assess_skill(s, self.as_of, self.config.skills)
            out.append(
                SkillOut(
                    skill=s.skill_name,
                    declared_level=s.proficiency_level,
                    verification=s.verification_status.value,
                    effective_level=a.effective_level,
                    months_since_assessment=a.months_since_assessment,
                    stale=a.stale,
                    evidence_count=len(evidence[s.skill_id]),
                    evidence_types=sorted(set(evidence[s.skill_id])),
                )
            )
        return out

    def _projects(self, profile: EmployeeProfile) -> list[ProjectRoleOut]:
        history = self.uow.performance.get_project_history(self.company.id, [profile.employee.id]).get(
            profile.employee.id, {}
        )
        roles = {m.project_id: (m.project_name, m.role) for m in profile.memberships}
        out = [
            ProjectRoleOut(project=name, role=role, completed_tasks=history.get(pid, 0))
            for pid, (name, role) in roles.items()
        ]
        return sorted(out, key=lambda p: (-p.completed_tasks, p.project))

    # employees
    def search_employees(
        self,
        *,
        department: str | None,
        team: str | None,
        job_title: str | None,
        required_skills: list[str],
        employment_status: EmploymentStatus | None,
        limit: int,
    ) -> SearchEmployeesOut:
        page = self.uow.employees.search_employees(
            self.company.id,
            department=department,
            team=team,
            job_title=job_title,
            skill_names=tuple(required_skills),
            status=employment_status,
            limit=limit,
        )
        return SearchEmployeesOut(
            total=page.total, returned=len(page.items), employees=[_summary(e) for e in page.items]
        )

    def employee_profile(self, ref: str) -> EmployeeProfileOut:
        profile = self.profile(ref)
        e = profile.employee
        window = self.current_window or self.window(self.as_of, self.as_of + timedelta(days=7))
        wf, availability = self._workforce(e, window)
        outcomes = self.uow.performance.get_outcomes(self.company.id, [e.id]).get(e.id, [])
        merged_past = merge_past_tasks(outcomes, profile.completed_tasks)
        similar = (
            rank_similar_past_tasks(
                self.current_requirements,
                outcomes,
                profile.completed_tasks,
                threshold=self.config.performance.similarity_threshold,
            )
            if self.current_requirements is not None
            else []
        )
        return EmployeeProfileOut(
            employee=_summary(e),
            hire_date=e.hire_date,
            skills=self._skills(profile),
            certifications=[self._credential(c) for c in profile.credentials],
            projects=self._projects(profile),
            performance=_performance(
                summarize_performance(e.id, outcomes, self.config.performance, self.current_requirements)
            ),
            availability_in_window=_availability(availability),
            current_assignments=len(wf.assignments),
            completed_tasks=[CompletedTaskToolOut.from_domain(ct) for ct in merged_past[:15]],
            similar_past_tasks=[MatchedPastTaskToolOut.from_domain(m) for m in similar[:5]],
        )

    def employee_past_tasks(
        self,
        ref: str,
        *,
        task_category: TaskCategory | None = None,
        limit: int = 15,
    ) -> EmployeePastTasksOut:
        profile = self.profile(ref)
        e = profile.employee
        outcomes = self.uow.performance.get_outcomes(self.company.id, [e.id]).get(e.id, [])
        merged_past = merge_past_tasks(outcomes, profile.completed_tasks)
        if task_category is not None:
            filtered = [ct for ct in merged_past if ct.task_category == task_category]
        else:
            filtered = merged_past
        similar = (
            rank_similar_past_tasks(
                self.current_requirements,
                outcomes,
                profile.completed_tasks,
                threshold=self.config.performance.similarity_threshold,
            )
            if self.current_requirements is not None
            else []
        )
        return EmployeePastTasksOut(
            employee_code=e.employee_code,
            name=e.full_name,
            total_completed_tasks=len(merged_past),
            completed_tasks=[CompletedTaskToolOut.from_domain(ct) for ct in filtered[:limit]],
            similar_to_current_task=[MatchedPastTaskToolOut.from_domain(m) for m in similar[:5]],
        )

    def employee_skills(self, ref: str) -> EmployeeSkillsOut:
        profile = self.profile(ref)
        return EmployeeSkillsOut(employee_code=profile.employee.employee_code, skills=self._skills(profile))

    def employee_experience(self, ref: str) -> EmployeeExperienceOut:
        profile = self.profile(ref)
        today = self.as_of.date()
        return EmployeeExperienceOut(
            employee_code=profile.employee.employee_code,
            experience_years=profile.employee.experience_years,
            experiences=[
                ExperienceEntryOut(
                    organization_or_project=x.organization_or_project,
                    role=x.role,
                    start_date=x.start_date,
                    end_date=x.end_date,
                    years=round(((x.end_date or today) - x.start_date).days / 365.25, 1),
                    skills=list(x.skill_names),
                )
                for x in profile.experiences
            ],
            projects=self._projects(profile),
            certifications_and_training=[self._credential(c) for c in profile.credentials],
        )

    def employee_performance(
        self,
        ref: str,
        *,
        date_from: date | None,
        date_to: date | None,
        task_category: TaskCategory | None,
        recent_limit: int,
    ) -> EmployeePerformanceOut:
        e = self.employee(ref)
        outcomes = self.uow.performance.get_outcomes(self.company.id, [e.id]).get(e.id, [])
        selected = [
            o
            for o in outcomes
            if (task_category is None or o.task_category == task_category)
            and (date_from is None or (o.reviewed_at is not None and o.reviewed_at.date() >= date_from))
            and (date_to is None or (o.reviewed_at is not None and o.reviewed_at.date() <= date_to))
        ]
        recent = sorted(selected, key=lambda o: o.reviewed_at or datetime.min.replace(tzinfo=self.tz))
        return EmployeePerformanceOut(
            employee_code=e.employee_code,
            filters={
                "date_from": date_from.isoformat() if date_from else None,
                "date_to": date_to.isoformat() if date_to else None,
                "task_category": task_category.value if task_category else None,
            },
            summary=_performance(summarize_performance(e.id, selected, self.config.performance)),
            recent_outcomes=[
                OutcomeOut(
                    task_code=o.task_code,
                    task_category=o.task_category.value if o.task_category else None,
                    complexity=o.complexity.value if o.complexity else None,
                    quality_score=o.quality_score,
                    accepted=o.accepted,
                    rework_count=o.rework_count,
                    on_time=o.on_time,
                    delay_reason=o.delay_reason.value if o.delay_reason else None,
                    reviewed_at=o.reviewed_at.date() if o.reviewed_at else None,
                )
                for o in reversed(recent[-recent_limit:])
            ],
            periodic_reviews=[
                EvaluationOut(
                    period_start=v.period_start,
                    period_end=v.period_end,
                    technical_quality=v.technical_quality,
                    delivery=v.delivery,
                    collaboration=v.collaboration,
                )
                for v in self.uow.performance.get_evaluations(self.company.id, e.id)
            ],
        )

    # workforce
    def attendance(self, ref: str, start: date | None, end: date | None) -> AttendanceOut:
        e = self.employee(ref)
        start, end = self.date_range(start, end, offset_days=-14, length_days=14)
        since = datetime.combine(start, dt_time.min, tzinfo=self.tz)
        window = self.current_window or self._range_window(end, end)
        wf, availability = self._workforce(e, window, attendance_since=since)
        return AttendanceOut(
            employee_code=e.employee_code,
            presence_at_evaluation_time=availability.presence.value,
            start_date=start,
            end_date=end,
            records=[
                AttendanceRecordOut(
                    work_date=r.work_date, status=r.status.value, check_in=r.check_in, check_out=r.check_out
                )
                for r in sorted(wf.attendance, key=lambda r: r.work_date)
                if start <= r.work_date <= end
            ],
        )

    def leaves(self, ref: str, start: date | None, end: date | None) -> LeavesOut:
        e = self.employee(ref)
        start, end = self.date_range(start, end, offset_days=0, length_days=14)
        window = self._range_window(start, end)
        wf, availability = self._workforce(e, window)
        return LeavesOut(
            employee_code=e.employee_code,
            start_date=start,
            end_date=end,
            leaves=[
                LeaveOut(
                    leave_type=lv.leave_type.value,
                    status=lv.status.value,
                    start_at=lv.start_at,
                    end_at=lv.end_at,
                )
                for lv in sorted(wf.leaves, key=lambda lv: lv.start_at)
                if lv.status in (LeaveStatus.APPROVED, LeaveStatus.REQUESTED)
            ],
            approved_leave_hours_in_range=availability.leave_hours,
            pending_leave_hours_in_range=availability.pending_leave_hours,
        )

    def schedule(self, ref: str, start: date | None, end: date | None) -> ScheduleOut:
        e = self.employee(ref)
        start, end = self.date_range(start, end, offset_days=0, length_days=6)
        window = self._range_window(start, end)
        wf, availability = self._workforce(e, window)
        holidays = sorted(d for d in self.s.workforce.holidays(self.company, start, end) if start <= d <= end)
        return ScheduleOut(
            employee_code=e.employee_code,
            timezone=wf.timezone,
            has_schedule=bool(wf.schedule),
            weekly_schedule=[
                ScheduleDayOut(
                    weekday=_WEEKDAYS[d.weekday],
                    start_time=d.start_time.isoformat(timespec="minutes"),
                    end_time=d.end_time.isoformat(timespec="minutes"),
                    break_minutes=d.break_minutes,
                )
                for d in sorted(wf.schedule, key=lambda d: d.weekday)
            ],
            start_date=start,
            end_date=end,
            holidays_in_range=holidays,
            scheduled_hours_in_range=availability.scheduled_hours,
            holiday_hours_in_range=availability.holiday_hours,
        )

    def assignments(self, ref: str, window: ExecutionWindow) -> AssignmentsOut:
        e = self.employee(ref)
        wf, avail = self._workforce(e, window)
        holidays = self.s.workforce.holidays(
            self.company, window.start.date(), window.end.date() + timedelta(days=1)
        )
        snap = SlotScheduler(self.config.workload, self.config.eligibility).build_snapshot(
            wf, avail, as_of=self.as_of, company=self.company, holidays=holidays
        )
        by_assign = {t.assignment_id: t for t in (*snap.active_tasks, *snap.completed_tasks_in_window)}
        return AssignmentsOut(
            employee_code=e.employee_code,
            window_start=window.start,
            window_end=window.end,
            assignments=[
                AssignmentOut(
                    task_code=a.task_code,
                    task_title=a.task_title,
                    status=a.assignment_status.value,
                    planned_start=a.planned_start,
                    planned_end=a.planned_end,
                    allocated_hours=a.allocated_hours,
                    remaining_estimated_hours=a.remaining_estimated_hours,
                    active_assignees=a.active_assignee_count,
                    logged_hours=a.logged_hours,
                    task_status=a.task_status.value if a.task_status else None,
                    task_priority=a.task_priority.value if a.task_priority else None,
                    progress_percent=snap_t.progress_percent
                    if (snap_t := by_assign.get(a.id)) is not None
                    else a.progress_percent,
                    deadline=a.deadline,
                    is_blocked=a.is_blocked,
                    is_stale=snap_t.is_stale if snap_t is not None else False,
                    is_at_risk=snap_t.is_at_risk if snap_t is not None else False,
                )
                for a in sorted(wf.assignments, key=lambda a: a.task_code)
            ],
        )

    @staticmethod
    def _active_task_out(t: ActiveTaskSummary) -> ActiveTaskToolOut:
        return ActiveTaskToolOut(
            task_code=t.task_code,
            title=t.title,
            task_status=t.task_status.value,
            assignment_status=t.assignment_status.value,
            priority=t.priority.value,
            progress_percent=t.progress_percent,
            progress_source=t.progress_source,
            allocated_hours=t.allocated_hours,
            logged_hours=t.logged_hours,
            remaining_hours=t.remaining_hours,
            deadline=t.deadline,
            is_blocked=t.is_blocked,
            is_stale=t.is_stale,
            is_at_risk=t.is_at_risk,
        )

    def _default_window(self) -> ExecutionWindow:
        if self.current_window is not None:
            return self.current_window
        resolved, _ = self.s.workforce.resolve_window(self.company, self.as_of, None)
        return resolved

    def team_workload(self, team: str | None = None, department: str | None = None) -> TeamWorkloadOut:
        window = self._default_window()
        summaries, snapshots, avail, profiles = self.s.workforce.team_workloads(
            self.company,
            window,
            self.as_of,
            team_filter=team,
            department_filter=department,
            min_slot_hours=self.config.workload.min_slot_hours,
            workload_policy=self.config.workload,
        )
        items: list[TeamWorkloadItemOut] = []
        for s in summaries:
            members: list[TeamMemberLoadOut] = []
            for eid in sorted(s.member_ids, key=lambda u: profiles[u].employee.employee_code if u in profiles else str(u)):
                prof = profiles.get(eid)
                av = avail.get(eid)
                snap = snapshots.get(eid)
                if prof is None or av is None:
                    continue
                members.append(
                    TeamMemberLoadOut(
                        employee_code=prof.employee.employee_code,
                        name=prof.employee.full_name,
                        availability_status=av.status.value,
                        available_capacity_hours=av.available_capacity_hours,
                        committed_hours=round(av.committed_work_hours + av.other_commitment_hours, 2),
                        active_wip_count=snap.active_wip_count if snap else 0,
                        active_tasks=[
                            TeamMemberTaskOut(
                                task_code=t.task_code,
                                title=t.title,
                                priority=t.priority.value,
                                progress_percent=t.progress_percent,
                                remaining_hours=t.remaining_hours,
                                is_blocked=t.is_blocked,
                                is_stale=t.is_stale,
                                is_at_risk=t.is_at_risk,
                            )
                            for t in (snap.active_tasks if snap else ())
                        ],
                    )
                )
            items.append(
                TeamWorkloadItemOut(
                    team_id=str(s.team_id) if s.team_id else None,
                    team_name=s.team_name,
                    department_name=s.department_name,
                    member_count=s.member_count,
                    available_count=s.available_count,
                    partially_available_count=s.partially_available_count,
                    busy_count=s.busy_count,
                    unavailable_count=s.unavailable_count,
                    utilization=s.utilization,
                    is_saturated=s.is_saturated,
                    free_capacity_hours=s.free_capacity_hours,
                    earliest_free_slot_start=s.earliest_free_slot_start,
                    active_tasks_count=s.active_tasks_count,
                    members=members,
                )
            )
        return TeamWorkloadOut(
            window_start=window.start,
            window_end=window.end,
            total_teams=len(items),
            teams=items,
        )

    def employee_active_tasks(
        self, ref: str, *, include_completed_in_window: bool = True
    ) -> EmployeeActiveTasksOut:
        profile = self.profile(ref)
        e = profile.employee
        window = self._default_window()
        wf, avail = self._workforce(e, window)
        holidays = self.s.workforce.holidays(
            self.company, window.start.date(), window.end.date() + timedelta(days=1)
        )
        snap = SlotScheduler(self.config.workload, self.config.eligibility).build_snapshot(
            wf, avail, as_of=self.as_of, company=self.company, profile=profile, holidays=holidays
        )
        return EmployeeActiveTasksOut(
            employee_code=e.employee_code,
            name=e.full_name,
            team=e.team_name,
            window_start=window.start,
            window_end=window.end,
            active_wip_count=snap.active_wip_count,
            free_slot_hours=snap.free_slot_hours,
            active_tasks=[self._active_task_out(t) for t in snap.active_tasks],
            completed_tasks_in_window=[
                self._active_task_out(t) for t in snap.completed_tasks_in_window
            ]
            if include_completed_in_window
            else [],
            free_blocks=[
                FreeBlockOut(
                    start=b.start,
                    end=b.end,
                    local_date=b.local_date,
                    net_hours=b.net_hours,
                )
                for b in snap.free_blocks
            ],
        )

    def task_progress_history(
        self, task_ref: str | None = None, *, limit: int = 10
    ) -> TaskProgressHistoryOut:
        ref = task_ref.strip() if task_ref else self.current_task_code
        if not ref:
            raise IncompleteDataError("Provide task_id or run inside a task recommendation context")
        record, entries = self.uow.tasks.get_progress_history(self.company.id, ref, limit=limit)
        return TaskProgressHistoryOut(
            task_code=record.task_code,
            title=record.title,
            status=record.status.value,
            progress_percent=record.progress_percent,
            is_blocked=record.is_blocked,
            blocker_reason=record.blocker_reason,
            last_progress_at=record.last_progress_at,
            history=[
                TaskProgressHistoryItemOut(
                    recorded_at=h.recorded_at,
                    recorded_by=h.recorded_by,
                    previous_status=h.previous_status,
                    new_status=h.new_status,
                    previous_progress_percent=h.previous_progress_percent,
                    new_progress_percent=h.new_progress_percent,
                    remaining_estimated_hours=h.remaining_estimated_hours,
                    logged_hours_delta=h.logged_hours_delta,
                    is_blocked=h.is_blocked,
                    note=h.note,
                )
                for h in entries
            ],
        )

    def workload(self, ref: str, window: ExecutionWindow) -> WorkloadOut:
        e = self.employee(ref)
        _, a = self._workforce(e, window)
        return WorkloadOut(
            employee_code=e.employee_code,
            window_start=window.start,
            window_end=window.end,
            committed_work_hours=a.committed_work_hours,
            other_commitment_hours=a.other_commitment_hours,
            workload_certainty=a.workload_certainty.value,
            items=[
                WorkloadItemOut(
                    task_code=i.task_code,
                    remaining_hours=i.remaining_hours,
                    basis=i.basis.value,
                    committed_hours_in_window=i.committed_hours_in_window,
                    certainty=i.certainty.value,
                    notes=list(i.notes),
                )
                for i in a.items
            ],
            unknown_remaining_effort_tasks=[
                i.task_code for i in a.items if i.basis == RemainingEffortBasis.UNKNOWN
            ],
        )

    def capacity(self, ref: str, window: ExecutionWindow) -> CapacityOut:
        e = self.employee(ref)
        _, a = self._workforce(e, window)
        return CapacityOut(
            employee_code=e.employee_code,
            window_start=window.start,
            window_end=window.end,
            scheduled_hours=a.scheduled_hours,
            holiday_hours=a.holiday_hours,
            leave_hours=a.leave_hours,
            available_working_hours=a.available_working_hours,
            committed_work_hours=a.committed_work_hours,
            other_commitment_hours=a.other_commitment_hours,
            available_capacity_hours=a.available_capacity_hours,
            overcommitted_hours=a.overcommitted_hours,
            utilization=a.utilization,
        )

    def availability(self, ref: str, window: ExecutionWindow) -> EmployeeAvailabilityOut:
        e = self.employee(ref)
        _, a = self._workforce(e, window)
        return EmployeeAvailabilityOut(employee_code=e.employee_code, availability=_availability(a))

    # tasks
    def task_details(self, task_ref: str | None) -> TaskDetailsOut:
        if task_ref is None and self.current_task_code is None:
            req = self._current()
            return TaskDetailsOut(
                task_code=None,
                title=req.title,
                status=None,
                project=None,
                sprint=None,
                priority=req.priority.value,
                complexity=req.complexity.value,
                task_category=req.task_category.value,
                estimated_hours=req.estimated_hours,
                remaining_estimated_hours=None,
                planned_start=None,
                deadline=None,
                required_skills=[_required_skill(s) for s in req.required_skills],
                required_certifications=list(req.required_certifications),
                dependencies=[],
                description_excerpt=None,
            )
        t = self.task(task_ref or str(self.current_task_code))
        sprint = self.uow.tasks.get_sprint(self.company.id, t.sprint_id) if t.sprint_id else None
        return TaskDetailsOut(
            task_code=t.task_code,
            title=t.title,
            status=t.status.value,
            project=t.project_name,
            sprint=SprintOut(
                name=sprint.name, start_date=sprint.start_date, end_date=sprint.end_date, status=sprint.status
            )
            if sprint
            else None,
            priority=t.priority.value if t.priority else None,
            complexity=t.complexity.value if t.complexity else None,
            task_category=t.task_category.value if t.task_category else None,
            estimated_hours=t.estimated_hours,
            remaining_estimated_hours=t.remaining_estimated_hours,
            planned_start=t.planned_start,
            deadline=t.deadline,
            required_skills=[_required_skill(s) for s in t.required_skills],
            required_certifications=list(t.required_certifications),
            dependencies=[
                DependencyOut(
                    task_code=d.task_code,
                    title=d.title,
                    status=d.status.value,
                    dependency_type=d.dependency_type.value,
                )
                for d in t.dependencies
            ],
            description_excerpt=(t.description or "")[:500] or None,
        )

    def _current(self) -> TaskRequirements:
        if self.current_requirements is None:
            raise IncompleteDataError("The task under analysis has no validated requirements yet")
        return self.current_requirements

    def task_required_skills(self, task_ref: str | None) -> TaskSkillsOut:
        req, code = self.requirements(task_ref)
        return TaskSkillsOut(
            task_code=code,
            mandatory=[_required_skill(s) for s in req.required_skills if s.mandatory],
            optional=[_required_skill(s) for s in req.required_skills if not s.mandatory],
            required_certifications=list(req.required_certifications),
        )

    def similar_tasks(
        self,
        *,
        skills: list[str],
        task_category: TaskCategory | None,
        complexity: TaskComplexity | None,
        limit: int,
        query: str | None = None,
    ) -> SimilarTasksOut:
        catalog = {s.name.lower(): s for s in self.uow.tasks.get_skill_catalog(self.company.id)}
        unknown = [s for s in skills if s.lower() not in catalog]
        if unknown:
            raise InputValidationError(
                f"Unknown skill(s): {', '.join(unknown)}", details={"unknown": unknown}
            )
        clean_query = (query or "").strip()
        if not skills and task_category is None and not clean_query:
            raise InputValidationError("Provide at least one skill, a task_category, or a search query")
        probe = TaskRequirements(
            title=clean_query if clean_query else "similarity probe",
            description=clean_query or None,
            task_category=task_category or TaskCategory.OTHER,
            required_skills=tuple(
                RequiredSkill(
                    skill_id=catalog[s.lower()].id,
                    skill_name=catalog[s.lower()].name,
                    minimum_level=0,
                    mandatory=False,
                    source=RequirementSource.MANAGER,
                )
                for s in skills
            ),
            complexity=complexity or TaskComplexity.MEDIUM,
            complexity_source=RequirementSource.MANAGER,
            estimated_hours=1,
            estimated_hours_source=RequirementSource.MANAGER,
            priority=TaskPriority.MEDIUM,
        )
        ids = self.uow.employees.list_employee_ids(self.company.id)
        profiles_map = self.uow.employees.get_profiles(self.company.id, ids)
        code_of = {p.employee.id: p.employee.employee_code for p in profiles_map.values()}
        outcomes_map = self.uow.performance.get_outcomes(self.company.id, ids)
        by_task: dict[str, list[tuple[str, float | None, float]]] = defaultdict(list)
        meta: dict[str, tuple[str, str | None, str | None, list[str]]] = {}
        for eid, prof in profiles_map.items():
            merged = merge_past_tasks(outcomes_map.get(eid, []), prof.completed_tasks)
            for ct in merged:
                if complexity is not None and ct.complexity != complexity:
                    continue
                if not clean_query:
                    # Legacy structural similarity when no free-text query is provided.
                    past_for_sim = ct.model_copy(update={"title": "", "description": None})
                    sim = task_similarity(past_for_sim, probe)
                else:
                    sim = match_past_task(ct, probe).similarity_score
                if sim <= 0:
                    continue
                by_task[ct.task_code].append((code_of.get(eid, "?"), ct.quality_score, sim))
                meta[ct.task_code] = (
                    ct.title,
                    ct.task_category.value if ct.task_category else None,
                    ct.complexity.value if ct.complexity else None,
                    list(ct.required_skills),
                )
        results = []
        for code, rows in by_task.items():
            qualities = [q for _, q, _ in rows if q is not None]
            results.append(
                SimilarTaskOut(
                    task_code=code,
                    title=meta[code][0],
                    task_category=meta[code][1],
                    complexity=meta[code][2],
                    skills=meta[code][3],
                    similarity=round(max(s for _, _, s in rows), 3),
                    completed_by=sorted({c for c, _, _ in rows}),
                    average_quality=round(sum(qualities) / len(qualities), 1) if qualities else None,
                )
            )
        results.sort(key=lambda r: (-r.similarity, r.task_code))
        return SimilarTasksOut(
            criteria={
                "skills": [catalog[s.lower()].name for s in skills],
                "task_category": task_category.value if task_category else None,
                "complexity": complexity.value if complexity else None,
                "query": clean_query or None,
                "status": TaskStatus.DONE.value,
            },
            results=results[:limit],
        )

    # deterministic evaluation
    def _candidate(self, ref: str, requirements: TaskRequirements, window: ExecutionWindow) -> CandidateInput:
        profile = self.profile(ref)
        e = profile.employee
        _, availability = self._workforce(e, window)
        perf = self.pipeline.performance([e.id])
        return CandidateInput(
            profile=profile,
            availability=availability,
            outcomes=perf.outcomes.get(e.id, ()),
            project_history=perf.project_history.get(e.id, {}),
        )

    def eligibility(self, ref: str, task_ref: str | None, window: ExecutionWindow) -> EligibilityOut:
        req, code = self.requirements(task_ref)
        candidate = self._candidate(ref, req, window)
        result = self.s.engine.check_eligibility(req, candidate, self.as_of)
        return EligibilityOut(
            employee_code=candidate.profile.employee.employee_code,
            task_code=code,
            eligible=result.eligible,
            exclusion_reasons=_exclusions(result.exclusion_reasons),
            warnings=list(result.warnings),
        )

    def candidate_score(self, ref: str, task_ref: str | None, window: ExecutionWindow) -> CandidateScoreOut:
        req, code = self.requirements(task_ref)
        candidate = self._candidate(ref, req, window)
        eligibility = self.s.engine.check_eligibility(req, candidate, self.as_of)
        ev: CandidateEvaluation = self.s.engine.score_candidate(req, candidate, eligibility, self.as_of)
        return CandidateScoreOut(
            employee_code=ev.employee_code,
            task_code=code,
            eligible=ev.eligible,
            suitability_score=ev.suitability_score,
            data_coverage=ev.data_coverage,
            confidence=ev.confidence,
            confidence_level=ev.confidence_level.value,
            criteria=[
                CriterionOut(
                    criterion=c.criterion.value,
                    applicable=c.applicable,
                    has_evidence=c.has_evidence,
                    raw_score=c.raw_score,
                    score_used=c.score_used,
                    weight=round(c.weight, 4),
                    weighted_score=round(c.weighted_score, 2),
                    evidence=list(c.evidence),
                )
                for c in ev.criteria
            ],
            exclusion_reasons=_exclusions(ev.exclusion_reasons),
            algorithm_version=ALGORITHM_VERSION,
        )

    def rank(self, task_ref: str | None, window: ExecutionWindow, top_n: int) -> RankingOut:
        req, code = self.requirements(task_ref)
        result = self.pipeline.evaluate(req, window, self.as_of)
        summary: dict[str, int] = defaultdict(int)
        for c in result.excluded:
            for r in {r.code.value for r in c.exclusion_reasons}:
                summary[r] += 1
        return RankingOut(
            task_code=code,
            status=result.status.value,
            algorithm_version=result.algorithm_version,
            ranked=[
                RankedCandidateOut(
                    rank=c.rank or 0,
                    employee_code=c.employee_code,
                    name=c.full_name,
                    suitability_score=c.suitability_score or 0.0,
                    data_coverage=c.data_coverage,
                    confidence_level=c.confidence_level.value,
                    availability_status=c.availability_status.value,
                )
                for c in result.ranked[:top_n]
            ],
            eligible_count=len(result.ranked),
            excluded_count=len(result.excluded),
            exclusion_summary=dict(sorted(summary.items())),
            warnings=list(result.warnings),
        )

    # evidence
    def recommendation_evidence(self, recommendation_id: str, employee_ref: str) -> RecommendationEvidenceOut:
        e = self.employee(employee_ref)
        try:
            rid = uuid.UUID(recommendation_id.strip())
        except ValueError as exc:
            raise InputValidationError("recommendation_id must be a UUID") from exc
        stored = self.uow.recommendations.get_run(self.company.id, rid)
        if stored is None:
            raise NotFoundError("Recommendation not found", details={"recommendation_id": recommendation_id})
        snap = stored.result_snapshot
        candidates = [
            *([snap["primary_candidate"]] if snap.get("primary_candidate") else []),
            *snap.get("alternatives", []),
            *snap.get("excluded_candidates", []),
        ]
        match = next((c for c in candidates if c.get("employee_code") == e.employee_code), None)
        if match is None:
            return RecommendationEvidenceOut(
                recommendation_id=str(rid),
                employee_code=e.employee_code,
                found=False,
                status=stored.status.value,
            )
        return RecommendationEvidenceOut(
            recommendation_id=str(rid),
            employee_code=e.employee_code,
            found=True,
            status=stored.status.value,
            rank=match.get("rank"),
            eligible=match.get("eligible"),
            suitability_score=match.get("suitability_score"),
            score_components=[
                {
                    k: c.get(k)
                    for k in ("criterion", "raw_score", "score_used", "weight", "has_evidence", "evidence")
                }
                for c in match.get("score_components", [])
            ],
            exclusion_reasons=list(match.get("exclusion_reasons", [])),
        )

    def explain_exclusion(
        self, ref: str, task_ref: str | None, window: ExecutionWindow
    ) -> ExclusionExplanationOut:
        result = self.eligibility(ref, task_ref, window)
        summary = (
            "Eligible: no hard constraint excludes this employee."
            if result.eligible
            else "Excluded by: " + "; ".join(r.message for r in result.exclusion_reasons)
        )
        return ExclusionExplanationOut(
            employee_code=result.employee_code,
            task_code=result.task_code,
            eligible=result.eligible,
            reasons=result.exclusion_reasons,
            summary=summary,
        )

    # read-only database schema & table inspection
    def _active_connection(self) -> tuple[Connection, str]:
        session = getattr(self.uow, "session", None)
        if session is not None:
            try:
                conn = session.connection()
            except sa_exc.SQLAlchemyError as exc:
                raise DataSourceUnavailableError("Database connection unavailable") from exc
            dialect = str(getattr(getattr(conn, "dialect", None), "name", "") or "unknown")
            return conn, dialect
        conn = getattr(self.uow, "connection", None)
        if conn is not None:
            dialect = str(getattr(getattr(conn, "dialect", None), "name", "") or "unknown")
            return conn, dialect
        raise ToolExecutionError("Active database unit of work does not expose a SQL connection")

    def _live_catalog(
        self, conn: Connection, dialect: str
    ) -> tuple[dict[str, list[str]], dict[str, list[str]], list[str], str | None]:
        """Inspect non-system tables/views, columns, and foreign keys on the active read-only connection."""
        tables_cols: dict[str, list[str]] = {}
        tables_fks: dict[str, list[str]] = defaultdict(list)

        if dialect == "postgresql":
            try:
                current_schema = str(conn.execute(text("SELECT current_schema()")).scalar() or "public")
                col_rows = conn.execute(
                    text(
                        """
                        SELECT
                            n.nspname AS schema_name,
                            c.relname AS table_name,
                            a.attname AS column_name
                        FROM pg_class c
                        JOIN pg_namespace n ON n.oid = c.relnamespace
                        JOIN pg_attribute a ON a.attrelid = c.oid
                        WHERE c.relkind IN ('r', 'p', 'v', 'm')
                          AND n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast', 'agent_checkpoints')
                          AND n.nspname NOT LIKE 'pg!_%' ESCAPE '!'
                          AND a.attnum > 0
                          AND NOT a.attisdropped
                        ORDER BY n.nspname, c.relname, a.attnum
                        """
                    )
                ).mappings()
                schemas_seen: set[str] = set()
                for row in col_rows:
                    sch = str(row["schema_name"])
                    tbl = str(row["table_name"])
                    if _is_excluded_table(sch, tbl):
                        continue
                    schemas_seen.add(sch)
                    key = tbl if sch == current_schema else f"{sch}.{tbl}"
                    tables_cols.setdefault(key, []).append(str(row["column_name"]))

                fk_rows = conn.execute(
                    text(
                        """
                        SELECT
                            ns.nspname AS src_schema,
                            cs.relname AS src_table,
                            a_src.attname AS src_column,
                            nt.nspname AS ref_schema,
                            ct.relname AS ref_table,
                            a_ref.attname AS ref_column
                        FROM pg_constraint con
                        JOIN pg_class cs ON cs.oid = con.conrelid
                        JOIN pg_namespace ns ON ns.oid = cs.relnamespace
                        JOIN pg_class ct ON ct.oid = con.confrelid
                        JOIN pg_namespace nt ON nt.oid = ct.relnamespace
                        JOIN LATERAL unnest(con.conkey, con.confkey) WITH ORDINALITY
                            AS k(src_attnum, ref_attnum, ord) ON TRUE
                        JOIN pg_attribute a_src ON a_src.attrelid = cs.oid AND a_src.attnum = k.src_attnum
                        JOIN pg_attribute a_ref ON a_ref.attrelid = ct.oid AND a_ref.attnum = k.ref_attnum
                        WHERE con.contype = 'f'
                          AND ns.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast', 'agent_checkpoints')
                          AND ns.nspname NOT LIKE 'pg!_%' ESCAPE '!'
                        ORDER BY ns.nspname, cs.relname, con.conname, k.ord
                        """
                    )
                ).mappings()
                for row in fk_rows:
                    src_sch = str(row["src_schema"])
                    src_tbl = str(row["src_table"])
                    if _is_excluded_table(src_sch, src_tbl):
                        continue
                    src_key = src_tbl if src_sch == current_schema else f"{src_sch}.{src_tbl}"
                    if src_key not in tables_cols:
                        continue
                    ref_sch = str(row["ref_schema"])
                    ref_tbl = str(row["ref_table"])
                    ref_key = ref_tbl if ref_sch == current_schema else f"{ref_sch}.{ref_tbl}"
                    tables_fks[src_key].append(f"{row['src_column']} -> {ref_key}.{row['ref_column']}")
            except sa_exc.SQLAlchemyError as exc:
                raise DataSourceUnavailableError("Failed inspecting PostgreSQL schema catalog") from exc

            schemas_scanned = sorted(schemas_seen) if schemas_seen else [current_schema]
            return tables_cols, dict(tables_fks), schemas_scanned, current_schema

        try:
            insp = sa_inspect(conn)
            default_schema = insp.default_schema_name or ("main" if dialect == "sqlite" else None)
            names = list(insp.get_table_names())
            try:
                for view_name in insp.get_view_names():
                    if view_name not in names:
                        names.append(view_name)
            except Exception as exc:
                logger.debug("View inspection skipped for dialect %s: %s", dialect, exc)
            for tbl in sorted(names):
                if _is_excluded_table(None, tbl):
                    continue
                cols = [str(c["name"]) for c in insp.get_columns(tbl)]
                if not cols:
                    continue
                tables_cols[tbl] = cols
                try:
                    for fk in insp.get_foreign_keys(tbl):
                        ref_tbl = str(fk.get("referred_table") or "")
                        if not ref_tbl or _is_excluded_table(None, ref_tbl):
                            continue
                        constrained = fk.get("constrained_columns") or []
                        referred = fk.get("referred_columns") or []
                        for src_col, ref_col in zip(constrained, referred, strict=False):
                            tables_fks[tbl].append(f"{src_col} -> {ref_tbl}.{ref_col}")
                except Exception as exc:
                    logger.debug("FK inspection skipped for %s: %s", tbl, exc)
        except sa_exc.SQLAlchemyError as exc:
            raise DataSourceUnavailableError("Failed inspecting database schema catalog") from exc

        schemas_scanned = [default_schema] if default_schema else []
        return tables_cols, dict(tables_fks), schemas_scanned, default_schema

    def _resolve_live_table(
        self, conn: Connection, dialect: str, table_ref: str
    ) -> tuple[str, str | None, str, list[str]]:
        """Validate ``table_ref`` against the live non-system catalog; return (canonical, schema, table, cols)."""
        raw = table_ref.strip()
        if not raw:
            raise InputValidationError("table must not be empty")
        parts = raw.split(".")
        if not 1 <= len(parts) <= 2 or not all(_SAFE_IDENT.match(p) for p in parts):
            raise InputValidationError(f"Invalid table name: {raw[:80]!r}")
        schema_part: str | None = parts[0] if len(parts) == 2 else None
        table_part = parts[-1]
        if _is_excluded_table(schema_part, table_part):
            raise InputValidationError(f"Table {raw!r} is a system table and cannot be inspected")

        if dialect == "postgresql":
            try:
                current_schema = str(conn.execute(text("SELECT current_schema()")).scalar() or "public")
                target_schema = schema_part or current_schema
                if _is_excluded_table(target_schema, table_part):
                    raise InputValidationError(f"Table {raw!r} is a system table and cannot be inspected")
                rows = conn.execute(
                    text(
                        """
                        SELECT a.attname AS column_name
                        FROM pg_class c
                        JOIN pg_namespace n ON n.oid = c.relnamespace
                        JOIN pg_attribute a ON a.attrelid = c.oid
                        WHERE n.nspname = :schema_name
                          AND c.relname = :table_name
                          AND c.relkind IN ('r', 'p', 'v', 'm')
                          AND n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast', 'agent_checkpoints')
                          AND n.nspname NOT LIKE 'pg!_%' ESCAPE '!'
                          AND a.attnum > 0
                          AND NOT a.attisdropped
                        ORDER BY a.attnum
                        """
                    ),
                    {"schema_name": target_schema, "table_name": table_part},
                ).scalars()
                cols = [str(c) for c in rows]
            except InputValidationError:
                raise
            except sa_exc.SQLAlchemyError as exc:
                raise DataSourceUnavailableError("Failed validating table against PostgreSQL catalog") from exc
            if not cols:
                raise InputValidationError(f"Table {raw!r} does not exist in the inspectable catalog")
            canonical = table_part if target_schema == current_schema else f"{target_schema}.{table_part}"
            return canonical, target_schema, table_part, cols

        try:
            insp = sa_inspect(conn)
            query_schema: str | None = None
            if schema_part is not None:
                if dialect == "sqlite":
                    if schema_part != "main":
                        raise InputValidationError(f"Unknown schema {schema_part!r} on SQLite database")
                else:
                    available_schemas = set(insp.get_schema_names())
                    if schema_part not in available_schemas:
                        raise InputValidationError(f"Schema {schema_part!r} not found")
                    query_schema = schema_part
            valid_names = set(insp.get_table_names(schema=query_schema))
            try:
                valid_names.update(insp.get_view_names(schema=query_schema))
            except Exception as exc:
                logger.debug("View lookup skipped for dialect %s: %s", dialect, exc)
            if table_part not in valid_names:
                raise InputValidationError(f"Table {raw!r} does not exist in the inspectable catalog")
            cols = [str(c["name"]) for c in insp.get_columns(table_part, schema=query_schema)]
        except InputValidationError:
            raise
        except sa_exc.SQLAlchemyError as exc:
            raise DataSourceUnavailableError("Failed validating table against database catalog") from exc

        if not cols:
            raise InputValidationError(f"Table {raw!r} has no inspectable columns")
        canonical = table_part if schema_part in (None, "main") else f"{schema_part}.{table_part}"
        return canonical, schema_part, table_part, cols

    def inspect_database_schema(
        self,
        *,
        include_unmapped_tables: bool = True,
        max_unmapped_tables: int = 15,
        table_filter: str | None = None,
    ) -> DatabaseSchemaOut:
        if not isinstance(max_unmapped_tables, int) or isinstance(max_unmapped_tables, bool) or not 1 <= max_unmapped_tables <= 50:
            raise InputValidationError("max_unmapped_tables must be between 1 and 50")

        conn, dialect = self._active_connection()
        tables_cols, tables_fks, live_schemas, current_schema = self._live_catalog(conn, dialect)

        source_info: dict[str, Any] = {}
        describe_fn = getattr(self.uow, "describe_data_source", None)
        if callable(describe_fn):
            raw_desc = describe_fn()
            if isinstance(raw_desc, dict):
                source_info = raw_desc
        elif self.schema_mapping is not None:
            cov_fn = getattr(self.schema_mapping, "coverage_summary", None)
            if callable(cov_fn):
                raw_cov = cov_fn()
                if isinstance(raw_cov, dict):
                    source_info = raw_cov

        adapter_kind = str(source_info.get("adapter_kind") or self.adapter_kind or "native")
        resolved_dialect = str(source_info.get("dialect") or dialect or "unknown")
        read_only = bool(
            source_info.get("read_only")
            or getattr(self.uow, "is_read_only", False)
            or getattr(self.uow, "read_only", False)
        )

        mapped_concepts: list[MappedConceptSchemaOut] = []
        missing_concepts: list[str] = []
        fallback_notes: list[str] = [str(n) for n in (source_info.get("fallback_notes") or []) if n]

        raw_mapped = source_info.get("mapped_concepts")
        if isinstance(raw_mapped, dict):
            for concept, info in raw_mapped.items():
                if not isinstance(info, dict) or not info.get("table"):
                    continue
                cols_raw = info.get("columns") or {}
                mapped_concepts.append(
                    MappedConceptSchemaOut(
                        concept=str(concept),
                        table=str(info["table"]),
                        confidence=float(info.get("confidence", 0.0)),
                        columns={str(k): str(v) for k, v in cols_raw.items() if v is not None},
                        notes=str(info.get("notes") or ""),
                    )
                )
            missing_concepts = [str(c) for c in (source_info.get("missing_concepts") or [])]
        elif self.schema_mapping is not None:
            from app.discovery import CONCEPTS

            for concept in CONCEPTS:
                tm = getattr(self.schema_mapping, concept, None)
                if tm is not None and tm.actual_table:
                    mapped_concepts.append(
                        MappedConceptSchemaOut(
                            concept=concept,
                            table=str(tm.actual_table),
                            confidence=float(tm.confidence),
                            columns={
                                str(df): str(cm.actual_column)
                                for df, cm in tm.columns.items()
                                if cm.actual_column is not None
                            },
                            notes=str(tm.notes or ""),
                        )
                    )
                else:
                    missing_concepts.append(concept)
        else:
            for concept, native_table in _NATIVE_CONCEPT_TABLES:
                if native_table in tables_cols:
                    mapped_concepts.append(
                        MappedConceptSchemaOut(
                            concept=concept,
                            table=native_table,
                            confidence=1.0,
                            columns={c: c for c in tables_cols[native_table]},
                            notes="native schema",
                        )
                    )
                else:
                    missing_concepts.append(concept)

        mapped_table_names: set[str] = set()
        for mc in mapped_concepts:
            mapped_table_names.add(mc.table)
            if current_schema and mc.table.startswith(f"{current_schema}."):
                mapped_table_names.add(mc.table[len(current_schema) + 1 :])

        all_unmapped = [t for t in sorted(tables_cols) if t not in mapped_table_names]

        # Prioritize tables that reference a mapped domain table via foreign key, then sort alphabetically.
        def _references_mapped(tbl: str) -> bool:
            for fk_desc in tables_fks.get(tbl, ()):
                if " -> " not in fk_desc:
                    continue
                target = fk_desc.split(" -> ", 1)[1].rsplit(".", 1)[0]
                if target in mapped_table_names:
                    return True
            return False

        all_unmapped.sort(key=lambda t: (0 if _references_mapped(t) else 1, t))

        clean_filter = (table_filter or "").strip().lower()
        filtered_unmapped = (
            [t for t in all_unmapped if clean_filter in t.lower()] if clean_filter else all_unmapped
        )

        unmapped_out: list[UnmappedTableSchemaOut] = []
        if include_unmapped_tables:
            for tbl in filtered_unmapped[:max_unmapped_tables]:
                unmapped_out.append(
                    UnmappedTableSchemaOut(
                        table=tbl,
                        columns=list(tables_cols[tbl]),
                        foreign_keys=list(tables_fks.get(tbl, ())),
                    )
                )

        schemas_scanned = list(
            dict.fromkeys([*(str(s) for s in (source_info.get("schemas_scanned") or [])), *live_schemas])
        )
        return DatabaseSchemaOut(
            adapter_kind=adapter_kind,
            dialect=resolved_dialect,
            read_only=read_only,
            schemas_scanned=schemas_scanned,
            mapped_concepts=mapped_concepts,
            missing_concepts=missing_concepts,
            fallback_notes=fallback_notes,
            total_tables=len(tables_cols),
            unmapped_tables_count=len(all_unmapped),
            unmapped_tables=unmapped_out,
        )

    def inspect_table_records(
        self,
        table: str,
        *,
        columns: Sequence[str] | None = None,
        filters: Sequence[TableFilter | dict[str, Any]] = (),
        order_by: str | None = None,
        order_dir: Literal["asc", "desc"] = "asc",
        limit: int = 10,
    ) -> TableRecordsOut:
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 25:
            raise InputValidationError("limit must be between 1 and 25")
        if order_dir not in ("asc", "desc"):
            raise InputValidationError("order_dir must be 'asc' or 'desc'")
        if len(filters) > 5:
            raise InputValidationError("At most 5 filters are allowed")

        parsed_filters: list[TableFilter] = []
        for raw_flt in filters:
            if isinstance(raw_flt, TableFilter):
                parsed_filters.append(raw_flt)
            else:
                try:
                    parsed_filters.append(TableFilter.model_validate(raw_flt))
                except ValidationError as exc:
                    raise InputValidationError("Invalid table filter specification") from exc

        conn, dialect = self._active_connection()
        canonical_table, _schema_part, table_part, real_columns = self._resolve_live_table(
            conn, dialect, table
        )
        real_col_set = set(real_columns)

        if columns is not None and len(columns) > 0:
            selected_cols = list(dict.fromkeys(columns))
            if len(selected_cols) > 25:
                raise InputValidationError("At most 25 columns may be selected")
            for col in selected_cols:
                if col not in real_col_set:
                    raise InputValidationError(
                        f"Unknown column {col!r} on table {canonical_table!r}"
                    )
        else:
            selected_cols = list(real_columns[:_MAX_DEFAULT_COLUMNS])

        for flt in parsed_filters:
            if flt.column not in real_col_set:
                raise InputValidationError(
                    f"Unknown filter column {flt.column!r} on table {canonical_table!r}"
                )
            if _SENSITIVE_COLUMN_RE.search(flt.column):
                raise InputValidationError(
                    f"Filtering on sensitive column {flt.column!r} is not permitted"
                )

        if order_by is not None:
            if order_by not in real_col_set:
                raise InputValidationError(
                    f"Unknown order_by column {order_by!r} on table {canonical_table!r}"
                )
            if _SENSITIVE_COLUMN_RE.search(order_by):
                raise InputValidationError(
                    f"Sorting on sensitive column {order_by!r} is not permitted"
                )

        safe_cols = [c for c in selected_cols if not _SENSITIVE_COLUMN_RE.search(c)]
        redacted_cols = [c for c in selected_cols if _SENSITIVE_COLUMN_RE.search(c)]

        q_table = _quote_table_safe(canonical_table, dialect)
        select_expr = (
            ", ".join(_quote_ident_safe(c, dialect) for c in safe_cols)
            if safe_cols
            else "1 AS _row_present"
        )

        where_clauses: list[str] = []
        params: dict[str, Any] = {"_row_limit": limit + 1}
        tenant_scoped = False

        if self.adapter_kind == "native":
            if "company_id" in real_col_set:
                where_clauses.append(f"{_quote_ident_safe('company_id', dialect)} = :_tenant_company_id")
                params["_tenant_company_id"] = str(self.company.id)
                tenant_scoped = True
            elif table_part == "companies" and "id" in real_col_set:
                where_clauses.append(f"{_quote_ident_safe('id', dialect)} = :_tenant_company_id")
                params["_tenant_company_id"] = str(self.company.id)
                tenant_scoped = True
            elif table_part in _NATIVE_INDIRECT_TENANT_SCOPE:
                fk_col, subq = _NATIVE_INDIRECT_TENANT_SCOPE[table_part]
                if fk_col in real_col_set:
                    where_clauses.append(f"{_quote_ident_safe(fk_col, dialect)} IN ({subq})")
                    params["_tenant_company_id"] = str(self.company.id)
                    tenant_scoped = True

        cast_type = "CHAR" if dialect.lower().startswith(("mysql", "mariadb")) else "TEXT"
        for idx, flt in enumerate(parsed_filters):
            q_col = _quote_ident_safe(flt.column, dialect)
            pname = f"f_{idx}"
            if flt.op == "eq":
                where_clauses.append(f"{q_col} = :{pname}")
                params[pname] = flt.value
            else:
                escaped = (
                    str(flt.value)
                    .replace("!", "!!")
                    .replace("%", "!%")
                    .replace("_", "!_")
                )
                where_clauses.append(
                    f"LOWER(CAST({q_col} AS {cast_type})) LIKE LOWER(:{pname}) ESCAPE '!'"
                )
                params[pname] = f"%{escaped}%"

        sql_parts = [f"SELECT {select_expr} FROM {q_table}"]  # noqa: S608 - identifiers validated against live catalog and quoted
        if where_clauses:
            sql_parts.append("WHERE " + " AND ".join(where_clauses))
        if order_by is not None:
            direction = "DESC" if order_dir == "desc" else "ASC"
            sql_parts.append(f"ORDER BY {_quote_ident_safe(order_by, dialect)} {direction}")
        sql_parts.append("LIMIT :_row_limit")

        try:
            raw_rows = list(conn.execute(text(" ".join(sql_parts)), params).mappings())
        except sa_exc.DataError as exc:
            raise InputValidationError("Filter value is not compatible with the column type") from exc
        except (sa_exc.OperationalError, sa_exc.InterfaceError) as exc:
            raise DataSourceUnavailableError("Database unavailable while inspecting table records") from exc
        except sa_exc.SQLAlchemyError as exc:
            raise InputValidationError("Unable to execute structured table query with given filters") from exc

        truncated = len(raw_rows) > limit
        rows_slice = raw_rows[:limit]
        redacted_set = set(redacted_cols)

        out_rows: list[dict[str, Any]] = []
        for raw_row in rows_slice:
            item: dict[str, Any] = {}
            for col in selected_cols:
                if col in redacted_set:
                    item[col] = "[REDACTED]"
                else:
                    item[col] = _sanitize_cell(raw_row.get(col))
            out_rows.append(item)

        return TableRecordsOut(
            table=canonical_table,
            columns=selected_cols,
            redacted_columns=redacted_cols,
            rows=out_rows,
            returned=len(out_rows),
            limit=limit,
            truncated=truncated,
            tenant_scoped=tenant_scoped,
        )

    # git delivery intelligence
    def _load_git_snapshot(self, **kwargs: Any) -> dict[str, Any]:
        try:
            from app.routes_git import get_git_intelligence_snapshot
        except Exception as exc:
            logger.debug("routes_git.get_git_intelligence_snapshot unavailable: %s", exc)
            return _empty_git_snapshot()
        try:
            snap = get_git_intelligence_snapshot(self.container, **kwargs)
            return snap if isinstance(snap, dict) else _empty_git_snapshot()
        except Exception as exc:
            logger.warning("get_git_intelligence_snapshot failed; using empty fallback: %s", exc)
            return _empty_git_snapshot()

    def git_delivery_overview(
        self,
        *,
        provider: str | None = None,
        delivery_state: str | None = None,
        limit: int = 15,
    ) -> GitDeliveryOverviewOut:
        clamped_limit = max(1, min(25, int(limit)))
        norm_provider = provider.strip().lower() if provider and provider.strip() else None
        if norm_provider == "all":
            norm_provider = None
        if norm_provider is not None and norm_provider not in _VALID_GIT_PROVIDERS:
            raise InputValidationError(
                f"Invalid Git provider {provider!r}; expected 'github' or 'gitlab'"
            )

        norm_state = delivery_state.strip().upper() if delivery_state and delivery_state.strip() else None
        if norm_state == "ALL":
            norm_state = None
        if norm_state is not None and norm_state not in _VALID_GIT_DELIVERY_STATES:
            raise InputValidationError(
                f"Invalid delivery_state {delivery_state!r}; expected one of "
                f"{', '.join(sorted(_VALID_GIT_DELIVERY_STATES))}"
            )

        snap = self._load_git_snapshot(
            company_id=self.company.id,
            provider=norm_provider,
            delivery_state=norm_state,
            limit=clamped_limit,
        )
        raw_conns = snap.get("connections")
        connections = (
            [c for c in raw_conns if isinstance(c, Mapping)] if isinstance(raw_conns, list) else []
        )
        if norm_provider is not None and connections:
            connections = [
                c for c in connections if str(c.get("provider") or "").strip().lower() == norm_provider
            ]

        kpis_raw = snap.get("kpis")
        kpis: Mapping[str, Any] = kpis_raw if isinstance(kpis_raw, Mapping) else {}

        raw_items = snap.get("items")
        parsed_items = (
            [_git_item_to_tool_out(it) for it in raw_items if isinstance(it, Mapping)]
            if isinstance(raw_items, list)
            else []
        )
        if norm_provider is not None:
            parsed_items = [it for it in parsed_items if not it.provider or it.provider == norm_provider]
        if norm_state is not None:
            parsed_items = [it for it in parsed_items if it.delivery_state == norm_state]
        items_out = parsed_items[:clamped_limit]

        providers_set = {
            str(c.get("provider")).strip().lower()
            for c in connections
            if c.get("provider") and str(c.get("provider")).strip()
        }
        if not providers_set:
            raw_providers = snap.get("providers")
            if isinstance(raw_providers, list):
                providers_set = {str(p).strip().lower() for p in raw_providers if str(p).strip()}
            else:
                providers_set = {it.provider for it in items_out if it.provider}

        connected_repos = int(snap.get("connected_repos", len(connections)))
        total_tracked = int(kpis.get("total_tracked", len(parsed_items)))
        merged_count = int(kpis.get("merged_count", 0))
        submitted_count = int(kpis.get("submitted_count", 0))
        in_progress_count = int(kpis.get("in_progress_count", 0))
        not_submitted_count = int(kpis.get("not_submitted_count", 0))
        overdue_count = int(kpis.get("overdue_count", 0))
        if "completion_rate_percent" in kpis and kpis.get("completion_rate_percent") is not None:
            completion_rate = round(float(kpis["completion_rate_percent"]), 1)
        else:
            completion_rate = (
                round((merged_count / total_tracked) * 100.0, 1) if total_tracked > 0 else 0.0
            )

        return GitDeliveryOverviewOut(
            connected_repos=max(0, connected_repos),
            providers=sorted(providers_set),
            total_tracked=max(0, total_tracked),
            merged_count=max(0, merged_count),
            submitted_count=max(0, submitted_count),
            in_progress_count=max(0, in_progress_count),
            not_submitted_count=max(0, not_submitted_count),
            overdue_count=max(0, overdue_count),
            completion_rate_percent=completion_rate,
            items=items_out,
        )

    def employee_git_activity(self, ref: str) -> EmployeeGitActivityOut:
        e = self.employee(ref)
        snap = self._load_git_snapshot(company_id=self.company.id, employee_id=e.id)

        dev: Mapping[str, Any] = {}
        raw_summary = snap.get("developer_summary")
        if isinstance(raw_summary, Mapping):
            sum_emp_id = raw_summary.get("employee_id")
            if sum_emp_id is None or str(sum_emp_id) == str(e.id):
                dev = raw_summary
        if not dev:
            raw_matrix = snap.get("developer_matrix")
            if isinstance(raw_matrix, list):
                emp_id_str = str(e.id)
                for row in raw_matrix:
                    if isinstance(row, Mapping) and str(row.get("employee_id") or "") == emp_id_str:
                        dev = row
                        break

        raw_recent = (
            dev.get("recent_items") if isinstance(dev.get("recent_items"), list) else snap.get("items")
        )
        recent_items: list[GitDeliveryItemToolOut] = []
        if isinstance(raw_recent, list):
            emp_id_str = str(e.id)
            for it in raw_recent:
                if not isinstance(it, Mapping):
                    continue
                item_emp_id = it.get("assignee_employee_id")
                if (
                    item_emp_id is not None
                    and str(item_emp_id) != emp_id_str
                    and str(it.get("merged_by_name") or "").strip().lower() != e.full_name.strip().lower()
                ):
                    continue
                recent_items.append(_git_item_to_tool_out(it))
                if len(recent_items) >= 15:
                    break

        git_handle_raw = dev.get("git_handle")
        git_handle = (
            _truncate_text(str(git_handle_raw).strip())
            if git_handle_raw is not None and str(git_handle_raw).strip()
            else None
        )
        last_active_raw = dev.get("last_active_at")
        if isinstance(last_active_raw, datetime | date):
            last_active: str | None = last_active_raw.isoformat()
        elif last_active_raw is not None and str(last_active_raw).strip():
            last_active = _truncate_text(str(last_active_raw).strip())
        else:
            last_active = None

        latest_summary_raw = dev.get("latest_action_summary")
        latest_summary = (
            _truncate_text(str(latest_summary_raw).strip())
            if latest_summary_raw is not None and str(latest_summary_raw).strip()
            else (recent_items[0].latest_action_summary if recent_items else None)
        )

        return EmployeeGitActivityOut(
            employee_id=str(e.id),
            employee_name=e.full_name,
            git_handle=git_handle,
            assigned_count=max(0, int(dev.get("assigned_count") or 0)),
            submitted_count=max(0, int(dev.get("submitted_count") or 0)),
            merged_count=max(0, int(dev.get("merged_count") or 0)),
            not_submitted_count=max(0, int(dev.get("not_submitted_count") or 0)),
            overdue_count=max(0, int(dev.get("overdue_count") or 0)),
            comments_count=max(0, int(dev.get("comments_count") or 0)),
            reviews_count=max(0, int(dev.get("reviews_count") or 0)),
            commits_count=max(0, int(dev.get("commits_count") or 0)),
            delivery_score=round(float(dev.get("delivery_score") or 0.0), 2),
            last_active_at=last_active,
            latest_action_summary=latest_summary,
            recent_items=recent_items,
        )


logger = logging.getLogger(__name__)


# ===========================================================================
# Tool Base Helpers & Safety
# ===========================================================================

# Injected by the ToolNode (never visible to the model). Parameterized with Any so pydantic does not try to
# serialize the run context when tool inputs are traced.
AgentRuntimeArg = ToolRuntime[Any, Any]


class ToolExecutionError(SprintMatchError):
    code = "TOOL_EXECUTION_ERROR"
    http_status = 500


class ToolResultTooLargeError(ToolExecutionError):
    code = "TOOL_RESULT_TOO_LARGE"


def _trim(obj: Any, max_items: int, truncated: dict[str, int], path: str) -> Any:
    if isinstance(obj, list):
        if len(obj) > max_items:
            truncated[path or "$"] = len(obj)
            obj = obj[:max_items]
        return [_trim(x, max_items, truncated, f"{path}[]") for x in obj]
    if isinstance(obj, dict):
        return {k: _trim(v, max_items, truncated, f"{path}.{k}" if path else k) for k, v in obj.items()}
    return obj


def bounded_json(data: dict[str, Any], limits: AgentLimits) -> str:
    """Serialize within the configured item/character budget, marking any truncation explicitly."""
    items = limits.max_result_items
    while True:
        truncated: dict[str, int] = {}
        trimmed = _trim(data, items, truncated, "")
        if truncated:
            trimmed["_truncated"] = {"max_items": items, "original_lengths": truncated}
        text = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"), default=str)
        if len(text) <= limits.max_result_chars:
            return text
        if items <= 1:
            raise ToolResultTooLargeError(
                f"Tool result exceeds {limits.max_result_chars} characters even after truncation"
            )
        items = max(1, items // 2)


def query_service(ctx: AgentContext, state: dict[str, Any], services: Any) -> AgentQueryService:
    req = state.get("requirements")
    window = state.get("execution_window")
    record = state.get("task_record") or {}
    return AgentQueryService(
        services,
        ctx.request.company,
        as_of=datetime.fromisoformat(state["as_of"]),
        config=ctx.container.config,
        analyzer=ctx.container.deterministic_analyzer,
        current_requirements=TaskRequirements.model_validate(req) if req else None,
        current_task_code=record.get("task_code"),
        current_window=ExecutionWindow.model_validate(window) if window else None,
        adapter_kind=getattr(ctx.container, "adapter_kind", "native"),
        schema_mapping=getattr(ctx.container, "schema_mapping", None),
        container=ctx.container,
    )


def run_query(runtime: ToolRuntime, fn: Callable[[AgentQueryService], BaseModel]) -> str:
    ctx = runtime.context
    if not isinstance(ctx, AgentContext):
        raise ToolExecutionError("Tools can only run inside a SprintMatch agent run")
    state: dict[str, Any] = dict(runtime.state or {})
    timeout_ms = int(ctx.limits.tool_timeout_seconds * 1000)
    with ctx.services(read_only=True, statement_timeout_ms=timeout_ms) as services:
        output = fn(query_service(ctx, state, services))
    return bounded_json(output.model_dump(mode="json"), ctx.limits)


def error_payload(code: str, message: str, *, retryable: bool = False) -> str:
    return json.dumps(
        {
            "error": {
                "code": code,
                "category": categorize(code).value,
                "message": redact(message)[:300],
                "retryable": retryable,
            }
        }
    )


def format_tool_error(e: Exception) -> str:
    """``ToolNode`` error handler: every failure becomes a structured, secret-free JSON error for the model."""
    if isinstance(e, SprintMatchError):
        return error_payload(e.code, e.message, retryable=e.retryable)
    if isinstance(e, ToolInvocationError | ValidationError):
        return error_payload("INVALID_TOOL_ARGUMENTS", "Arguments do not match the tool schema")
    return error_payload("INTERNAL_ERROR", "Unexpected tool failure")


def employee_codes_in(data: Any, limit: int = 50) -> list[str]:
    """Employee codes present in a tool result (schema fields ``employee_code`` / ``completed_by``)."""
    found: set[str] = set()

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "employee_code" and isinstance(v, str):
                    found.add(v)
                elif k == "completed_by" and isinstance(v, list):
                    found.update(x for x in v if isinstance(x, str))
                else:
                    walk(v)
        elif isinstance(obj, list):
            for x in obj:
                walk(x)

    walk(data)
    return sorted(found)[:limit]

# ===========================================================================
# Tool Call Policy Guardrails
# ===========================================================================

_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="sprintmatch-tool")

# Read-only tools; a higher role can be required per tool if one ever exposes more sensitive data.
TOOL_MIN_ROLE: dict[str, Role] = {}
_SCALAR_RESULT_KEYS = (
    "employee_code",
    "task_code",
    "status",
    "eligible",
    "suitability_score",
    "total",
    "returned",
    "eligible_count",
    "excluded_count",
    "found",
    "table",
    "adapter_kind",
    "dialect",
    "unmapped_tables_count",
    "tenant_scoped",
    "connected_repos",
    "total_tracked",
    "delivery_score",
)


def summarize_arguments(args: dict[str, Any], signature: str) -> dict[str, Any]:
    out: dict[str, Any] = {"_signature": signature}
    for key, value in list(args.items())[:12]:
        if isinstance(value, str):
            out[key] = value[:80]
        elif isinstance(value, UUID):
            out[key] = str(value)
        elif isinstance(value, list):
            out[key] = [str(v)[:40] for v in value[:10]]
        elif isinstance(value, int | float | bool) or value is None:
            out[key] = value
        else:
            out[key] = type(value).__name__
    return out


def summarize_result(content: str) -> dict[str, Any]:
    try:
        data = json.loads(content)
    except ValueError:
        return {"chars": len(content)}
    if not isinstance(data, dict):
        return {"chars": len(content)}
    if "error" in data and isinstance(data["error"], dict):
        return {"error": data["error"].get("code")}
    out: dict[str, Any] = {"chars": len(content), "employee_codes": employee_codes_in(data)}
    for key, value in data.items():
        if isinstance(value, list):
            out[f"{key}_count"] = len(value)
        elif key in _SCALAR_RESULT_KEYS:
            out[key] = value
    if "_truncated" in data:
        out["truncated"] = True
    return out


def _error_code(content: str) -> str | None:
    try:
        data = json.loads(content)
    except ValueError:
        return None
    err = data.get("error") if isinstance(data, dict) else None
    return err.get("code") if isinstance(err, dict) else None


@dataclass
class _Call:
    ctx: AgentContext
    name: str
    call_id: str
    args: dict[str, Any]
    signature: str
    round: int
    sequence: int
    started: float


class ToolCallPolicy:
    # shared steps
    def _prepare(self, request: ToolCallRequest) -> _Call:
        ctx = request.runtime.context
        if not isinstance(ctx, AgentContext):  # pragma: no cover - the graph always provides it
            raise TypeError("ToolNode must run inside a SprintMatch agent graph")
        state: dict[str, Any] = dict(request.state or {})
        messages = list(state.get("messages", []))
        records = list(state.get("agent_tool_results", []))
        ctx.workspace.sync_tool_state(records, messages)
        call = request.tool_call
        args = dict(call.get("args") or {})
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        ids = [c["id"] for c in last_ai.tool_calls] if last_ai else []
        index = ids.index(call["id"]) if call["id"] in ids else len(ids)
        return _Call(
            ctx=ctx,
            name=call["name"],
            call_id=str(call["id"]),
            args=args,
            signature=call_signature(call["name"], args),
            round=int(state.get("research_rounds", 0)),
            sequence=len(records) + index + 1,
            started=time.perf_counter(),
        )

    def _reject_reason(self, request: ToolCallRequest, c: _Call) -> tuple[str, str] | None:
        tool = request.tool
        if tool is None:
            return "UNKNOWN_TOOL", f"{c.name!r} is not an approved tool"
        if MALFORMED_ARGUMENTS_KEY in c.args:
            return "INVALID_TOOL_ARGUMENTS", "Arguments are not valid JSON"
        schema = tool.tool_call_schema
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            unexpected = sorted(set(c.args) - set(schema.model_fields))
            if unexpected:
                return "INVALID_TOOL_ARGUMENTS", f"Unexpected argument(s): {', '.join(unexpected)}"
            try:
                schema.model_validate(c.args)
            except ValidationError as exc:
                fields = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})
                return "INVALID_TOOL_ARGUMENTS", f"Invalid argument(s): {', '.join(fields)}"
        min_role = TOOL_MIN_ROLE.get(c.name, Role.VIEWER)
        if c.ctx.request.role.rank < min_role.rank:
            return "FORBIDDEN", f"role {c.ctx.request.role.value} may not use {c.name}"
        return None

    def _limit_reason(self, c: _Call) -> tuple[str, str] | None:
        limits = c.ctx.limits
        ref = c.args.get("employee_id")
        if isinstance(ref, str | UUID) and not c.ctx.workspace.expand_employee(
            str(ref), limits.max_profile_expansions
        ):
            return (
                "PROFILE_EXPANSION_LIMIT",
                f"At most {limits.max_profile_expansions} distinct employees can be inspected per run",
            )
        # Checked last so that rejected calls never consume the execution budget.
        if not c.ctx.workspace.acquire_call(limits.max_tool_calls):
            return (
                "TOOL_CALL_BUDGET_EXCEEDED",
                f"At most {limits.max_tool_calls} tool calls per recommendation",
            )
        return None

    def _finish(
        self,
        c: _Call,
        status: ToolExecutionStatus,
        content: str,
        error_code: str | None = None,
    ) -> Command[Any]:
        duration = int((time.perf_counter() - c.started) * 1000)
        res_summary = summarize_result(content)
        if (
            status in (ToolExecutionStatus.OK, ToolExecutionStatus.DUPLICATE)
            and c.name == "get_employee_git_activity"
            and not res_summary.get("employee_codes")
        ):
            raw_ref = c.args.get("employee_id")
            if isinstance(raw_ref, str) and raw_ref.strip():
                try:
                    uuid.UUID(raw_ref.strip())
                except ValueError:
                    res_summary["employee_codes"] = [raw_ref.strip()]
        record = {
            "sequence": c.sequence,
            "research_round": c.round,
            "tool_call_id": c.call_id,
            "tool_name": c.name,
            "status": status.value,
            "arguments_summary": summarize_arguments(c.args, c.signature),
            "result_summary": res_summary,
            "error_code": error_code,
            "duration_ms": duration,
        }
        logger.info(
            "agent tool call",
            extra={
                "tool": c.name,
                "tool_status": status.value,
                "error_code": error_code,
                "duration_ms": duration,
                "request_id": c.ctx.request.request_id,
            },
        )
        ok = status in (ToolExecutionStatus.OK, ToolExecutionStatus.DUPLICATE)
        message = ToolMessage(
            content=content, name=c.name, tool_call_id=c.call_id, status="success" if ok else "error"
        )
        return Command(update={"messages": [message], "agent_tool_results": [record]})

    def _outcome(self, c: _Call, result: Any) -> tuple[ToolExecutionStatus, str, str | None]:
        message = result if isinstance(result, ToolMessage) else None
        if message is None:  # pragma: no cover - our tools never return Commands
            return (
                ToolExecutionStatus.ERROR,
                error_payload("TOOL_EXECUTION_ERROR", "Unexpected tool output"),
                ("TOOL_EXECUTION_ERROR"),
            )
        content = message.content if isinstance(message.content, str) else json.dumps(message.content)
        if message.status == "error":
            code = _error_code(content) or "TOOL_EXECUTION_ERROR"
            return ToolExecutionStatus.ERROR, content, code
        return ToolExecutionStatus.OK, content, None

    def _pre(self, request: ToolCallRequest) -> tuple[_Call, Command[Any] | Future[str] | None, bool]:
        """Returns (call, early result | duplicate future | None, owns_future)."""
        c = self._prepare(request)
        rejected = self._reject_reason(request, c)
        if rejected:
            code, message = rejected
            return c, self._finish(c, ToolExecutionStatus.REJECTED, error_payload(code, message), code), False
        first, fut = c.ctx.workspace.claim(c.signature)
        if not first:
            return c, fut, False
        limited = self._limit_reason(c)
        if limited:
            code, message = limited
            content = error_payload(code, message)
            fut.set_result(content)
            return c, self._finish(c, ToolExecutionStatus.REJECTED, content, code), True
        return c, fut, True

    def _duplicate(self, c: _Call, content: str) -> Command[Any]:
        return self._finish(c, ToolExecutionStatus.DUPLICATE, content, _error_code(content))

    def _timeout(self, c: _Call, fut: Future[str]) -> Command[Any]:
        content = error_payload(
            "TOOL_TIMEOUT", f"Tool exceeded {c.ctx.limits.tool_timeout_seconds:g}s", retryable=True
        )
        if not fut.done():
            fut.set_result(content)
        return self._finish(c, ToolExecutionStatus.TIMEOUT, content, "TOOL_TIMEOUT")

    # sync (graph.invoke / graph.stream)
    def wrap(
        self, request: ToolCallRequest, execute: Callable[[ToolCallRequest], ToolMessage | Command[Any]]
    ) -> ToolMessage | Command[Any]:
        c, early, owns = self._pre(request)
        if isinstance(early, Command):
            return early
        assert early is not None
        if not owns:
            try:
                return self._duplicate(c, early.result(timeout=c.ctx.limits.tool_timeout_seconds))
            except FutureTimeout:
                return self._timeout(c, Future())
        context = contextvars.copy_context()
        job = _EXECUTOR.submit(context.run, execute, request)
        try:
            result = job.result(timeout=c.ctx.limits.tool_timeout_seconds)
        except FutureTimeout:
            return self._timeout(c, early)
        status, content, code = self._outcome(c, result)
        early.set_result(content)
        return self._finish(c, status, content, code)

    # async (graph.ainvoke / graph.astream)
    async def awrap(
        self,
        request: ToolCallRequest,
        execute: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        c, early, owns = self._pre(request)
        if isinstance(early, Command):
            return early
        assert early is not None
        timeout = c.ctx.limits.tool_timeout_seconds
        if not owns:
            try:
                content = await asyncio.wait_for(asyncio.wrap_future(early), timeout)
            except TimeoutError:
                return self._timeout(c, Future())
            return self._duplicate(c, content)
        try:
            result = await asyncio.wait_for(execute(request), timeout)
        except TimeoutError:
            return self._timeout(c, early)
        status, content, code = self._outcome(c, result)
        early.set_result(content)
        return self._finish(c, status, content, code)

# ===========================================================================
# Employee Lookup Tools
# ===========================================================================

EmployeeId = Annotated[str, Field(description="Employee code (e.g. EMP-001) or employee UUID", max_length=64)]
CategoryName = Literal[
    "backend_development",
    "frontend_development",
    "mobile_development",
    "data_engineering",
    "machine_learning",
    "devops",
    "qa_testing",
    "database",
    "security",
    "other",
]


@tool("search_employees")
def search_employees(
    runtime: AgentRuntimeArg,
    department: Annotated[str | None, Field(description="Exact department name", max_length=120)] = None,
    team: Annotated[str | None, Field(description="Exact team name", max_length=120)] = None,
    job_title: Annotated[str | None, Field(description="Part of the job title", max_length=120)] = None,
    required_skills: Annotated[
        list[str], Field(description="Skill names every result must hold", max_length=10)
    ] = [],  # noqa: B006 - immutable default for the tool schema
    employment_status: Literal["ACTIVE", "SUSPENDED", "INACTIVE"] | None = "ACTIVE",
    limit: Annotated[int, Field(ge=1, le=50)] = 25,
) -> str:
    """Find employees with database filters (department, team, job title, skills held, employment status).

    Returns employee codes and work-related profile fields only. Use it to discover candidates; it does not
    evaluate suitability.
    """
    return run_query(
        runtime,
        lambda q: q.search_employees(
            department=department,
            team=team,
            job_title=job_title,
            required_skills=list(required_skills),
            employment_status=EmploymentStatus(employment_status) if employment_status else None,
            limit=limit,
        ),
    )


@tool("get_employee_profile")
def get_employee_profile(employee_id: EmployeeId, runtime: AgentRuntimeArg) -> str:
    """Retrieve the Employee 360 professional profile: skills (declared, verification, effective level),
    certifications, projects, reviewed-performance indicators with sample counts, and availability in the
    current execution window."""
    return run_query(runtime, lambda q: q.employee_profile(employee_id))


@tool("get_employee_skills")
def get_employee_skills(employee_id: EmployeeId, runtime: AgentRuntimeArg) -> str:
    """Retrieve an employee's skills with declared level, verification status, effective level (after
    verification and staleness factors) and the types of supporting evidence."""
    return run_query(runtime, lambda q: q.employee_skills(employee_id))


@tool("get_employee_experience")
def get_employee_experience(employee_id: EmployeeId, runtime: AgentRuntimeArg) -> str:
    """Retrieve previous projects and responsibilities, relevant experience entries with their skills,
    completed tasks per project, and certifications/training."""
    return run_query(runtime, lambda q: q.employee_experience(employee_id))


@tool("get_employee_performance")
def get_employee_performance(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    date_from: Annotated[date | None, Field(description="Only outcomes reviewed on/after this date")] = None,
    date_to: Annotated[date | None, Field(description="Only outcomes reviewed on/before this date")] = None,
    task_category: CategoryName | None = None,
) -> str:
    """Retrieve historical task performance (quality, acceptance, rework, on-time delivery, delays) with
    sample counts. Missing evidence is reported as null, never as zero."""
    return run_query(
        runtime,
        lambda q: q.employee_performance(
            employee_id,
            date_from=date_from,
            date_to=date_to,
            task_category=TaskCategory(task_category) if task_category else None,
            recent_limit=10,
        ),
    )


@tool("get_employee_past_tasks")
def get_employee_past_tasks(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    task_category: CategoryName | None = None,
    limit: Annotated[int, Field(ge=1, le=30)] = 15,
) -> str:
    """Retrieve the completed past tasks stored on an employee's profile (task code, title, project, skills,
    quality score, on-time delivery, completion timestamp) along with the top tasks most related/similar to
    the task currently being researched."""
    return run_query(
        runtime,
        lambda q: q.employee_past_tasks(
            employee_id,
            task_category=TaskCategory(task_category) if task_category else None,
            limit=limit,
        ),
    )


EMPLOYEE_TOOLS = [
    search_employees,
    get_employee_profile,
    get_employee_skills,
    get_employee_experience,
    get_employee_performance,
    get_employee_past_tasks,
]

# ===========================================================================
# Task Analysis & Requirement Tools
# ===========================================================================

TaskId = Annotated[
    str | None,
    Field(
        description="Task code (e.g. TASK-SCN-01) or UUID; default: the task being researched", max_length=64
    ),
]


@tool("get_task_details")
def get_task_details(runtime: AgentRuntimeArg, task_id: TaskId = None) -> str:
    """Retrieve a task with its project, sprint, priority, complexity, estimate, dates, required skills,
    required certifications and dependencies."""
    return run_query(runtime, lambda q: q.task_details(task_id))


@tool("get_task_required_skills")
def get_task_required_skills(runtime: AgentRuntimeArg, task_id: TaskId = None) -> str:
    """Retrieve the mandatory and optional skill requirements (with minimum levels and their source) and
    required certifications of a task."""
    return run_query(runtime, lambda q: q.task_required_skills(task_id))


@tool("search_similar_tasks")
def search_similar_tasks(
    runtime: AgentRuntimeArg,
    skills: Annotated[list[str], Field(description="Skill names of the new task", max_length=10)] = [],  # noqa: B006
    task_category: CategoryName | None = None,
    complexity: Literal["low", "medium", "high", "critical"] | None = None,
    query: Annotated[
        str | None,
        Field(description="Optional task title or topic keywords to match semantically", max_length=300),
    ] = None,
    limit: Annotated[int, Field(ge=1, le=25)] = 10,
) -> str:
    """Find previously completed tasks across employee profiles similar by skills, category, complexity, or
    title/description topic keywords, with who completed them and their average reviewed quality."""
    return run_query(
        runtime,
        lambda q: q.similar_tasks(
            skills=list(skills),
            task_category=TaskCategory(task_category) if task_category else None,
            complexity=TaskComplexity(complexity) if complexity else None,
            query=query,
            limit=limit,
        ),
    )


@tool("get_task_progress_history")
def get_task_progress_history(
    runtime: AgentRuntimeArg,
    task_id: TaskId = None,
    limit: Annotated[int, Field(ge=1, le=25)] = 10,
) -> str:
    """Retrieve a task's current progress percentage, status, blocker flags, and recent progress history
    events ordered from newest to oldest."""
    return run_query(runtime, lambda q: q.task_progress_history(task_id, limit=limit))


TASK_TOOLS = [get_task_details, get_task_required_skills, search_similar_tasks, get_task_progress_history]

# ===========================================================================
# Workforce Capacity Tools
# ===========================================================================

WindowStart = Annotated[
    datetime | None, Field(description="Window start (ISO-8601 with offset); default: the task's window")
]
WindowEnd = Annotated[
    datetime | None, Field(description="Window end (ISO-8601 with offset); default: the task's window")
]
StartDate = Annotated[date | None, Field(description="First day (inclusive)")]
EndDate = Annotated[date | None, Field(description="Last day (inclusive)")]


@tool("get_employee_attendance")
def get_employee_attendance(
    employee_id: EmployeeId, runtime: AgentRuntimeArg, start_date: StartDate = None, end_date: EndDate = None
) -> str:
    """Retrieve attendance evidence (check-in/check-out records) and presence at evaluation time.
    Default range: the last 14 days. Presence today does not imply capacity for the task."""
    return run_query(runtime, lambda q: q.attendance(employee_id, start_date, end_date))


@tool("get_employee_leave")
def get_employee_leave(
    employee_id: EmployeeId, runtime: AgentRuntimeArg, start_date: StartDate = None, end_date: EndDate = None
) -> str:
    """Retrieve approved and requested leave overlapping a date range (default: next 14 days), with the
    approved and pending leave hours inside the range."""
    return run_query(runtime, lambda q: q.leaves(employee_id, start_date, end_date))


@tool("get_employee_schedule")
def get_employee_schedule(
    employee_id: EmployeeId, runtime: AgentRuntimeArg, start_date: StartDate = None, end_date: EndDate = None
) -> str:
    """Retrieve the weekly working schedule, company holidays and scheduled hours for a date range
    (default: the next 7 days)."""
    return run_query(runtime, lambda q: q.schedule(employee_id, start_date, end_date))


@tool("get_employee_assignments")
def get_employee_assignments(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    window_start: WindowStart = None,
    window_end: WindowEnd = None,
) -> str:
    """Retrieve current planned/active task assignments relevant to an execution window."""
    return run_query(runtime, lambda q: q.assignments(employee_id, q.window(window_start, window_end)))


@tool("calculate_employee_workload")
def calculate_employee_workload(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    window_start: WindowStart = None,
    window_end: WindowEnd = None,
) -> str:
    """Calculate remaining committed work inside an execution window per assignment (with the effort basis
    and certainty; unknown remaining effort is flagged, never assumed)."""
    return run_query(runtime, lambda q: q.workload(employee_id, q.window(window_start, window_end)))


@tool("calculate_employee_capacity")
def calculate_employee_capacity(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    window_start: WindowStart = None,
    window_end: WindowEnd = None,
) -> str:
    """Calculate remaining working capacity in an execution window: scheduled, holiday and leave hours,
    committed work, other commitments and available capacity (with the formula used)."""
    return run_query(runtime, lambda q: q.capacity(employee_id, q.window(window_start, window_end)))


@tool("get_employee_availability")
def get_employee_availability(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    window_start: WindowStart = None,
    window_end: WindowEnd = None,
) -> str:
    """Return the availability status (AVAILABLE, PARTIALLY_AVAILABLE, BUSY, UNAVAILABLE, UNKNOWN) for an
    execution window with the supporting hours and warnings."""
    return run_query(runtime, lambda q: q.availability(employee_id, q.window(window_start, window_end)))


@tool("get_team_workload")
def get_team_workload(
    runtime: AgentRuntimeArg,
    team: Annotated[str | None, Field(description="Team name or team UUID; omit for all teams", max_length=120)] = None,
    department: Annotated[str | None, Field(description="Optional exact department name filter", max_length=120)] = None,
) -> str:
    """Retrieve team-level workload summaries, saturation status, earliest free slot, and each member's
    in-flight tasks with progress percentages without consuming per-employee profile expansion budget."""
    return run_query(runtime, lambda q: q.team_workload(team=team, department=department))


@tool("get_employee_active_tasks")
def get_employee_active_tasks(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    include_completed_in_window: Annotated[
        bool, Field(description="Include tasks completed inside the current execution window")
    ] = True,
) -> str:
    """Retrieve an employee's active and recently completed tasks with progress percentages, priority,
    at-risk/stale flags, and discrete free shift blocks in the execution window."""
    return run_query(
        runtime,
        lambda q: q.employee_active_tasks(
            employee_id, include_completed_in_window=include_completed_in_window
        ),
    )


WORKFORCE_TOOLS = [
    get_employee_attendance,
    get_employee_leave,
    get_employee_schedule,
    get_employee_assignments,
    calculate_employee_workload,
    calculate_employee_capacity,
    get_employee_availability,
    get_team_workload,
    get_employee_active_tasks,
]

# ===========================================================================
# Official Ranking & Eligibility Tools
# ===========================================================================

@tool("evaluate_employee_eligibility")
def evaluate_employee_eligibility(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    task_id: TaskId = None,
    window_start: WindowStart = None,
    window_end: WindowEnd = None,
) -> str:
    """Execute the deterministic eligibility rules (employment status, mandatory skills and thresholds,
    certifications, access, leave, capacity) for one employee and a task."""
    return run_query(
        runtime, lambda q: q.eligibility(employee_id, task_id, q.window(window_start, window_end))
    )


@tool("get_candidate_score")
def get_candidate_score(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    task_id: TaskId = None,
    window_start: WindowStart = None,
    window_end: WindowEnd = None,
) -> str:
    """Retrieve the deterministic candidate evaluation: suitability score (0-100, not a probability),
    criterion breakdown with weights and evidence, data coverage and confidence."""
    return run_query(
        runtime, lambda q: q.candidate_score(employee_id, task_id, q.window(window_start, window_end))
    )


@tool("rank_task_candidates")
def rank_task_candidates(
    runtime: AgentRuntimeArg,
    task_id: TaskId = None,
    window_start: WindowStart = None,
    window_end: WindowEnd = None,
    top_n: Annotated[int, Field(ge=1, le=10)] = 5,
) -> str:
    """Execute the official recommendation engine for a task and return the ranked eligible candidates and
    a summary of exclusion reasons."""
    return run_query(runtime, lambda q: q.rank(task_id, q.window(window_start, window_end), top_n))


@tool("get_recommendation_evidence")
def get_recommendation_evidence(
    recommendation_id: Annotated[str, Field(description="Recommendation UUID", max_length=64)],
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
) -> str:
    """Retrieve the stored evidence (score components, exclusion reasons) of an employee in an existing
    recommendation."""
    return run_query(runtime, lambda q: q.recommendation_evidence(recommendation_id, employee_id))


@tool("explain_exclusion_reason")
def explain_exclusion_reason(
    employee_id: EmployeeId,
    runtime: AgentRuntimeArg,
    task_id: TaskId = None,
    window_start: WindowStart = None,
    window_end: WindowEnd = None,
) -> str:
    """Return the structured reasons why an employee is excluded from a task (or confirm eligibility)."""
    return run_query(
        runtime, lambda q: q.explain_exclusion(employee_id, task_id, q.window(window_start, window_end))
    )


RECOMMENDATION_TOOLS = [
    evaluate_employee_eligibility,
    get_candidate_score,
    rank_task_candidates,
    get_recommendation_evidence,
    explain_exclusion_reason,
]

# ===========================================================================
# Read-Only Database Schema & Table Inspection Tools
# ===========================================================================


@tool("inspect_database_schema")
def inspect_database_schema(
    runtime: AgentRuntimeArg,
    include_unmapped_tables: Annotated[
        bool,
        Field(description="Include non-system unmapped/custom tables with their columns and foreign keys"),
    ] = True,
    max_unmapped_tables: Annotated[
        int, Field(description="Maximum unmapped tables to list (1-50)", ge=1, le=50)
    ] = 15,
    table_filter: Annotated[
        str | None,
        Field(description="Optional case-insensitive substring to filter unmapped table names", max_length=120),
    ] = None,
) -> str:
    """Inspect the connected database's read-only schema coverage: adapter mode, dialect, mapped domain
    concepts with table and column mappings, missing concepts, fallback notes, and custom or unmapped
    tables with columns and foreign keys."""
    return run_query(
        runtime,
        lambda q: q.inspect_database_schema(
            include_unmapped_tables=include_unmapped_tables,
            max_unmapped_tables=max_unmapped_tables,
            table_filter=table_filter,
        ),
    )


@tool("inspect_table_records")
def inspect_table_records(
    table: Annotated[
        str,
        Field(
            description="Exact table name (or schema.table) validated from inspect_database_schema",
            min_length=1,
            max_length=160,
        ),
    ],
    runtime: AgentRuntimeArg,
    columns: Annotated[
        list[str] | None,
        Field(description="Optional subset of exact column names to return (max 25)", max_length=25),
    ] = None,
    filters: Annotated[
        list[TableFilter],
        Field(
            description="Up to 5 exact ('eq') or substring ('contains') filters on non-sensitive columns",
            max_length=5,
        ),
    ] = [],  # noqa: B006 - immutable default for the tool schema
    order_by: Annotated[
        str | None,
        Field(description="Optional non-sensitive column name to sort results by", max_length=128),
    ] = None,
    order_dir: Literal["asc", "desc"] = "asc",
    limit: Annotated[int, Field(description="Maximum rows to return (1-25)", ge=1, le=25)] = 10,
) -> str:
    """Read a bounded, read-only sample of rows (up to 25) from a validated non-system database table using
    structured column filters and automatic redaction of sensitive columns. Use after inspect_database_schema
    when relevant domain evidence lives in custom or unmapped tables."""
    return run_query(
        runtime,
        lambda q: q.inspect_table_records(
            table,
            columns=columns,
            filters=filters,
            order_by=order_by,
            order_dir=order_dir,
            limit=limit,
        ),
    )


DATABASE_TOOLS = [inspect_database_schema, inspect_table_records]

# ===========================================================================
# Read-Only GitHub & GitLab Delivery Intelligence Tools
# ===========================================================================


def _coerce_employee_ref(value: Any) -> Any:
    return str(value) if isinstance(value, UUID) else value


GitEmployeeId = Annotated[
    str,
    BeforeValidator(_coerce_employee_ref),
    Field(description="Employee UUID or employee code (e.g. EMP-001)", min_length=1, max_length=64),
]


@tool("get_git_delivery_overview")
def get_git_delivery_overview(
    runtime: AgentRuntimeArg,
    provider: Annotated[
        str | None,
        Field(description="Optional Git provider filter ('github' or 'gitlab')", max_length=32),
    ] = None,
    delivery_state: Annotated[
        str | None,
        Field(
            description=(
                "Optional delivery state filter: MERGED, SUBMITTED, CHANGES_REQUESTED, "
                "IN_PROGRESS, NOT_SUBMITTED, or OVERDUE"
            ),
            max_length=40,
        ),
    ] = None,
    limit: Annotated[
        int,
        Field(description="Maximum delivery items to return (clamped to 1..25)"),
    ] = 15,
) -> str:
    """Return repository delivery health across connected GitHub and GitLab repositories, including
    merged PRs/MRs, open reviews, in-progress branches, and unsubmitted or overdue tasks."""
    return run_query(
        runtime,
        lambda q: q.git_delivery_overview(
            provider=provider,
            delivery_state=delivery_state,
            limit=limit,
        ),
    )


@tool("get_employee_git_activity")
def get_employee_git_activity(
    employee_id: GitEmployeeId,
    runtime: AgentRuntimeArg,
) -> str:
    """Retrieve an employee's GitHub and GitLab delivery activity: assigned tasks, submitted and merged
    PRs/MRs, unsubmitted or overdue items, code review comments, commits, delivery score, and recent items."""
    return run_query(runtime, lambda q: q.employee_git_activity(employee_id))


GIT_TOOLS = [get_git_delivery_overview, get_employee_git_activity]

# ===========================================================================
# ToolNode Builder & Registry
# ===========================================================================

ALL_TOOLS: list[BaseTool] = [
    *EMPLOYEE_TOOLS,
    *WORKFORCE_TOOLS,
    *TASK_TOOLS,
    *RECOMMENDATION_TOOLS,
    *DATABASE_TOOLS,
    *GIT_TOOLS,
]
TOOL_NAMES: tuple[str, ...] = tuple(t.name for t in ALL_TOOLS)
TOOL_NODE_NAME = "tool_execution"

assert len(set(TOOL_NAMES)) == len(TOOL_NAMES), "tool names must be unique"


def build_tools() -> list[BaseTool]:
    return list(ALL_TOOLS)


def build_tool_node() -> ToolNode:
    policy = ToolCallPolicy()
    return ToolNode(
        ALL_TOOLS,
        name=TOOL_NODE_NAME,
        handle_tool_errors=format_tool_error,
        wrap_tool_call=policy.wrap,
        awrap_tool_call=policy.awrap,
    )
