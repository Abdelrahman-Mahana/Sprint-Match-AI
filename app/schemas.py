"""Pydantic v2 API request/response schemas and agent tool output schemas."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core import categorize
from app.domain import (
    ActiveTaskSummary,
    AgentMode,
    AssignmentStatus,
    AttendanceRecord,
    AvailabilityResult,
    AvailabilityStatus,
    CandidateEvaluation,
    CompletedTaskRecord,
    ConfidenceLevel,
    Criterion,
    DeferralSuggestion,
    DelayReason,
    Employee,
    Employee360,
    ExecutionTraceEntry,
    ExecutionWindow,
    MatchedPastTask,
    PerformanceSummary,
    PresenceStatus,
    ProposedSchedule,
    ProposedSlot,
    RecommendationStatus,
    RequiredSkill,
    RunErrorRecord,
    SkillRequirementInput,
    StoredRecommendation,
    TaskCategory,
    TaskComplexity,
    TaskInput,
    TaskPriority,
    TaskRecord,
    TaskStatus,
    TeamLoadSummary,
    ToolExecutionRecord,
    WindowPreset,
    WorkloadCertainty,
)

# ===========================================================================
# Common API Schemas
# ===========================================================================

class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorBody


class EmployeePage(BaseModel):
    items: list[Employee]
    total: int
    limit: int
    offset: int


class TaskPage(BaseModel):
    items: list[TaskRecord]
    total: int
    limit: int
    offset: int


class AttendanceSnapshotOut(BaseModel):
    work_date: date
    status: str
    check_in: datetime | None = None
    check_out: datetime | None = None
    worked_hours: float | None = None

    @classmethod
    def from_record(
        cls, rec: AttendanceRecord, *, as_of: datetime | None = None
    ) -> AttendanceSnapshotOut:
        worked_hours: float | None = None
        if rec.check_in is not None and rec.check_out is not None:
            check_in_utc = (
                rec.check_in.astimezone(UTC)
                if rec.check_in.tzinfo is not None
                else rec.check_in.replace(tzinfo=UTC)
            )
            check_out_utc = (
                rec.check_out.astimezone(UTC)
                if rec.check_out.tzinfo is not None
                else rec.check_out.replace(tzinfo=UTC)
            )
            worked_hours = round(
                max(0.0, (check_out_utc - check_in_utc).total_seconds() / 3600.0), 2
            )
        elif rec.check_in is not None and rec.check_out is None and as_of is not None:
            check_in_utc = (
                rec.check_in.astimezone(UTC)
                if rec.check_in.tzinfo is not None
                else rec.check_in.replace(tzinfo=UTC)
            )
            as_of_utc = (
                as_of.astimezone(UTC)
                if as_of.tzinfo is not None
                else as_of.replace(tzinfo=UTC)
            )
            worked_hours = round(
                max(0.0, min(16.0, (as_of_utc - check_in_utc).total_seconds() / 3600.0)),
                2,
            )
        status_val = rec.status.value if hasattr(rec.status, "value") else str(rec.status)
        return cls(
            work_date=rec.work_date,
            status=status_val,
            check_in=rec.check_in,
            check_out=rec.check_out,
            worked_hours=worked_hours,
        )


class Employee360Out(BaseModel):
    """Employee 360: professional profile, effective skills, evidence-based performance and current capacity."""

    data: Employee360
    window: ExecutionWindow
    today_attendance: AttendanceSnapshotOut | None = None
    recent_attendance: list[AttendanceSnapshotOut] = Field(default_factory=list)


class AvailabilityOut(BaseModel):
    employee_id: UUID
    employee_code: str | None = None
    full_name: str | None = None
    availability: AvailabilityResult
    today_attendance: AttendanceSnapshotOut | None = None


class AssignedTaskDetailOut(BaseModel):
    task_id: str
    task_code: str
    title: str
    employee_id: str
    employee_code: str
    employee_name: str
    job_title: str
    assigned_at: str
    allocated_hours: float
    assignment_status: str = "ACTIVE"
    scheduled_slots: list[dict[str, Any]] = Field(default_factory=list)


class AssignTaskResponse(BaseModel):
    status: str = "success"
    message: str
    assignment: AssignedTaskDetailOut
    reassigned_from_employee_id: str | None = None
    reassigned_from_employee_name: str | None = None
    git_tracking: dict[str, Any] | None = None


class WorkforceAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    employee_ids: list[UUID] | None = Field(default=None, max_length=500)
    as_of: datetime | None = None
    window_start: datetime | None = None
    window_deadline: datetime | None = None
    working_days: int | None = Field(default=None, ge=1, le=60)


class WorkforceAnalysisOut(BaseModel):
    window: ExecutionWindow
    warnings: list[str]
    employees: list[AvailabilityOut]
    status_counts: dict[str, int]


class PerformanceOut(BaseModel):
    summary: PerformanceSummary
    outcome_count: int


class TaskOutcomeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: UUID
    employee_id: UUID
    quality_score: float | None = Field(default=None, ge=0, le=100)
    accepted: bool | None = None
    rework_count: int = Field(default=0, ge=0, le=100)
    on_time: bool | None = None
    delay_reason: DelayReason | None = None
    blocker_hours: float = Field(default=0, ge=0, le=1000)
    reviewed_at: datetime | None = None


class CreatedOut(BaseModel):
    id: UUID

# ===========================================================================
# Recommendation Schemas
# ===========================================================================

class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExecutionWindowRequest(ApiModel):
    preset: WindowPreset | None = Field(
        default=None, description="Defaults to EXPLICIT when start/deadline are given, else the task's plan."
    )
    start: datetime | None = None
    deadline: datetime | None = None
    working_days: int | None = Field(default=None, ge=1, le=60, description="For NEXT_WORKING_DAYS")


class TaskSpecification(ApiModel):
    """Structured task input, for recommendations without a pre-existing database task."""

    title: str = Field(default="", max_length=300)
    description: str | None = Field(default=None, max_length=20_000)
    project_id: UUID | None = None
    sprint_id: UUID | None = None
    priority: TaskPriority | None = None
    complexity: TaskComplexity | None = None
    estimated_hours: float | None = Field(default=None, gt=0, le=2000)
    planned_start: datetime | None = None
    deadline: datetime | None = None
    task_category: TaskCategory | None = None
    acceptance_criteria: str | None = Field(default=None, max_length=10_000)
    dependencies: list[str] = Field(default_factory=list, max_length=50)
    required_skills: list[SkillRequirementInput] = Field(default_factory=list, max_length=30)
    required_certifications: list[str] = Field(default_factory=list, max_length=10)
    auto_complete: bool = Field(
        default=False,
        description="When true, automatically infers missing title, effort, complexity, priority, category, and skills.",
    )

    @model_validator(mode="after")
    def _require_title_or_description(self) -> TaskSpecification:
        if not self.title.strip() and not (self.description or "").strip():
            raise ValueError("provide at least a task title or description")
        return self

    def to_task_input(self) -> TaskInput:
        data = self.model_dump()
        data["dependencies"] = tuple(data["dependencies"])
        data["required_skills"] = tuple(self.required_skills)
        data["required_certifications"] = tuple(self.required_certifications)
        return TaskInput(**data)


SkillRequirement = RequiredSkill


class VoiceTaskIntakeRequest(ApiModel):
    audio_base64: str | None = Field(default=None, max_length=12_000_000)
    audio_mime_type: str = Field(default="audio/webm", max_length=120)
    transcript: str | None = Field(default=None, max_length=8_000)
    language_hint: Literal["ar", "en", "auto"] | None = "auto"
    reference_date: date | None = None


class VoiceTaskIntakeResponse(ApiModel):
    transcript: str
    detected_language: Literal["ar", "en"]
    transcription_source: Literal["whisper", "browser", "text"]
    enhancement_source: Literal["llm", "deterministic"]
    title: str
    description: str
    estimated_hours: float
    complexity: TaskComplexity
    priority: TaskPriority
    target_deadline: date
    required_skills: list[SkillRequirement] = Field(default_factory=list)


class TaskAutofillRequest(ApiModel):
    title: str | None = Field(default=None, max_length=300)
    description: str | None = Field(default=None, max_length=8000)
    estimated_hours: float | None = Field(default=None, gt=0, le=500)
    complexity: TaskComplexity | None = None
    priority: TaskPriority | None = None
    exclude_titles: list[str] = Field(default_factory=list, max_length=20)
    reference_date: date | None = None

    @field_validator("complexity", "priority", mode="before")
    @classmethod
    def _normalize_optional_enum(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned or None
        return value


class TaskAutofillResponse(ApiModel):
    mode: Literal["database_template", "complete_partial"]
    source_database: str
    source_adapter: Literal["native", "adaptive"]
    enhancement_source: Literal["llm", "deterministic"]
    title: str
    description: str
    estimated_hours: float
    complexity: TaskComplexity
    priority: TaskPriority
    target_deadline: date
    required_skills: list[SkillRequirement] = Field(default_factory=list)
    context_summary: str | None = None


class RecommendationRequest(ApiModel):
    task_id: UUID | None = None
    task_code: str | None = Field(default=None, max_length=32)
    task: TaskSpecification | None = None
    execution_window: ExecutionWindowRequest | None = None
    requested_by: str | None = Field(default=None, max_length=120)
    include_alternatives: bool = True
    max_alternatives: int = Field(default=3, ge=0, le=10)
    as_of: datetime | None = Field(
        default=None,
        description="Evaluation instant (timezone-aware). Defaults to now; fix it for reproducibility.",
    )

    @model_validator(mode="after")
    def _one_task_reference(self) -> RecommendationRequest:
        if sum(x is not None for x in (self.task_id, self.task_code, self.task)) != 1:
            raise ValueError("provide exactly one of task_id, task_code or task")
        if self.as_of is not None and self.as_of.tzinfo is None:
            raise ValueError("as_of must include a timezone offset")
        return self


class ScoreComponentOut(ApiModel):
    criterion: Criterion
    raw_score: float | None
    score_used: float
    weight: float
    weighted_score: float
    has_evidence: bool
    applicable: bool
    evidence: list[str]


class ExclusionReasonOut(ApiModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ActiveTaskSummaryOut(ApiModel):
    assignment_id: UUID
    task_id: UUID
    task_code: str
    title: str
    task_status: TaskStatus
    assignment_status: AssignmentStatus
    priority: TaskPriority
    progress_percent: int = Field(default=0, ge=0, le=100)
    progress_source: Literal["EXPLICIT", "INFERRED"] = "EXPLICIT"
    estimated_hours: float | None = None
    allocated_hours: float | None = None
    logged_hours: float = 0.0
    remaining_hours: float | None = None
    committed_hours_in_window: float = 0.0
    planned_start: datetime | None = None
    planned_end: datetime | None = None
    deadline: datetime | None = None
    is_blocked: bool = False
    blocker_reason: str | None = None
    is_stale: bool = False
    is_at_risk: bool = False
    risk_deficit_hours: float = 0.0

    @classmethod
    def from_domain(cls, item: ActiveTaskSummary) -> ActiveTaskSummaryOut:
        return cls(
            assignment_id=item.assignment_id,
            task_id=item.task_id,
            task_code=item.task_code,
            title=item.title,
            task_status=item.task_status,
            assignment_status=item.assignment_status,
            priority=item.priority,
            progress_percent=item.progress_percent,
            progress_source=item.progress_source,
            estimated_hours=item.estimated_hours,
            allocated_hours=item.allocated_hours,
            logged_hours=item.logged_hours,
            remaining_hours=item.remaining_hours,
            committed_hours_in_window=item.committed_hours_in_window,
            planned_start=item.planned_start,
            planned_end=item.planned_end,
            deadline=item.deadline,
            is_blocked=item.is_blocked,
            blocker_reason=item.blocker_reason,
            is_stale=item.is_stale,
            is_at_risk=item.is_at_risk,
            risk_deficit_hours=item.risk_deficit_hours,
        )


class ProposedSlotOut(ApiModel):
    slot_index: int
    task_code: str
    task_title: str
    is_new_task: bool
    start: datetime
    end: datetime
    local_date: date
    net_hours: float

    @classmethod
    def from_domain(cls, slot: ProposedSlot) -> ProposedSlotOut:
        return cls(
            slot_index=slot.slot_index,
            task_code=slot.task_code,
            task_title=slot.task_title,
            is_new_task=slot.is_new_task,
            start=slot.start,
            end=slot.end,
            local_date=slot.local_date,
            net_hours=slot.net_hours,
        )


class DeferralSuggestionOut(ApiModel):
    task_id: UUID
    task_code: str
    task_title: str
    current_priority: TaskPriority
    deferred_hours: float
    current_planned_end: datetime | None = None
    suggested_new_end: datetime | None = None
    reason: str
    advisory_only: Literal[True] = True

    @classmethod
    def from_domain(cls, item: DeferralSuggestion) -> DeferralSuggestionOut:
        return cls(
            task_id=item.task_id,
            task_code=item.task_code,
            task_title=item.task_title,
            current_priority=item.current_priority,
            deferred_hours=item.deferred_hours,
            current_planned_end=item.current_planned_end,
            suggested_new_end=item.suggested_new_end,
            reason=item.reason,
            advisory_only=item.advisory_only,
        )


class ProposedScheduleOut(ApiModel):
    feasible: bool = True
    wip_exceeded: bool = False
    slotting_mode: Literal["FREE_SLOTS", "ADVISORY_PREEMPTION", "INFEASIBLE"] = "FREE_SLOTS"
    active_wip_before: int = 0
    active_wip_after: int = 1
    parallel_wip_after: int = 1
    max_concurrent_tasks: int = 3
    total_new_task_hours: float = 0.0
    free_slot_hours_used: float = 0.0
    preempted_hours: float = 0.0
    preemptable_hours_available: float = 0.0
    remaining_buffer_hours_after: float = 0.0
    slots: list[ProposedSlotOut] = Field(default_factory=list)
    deferral_suggestions: list[DeferralSuggestionOut] = Field(default_factory=list)

    @classmethod
    def from_domain(cls, schedule: ProposedSchedule) -> ProposedScheduleOut:
        return cls(
            feasible=schedule.feasible,
            wip_exceeded=schedule.wip_exceeded,
            slotting_mode=schedule.slotting_mode,
            active_wip_before=schedule.active_wip_before,
            active_wip_after=schedule.active_wip_after,
            parallel_wip_after=schedule.parallel_wip_after,
            max_concurrent_tasks=schedule.max_concurrent_tasks,
            total_new_task_hours=schedule.total_new_task_hours,
            free_slot_hours_used=schedule.free_slot_hours_used,
            preempted_hours=schedule.preempted_hours,
            preemptable_hours_available=schedule.preemptable_hours_available,
            remaining_buffer_hours_after=schedule.remaining_buffer_hours_after,
            slots=[ProposedSlotOut.from_domain(s) for s in schedule.slots],
            deferral_suggestions=[
                DeferralSuggestionOut.from_domain(d) for d in schedule.deferral_suggestions
            ],
        )


class TeamLoadSummaryOut(ApiModel):
    team_id: UUID | None = None
    team_name: str
    department_name: str | None = None
    member_count: int = 0
    available_count: int = 0
    partially_available_count: int = 0
    busy_count: int = 0
    unavailable_count: int = 0
    available_work_hours: float = 0.0
    committed_hours: float = 0.0
    free_capacity_hours: float = 0.0
    utilization: float | None = None
    is_saturated: bool = False
    earliest_free_slot_start: datetime | None = None
    active_tasks_count: int = 0

    @classmethod
    def from_domain(cls, item: TeamLoadSummary) -> TeamLoadSummaryOut:
        return cls(
            team_id=item.team_id,
            team_name=item.team_name,
            department_name=item.department_name,
            member_count=item.member_count,
            available_count=item.available_count,
            partially_available_count=item.partially_available_count,
            busy_count=item.busy_count,
            unavailable_count=item.unavailable_count,
            available_work_hours=item.available_work_hours,
            committed_hours=item.committed_hours,
            free_capacity_hours=item.free_capacity_hours,
            utilization=item.utilization,
            is_saturated=item.is_saturated,
            earliest_free_slot_start=item.earliest_free_slot_start,
            active_tasks_count=item.active_tasks_count,
        )


class MatchedPastTaskOut(ApiModel):
    task_id: UUID
    task_code: str
    title: str
    project_name: str | None = None
    task_category: str | None = None
    complexity: str | None = None
    similarity_score: float
    matched_skills: list[str] = Field(default_factory=list)
    shared_keywords: list[str] = Field(default_factory=list)
    match_reasons: list[str] = Field(default_factory=list)
    quality_score: float | None = None
    on_time: bool | None = None
    completed_at: datetime | None = None

    @classmethod
    def from_domain(cls, item: MatchedPastTask) -> MatchedPastTaskOut:
        return cls(
            task_id=item.task_id,
            task_code=item.task_code,
            title=item.title,
            project_name=item.project_name,
            task_category=item.task_category.value if item.task_category else None,
            complexity=item.complexity.value if item.complexity else None,
            similarity_score=item.similarity_score,
            matched_skills=list(item.matched_skills),
            shared_keywords=list(item.shared_keywords),
            match_reasons=list(item.match_reasons),
            quality_score=item.quality_score,
            on_time=item.on_time,
            completed_at=item.completed_at,
        )


class CandidateOut(ApiModel):
    employee_id: UUID
    employee_code: str
    name: str
    rank: int | None
    eligible: bool
    suitability_score: float | None
    availability_status: AvailabilityStatus
    presence: PresenceStatus
    available_hours: float
    workload_certainty: WorkloadCertainty
    confidence: float
    confidence_level: ConfidenceLevel
    data_coverage: float
    score_components: list[ScoreComponentOut]
    exclusion_reasons: list[ExclusionReasonOut]
    missing_information: list[str]
    warnings: list[str]
    current_workload: list[ActiveTaskSummaryOut] = Field(default_factory=list)
    proposed_schedule: ProposedScheduleOut | None = None
    similar_past_tasks: list[MatchedPastTaskOut] = Field(default_factory=list)

    @classmethod
    def from_evaluation(cls, e: CandidateEvaluation, *, is_arabic_task: bool = False) -> CandidateOut:
        from app.engine import translate_evidence_ar

        return cls(
            employee_id=e.employee_id,
            employee_code=e.employee_code,
            name=e.full_name,
            rank=e.rank,
            eligible=e.eligible,
            suitability_score=e.suitability_score,
            availability_status=e.availability_status,
            presence=e.presence,
            available_hours=e.available_capacity_hours,
            workload_certainty=e.workload_certainty,
            confidence=e.confidence,
            confidence_level=e.confidence_level,
            data_coverage=e.data_coverage,
            score_components=[
                ScoreComponentOut(
                    criterion=c.criterion,
                    raw_score=c.raw_score,
                    score_used=c.score_used,
                    weight=c.weight,
                    weighted_score=round(c.weighted_score, 2),
                    has_evidence=c.has_evidence,
                    applicable=c.applicable,
                    evidence=[translate_evidence_ar(ev) for ev in c.evidence]
                    if is_arabic_task
                    else list(c.evidence),
                )
                for c in e.criteria
            ],
            exclusion_reasons=[
                ExclusionReasonOut(code=r.code.value, message=r.message, details=r.details)
                for r in e.exclusion_reasons
            ],
            missing_information=list(e.missing_information),
            warnings=list(e.warnings),
            current_workload=[ActiveTaskSummaryOut.from_domain(item) for item in e.current_workload],
            proposed_schedule=ProposedScheduleOut.from_domain(e.proposed_schedule)
            if e.proposed_schedule is not None
            else None,
            similar_past_tasks=[MatchedPastTaskOut.from_domain(item) for item in e.similar_past_tasks],
        )


class ExecutionWindowOut(ApiModel):
    start: datetime
    end: datetime
    preset: WindowPreset


class DataQualityOut(ApiModel):
    coverage: float
    candidates_evaluated: int
    eligible_candidates: int
    employees_with_unknown_availability: int
    employees_without_performance_history: int


class TraceEntryOut(ApiModel):
    node: str
    status: str
    duration_ms: int
    attempts: int
    error: str | None = None


class ErrorOut(ApiModel):
    code: str
    category: str = ""
    message: str
    node: str | None = None
    retryable: bool = False

    @model_validator(mode="after")
    def _category(self) -> ErrorOut:
        if not self.category:
            self.category = categorize(self.code).value
        return self


class LLMUsageOut(ApiModel):
    calls: int
    prompt_tokens: int
    completion_tokens: int


class RevalidationOut(ApiModel):
    revalidated_from: UUID
    previous_primary_employee_id: UUID | None
    current_primary_employee_id: UUID | None
    still_valid: bool
    changes: list[str]


class RecommendationResponse(ApiModel):
    recommendation_id: UUID
    request_id: str
    status: RecommendationStatus
    task_id: UUID | None
    task_code: str | None
    task_title: str | None
    execution_window: ExecutionWindowOut | None
    primary_candidate: CandidateOut | None
    alternatives: list[CandidateOut]
    excluded_candidates: list[CandidateOut]
    explanation: str | None
    explanation_source: Literal["deterministic", "llm"] | None
    warnings: list[str]
    missing_information: list[str]
    task_analysis: dict[str, Any] | None
    data_quality: DataQualityOut | None
    algorithm_version: str
    scoring_config_fingerprint: str | None
    prompt_version: str | None
    llm_provider: str | None
    llm_model: str | None
    as_of: datetime
    execution_time_ms: int
    trace: list[TraceEntryOut]
    errors: list[ErrorOut]
    persisted: bool
    auto_assigned: Literal[False] = False
    revalidation: RevalidationOut | None = None
    # agent execution
    thread_id: str | None = None
    agent_mode: AgentMode | None = None
    research: dict[str, Any] | None = Field(
        default=None, description="Advisory research summary of the tool-using agent (never used for ranking)"
    )
    tool_calls: int = 0
    llm_usage: LLMUsageOut | None = None
    resumable: bool = Field(default=False, description="FAILED run that can be resumed from its checkpoint")
    retry_of_id: UUID | None = None
    idempotent_replay: bool = False
    team_workload_summary: list[TeamLoadSummaryOut] = Field(default_factory=list)


# ===========================================================================
# Task Progress, Schedule Slots & Team Load API Schemas
# ===========================================================================


class ScheduleSlotInput(ApiModel):
    slot_index: int = Field(default=0, ge=0)
    start: datetime = Field(validation_alias=AliasChoices("start", "slot_start"))
    end: datetime = Field(validation_alias=AliasChoices("end", "slot_end"))
    net_hours: float = Field(gt=0)

    @model_validator(mode="after")
    def _valid_window(self) -> ScheduleSlotInput:
        if self.end <= self.start:
            raise ValueError("slot end must be after start")
        return self


class TaskProgressUpdateRequest(ApiModel):
    progress_percent: int | None = Field(default=None, ge=0, le=100)
    status: TaskStatus | None = None
    remaining_estimated_hours: float | None = Field(default=None, ge=0, le=2000)
    employee_id: UUID | None = None
    logged_hours_delta: float = Field(default=0.0, ge=0, le=24)
    entry_date: date | None = None
    is_blocked: bool | None = None
    blocker_reason: str | None = Field(default=None, max_length=500)
    note: str | None = Field(default=None, max_length=2000)

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class TaskProgressOut(ApiModel):
    task_id: UUID
    task_code: str
    assignment_id: UUID | None = None
    employee_id: UUID | None = None
    previous_status: TaskStatus
    new_status: TaskStatus
    previous_progress_percent: int
    new_progress_percent: int
    remaining_estimated_hours: float | None = None
    logged_hours_delta: float = 0.0
    is_blocked: bool = False
    blocker_reason: str | None = None
    last_progress_at: datetime
    history_entry_id: UUID


class FreeBlockApiOut(ApiModel):
    start: datetime
    end: datetime
    local_date: date
    net_hours: float


class TeamWorkloadMemberTaskOut(ApiModel):
    task_id: UUID
    task_code: str
    title: str
    task_status: TaskStatus
    priority: TaskPriority
    progress_percent: int = Field(ge=0, le=100)
    remaining_hours: float | None = None
    is_blocked: bool = False
    is_stale: bool = False
    is_at_risk: bool = False


class TeamWorkloadMemberOut(ApiModel):
    employee_id: UUID
    employee_code: str
    full_name: str
    job_title: str
    availability_status: AvailabilityStatus
    available_capacity_hours: float
    committed_hours: float
    active_wip_count: int
    free_slot_hours: float
    active_tasks: list[TeamWorkloadMemberTaskOut] = Field(default_factory=list)
    free_blocks: list[FreeBlockApiOut] = Field(default_factory=list)


class TeamWorkloadDetailOut(TeamLoadSummaryOut):
    window: ExecutionWindowOut | None = None
    members: list[TeamWorkloadMemberOut] = Field(default_factory=list)


class TeamWorkloadListOut(ApiModel):
    window: ExecutionWindowOut
    as_of: datetime
    total_teams: int
    saturated_teams: int
    teams: list[TeamWorkloadDetailOut] = Field(default_factory=list)

# ===========================================================================
# Agent Run Schemas
# ===========================================================================

class ApiOut(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentRunOut(ApiOut):
    run_id: UUID
    request_id: str
    thread_id: str | None
    status: str
    task_id: UUID | None
    requested_by: str
    agent_mode: str | None
    llm_provider: str | None
    llm_model: str | None
    llm_usage: LLMUsageOut | None
    tool_calls: int
    execution_time_ms: int
    error_category: str | None
    resumable: bool
    retry_of_id: UUID | None
    idempotency_key: str | None
    generated_at: datetime
    updated_at: datetime | None
    primary_employee_code: str | None
    auto_assigned: bool = False

    @classmethod
    def from_stored(cls, s: StoredRecommendation) -> AgentRunOut:
        primary = s.result_snapshot.get("primary_candidate") or {}
        usage = (
            LLMUsageOut(
                calls=s.llm_calls,
                prompt_tokens=s.llm_prompt_tokens or 0,
                completion_tokens=s.llm_completion_tokens or 0,
            )
            if s.llm_calls or s.llm_prompt_tokens
            else None
        )
        return cls(
            run_id=s.id,
            request_id=s.request_id,
            thread_id=s.thread_id,
            status=s.status.value,
            task_id=s.task_id,
            requested_by=s.requested_by,
            agent_mode=s.agent_mode.value if s.agent_mode else None,
            llm_provider=s.llm_provider,
            llm_model=s.llm_model,
            llm_usage=usage,
            tool_calls=s.tool_calls_count,
            execution_time_ms=s.execution_time_ms,
            error_category=s.error_category.value if s.error_category else None,
            resumable=s.resumable,
            retry_of_id=s.retry_of_id,
            idempotency_key=s.idempotency_key,
            generated_at=s.generated_at,
            updated_at=s.updated_at,
            primary_employee_code=primary.get("employee_code"),
        )


class NodeLogOut(ApiOut):
    sequence: int
    node: str
    status: str
    duration_ms: int
    attempts: int
    started_at: datetime | None
    finished_at: datetime | None
    llm_prompt_tokens: int | None
    llm_completion_tokens: int | None
    output_summary: dict[str, Any]
    error: str | None

    @classmethod
    def from_entry(cls, seq: int, e: ExecutionTraceEntry) -> NodeLogOut:
        return cls(
            sequence=seq,
            node=e.node_name,
            status=e.execution_status,
            duration_ms=e.duration_ms,
            attempts=e.attempts,
            started_at=e.started_at,
            finished_at=e.finished_at,
            llm_prompt_tokens=e.llm_prompt_tokens,
            llm_completion_tokens=e.llm_completion_tokens,
            output_summary=e.output_summary,
            error=e.error_message,
        )


class ToolExecutionOut(ApiOut):
    sequence: int
    research_round: int
    tool_call_id: str
    tool: str
    status: str
    arguments_summary: dict[str, Any]
    result_summary: dict[str, Any]
    error_code: str | None
    duration_ms: int

    @classmethod
    def from_record(cls, r: ToolExecutionRecord) -> ToolExecutionOut:
        return cls(
            sequence=r.sequence,
            research_round=r.research_round,
            tool_call_id=r.tool_call_id,
            tool=r.tool_name,
            status=r.status.value,
            arguments_summary=r.arguments_summary,
            result_summary=r.result_summary,
            error_code=r.error_code,
            duration_ms=r.duration_ms,
        )


class RunErrorOut(ApiOut):
    node: str | None
    code: str
    category: str
    message: str
    retryable: bool

    @classmethod
    def from_record(cls, r: RunErrorRecord) -> RunErrorOut:
        return cls(
            node=r.node_name, code=r.code, category=r.category.value, message=r.message, retryable=r.retryable
        )


class CheckpointOut(ApiOut):
    checkpoint_id: str | None
    step: int | None
    source: str | None
    next: list[str]
    created_at: str | None
    execution_status: str | None
    research_rounds: int | None
    tool_calls: int


class AgentHealthOut(ApiOut):
    status: str
    graph: dict[str, Any]
    tools: list[str]
    agent_mode: str
    agent_mode_reason: str | None
    capabilities: dict[str, Any] | None
    checkpointer: dict[str, Any]
    limits: dict[str, Any]


class LLMHealthOut(ApiOut):
    configured: bool
    provider: str | None = None
    model: str | None = None
    ok: bool | None = None
    latency_ms: int | None = None
    detail: str | None = None
    capabilities: dict[str, Any] | None = None

# ===========================================================================
# Agent Tool Schemas
# ===========================================================================

class ToolOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


# employees
class EmployeeSummaryOut(ToolOutput):
    employee_code: str
    name: str
    job_title: str
    department: str | None
    team: str | None
    employment_status: str
    experience_years: float | None


class SearchEmployeesOut(ToolOutput):
    total: int
    returned: int
    employees: list[EmployeeSummaryOut]


class SkillOut(ToolOutput):
    skill: str
    declared_level: int
    verification: str
    effective_level: float
    months_since_assessment: int | None
    stale: bool
    evidence_count: int = 0
    evidence_types: list[str] = Field(default_factory=list)


class CredentialOut(ToolOutput):
    name: str
    credential_type: str
    issuer: str | None
    verification: str
    issued_at: date | None
    expires_at: date | None
    valid_on_evaluation_date: bool


class ProjectRoleOut(ToolOutput):
    project: str
    role: str | None
    completed_tasks: int


class ToolPerformanceOut(ToolOutput):
    """Raw indicators with sample counts; ``None`` means no evidence (never zero)."""

    outcomes_reviewed: int
    quality_samples: int
    quality_mean: float | None
    acceptance_rate: float | None
    average_rework: float | None
    reliability_samples: int
    on_time_rate: float | None
    attributable_delays: int
    excused_delays: int


class ToolAvailabilityOut(ToolOutput):
    window_start: datetime
    window_end: datetime
    status: str
    presence: str
    scheduled_hours: float
    holiday_hours: float
    leave_hours: float
    pending_leave_hours: float
    available_working_hours: float
    committed_work_hours: float
    other_commitment_hours: float
    available_capacity_hours: float
    overcommitted_hours: float
    workload_certainty: str
    has_schedule: bool
    warnings: list[str]


class CompletedTaskToolOut(ToolOutput):
    task_code: str
    title: str
    description_excerpt: str | None = None
    project: str | None = None
    task_category: str | None = None
    complexity: str | None = None
    estimated_hours: float | None = None
    required_skills: list[str] = Field(default_factory=list)
    quality_score: float | None = None
    accepted: bool | None = None
    rework_count: int = 0
    on_time: bool | None = None
    completed_at: datetime | None = None

    @classmethod
    def from_domain(cls, item: CompletedTaskRecord) -> CompletedTaskToolOut:
        return cls(
            task_code=item.task_code,
            title=item.title,
            description_excerpt=(item.description or "")[:240] or None,
            project=item.project_name,
            task_category=item.task_category.value if item.task_category else None,
            complexity=item.complexity.value if item.complexity else None,
            estimated_hours=item.estimated_hours,
            required_skills=list(item.required_skills),
            quality_score=item.quality_score,
            accepted=item.accepted,
            rework_count=item.rework_count,
            on_time=item.on_time,
            completed_at=item.completed_at,
        )


class MatchedPastTaskToolOut(ToolOutput):
    task_code: str
    title: str
    project: str | None = None
    task_category: str | None = None
    complexity: str | None = None
    similarity_score: float
    matched_skills: list[str] = Field(default_factory=list)
    shared_keywords: list[str] = Field(default_factory=list)
    match_reasons: list[str] = Field(default_factory=list)
    quality_score: float | None = None
    on_time: bool | None = None
    completed_at: datetime | None = None

    @classmethod
    def from_domain(cls, item: MatchedPastTask) -> MatchedPastTaskToolOut:
        return cls(
            task_code=item.task_code,
            title=item.title,
            project=item.project_name,
            task_category=item.task_category.value if item.task_category else None,
            complexity=item.complexity.value if item.complexity else None,
            similarity_score=item.similarity_score,
            matched_skills=list(item.matched_skills),
            shared_keywords=list(item.shared_keywords),
            match_reasons=list(item.match_reasons),
            quality_score=item.quality_score,
            on_time=item.on_time,
            completed_at=item.completed_at,
        )


class EmployeePastTasksOut(ToolOutput):
    employee_code: str
    name: str
    total_completed_tasks: int
    completed_tasks: list[CompletedTaskToolOut] = Field(default_factory=list)
    similar_to_current_task: list[MatchedPastTaskToolOut] = Field(default_factory=list)


class EmployeeProfileOut(ToolOutput):
    employee: EmployeeSummaryOut
    hire_date: date | None
    skills: list[SkillOut]
    certifications: list[CredentialOut]
    projects: list[ProjectRoleOut]
    performance: ToolPerformanceOut
    availability_in_window: ToolAvailabilityOut
    current_assignments: int
    completed_tasks: list[CompletedTaskToolOut] = Field(default_factory=list)
    similar_past_tasks: list[MatchedPastTaskToolOut] = Field(default_factory=list)


class EmployeeSkillsOut(ToolOutput):
    employee_code: str
    skills: list[SkillOut]


class ExperienceEntryOut(ToolOutput):
    organization_or_project: str
    role: str
    start_date: date
    end_date: date | None
    years: float
    skills: list[str]


class EmployeeExperienceOut(ToolOutput):
    employee_code: str
    experience_years: float | None
    experiences: list[ExperienceEntryOut]
    projects: list[ProjectRoleOut]
    certifications_and_training: list[CredentialOut]


class OutcomeOut(ToolOutput):
    task_code: str
    task_category: str | None
    complexity: str | None
    quality_score: float | None
    accepted: bool | None
    rework_count: int
    on_time: bool | None
    delay_reason: str | None
    reviewed_at: date | None


class EvaluationOut(ToolOutput):
    period_start: date
    period_end: date
    technical_quality: float | None
    delivery: float | None
    collaboration: float | None


class EmployeePerformanceOut(ToolOutput):
    employee_code: str
    filters: dict[str, Any]
    summary: ToolPerformanceOut
    recent_outcomes: list[OutcomeOut]
    periodic_reviews: list[EvaluationOut]
    note: str = "Periodic reviews are informational context; scores use reviewed task outcomes only."


# workforce
class AttendanceRecordOut(ToolOutput):
    work_date: date
    status: str
    check_in: datetime | None
    check_out: datetime | None


class AttendanceOut(ToolOutput):
    employee_code: str
    presence_at_evaluation_time: str
    start_date: date
    end_date: date
    records: list[AttendanceRecordOut]


class LeaveOut(ToolOutput):
    leave_type: str
    status: str
    start_at: datetime
    end_at: datetime


class LeavesOut(ToolOutput):
    employee_code: str
    start_date: date
    end_date: date
    leaves: list[LeaveOut]
    approved_leave_hours_in_range: float
    pending_leave_hours_in_range: float


class ScheduleDayOut(ToolOutput):
    weekday: str
    start_time: str
    end_time: str
    break_minutes: int


class ScheduleOut(ToolOutput):
    employee_code: str
    timezone: str
    has_schedule: bool
    weekly_schedule: list[ScheduleDayOut]
    start_date: date
    end_date: date
    holidays_in_range: list[date]
    scheduled_hours_in_range: float
    holiday_hours_in_range: float


class AssignmentOut(ToolOutput):
    task_code: str
    task_title: str
    status: str
    planned_start: datetime | None
    planned_end: datetime | None
    allocated_hours: float | None
    remaining_estimated_hours: float | None
    active_assignees: int
    logged_hours: float
    task_status: str | None = None
    task_priority: str | None = None
    progress_percent: int | None = None
    deadline: datetime | None = None
    is_blocked: bool = False
    is_stale: bool = False
    is_at_risk: bool = False


class AssignmentsOut(ToolOutput):
    employee_code: str
    window_start: datetime
    window_end: datetime
    assignments: list[AssignmentOut]


class FreeBlockOut(ToolOutput):
    start: datetime
    end: datetime
    local_date: date
    net_hours: float


class ActiveTaskToolOut(ToolOutput):
    task_code: str
    title: str
    task_status: str
    assignment_status: str
    priority: str
    progress_percent: int
    progress_source: str
    allocated_hours: float | None = None
    logged_hours: float = 0.0
    remaining_hours: float | None = None
    deadline: datetime | None = None
    is_blocked: bool = False
    is_stale: bool = False
    is_at_risk: bool = False


class EmployeeActiveTasksOut(ToolOutput):
    employee_code: str
    name: str
    team: str | None = None
    window_start: datetime
    window_end: datetime
    active_wip_count: int
    free_slot_hours: float
    active_tasks: list[ActiveTaskToolOut]
    completed_tasks_in_window: list[ActiveTaskToolOut] = Field(default_factory=list)
    free_blocks: list[FreeBlockOut] = Field(default_factory=list)


class TeamMemberTaskOut(ToolOutput):
    task_code: str
    title: str
    priority: str
    progress_percent: int
    remaining_hours: float | None = None
    is_blocked: bool = False
    is_stale: bool = False
    is_at_risk: bool = False


class TeamMemberLoadOut(ToolOutput):
    employee_code: str
    name: str
    availability_status: str
    available_capacity_hours: float
    committed_hours: float
    active_wip_count: int
    active_tasks: list[TeamMemberTaskOut] = Field(default_factory=list)


class TeamWorkloadItemOut(ToolOutput):
    team_id: str | None = None
    team_name: str
    department_name: str | None = None
    member_count: int
    available_count: int
    partially_available_count: int
    busy_count: int
    unavailable_count: int
    utilization: float | None = None
    is_saturated: bool
    free_capacity_hours: float
    earliest_free_slot_start: datetime | None = None
    active_tasks_count: int
    members: list[TeamMemberLoadOut] = Field(default_factory=list)


class TeamWorkloadOut(ToolOutput):
    window_start: datetime
    window_end: datetime
    total_teams: int
    teams: list[TeamWorkloadItemOut]


class TaskProgressHistoryItemOut(ToolOutput):
    recorded_at: datetime
    recorded_by: str
    previous_status: str | None = None
    new_status: str
    previous_progress_percent: int | None = None
    new_progress_percent: int
    remaining_estimated_hours: float | None = None
    logged_hours_delta: float = 0.0
    is_blocked: bool = False
    note: str | None = None


class TaskProgressHistoryOut(ToolOutput):
    task_code: str
    title: str
    status: str
    progress_percent: int
    is_blocked: bool
    blocker_reason: str | None = None
    last_progress_at: datetime | None = None
    history: list[TaskProgressHistoryItemOut]


class WorkloadItemOut(ToolOutput):
    task_code: str
    remaining_hours: float | None
    basis: str
    committed_hours_in_window: float
    certainty: str
    notes: list[str]


class WorkloadOut(ToolOutput):
    employee_code: str
    window_start: datetime
    window_end: datetime
    committed_work_hours: float
    other_commitment_hours: float
    workload_certainty: str
    items: list[WorkloadItemOut]
    unknown_remaining_effort_tasks: list[str]
    note: str = "Logged timesheet hours are never subtracted from capacity (no double counting)."


class CapacityOut(ToolOutput):
    employee_code: str
    window_start: datetime
    window_end: datetime
    scheduled_hours: float
    holiday_hours: float
    leave_hours: float
    available_working_hours: float
    committed_work_hours: float
    other_commitment_hours: float
    available_capacity_hours: float
    overcommitted_hours: float
    utilization: float | None
    formula: str = (
        "available_working_hours = scheduled - holiday - approved leave; "
        "available_capacity = max(0, available_working_hours - committed work - other commitments)"
    )


class EmployeeAvailabilityOut(ToolOutput):
    employee_code: str
    availability: ToolAvailabilityOut


# tasks
class RequiredSkillOut(ToolOutput):
    skill: str
    minimum_level: int
    mandatory: bool
    weight: float
    requires_verification: bool
    source: str


class DependencyOut(ToolOutput):
    task_code: str
    title: str
    status: str
    dependency_type: str


class SprintOut(ToolOutput):
    name: str
    start_date: date
    end_date: date
    status: str


class TaskDetailsOut(ToolOutput):
    task_code: str | None
    title: str
    status: str | None
    project: str | None
    sprint: SprintOut | None
    priority: str | None
    complexity: str | None
    task_category: str | None
    estimated_hours: float | None
    remaining_estimated_hours: float | None
    planned_start: datetime | None
    deadline: datetime | None
    required_skills: list[RequiredSkillOut]
    required_certifications: list[str]
    dependencies: list[DependencyOut]
    description_excerpt: str | None


class TaskSkillsOut(ToolOutput):
    task_code: str | None
    mandatory: list[RequiredSkillOut]
    optional: list[RequiredSkillOut]
    required_certifications: list[str]


class SimilarTaskOut(ToolOutput):
    task_code: str
    title: str = ""
    task_category: str | None
    complexity: str | None
    skills: list[str] = Field(default_factory=list)
    similarity: float
    completed_by: list[str]
    average_quality: float | None


class SimilarTasksOut(ToolOutput):
    criteria: dict[str, Any]
    results: list[SimilarTaskOut]


# recommendation
class ExclusionOut(ToolOutput):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class EligibilityOut(ToolOutput):
    employee_code: str
    task_code: str | None
    eligible: bool
    exclusion_reasons: list[ExclusionOut]
    warnings: list[str]


class CriterionOut(ToolOutput):
    criterion: str
    applicable: bool
    has_evidence: bool
    raw_score: float | None
    score_used: float
    weight: float
    weighted_score: float
    evidence: list[str]


class CandidateScoreOut(ToolOutput):
    employee_code: str
    task_code: str | None
    eligible: bool
    suitability_score: float | None
    data_coverage: float
    confidence: float
    confidence_level: str
    criteria: list[CriterionOut]
    exclusion_reasons: list[ExclusionOut]
    algorithm_version: str
    note: str = "Suitability score (0-100) of the deterministic engine; it is not a probability of success."


class RankedCandidateOut(ToolOutput):
    rank: int
    employee_code: str
    name: str
    suitability_score: float
    data_coverage: float
    confidence_level: str
    availability_status: str


class RankingOut(ToolOutput):
    task_code: str | None
    status: str
    algorithm_version: str
    ranked: list[RankedCandidateOut]
    eligible_count: int
    excluded_count: int
    exclusion_summary: dict[str, int]
    warnings: list[str]


class RecommendationEvidenceOut(ToolOutput):
    recommendation_id: str
    employee_code: str
    found: bool
    status: str | None = None
    rank: int | None = None
    eligible: bool | None = None
    suitability_score: float | None = None
    score_components: list[dict[str, Any]] = Field(default_factory=list)
    exclusion_reasons: list[dict[str, Any]] = Field(default_factory=list)


class ExclusionExplanationOut(ToolOutput):
    employee_code: str
    task_code: str | None
    eligible: bool
    reasons: list[ExclusionOut]
    summary: str


# database inspection
class TableFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1, max_length=128, description="Exact non-sensitive column name")
    op: Literal["eq", "contains"] = Field(
        default="eq",
        description="Filter operator: 'eq' (exact match) or 'contains' (case-insensitive substring)",
    )
    value: str | int | float | bool = Field(description="Scalar filter value")


class MappedConceptSchemaOut(ToolOutput):
    concept: str
    table: str
    confidence: float
    columns: dict[str, str] = Field(default_factory=dict)
    notes: str = ""


class UnmappedTableSchemaOut(ToolOutput):
    table: str
    columns: list[str] = Field(default_factory=list)
    foreign_keys: list[str] = Field(default_factory=list)


class DatabaseSchemaOut(ToolOutput):
    adapter_kind: str
    dialect: str
    read_only: bool
    schemas_scanned: list[str] = Field(default_factory=list)
    mapped_concepts: list[MappedConceptSchemaOut] = Field(default_factory=list)
    missing_concepts: list[str] = Field(default_factory=list)
    fallback_notes: list[str] = Field(default_factory=list)
    total_tables: int = 0
    unmapped_tables_count: int = 0
    unmapped_tables: list[UnmappedTableSchemaOut] = Field(default_factory=list)


class TableRecordsOut(ToolOutput):
    table: str
    columns: list[str] = Field(default_factory=list)
    redacted_columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    returned: int = 0
    limit: int = 10
    truncated: bool = False
    tenant_scoped: bool = False


# git delivery intelligence
class GitDeliveryItemToolOut(ToolOutput):
    task_code: str | None = None
    title: str = ""
    provider: str = ""
    repo_name: str = ""
    branch: str | None = None
    pr_number: int | None = None
    issue_number: int | None = None
    delivery_state: str = "NOT_SUBMITTED"
    assignee_name: str | None = None
    merged_by_name: str | None = None
    comments_count: int = 0
    latest_action_summary: str | None = None
    updated_at: str | None = None


class GitDeliveryOverviewOut(ToolOutput):
    connected_repos: int = 0
    providers: list[str] = Field(default_factory=list)
    total_tracked: int = 0
    merged_count: int = 0
    submitted_count: int = 0
    in_progress_count: int = 0
    not_submitted_count: int = 0
    overdue_count: int = 0
    completion_rate_percent: float = 0.0
    items: list[GitDeliveryItemToolOut] = Field(default_factory=list)


class EmployeeGitActivityOut(ToolOutput):
    employee_id: str
    employee_name: str
    git_handle: str | None = None
    assigned_count: int = 0
    submitted_count: int = 0
    merged_count: int = 0
    not_submitted_count: int = 0
    overdue_count: int = 0
    comments_count: int = 0
    reviews_count: int = 0
    commits_count: int = 0
    delivery_score: float = 0.0
    last_active_at: str | None = None
    latest_action_summary: str | None = None
    recent_items: list[GitDeliveryItemToolOut] = Field(default_factory=list)
