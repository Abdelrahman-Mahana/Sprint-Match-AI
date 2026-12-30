"""Deterministic workforce intelligence, eligibility/scoring/explanation engine, application services, DI container, and RecommendationPipeline."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import Field

from app.analyzer import (
    ANALYZER_VERSION,
    TaskAnalyzer,
    explanation_messages,
    hinted_skill_names,
    normalize,
    task_text_similarity,
    text_mentions,
)
from app.core import InputValidationError, NotFoundError, Settings
from app.discovery import SchemaMapping
from app.domain import (
    ActiveTaskSummary,
    Assignment,
    AssignmentStatus,
    AttendanceRecord,
    AttendanceStatus,
    AvailabilityPolicy,
    AvailabilityResult,
    AvailabilityStatus,
    CandidateEvaluation,
    Company,
    CompletedTaskRecord,
    ConfidenceLevel,
    Criterion,
    CriterionScore,
    DataQuality,
    DeferralSuggestion,
    DomainModel,
    EligibilityPolicy,
    EligibilityResult,
    Employee,
    Employee360,
    EmployeePerformance,
    EmployeeProfile,
    EmployeeSkill,
    EmployeeWorkforceData,
    EmployeeWorkloadSnapshot,
    EmploymentStatus,
    EngineResult,
    ExclusionDetail,
    ExclusionReason,
    ExecutionWindow,
    LeaveStatus,
    MatchedPastTask,
    NewTask,
    Page,
    PerformancePolicy,
    PerformanceSummary,
    PresenceStatus,
    ProposedSchedule,
    ProposedSlot,
    RecommendationStatus,
    RemainingEffortBasis,
    RequiredSkill,
    RequirementSource,
    Role,
    ScheduleDay,
    ScoringConfig,
    SkillAssessment,
    SkillPolicy,
    SkillRequirementInput,
    SkillVerificationStatus,
    Sprint,
    TaskAnalysis,
    TaskComplexity,
    TaskInput,
    TaskOutcomeRecord,
    TaskPriority,
    TaskRecord,
    TaskRequirements,
    TaskStatus,
    TeamLoadSummary,
    TimeSlot,
    UnitOfWork,
    UnitOfWorkFactory,
    WindowPreset,
    WorkloadCertainty,
    WorkloadItem,
    WorkloadPolicy,
)
from app.llm import LLMError, LLMProvider
from app.schemas import ExecutionWindowRequest

# ===========================================================================
# Skill Proficiency & Decay Assessment
# ===========================================================================

def _months_between(earlier: datetime, later: datetime) -> int:
    months = (later.year - earlier.year) * 12 + (later.month - earlier.month)
    if later.day < earlier.day:
        months -= 1
    return max(months, 0)


def assess_skill(skill: EmployeeSkill, as_of: datetime, policy: SkillPolicy) -> SkillAssessment:
    verification_factor = policy.verification_factors.get(skill.verification_status, 0.0)
    assessed = skill.last_assessed_at or skill.verified_at
    months = _months_between(assessed, as_of) if assessed else None
    recency_factor = 1.0
    if months is not None:
        for min_months, factor in sorted(policy.staleness_steps, key=lambda s: -s[0]):
            if months >= min_months:
                recency_factor = factor
                break
    effective = round(skill.proficiency_level * verification_factor * recency_factor, 2)
    return SkillAssessment(
        skill_id=skill.skill_id,
        skill_name=skill.skill_name,
        proficiency_level=skill.proficiency_level,
        verification_status=skill.verification_status,
        verification_factor=verification_factor,
        recency_factor=recency_factor,
        effective_level=effective,
        months_since_assessment=months,
        stale=recency_factor < 1.0,
    )

# ===========================================================================
# Performance Metrics & Bayesian Shrinkage
# ===========================================================================

def match_past_task(
    past_task: CompletedTaskRecord | TaskOutcomeRecord,
    requirements: TaskRequirements,
) -> MatchedPastTask:
    """Multi-signal relatedness between a candidate's past task and a new task's requirements.

    Combines explicit & text-inferred skill overlap, category match, and bilingual title/description
    semantic topic overlap while staying strictly backward-compatible with legacy structural scores
    whenever ``base_structural == 1.0`` or ``past_task.title == ""``.
    """
    past_skill_ids = set(past_task.required_skill_ids)
    raw_names = (
        past_task.required_skills
        if isinstance(past_task, CompletedTaskRecord)
        else past_task.required_skill_names
    )
    past_skill_names_norm = {normalize(n) for n in raw_names if n}
    past_title = past_task.title or ""
    past_desc = past_task.description
    past_corpus = "\n".join(p for p in (past_title, past_desc or "") if p)
    hinted_in_past = {normalize(n) for n in hinted_skill_names(past_corpus)} if past_corpus else set()

    all_reqs = list(requirements.required_skills)
    id_reqs = [s for s in all_reqs if s.skill_id is not None]
    category_match = (
        1.0
        if past_task.task_category is not None
        and past_task.task_category == requirements.task_category
        else 0.0
    )

    if not id_reqs:
        explicit_skill_overlap = 0.0
        base_structural = category_match
    else:
        id_total = sum(s.weight for s in id_reqs)
        id_shared = sum(s.weight for s in id_reqs if s.skill_id in past_skill_ids)
        explicit_skill_overlap = (id_shared / id_total) if id_total > 0 else 0.0
        base_structural = round(0.8 * explicit_skill_overlap + 0.2 * category_match, 4)

    matched_skills: list[str] = []
    seen_skills: set[str] = set()
    effective_weighted = 0.0
    total_weight = sum(s.weight for s in all_reqs)

    for req_s in all_reqs:
        req_norm = normalize(req_s.skill_name)
        exact_hit = (req_s.skill_id is not None and req_s.skill_id in past_skill_ids) or (
            bool(req_norm) and req_norm in past_skill_names_norm
        )
        if exact_hit:
            effective_weighted += req_s.weight
            if req_s.skill_name not in seen_skills:
                matched_skills.append(req_s.skill_name)
                seen_skills.add(req_s.skill_name)
            continue
        if past_corpus and (req_norm in hinted_in_past or text_mentions(req_s.skill_name, past_corpus)):
            effective_weighted += 0.85 * req_s.weight
            if req_s.skill_name not in seen_skills:
                matched_skills.append(req_s.skill_name)
                seen_skills.add(req_s.skill_name)

    effective_skill_overlap = (effective_weighted / total_weight) if total_weight > 0 else 0.0

    has_past_text = bool(past_title.strip() or (past_desc or "").strip())
    if has_past_text:
        text_sim, shared_kw = task_text_similarity(
            requirements.title,
            requirements.description,
            past_title,
            past_desc,
        )
        if all_reqs:
            semantic_blend = (
                0.50 * effective_skill_overlap + 0.15 * category_match + 0.35 * text_sim
            )
        else:
            semantic_blend = 0.35 * category_match + 0.65 * text_sim
        similarity = min(
            1.0,
            round(
                max(base_structural, semantic_blend) + 0.15 * text_sim * (1.0 - base_structural),
                4,
            ),
        )
    else:
        text_sim, shared_kw = 0.0, ()
        similarity = round(base_structural, 4)

    reasons: list[str] = []
    if matched_skills or explicit_skill_overlap > 0:
        reasons.append("skills")
    if category_match > 0:
        reasons.append("category")
    if text_sim > 0 and shared_kw:
        reasons.append("title_semantics")

    completed_at = (
        past_task.completed_at
        if past_task.completed_at is not None
        else (past_task.reviewed_at if isinstance(past_task, TaskOutcomeRecord) else None)
    )
    return MatchedPastTask(
        task_id=past_task.task_id,
        task_code=past_task.task_code,
        title=past_title or past_task.task_code,
        project_name=past_task.project_name,
        task_category=past_task.task_category,
        complexity=past_task.complexity,
        similarity_score=similarity,
        matched_skills=tuple(matched_skills),
        shared_keywords=shared_kw,
        match_reasons=tuple(reasons),
        quality_score=past_task.quality_score,
        on_time=past_task.on_time,
        completed_at=completed_at,
    )


def merge_past_tasks(
    outcomes: Sequence[TaskOutcomeRecord],
    completed_tasks: Sequence[CompletedTaskRecord] = (),
) -> list[CompletedTaskRecord]:
    """Combine ``outcomes`` and ``profile.completed_tasks``, deduplicating profile-only records by ``task_id``."""
    out: list[CompletedTaskRecord] = []
    profile_by_id = {ct.task_id: ct for ct in completed_tasks}
    outcome_task_ids: set[UUID] = set()

    for o in outcomes:
        outcome_task_ids.add(o.task_id)
        prof_ct = profile_by_id.get(o.task_id)
        out.append(
            CompletedTaskRecord(
                task_id=o.task_id,
                task_code=o.task_code,
                title=(prof_ct.title if prof_ct and prof_ct.title else o.title),
                description=(prof_ct.description if prof_ct and prof_ct.description else o.description),
                project_id=o.project_id or (prof_ct.project_id if prof_ct else None),
                project_name=o.project_name or (prof_ct.project_name if prof_ct else None),
                task_category=o.task_category or (prof_ct.task_category if prof_ct else None),
                complexity=o.complexity or (prof_ct.complexity if prof_ct else None),
                estimated_hours=prof_ct.estimated_hours if prof_ct else None,
                required_skill_ids=o.required_skill_ids or (prof_ct.required_skill_ids if prof_ct else ()),
                required_skills=o.required_skill_names or (prof_ct.required_skills if prof_ct else ()),
                completed_at=(
                    (prof_ct.completed_at if prof_ct else None) or o.completed_at or o.reviewed_at
                ),
                quality_score=o.quality_score
                if o.quality_score is not None
                else (prof_ct.quality_score if prof_ct else None),
                accepted=o.accepted if o.accepted is not None else (prof_ct.accepted if prof_ct else True),
                rework_count=o.rework_count
                if o.rework_count
                else (prof_ct.rework_count if prof_ct else 0),
                on_time=o.on_time if o.on_time is not None else (prof_ct.on_time if prof_ct else None),
            )
        )

    for ct in completed_tasks:
        if ct.task_id not in outcome_task_ids:
            out.append(ct)
    return out


def rank_similar_past_tasks(
    requirements: TaskRequirements,
    outcomes: Sequence[TaskOutcomeRecord],
    completed_tasks: Sequence[CompletedTaskRecord] = (),
    *,
    threshold: float = 0.5,
) -> list[MatchedPastTask]:
    """Match and sort all related past tasks at or above ``threshold``."""
    merged = merge_past_tasks(outcomes, completed_tasks)
    matches = [match_past_task(item, requirements) for item in merged]
    qualified = [m for m in matches if m.similarity_score >= threshold]
    qualified.sort(
        key=lambda m: (
            -m.similarity_score,
            -(m.quality_score if m.quality_score is not None else -1.0),
            m.task_code,
        )
    )
    return qualified


def task_similarity(
    outcome: TaskOutcomeRecord | CompletedTaskRecord, requirements: TaskRequirements
) -> float:
    """0..1 multi-signal relatedness score between a past task and ``requirements``."""
    return match_past_task(outcome, requirements).similarity_score


def outcome_quality(outcome: TaskOutcomeRecord, policy: PerformancePolicy) -> float | None:
    if outcome.quality_score is None:
        return None
    q = outcome.quality_score - policy.rework_penalty * outcome.rework_count
    if outcome.accepted is False:
        q = min(q, policy.rejected_quality_cap)
    return max(min(q, 100.0), 0.0)


def summarize_performance(
    employee_id: UUID,
    outcomes: Sequence[TaskOutcomeRecord],
    policy: PerformancePolicy,
    requirements: TaskRequirements | None = None,
) -> PerformanceSummary:
    weighted_sum = 0.0
    weight_total = 0.0
    quality_samples = 0
    similar = 0
    for o in outcomes:
        is_similar = (
            requirements is not None and task_similarity(o, requirements) >= policy.similarity_threshold
        )
        similar += int(is_similar)
        q = outcome_quality(o, policy)
        if q is None:
            continue
        w = policy.similar_task_weight if is_similar else 1.0
        weighted_sum += w * q
        weight_total += w
        quality_samples += 1

    accepted_known = [o.accepted for o in outcomes if o.accepted is not None]
    on_time = 0
    attributable = 0
    excused = 0
    for o in outcomes:
        if o.on_time is None:
            continue
        if o.on_time:
            on_time += 1
        elif o.delay_reason is None or o.delay_reason.attributable_to_employee:
            attributable += 1
        else:
            excused += 1
    reliability_samples = on_time + attributable

    return PerformanceSummary(
        employee_id=employee_id,
        outcome_count=len(outcomes),
        quality_sample_count=quality_samples,
        raw_quality_mean=round(weighted_sum / weight_total, 2) if weight_total else None,
        acceptance_rate=round(sum(accepted_known) / len(accepted_known), 4) if accepted_known else None,
        average_rework=round(sum(o.rework_count for o in outcomes) / len(outcomes), 2) if outcomes else None,
        reliability_sample_count=reliability_samples,
        on_time_rate=round(on_time / reliability_samples, 4) if reliability_samples else None,
        excused_delays=excused,
        attributable_delays=attributable,
        similar_task_count=similar,
    )


def shrink(value: float, samples: int, prior: float, pseudo_count: int) -> float:
    """Bayesian shrinkage toward the prior: small samples cannot produce extreme scores."""
    return (samples * value + pseudo_count * prior) / (samples + pseudo_count)

# ===========================================================================
# Working-Time Calendar Algebra
# ===========================================================================

Interval = tuple[datetime, datetime]


def hours_between(start: datetime, end: datetime) -> float:
    return max((end - start).total_seconds(), 0.0) / 3600.0


@dataclass(frozen=True, slots=True)
class WorkBlock:
    start: datetime  # UTC
    end: datetime  # UTC
    net_factor: float
    local_date: date
    holiday: bool

    @property
    def net_hours(self) -> float:
        return hours_between(self.start, self.end) * self.net_factor

    def net_hours_within(self, start: datetime, end: datetime) -> float:
        s, e = max(self.start, start), min(self.end, end)
        return hours_between(s, e) * self.net_factor if e > s else 0.0

    def net_hours_covered_by(self, intervals: Sequence[Interval]) -> float:
        return sum(self.net_hours_within(s, e) for s, e in intervals)


def build_work_blocks(
    schedule: Sequence[ScheduleDay],
    timezone: str,
    start: datetime,
    end: datetime,
    holidays: set[date] | frozenset[date] = frozenset(),
) -> list[WorkBlock]:
    """Expand a weekly schedule into concrete working blocks clipped to [start, end)."""
    if end <= start or not schedule:
        return []
    tz = ZoneInfo(timezone)
    start_utc, end_utc = start.astimezone(UTC), end.astimezone(UTC)
    by_weekday = {d.weekday: d for d in schedule}
    day = start.astimezone(tz).date() - timedelta(days=1)  # shifts may cross midnight
    last_day = end.astimezone(tz).date()
    blocks: list[WorkBlock] = []
    while day <= last_day:
        shift = by_weekday.get(day.weekday())
        if shift is not None:
            s = datetime.combine(day, shift.start_time, tzinfo=tz).astimezone(UTC)
            e_day = day if shift.end_time > shift.start_time else day + timedelta(days=1)
            e = datetime.combine(e_day, shift.end_time, tzinfo=tz).astimezone(UTC)
            gross = hours_between(s, e)
            if gross > 0:
                factor = max(gross - shift.break_minutes / 60.0, 0.0) / gross
                cs, ce = max(s, start_utc), min(e, end_utc)
                if ce > cs:
                    blocks.append(WorkBlock(cs, ce, factor, day, day in holidays))
        day += timedelta(days=1)
    return blocks


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    ordered = sorted((s.astimezone(UTC), e.astimezone(UTC)) for s, e in intervals if e > s)
    merged: list[Interval] = []
    for s, e in ordered:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def subtract_intervals(blocks: Sequence[WorkBlock], busy: Iterable[Interval]) -> list[WorkBlock]:
    """Subtract UTC intervals (approved leaves, occupied slots) from concrete WorkBlocks."""
    if not blocks:
        return []
    merged = merge_intervals(busy)
    if not merged:
        return list(blocks)
    out: list[WorkBlock] = []
    for block in blocks:
        segments: list[Interval] = [(block.start, block.end)]
        for bs, be in merged:
            if be <= block.start or bs >= block.end:
                continue
            next_segments: list[Interval] = []
            for s, e in segments:
                if be <= s or bs >= e:
                    next_segments.append((s, e))
                else:
                    if bs > s:
                        next_segments.append((s, bs))
                    if be < e:
                        next_segments.append((be, e))
            segments = next_segments
            if not segments:
                break
        for s, e in segments:
            if hours_between(s, e) * block.net_factor > 1e-6:
                out.append(WorkBlock(s, e, block.net_factor, block.local_date, block.holiday))
    return out


def working_days_between(
    earlier: datetime,
    later: datetime,
    working_weekdays: Iterable[int],
    holidays: set[date] | frozenset[date] = frozenset(),
    timezone: str = "UTC",
) -> int:
    """Count scheduled working days strictly after ``earlier``'s local date up to ``later``'s local date."""
    tz = ZoneInfo(timezone)
    d_start = earlier.astimezone(tz).date()
    d_end = later.astimezone(tz).date()
    if d_end <= d_start:
        return 0
    weekdays = set(working_weekdays)
    if not weekdays:
        return 0
    count = 0
    day = d_start + timedelta(days=1)
    while day <= d_end:
        if is_working_day(day, weekdays, holidays):
            count += 1
        day += timedelta(days=1)
    return count


def overlap_fraction(start: datetime, end: datetime, window_start: datetime, window_end: datetime) -> float:
    total = hours_between(start, end)
    if total <= 0:
        return 0.0
    return hours_between(max(start, window_start), min(end, window_end)) / total


def is_working_day(day: date, working_weekdays: Iterable[int], holidays: set[date] | frozenset[date]) -> bool:
    return day.weekday() in set(working_weekdays) and day not in holidays


def next_working_days(
    after: date, count: int, working_weekdays: Iterable[int], holidays: set[date] | frozenset[date]
) -> list[date]:
    """The next ``count`` working days strictly after ``after``."""
    weekdays = set(working_weekdays)
    if not weekdays:
        raise ValueError("working_weekdays must not be empty")
    days: list[date] = []
    day = after
    while len(days) < count:
        day += timedelta(days=1)
        if is_working_day(day, weekdays, holidays):
            days.append(day)
    return days

# ===========================================================================
# Execution Window Resolver
# ===========================================================================

def _day_start(day: date, tz: ZoneInfo) -> datetime:
    return datetime.combine(day, time.min, tzinfo=tz)


def resolve_window(
    preset: WindowPreset,
    *,
    as_of: datetime,
    company: Company,
    holidays: set[date] | frozenset[date] = frozenset(),
    working_days: int | None = None,
    sprint: Sprint | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> tuple[ExecutionWindow, list[str]]:
    if as_of.tzinfo is None:
        raise InputValidationError("as_of must be timezone-aware")
    tz = ZoneInfo(company.timezone)
    today = as_of.astimezone(tz).date()
    warnings: list[str] = []

    if preset == WindowPreset.TODAY:
        w_start, w_end = _day_start(today, tz), _day_start(today + timedelta(days=1), tz)
    elif preset == WindowPreset.REMAINING_DAY:
        w_start, w_end = as_of, _day_start(today + timedelta(days=1), tz)
    elif preset in (WindowPreset.NEXT_WORKING_DAY, WindowPreset.NEXT_WORKING_DAYS):
        count = 1 if preset == WindowPreset.NEXT_WORKING_DAY else (working_days or 0)
        if count < 1:
            raise InputValidationError("working_days must be >= 1 for NEXT_WORKING_DAYS")
        days = next_working_days(today, count, company.working_weekdays, holidays)
        w_start, w_end = _day_start(days[0], tz), _day_start(days[-1] + timedelta(days=1), tz)
    elif preset == WindowPreset.CURRENT_SPRINT:
        if sprint is None:
            raise InputValidationError("CURRENT_SPRINT requires a task that belongs to a sprint")
        w_start = _day_start(sprint.start_date, tz)
        w_end = _day_start(sprint.end_date + timedelta(days=1), tz)
    elif preset in (WindowPreset.EXPLICIT, WindowPreset.TASK_PLANNED):
        if end is None:
            raise InputValidationError("an explicit window requires a deadline/end")
        if end.tzinfo is None or (start is not None and start.tzinfo is None):
            raise InputValidationError("window datetimes must include a timezone offset")
        w_start, w_end = (start or as_of), end
    else:  # pragma: no cover - exhaustive enum
        raise InputValidationError(f"unsupported window preset {preset}")

    if w_end <= as_of:
        raise InputValidationError(
            "execution window lies entirely in the past",
            details={"window_end": w_end.isoformat(), "as_of": as_of.isoformat()},
        )
    if w_start < as_of:
        if preset in (WindowPreset.EXPLICIT, WindowPreset.TASK_PLANNED):
            warnings.append("WINDOW_START_CLAMPED_TO_NOW")
        w_start = as_of
    if w_end <= w_start:
        raise InputValidationError("execution window end must be after its start")
    return ExecutionWindow(start=w_start, end=w_end, preset=preset), warnings

# ===========================================================================
# Workforce Availability & Capacity Calculator
# ===========================================================================

_EPS = 1e-6
HoursFn = Callable[[datetime, datetime], float]


def _r(value: float) -> float:
    return round(value + 0.0, 2)


def is_stale(
    a: Assignment,
    *,
    as_of: datetime,
    working_weekdays: Iterable[int] = (0, 1, 2, 3, 4),
    holidays: set[date] | frozenset[date] = frozenset(),
    stale_working_days: int = 3,
    timezone: str = "UTC",
) -> bool:
    """True when an active assignment has had no progress or timesheet activity for ``stale_working_days``."""
    if not a.assignment_status.consumes_capacity or a.task_status in (
        TaskStatus.DONE,
        TaskStatus.CANCELLED,
    ):
        return False
    if a.progress_percent == 100 or a.task_progress_percent == 100:
        return False
    if (
        a.planned_start is not None
        and a.planned_start > as_of
        and a.started_at is None
        and a.last_progress_at is None
        and a.logged_hours <= 0
    ):
        return False
    activity_points = [
        ts
        for ts in (a.last_progress_at, a.latest_timesheet_at, a.started_at, a.assigned_at)
        if ts is not None
    ]
    if not activity_points:
        return False
    last_activity = max(activity_points, key=lambda dt: dt.astimezone(UTC))
    return (
        working_days_between(last_activity, as_of, working_weekdays, holidays, timezone)
        >= stale_working_days
    )


def is_at_risk(
    a: Assignment,
    remaining_hours: float | None,
    *,
    as_of: datetime,
    effective_hours_fn: HoursFn | None = None,
) -> tuple[bool, float]:
    """Return ``(at_risk, risk_deficit_hours)`` for an active assignment relative to its due timestamp."""
    if not a.assignment_status.consumes_capacity or a.task_status in (
        TaskStatus.DONE,
        TaskStatus.CANCELLED,
    ):
        return False, 0.0
    rem = max(0.0, remaining_hours or 0.0)
    if rem <= _EPS and not a.is_blocked:
        return False, 0.0
    due_candidates = [dt for dt in (a.deadline, a.planned_end) if dt is not None]
    due_at = min(due_candidates, key=lambda dt: dt.astimezone(UTC)) if due_candidates else None
    deficit = 0.0
    overdue = False
    if due_at is not None:
        if due_at <= as_of:
            overdue = True
            deficit = _r(rem)
        elif effective_hours_fn is not None:
            avail_to_due = max(0.0, effective_hours_fn(as_of, due_at))
            deficit = _r(max(0.0, rem - avail_to_due))
    return bool(a.is_blocked or overdue or deficit > _EPS), deficit


@dataclass(frozen=True, slots=True)
class RemainingEffortResolution:
    remaining_hours: float | None
    basis: RemainingEffortBasis
    certainty: WorkloadCertainty
    progress_percent: int
    progress_source: Literal["EXPLICIT", "INFERRED"]
    warnings: tuple[str, ...] = ()


def resolve_remaining_effort_details(
    a: Assignment,
    *,
    as_of: datetime | None = None,
    working_weekdays: Iterable[int] = (0, 1, 2, 3, 4),
    holidays: set[date] | frozenset[date] = frozenset(),
    stale_working_days: int = 3,
    timezone: str = "UTC",
) -> RemainingEffortResolution:
    """Full remaining-effort & progress resolution with completion short-circuit and divergence checks."""
    if (
        a.task_status in (TaskStatus.DONE, TaskStatus.CANCELLED)
        or a.assignment_status in (AssignmentStatus.COMPLETED, AssignmentStatus.CANCELLED)
        or a.progress_percent == 100
        or a.task_progress_percent == 100
    ):
        return RemainingEffortResolution(
            0.0,
            RemainingEffortBasis.TASK_COMPLETED,
            WorkloadCertainty.CERTAIN,
            100,
            "EXPLICIT",
        )

    explicit_pct: int | None = None
    if a.progress_percent is not None:
        explicit_pct = a.progress_percent
    elif (
        a.active_assignee_count == 1
        and a.task_progress_percent is not None
        and (a.task_progress_percent > 0 or a.last_progress_at is not None)
    ):
        explicit_pct = a.task_progress_percent

    base_hours: float | None = None
    if a.allocated_hours is not None and a.allocated_hours > 0:
        base_hours = a.allocated_hours
    elif a.active_assignee_count == 1 and a.task_estimated_hours is not None and a.task_estimated_hours > 0:
        base_hours = a.task_estimated_hours

    if a.remaining_estimated_hours is not None:
        rem = a.remaining_estimated_hours
        warns: list[str] = []
        if explicit_pct is not None and base_hours is not None:
            e_pct = max(0.0, base_hours * (1.0 - explicit_pct / 100.0))
            if abs(rem - e_pct) > max(2.0, 0.25 * base_hours):
                warns.append(f"PROGRESS_ESTIMATE_DIVERGENCE:{a.task_code}")
                if a.last_progress_at is not None and (
                    a.assigned_at is None or a.last_progress_at > a.assigned_at
                ):
                    rem = e_pct
                else:
                    rem = max(rem, e_pct)
            pct_val = explicit_pct
            pct_src: Literal["EXPLICIT", "INFERRED"] = "EXPLICIT"
        elif explicit_pct is not None:
            pct_val = explicit_pct
            pct_src = "EXPLICIT"
        else:
            pct_val = (
                min(99, max(0, round((1.0 - min(rem / base_hours, 1.0)) * 100)))
                if base_hours is not None
                else 0
            )
            pct_src = "INFERRED"
        return RemainingEffortResolution(
            rem,
            RemainingEffortBasis.ASSIGNMENT_REMAINING_ESTIMATE,
            WorkloadCertainty.CERTAIN,
            pct_val,
            pct_src,
            tuple(warns),
        )

    if a.active_assignee_count == 1 and a.task_remaining_estimated_hours is not None:
        rem = a.task_remaining_estimated_hours
        warns = []
        if explicit_pct is not None and base_hours is not None:
            e_pct = max(0.0, base_hours * (1.0 - explicit_pct / 100.0))
            if abs(rem - e_pct) > max(2.0, 0.25 * base_hours):
                warns.append(f"PROGRESS_ESTIMATE_DIVERGENCE:{a.task_code}")
                if a.last_progress_at is not None and (
                    a.assigned_at is None or a.last_progress_at > a.assigned_at
                ):
                    rem = e_pct
                else:
                    rem = max(rem, e_pct)
        pct_val = (
            explicit_pct
            if explicit_pct is not None
            else (
                min(99, max(0, round((1.0 - min(rem / base_hours, 1.0)) * 100)))
                if base_hours is not None
                else 0
            )
        )
        pct_src = "EXPLICIT" if explicit_pct is not None else "INFERRED"
        return RemainingEffortResolution(
            rem,
            RemainingEffortBasis.TASK_REMAINING_SOLE_ASSIGNEE,
            WorkloadCertainty.CERTAIN,
            pct_val,
            pct_src,
            tuple(warns),
        )

    if explicit_pct is not None and base_hours is not None:
        rem = max(0.0, base_hours * (1.0 - explicit_pct / 100.0))
        stale_flag = (
            is_stale(
                a,
                as_of=as_of,
                working_weekdays=working_weekdays,
                holidays=holidays,
                stale_working_days=stale_working_days,
                timezone=timezone,
            )
            if as_of is not None
            else False
        )
        cert = WorkloadCertainty.ESTIMATED if stale_flag else WorkloadCertainty.CERTAIN
        return RemainingEffortResolution(
            rem,
            RemainingEffortBasis.PROGRESS_PERCENT,
            cert,
            explicit_pct,
            "EXPLICIT",
        )

    if a.allocated_hours is not None:
        rem = max(a.allocated_hours - a.logged_hours, 0.0)
        inferred_pct = (
            min(95, max(0, round((a.logged_hours / a.allocated_hours) * 100)))
            if a.allocated_hours > 0
            else 0
        )
        return RemainingEffortResolution(
            rem,
            RemainingEffortBasis.ALLOCATION_MINUS_LOGGED,
            WorkloadCertainty.ESTIMATED,
            inferred_pct,
            "INFERRED",
        )

    # Multi-assignee task without employee-level split, or no estimate at all: never guess.
    return RemainingEffortResolution(
        None,
        RemainingEffortBasis.UNKNOWN,
        WorkloadCertainty.UNCERTAIN,
        explicit_pct or 0,
        "EXPLICIT" if explicit_pct is not None else "INFERRED",
    )


def resolve_remaining_effort(
    a: Assignment,
    *,
    as_of: datetime | None = None,
    working_weekdays: Iterable[int] = (0, 1, 2, 3, 4),
    holidays: set[date] | frozenset[date] = frozenset(),
    stale_working_days: int = 3,
    timezone: str = "UTC",
) -> tuple[float | None, RemainingEffortBasis, WorkloadCertainty]:
    """Documented precedence for the remaining effort of one employee-level assignment."""
    res = resolve_remaining_effort_details(
        a,
        as_of=as_of,
        working_weekdays=working_weekdays,
        holidays=holidays,
        stale_working_days=stale_working_days,
        timezone=timezone,
    )
    return res.remaining_hours, res.basis, res.certainty


def _carve_hours_from_blocks(
    blocks: Sequence[WorkBlock],
    needed_hours: float,
    *,
    range_start: datetime | None = None,
    range_end: datetime | None = None,
) -> tuple[list[WorkBlock], list[WorkBlock], float]:
    """Carve up to ``needed_hours`` net hours from ``blocks`` inside ``[range_start, range_end)``.

    Returns ``(carved_blocks, remaining_blocks, unfulfilled_hours)`` with strictly disjoint UTC intervals.
    """
    if needed_hours <= _EPS or not blocks:
        return [], list(blocks), max(0.0, needed_hours)

    rs_utc = range_start.astimezone(UTC) if range_start is not None else None
    re_utc = range_end.astimezone(UTC) if range_end is not None else None
    remaining_need = needed_hours
    carved: list[WorkBlock] = []
    leftover: list[WorkBlock] = []

    for b in blocks:
        if remaining_need <= _EPS or b.net_factor <= 0:
            leftover.append(b)
            continue
        cs = max(b.start, rs_utc) if rs_utc is not None else b.start
        ce = min(b.end, re_utc) if re_utc is not None else b.end
        if ce <= cs:
            leftover.append(b)
            continue
        avail_net = hours_between(cs, ce) * b.net_factor
        if avail_net <= _EPS:
            leftover.append(b)
            continue
        if b.start < cs and hours_between(b.start, cs) * b.net_factor > _EPS:
            leftover.append(WorkBlock(b.start, cs, b.net_factor, b.local_date, b.holiday))
        if avail_net <= remaining_need + _EPS:
            carved.append(WorkBlock(cs, ce, b.net_factor, b.local_date, b.holiday))
            remaining_need = max(0.0, remaining_need - avail_net)
        else:
            gross_needed = remaining_need / b.net_factor
            split_dt = min(ce, cs + timedelta(seconds=max(1, round(gross_needed * 3600))))
            carved.append(WorkBlock(cs, split_dt, b.net_factor, b.local_date, b.holiday))
            if split_dt < ce and hours_between(split_dt, ce) * b.net_factor > _EPS:
                leftover.append(WorkBlock(split_dt, ce, b.net_factor, b.local_date, b.holiday))
            remaining_need = 0.0
        if ce < b.end and hours_between(ce, b.end) * b.net_factor > _EPS:
            leftover.append(WorkBlock(ce, b.end, b.net_factor, b.local_date, b.holiday))

    return carved, leftover, remaining_need


@dataclass(frozen=True, slots=True)
class _OccupiedSlice:
    assignment: Assignment
    item: WorkloadItem
    block: WorkBlock


def _layout_shift_timeline(
    data: EmployeeWorkforceData,
    window: ExecutionWindow,
    items: Sequence[WorkloadItem],
    approved_leaves: Sequence[Interval],
    holidays: set[date] | frozenset[date],
) -> tuple[list[WorkBlock], list[_OccupiedSlice]]:
    """Place leaves, non-task commitments, and active assignments onto concrete shift blocks."""
    raw_blocks = [
        b
        for b in build_work_blocks(data.schedule, data.timezone, window.start, window.end, holidays)
        if not b.holiday
    ]
    net_blocks = subtract_intervals(raw_blocks, approved_leaves)
    if not net_blocks:
        return [], []

    for c in sorted(data.commitments, key=lambda cm: (cm.start_at.astimezone(UTC), str(cm.id))):
        c_hours = c.hours * overlap_fraction(c.start_at, c.end_at, window.start, window.end)
        if c_hours <= _EPS:
            continue
        _, net_blocks, rem_c = _carve_hours_from_blocks(
            net_blocks,
            c_hours,
            range_start=max(window.start, c.start_at),
            range_end=min(window.end, c.end_at),
        )
        if rem_c > _EPS:
            _, net_blocks, _ = _carve_hours_from_blocks(net_blocks, rem_c)

    item_by_id = {i.assignment_id: i for i in items}
    active_pairs = [
        (a, item_by_id[a.id])
        for a in data.assignments
        if a.id in item_by_id and item_by_id[a.id].committed_hours_in_window > _EPS
    ]

    def _sort_key(pair: tuple[Assignment, WorkloadItem]) -> tuple[int, datetime, str]:
        a, _ = pair
        prio = (a.task_priority or TaskPriority.MEDIUM).rank
        due_candidates = [dt for dt in (a.deadline, a.planned_end) if dt is not None]
        due = min(due_candidates, key=lambda d: d.astimezone(UTC)) if due_candidates else window.end
        return (-prio, due.astimezone(UTC), a.task_code)

    active_pairs.sort(key=_sort_key)
    occupied: list[_OccupiedSlice] = []

    for a, item in active_pairs:
        if not net_blocks:
            break
        explicit_slots = [
            sl
            for sl in a.scheduled_slots
            if sl.slot_status != "DEFERRED" and sl.slot_end > window.start and sl.slot_start < window.end
        ]
        if explicit_slots:
            for sl in sorted(explicit_slots, key=lambda s: (s.slot_start.astimezone(UTC), s.slot_index)):
                carved, net_blocks, _ = _carve_hours_from_blocks(
                    net_blocks,
                    sl.net_hours,
                    range_start=max(window.start, sl.slot_start),
                    range_end=min(window.end, sl.slot_end),
                )
                for cb in carved:
                    occupied.append(_OccupiedSlice(assignment=a, item=item, block=cb))
            continue

        needed = item.committed_hours_in_window
        p_start = (
            max(window.start, a.planned_start)
            if a.planned_start is not None and a.planned_start < window.end
            else window.start
        )
        p_end = (
            min(window.end, a.planned_end)
            if a.planned_end is not None and a.planned_end > p_start
            else window.end
        )
        carved, net_blocks, rem = _carve_hours_from_blocks(
            net_blocks, needed, range_start=p_start, range_end=p_end
        )
        if rem > _EPS and net_blocks:
            extra_carved, net_blocks, _ = _carve_hours_from_blocks(net_blocks, rem)
            carved.extend(extra_carved)
        for cb in carved:
            occupied.append(_OccupiedSlice(assignment=a, item=item, block=cb))

    return net_blocks, occupied


class WorkforceCalculator:
    def __init__(self, policy: AvailabilityPolicy | None = None, stale_working_days: int = 3) -> None:
        self.policy = policy or AvailabilityPolicy()
        self.stale_working_days = stale_working_days

    def calculate(
        self,
        data: EmployeeWorkforceData,
        window: ExecutionWindow,
        *,
        as_of: datetime,
        holidays: set[date] | frozenset[date] = frozenset(),
    ) -> AvailabilityResult:
        warnings: list[str] = []
        has_schedule = bool(data.schedule)
        if not has_schedule:
            warnings.append("NO_WORK_SCHEDULE")

        approved = merge_intervals(
            (lv.start_at, lv.end_at) for lv in data.leaves if lv.status == LeaveStatus.APPROVED
        )
        pending = merge_intervals(
            (lv.start_at, lv.end_at) for lv in data.leaves if lv.status == LeaveStatus.REQUESTED
        )

        blocks = build_work_blocks(data.schedule, data.timezone, window.start, window.end, holidays)
        scheduled = sum(b.net_hours for b in blocks)
        holiday_hours = sum(b.net_hours for b in blocks if b.holiday)
        working_blocks = [b for b in blocks if not b.holiday]
        leave_hours = sum(b.net_hours_covered_by(approved) for b in working_blocks)
        pending_hours = sum(b.net_hours_covered_by(pending) for b in working_blocks)
        if pending_hours > _EPS:
            warnings.append("PENDING_LEAVE_IN_WINDOW")

        available_working = max(scheduled - holiday_hours - leave_hours, 0.0)
        non_holiday = scheduled - holiday_hours
        fully_on_leave = non_holiday > _EPS and leave_hours >= non_holiday - _EPS
        sched_weekdays = tuple({d.weekday for d in data.schedule}) or (0, 1, 2, 3, 4)

        def effective_hours(start: datetime, end: datetime) -> float:
            """Employee working time in [start, end) excluding holidays and approved leave."""
            if end <= start:
                return 0.0
            bs = build_work_blocks(data.schedule, data.timezone, start, end, holidays)
            return sum(b.net_hours - b.net_hours_covered_by(approved) for b in bs if not b.holiday)

        items: list[WorkloadItem] = []
        for assignment in data.assignments:
            if not assignment.assignment_status.consumes_capacity:
                continue
            item, item_warnings = self._workload_item(
                assignment,
                window,
                as_of,
                effective_hours,
                has_schedule,
                working_weekdays=sched_weekdays,
                holidays=holidays,
                timezone=data.timezone,
            )
            items.append(item)
            warnings.extend(item_warnings)
            if item.basis == RemainingEffortBasis.UNKNOWN:
                warnings.append(f"REMAINING_EFFORT_UNKNOWN:{assignment.task_code}")
            elif item.basis == RemainingEffortBasis.ALLOCATION_MINUS_LOGGED:
                warnings.append(f"REMAINING_EFFORT_ESTIMATED:{assignment.task_code}")
            for note in item.notes:
                if note == "OVERDUE_FULLY_ALLOCATED":
                    warnings.append(f"OVERDUE_ASSIGNMENT:{assignment.task_code}")

        committed = sum(i.committed_hours_in_window for i in items)
        other = sum(
            c.hours * overlap_fraction(c.start_at, c.end_at, window.start, window.end)
            for c in data.commitments
        )
        raw_capacity = available_working - committed - other
        capacity = max(raw_capacity, 0.0)
        overcommitted = max(-raw_capacity, 0.0)
        utilization = (committed + other) / available_working if available_working > _EPS else None

        certainties = {i.certainty for i in items}
        if WorkloadCertainty.UNCERTAIN in certainties:
            certainty = WorkloadCertainty.UNCERTAIN
        elif WorkloadCertainty.ESTIMATED in certainties:
            certainty = WorkloadCertainty.ESTIMATED
        else:
            certainty = WorkloadCertainty.CERTAIN

        presence = self.determine_presence(data, as_of, holidays, approved)
        tz = ZoneInfo(data.timezone)
        today_local = as_of.astimezone(tz).date()
        today_attendance = self._select_today_attendance(data.attendance, today_local)
        if window.start.astimezone(tz).date() == today_local and presence in (
            PresenceStatus.NO_RECORD,
            PresenceStatus.ABSENT,
        ):
            warnings.append("NOT_CHECKED_IN_TODAY")

        free_work_blocks, _ = (
            _layout_shift_timeline(data, window, items, approved, holidays) if has_schedule else ([], [])
        )
        free_slots = tuple(
            TimeSlot(
                start=fb.start.astimezone(tz),
                end=fb.end.astimezone(tz),
                local_date=fb.local_date,
                net_hours=_r(fb.net_hours),
            )
            for fb in free_work_blocks
            if _r(fb.net_hours) > 0
        )

        status = self.classify(
            employment_status=data.employment_status,
            has_schedule=has_schedule,
            available_working_hours=available_working,
            capacity=capacity,
            certainty=certainty,
        )
        return AvailabilityResult(
            employee_id=data.employee_id,
            window=window,
            presence=presence,
            scheduled_hours=_r(scheduled),
            holiday_hours=_r(holiday_hours),
            leave_hours=_r(leave_hours),
            pending_leave_hours=_r(pending_hours),
            available_working_hours=_r(available_working),
            committed_work_hours=_r(committed),
            other_commitment_hours=_r(other),
            available_capacity_hours=_r(capacity),
            overcommitted_hours=_r(overcommitted),
            utilization=round(utilization, 4) if utilization is not None else None,
            status=status,
            workload_certainty=certainty,
            fully_on_leave=fully_on_leave,
            has_schedule=has_schedule,
            items=tuple(items),
            warnings=tuple(dict.fromkeys(warnings)),
            free_blocks=free_slots,
            today_attendance=today_attendance,
        )

    def _workload_item(
        self,
        a: Assignment,
        window: ExecutionWindow,
        as_of: datetime,
        effective_hours: HoursFn,
        has_schedule: bool,
        *,
        working_weekdays: Iterable[int] = (0, 1, 2, 3, 4),
        holidays: set[date] | frozenset[date] = frozenset(),
        timezone: str = "UTC",
    ) -> tuple[WorkloadItem, tuple[str, ...]]:
        res = resolve_remaining_effort_details(
            a,
            as_of=as_of,
            working_weekdays=working_weekdays,
            holidays=holidays,
            stale_working_days=self.stale_working_days,
            timezone=timezone,
        )
        remaining, basis, certainty = res.remaining_hours, res.basis, res.certainty
        notes: list[str] = []
        committed = 0.0
        if remaining is not None and remaining > 0:
            committed, notes = self._prorate(remaining, a, window, as_of, effective_hours, has_schedule)
            if notes and certainty == WorkloadCertainty.CERTAIN and "NO_PLANNED_END_FULLY_ALLOCATED" in notes:
                certainty = WorkloadCertainty.ESTIMATED
        stale_flag = (
            is_stale(
                a,
                as_of=as_of,
                working_weekdays=working_weekdays,
                holidays=holidays,
                stale_working_days=self.stale_working_days,
                timezone=timezone,
            )
            if (remaining is None or remaining > _EPS)
            else False
        )
        at_risk_flag, deficit = is_at_risk(
            a,
            remaining,
            as_of=as_of,
            effective_hours_fn=effective_hours if has_schedule else None,
        )
        return (
            WorkloadItem(
                assignment_id=a.id,
                task_code=a.task_code,
                remaining_hours=_r(remaining) if remaining is not None else None,
                basis=basis,
                committed_hours_in_window=_r(committed),
                certainty=certainty,
                notes=tuple(notes),
                progress_percent=res.progress_percent,
                progress_source=res.progress_source,
                is_blocked=a.is_blocked,
                is_stale=stale_flag,
                is_at_risk=at_risk_flag,
                risk_deficit_hours=deficit,
            ),
            res.warnings,
        )

    @staticmethod
    def _prorate(
        remaining: float,
        a: Assignment,
        window: ExecutionWindow,
        as_of: datetime,
        effective_hours: HoursFn,
        has_schedule: bool,
    ) -> tuple[float, list[str]]:
        """Share of ``remaining`` that falls into the window, assuming even spread over the planned period."""
        if a.planned_end is None:
            return remaining, ["NO_PLANNED_END_FULLY_ALLOCATED"]
        if a.planned_end <= as_of:
            return remaining, ["OVERDUE_FULLY_ALLOCATED"]
        period_start = max(as_of, a.planned_start) if a.planned_start else as_of
        if a.planned_end <= window.start or period_start >= window.end:
            return 0.0, []
        if not has_schedule:
            return remaining * overlap_fraction(period_start, a.planned_end, window.start, window.end), [
                "PRORATED_BY_CALENDAR_TIME"
            ]
        total = effective_hours(period_start, a.planned_end)
        if total <= _EPS:
            return remaining, ["PLAN_PERIOD_WITHOUT_WORKING_TIME"]
        in_window = effective_hours(max(period_start, window.start), min(a.planned_end, window.end))
        return remaining * min(in_window / total, 1.0), []

    @staticmethod
    def _select_today_attendance(
        attendance: Sequence[AttendanceRecord], today: date
    ) -> AttendanceRecord | None:
        today_rows = [r for r in attendance if r.work_date == today]
        if not today_rows:
            return None
        epoch = datetime.min.replace(tzinfo=UTC)
        return max(
            today_rows,
            key=lambda r: (
                r.check_in is not None and r.check_out is None,
                r.check_in.astimezone(UTC) if r.check_in is not None else epoch,
                r.check_out.astimezone(UTC) if r.check_out is not None else epoch,
            ),
        )

    @staticmethod
    def determine_presence(
        data: EmployeeWorkforceData,
        as_of: datetime,
        holidays: set[date] | frozenset[date],
        approved_leaves: list[Interval] | None = None,
    ) -> PresenceStatus:
        """Current operational indicator only. Presence is never used as a proxy for future availability."""
        if approved_leaves is None:
            approved_leaves = merge_intervals(
                (lv.start_at, lv.end_at) for lv in data.leaves if lv.status == LeaveStatus.APPROVED
            )
        if any(s <= as_of < e for s, e in approved_leaves):
            return PresenceStatus.ON_LEAVE
        today = as_of.astimezone(ZoneInfo(data.timezone)).date()
        record = WorkforceCalculator._select_today_attendance(data.attendance, today)
        if record is not None:
            if record.status == AttendanceStatus.ON_LEAVE:
                return PresenceStatus.ON_LEAVE
            if record.status == AttendanceStatus.ABSENT:
                return PresenceStatus.ABSENT
            if record.check_in is not None and record.check_out is None:
                return PresenceStatus.PRESENT
            if record.check_out is not None:
                return PresenceStatus.CHECKED_OUT
        scheduled_today = any(d.weekday == today.weekday() for d in data.schedule)
        if not scheduled_today or today in holidays:
            return PresenceStatus.NOT_SCHEDULED
        return PresenceStatus.NO_RECORD

    def classify(
        self,
        *,
        employment_status: EmploymentStatus,
        has_schedule: bool,
        available_working_hours: float,
        capacity: float,
        certainty: WorkloadCertainty,
    ) -> AvailabilityStatus:
        """Rules are evaluated in order; see docs/SCORING.md for the table."""
        p = self.policy
        if employment_status != EmploymentStatus.ACTIVE:
            return AvailabilityStatus.UNAVAILABLE
        if not has_schedule:
            return AvailabilityStatus.UNKNOWN
        if available_working_hours <= _EPS:
            return AvailabilityStatus.UNAVAILABLE
        free_ratio = capacity / available_working_hours
        if free_ratio <= p.busy_max_free_ratio or (
            capacity < p.busy_max_free_hours and free_ratio < p.available_min_free_ratio
        ):
            return AvailabilityStatus.BUSY
        if certainty == WorkloadCertainty.UNCERTAIN:
            return AvailabilityStatus.UNKNOWN
        if free_ratio >= p.available_min_free_ratio:
            return AvailabilityStatus.AVAILABLE
        return AvailabilityStatus.PARTIALLY_AVAILABLE


# ===========================================================================
# Team Workload & Multi-Task Priority Slot Scheduler
# ===========================================================================

def summarize_team_load(
    team_id: UUID | None,
    team_name: str,
    members_availability: Sequence[AvailabilityResult],
    active_snapshots: Mapping[UUID, EmployeeWorkloadSnapshot] | Sequence[EmployeeWorkloadSnapshot] = (),
    *,
    department_name: str | None = None,
    min_slot_hours: float = 1.0,
) -> TeamLoadSummary:
    """Pure team-level capacity, saturation, and earliest-free-slot aggregator."""
    snap_by_emp: dict[UUID, EmployeeWorkloadSnapshot]
    if isinstance(active_snapshots, Mapping):
        snap_by_emp = dict(active_snapshots)
    else:
        snap_by_emp = {s.employee_id: s for s in active_snapshots}

    available_count = sum(1 for a in members_availability if a.status == AvailabilityStatus.AVAILABLE)
    partial_count = sum(
        1 for a in members_availability if a.status == AvailabilityStatus.PARTIALLY_AVAILABLE
    )
    busy_count = sum(1 for a in members_availability if a.status == AvailabilityStatus.BUSY)
    unavailable_count = sum(
        1
        for a in members_availability
        if a.status in (AvailabilityStatus.UNAVAILABLE, AvailabilityStatus.UNKNOWN)
    )
    work_h = sum(a.available_working_hours for a in members_availability)
    comm_h = sum(a.committed_work_hours + a.other_commitment_hours for a in members_availability)
    free_h = sum(a.available_capacity_hours for a in members_availability)
    util = round(comm_h / work_h, 4) if work_h > _EPS else None
    is_saturated = bool(
        members_availability and ((available_count == 0) or (util is not None and util >= 0.85))
    )

    earliest: datetime | None = None
    for a in members_availability:
        if a.status in (AvailabilityStatus.UNAVAILABLE, AvailabilityStatus.UNKNOWN) or a.fully_on_leave:
            continue
        for fb in a.free_blocks:
            if fb.net_hours + _EPS >= min_slot_hours and (
                earliest is None or fb.start.astimezone(UTC) < earliest.astimezone(UTC)
            ):
                earliest = fb.start

    active_tasks_count = 0
    for a in members_availability:
        snap = snap_by_emp.get(a.employee_id)
        if snap is not None:
            active_tasks_count += snap.active_wip_count
        else:
            active_tasks_count += sum(
                1
                for i in a.items
                if (i.remaining_hours is None or i.remaining_hours > _EPS)
            )

    return TeamLoadSummary(
        team_id=team_id,
        team_name=team_name,
        department_name=department_name,
        member_count=len(members_availability),
        available_count=available_count,
        partially_available_count=partial_count,
        busy_count=busy_count,
        unavailable_count=unavailable_count,
        available_work_hours=_r(work_h),
        committed_hours=_r(comm_h),
        free_capacity_hours=_r(free_h),
        utilization=util,
        is_saturated=is_saturated,
        earliest_free_slot_start=earliest,
        active_tasks_count=active_tasks_count,
        member_ids=tuple(a.employee_id for a in members_availability),
    )


class SlotScheduler:
    """Deterministic priority-aware time-slot packer supporting 1..3 tasks and advisory deferrals."""

    def __init__(
        self,
        workload_policy: WorkloadPolicy | None = None,
        eligibility_policy: EligibilityPolicy | None = None,
    ) -> None:
        self.policy = workload_policy or WorkloadPolicy()
        self.eligibility_policy = eligibility_policy or EligibilityPolicy()

    def build_snapshot(
        self,
        data: EmployeeWorkforceData,
        availability: AvailabilityResult,
        *,
        as_of: datetime,
        company: Company | None = None,
        profile: EmployeeProfile | None = None,
        holidays: set[date] | frozenset[date] = frozenset(),
    ) -> EmployeeWorkloadSnapshot:
        item_by_id = {i.assignment_id: i for i in availability.items}
        weekdays = (
            company.working_weekdays
            if company is not None
            else (tuple({d.weekday for d in data.schedule}) or (0, 1, 2, 3, 4))
        )
        approved = merge_intervals(
            (lv.start_at, lv.end_at) for lv in data.leaves if lv.status == LeaveStatus.APPROVED
        )

        def effective_hours(start: datetime, end: datetime) -> float:
            if end <= start or not data.schedule:
                return 0.0
            bs = build_work_blocks(data.schedule, data.timezone, start, end, holidays)
            return sum(b.net_hours - b.net_hours_covered_by(approved) for b in bs if not b.holiday)

        active_tasks: list[ActiveTaskSummary] = []
        completed_tasks: list[ActiveTaskSummary] = []
        warnings: list[str] = []

        for a in data.assignments:
            item = item_by_id.get(a.id)
            if item is not None:
                rem = item.remaining_hours
                pct = item.progress_percent if item.progress_percent is not None else 0
                src = item.progress_source
                stale_flag = item.is_stale
                at_risk_flag = item.is_at_risk
                deficit = item.risk_deficit_hours
                comm_win = item.committed_hours_in_window
            else:
                res = resolve_remaining_effort_details(
                    a,
                    as_of=as_of,
                    working_weekdays=weekdays,
                    holidays=holidays,
                    stale_working_days=self.policy.stale_progress_working_days,
                    timezone=data.timezone,
                )
                rem = _r(res.remaining_hours) if res.remaining_hours is not None else None
                pct = res.progress_percent
                src = res.progress_source
                warnings.extend(res.warnings)
                stale_flag = False
                at_risk_flag, deficit = is_at_risk(
                    a,
                    rem,
                    as_of=as_of,
                    effective_hours_fn=effective_hours if data.schedule else None,
                )
                comm_win = 0.0

            t_status = a.task_status or (
                TaskStatus.DONE
                if (a.assignment_status == AssignmentStatus.COMPLETED or pct == 100)
                else TaskStatus.IN_PROGRESS
            )
            prio = a.task_priority or TaskPriority.MEDIUM
            summary = ActiveTaskSummary(
                assignment_id=a.id,
                task_id=a.task_id,
                task_code=a.task_code,
                title=a.task_title,
                task_status=t_status,
                assignment_status=a.assignment_status,
                priority=prio,
                progress_percent=pct,
                progress_source=src,
                estimated_hours=a.task_estimated_hours,
                allocated_hours=a.allocated_hours,
                logged_hours=_r(a.logged_hours),
                remaining_hours=rem,
                committed_hours_in_window=comm_win,
                planned_start=a.planned_start,
                planned_end=a.planned_end,
                deadline=a.deadline,
                is_blocked=a.is_blocked,
                blocker_reason=a.blocker_reason,
                is_stale=stale_flag,
                is_at_risk=at_risk_flag,
                risk_deficit_hours=deficit,
            )
            is_completed = (
                t_status == TaskStatus.DONE
                or a.assignment_status == AssignmentStatus.COMPLETED
                or (rem is not None and rem <= _EPS and pct == 100)
            )
            if t_status == TaskStatus.CANCELLED or a.assignment_status == AssignmentStatus.CANCELLED:
                continue
            if is_completed:
                completed_tasks.append(summary)
            elif rem is None or rem > _EPS:
                active_tasks.append(summary)

        for w in availability.warnings:
            if w.startswith("PROGRESS_ESTIMATE_DIVERGENCE:"):
                warnings.append(w)

        emp = profile.employee if profile is not None else None
        active_in_window = [
            t for t in active_tasks if t.committed_hours_in_window > _EPS or t.remaining_hours is None
        ]
        return EmployeeWorkloadSnapshot(
            employee_id=data.employee_id,
            employee_code=emp.employee_code if emp is not None else "",
            full_name=emp.full_name if emp is not None else "",
            team_id=emp.team_id if emp is not None else None,
            team_name=emp.team_name if emp is not None else None,
            active_tasks=tuple(active_tasks),
            completed_tasks_in_window=tuple(completed_tasks),
            active_wip_count=len(active_in_window) if active_in_window else len(active_tasks),
            at_risk_count=sum(1 for t in active_tasks if t.is_at_risk),
            stale_count=sum(1 for t in active_tasks if t.is_stale),
            blocked_count=sum(1 for t in active_tasks if t.is_blocked),
            free_blocks=availability.free_blocks,
            free_slot_hours=_r(sum(b.net_hours for b in availability.free_blocks)),
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def _next_available_finish(
        self,
        data: EmployeeWorkforceData,
        start_after: datetime,
        deferred_hours: float,
        approved_leaves: Sequence[Interval],
        holidays: set[date] | frozenset[date],
    ) -> datetime | None:
        if deferred_hours <= _EPS or not data.schedule:
            return None
        tz = ZoneInfo(data.timezone)
        horizon_end = start_after + timedelta(days=35)
        future_blocks = [
            b
            for b in build_work_blocks(data.schedule, data.timezone, start_after, horizon_end, holidays)
            if not b.holiday
        ]
        future_free = subtract_intervals(future_blocks, approved_leaves)
        carved, _, rem = _carve_hours_from_blocks(future_free, deferred_hours)
        if not carved or rem > _EPS:
            return None
        return carved[-1].end.astimezone(tz)

    @staticmethod
    def _merge_adjacent_slots(raw_slots: list[ProposedSlot]) -> tuple[ProposedSlot, ...]:
        if not raw_slots:
            return ()
        ordered = sorted(
            raw_slots,
            key=lambda s: (s.start.astimezone(UTC), s.end.astimezone(UTC), not s.is_new_task, s.task_code),
        )
        merged: list[ProposedSlot] = []
        for slot in ordered:
            if (
                merged
                and merged[-1].task_code == slot.task_code
                and merged[-1].is_new_task == slot.is_new_task
                and merged[-1].local_date == slot.local_date
                and abs((slot.start.astimezone(UTC) - merged[-1].end.astimezone(UTC)).total_seconds()) <= 60
            ):
                prev = merged[-1]
                merged[-1] = ProposedSlot(
                    slot_index=prev.slot_index,
                    task_code=prev.task_code,
                    task_title=prev.task_title,
                    is_new_task=prev.is_new_task,
                    start=prev.start,
                    end=slot.end,
                    local_date=prev.local_date,
                    net_hours=_r(prev.net_hours + slot.net_hours),
                )
            else:
                merged.append(slot)
        return tuple(
            s.model_copy(update={"slot_index": idx}) for idx, s in enumerate(merged)
        )

    def plan(
        self,
        requirements: TaskRequirements,
        data: EmployeeWorkforceData,
        availability: AvailabilityResult,
        *,
        as_of: datetime,
        company: Company | None = None,
        holidays: set[date] | frozenset[date] = frozenset(),
    ) -> ProposedSchedule:
        max_wip = self.policy.max_concurrent_tasks
        if (
            data.employment_status != EmploymentStatus.ACTIVE
            or not availability.has_schedule
            or availability.fully_on_leave
            or availability.available_working_hours <= _EPS
            or availability.workload_certainty == WorkloadCertainty.UNCERTAIN
        ):
            return ProposedSchedule(
                feasible=False,
                slotting_mode="INFEASIBLE",
                max_concurrent_tasks=max_wip,
                infeasibility_reason="UNAVAILABLE_OR_UNCERTAIN",
            )

        approved = merge_intervals(
            (lv.start_at, lv.end_at) for lv in data.leaves if lv.status == LeaveStatus.APPROVED
        )
        free_blocks, occupied = _layout_shift_timeline(
            data, availability.window, availability.items, approved, holidays
        )

        active_items = [
            i
            for i in availability.items
            if (i.committed_hours_in_window > _EPS) or ((i.remaining_hours or 0.0) > _EPS)
        ]
        active_wip_before = len(active_items)
        window_tasks_after = active_wip_before + 1

        if (
            active_wip_before >= max_wip
            or window_tasks_after > self.policy.max_tasks_per_window
        ):
            return ProposedSchedule(
                feasible=False,
                wip_exceeded=True,
                slotting_mode="INFEASIBLE",
                active_wip_before=active_wip_before,
                active_wip_after=window_tasks_after,
                parallel_wip_after=window_tasks_after,
                max_concurrent_tasks=max_wip,
                infeasibility_reason="MAX_CONCURRENT_TASKS_REACHED",
            )

        tz = ZoneInfo(data.timezone)
        new_code = "NEW-TASK"
        if requirements.task_id is not None:
            new_code = f"TASK-{str(requirements.task_id)[:8].upper()}"
        new_title = requirements.title
        est_hours = requirements.estimated_hours
        required_hours = est_hours * self.eligibility_policy.capacity_buffer
        min_block = min(self.policy.min_slot_hours, est_hours)
        usable_free = [b for b in free_blocks if b.net_hours + _EPS >= min_block]
        free_total = sum(b.net_hours for b in usable_free)

        # 1. FREE_SLOTS mode (zero deferral)
        if free_total + _EPS >= required_hours:
            carved_new, _, _ = _carve_hours_from_blocks(usable_free, est_hours)
            raw_slots: list[ProposedSlot] = [
                ProposedSlot(
                    slot_index=0,
                    task_code=occ.assignment.task_code,
                    task_title=occ.assignment.task_title,
                    is_new_task=False,
                    start=occ.block.start.astimezone(tz),
                    end=occ.block.end.astimezone(tz),
                    local_date=occ.block.local_date,
                    net_hours=max(0.01, _r(occ.block.net_hours)),
                )
                for occ in occupied
                if _r(occ.block.net_hours) > 0
            ]
            for nb in carved_new:
                if _r(nb.net_hours) > 0:
                    raw_slots.append(
                        ProposedSlot(
                            slot_index=0,
                            task_code=new_code,
                            task_title=new_title,
                            is_new_task=True,
                            start=nb.start.astimezone(tz),
                            end=nb.end.astimezone(tz),
                            local_date=nb.local_date,
                            net_hours=max(0.01, _r(nb.net_hours)),
                        )
                    )
            merged_slots = self._merge_adjacent_slots(raw_slots)
            new_start = min(
                (s.start.astimezone(UTC) for s in merged_slots if s.is_new_task),
                default=availability.window.start.astimezone(UTC),
            )
            existing_end = max(
                (s.end.astimezone(UTC) for s in merged_slots if not s.is_new_task),
                default=availability.window.start.astimezone(UTC),
            )
            parallel_wip = 1 if (not occupied or new_start >= existing_end) else window_tasks_after
            return ProposedSchedule(
                feasible=True,
                wip_exceeded=False,
                slotting_mode="FREE_SLOTS",
                active_wip_before=active_wip_before,
                active_wip_after=window_tasks_after,
                parallel_wip_after=parallel_wip,
                max_concurrent_tasks=max_wip,
                total_new_task_hours=_r(sum(s.net_hours for s in merged_slots if s.is_new_task)),
                free_slot_hours_used=_r(est_hours),
                preempted_hours=0.0,
                preemptable_hours_available=0.0,
                remaining_buffer_hours_after=_r(max(0.0, free_total - est_hours)),
                slots=merged_slots,
                deferral_suggestions=(),
            )

        # 2. ADVISORY_PREEMPTION mode
        can_preempt_globally = (
            self.policy.allow_advisory_preemption
            and requirements.priority.rank >= self.policy.min_priority_for_preemption.rank
        )
        preemptable_by_assign: dict[UUID, list[_OccupiedSlice]] = {}
        non_preemptable: list[_OccupiedSlice] = []
        for occ in occupied:
            a = occ.assignment
            a_prio = a.task_priority or TaskPriority.MEDIUM
            gap_ok = (requirements.priority.rank - a_prio.rank) >= self.policy.min_priority_gap
            health_ok = (not a.is_blocked) and (
                (not occ.item.is_at_risk)
                or (requirements.priority == TaskPriority.URGENT and self.policy.urgent_can_preempt_at_risk)
            )
            if can_preempt_globally and gap_ok and health_ok:
                preemptable_by_assign.setdefault(a.id, []).append(occ)
            else:
                non_preemptable.append(occ)

        preemptable_total = sum(
            s.block.net_hours for group in preemptable_by_assign.values() for s in group
        )
        if not can_preempt_globally or (free_total + preemptable_total + _EPS < required_hours):
            return ProposedSchedule(
                feasible=False,
                wip_exceeded=False,
                slotting_mode="INFEASIBLE",
                active_wip_before=active_wip_before,
                active_wip_after=window_tasks_after,
                parallel_wip_after=window_tasks_after,
                max_concurrent_tasks=max_wip,
                preemptable_hours_available=_r(preemptable_total),
                infeasibility_reason="INSUFFICIENT_SLOTTABLE_CAPACITY",
            )

        # Fill all usable free blocks first, then preempt only the remaining deficit from lowest-priority tasks.
        carved_free, _, rem_after_free = _carve_hours_from_blocks(usable_free, est_hours)
        used_free = est_hours - rem_after_free
        deficit = max(0.0, rem_after_free)

        def _preempt_order(aid: UUID) -> tuple[int, float, str]:
            sample = preemptable_by_assign[aid][0].assignment
            p_rank = (sample.task_priority or TaskPriority.MEDIUM).rank
            due_candidates = [dt for dt in (sample.deadline, sample.planned_end) if dt is not None]
            due_ts = (
                min(due_candidates, key=lambda d: d.astimezone(UTC)).timestamp()
                if due_candidates
                else availability.window.end.astimezone(UTC).timestamp() + 1e9
            )
            return (p_rank, -due_ts, sample.task_code)

        kept_existing: list[_OccupiedSlice] = list(non_preemptable)
        preempted_new_blocks: list[WorkBlock] = []
        deferrals: list[DeferralSuggestion] = []

        for aid in sorted(preemptable_by_assign, key=_preempt_order):
            group = sorted(
                preemptable_by_assign[aid], key=lambda s: s.block.start.astimezone(UTC), reverse=True
            )
            if deficit <= _EPS:
                kept_existing.extend(group)
                continue
            sample_a = group[0].assignment
            group_blocks = [g.block for g in group]
            taken, untouched, next_deficit = _carve_hours_from_blocks(group_blocks, deficit)
            deferred_h = _r(deficit - next_deficit)
            deficit = next_deficit
            preempted_new_blocks.extend(taken)
            for ub in untouched:
                kept_existing.append(_OccupiedSlice(assignment=sample_a, item=group[0].item, block=ub))
            if deferred_h > 0:
                a_prio = sample_a.task_priority or TaskPriority.MEDIUM
                resume_from = max(
                    [availability.window.end, *( [sample_a.planned_end] if sample_a.planned_end else [] )],
                    key=lambda d: d.astimezone(UTC),
                )
                new_end = self._next_available_finish(data, resume_from, deferred_h, approved, holidays)
                deferrals.append(
                    DeferralSuggestion(
                        task_id=sample_a.task_id,
                        task_code=sample_a.task_code,
                        task_title=sample_a.task_title,
                        current_priority=a_prio,
                        deferred_hours=deferred_h,
                        current_planned_end=sample_a.planned_end or sample_a.deadline,
                        suggested_new_end=new_end,
                        reason=(
                            f"Advisory deferral of {deferred_h:.1f}h on {a_prio.value}-priority task "
                            f"{sample_a.task_code} to accommodate {requirements.priority.value}-priority work."
                        ),
                        advisory_only=True,
                    )
                )

        raw_slots = [
            ProposedSlot(
                slot_index=0,
                task_code=occ.assignment.task_code,
                task_title=occ.assignment.task_title,
                is_new_task=False,
                start=occ.block.start.astimezone(tz),
                end=occ.block.end.astimezone(tz),
                local_date=occ.block.local_date,
                net_hours=max(0.01, _r(occ.block.net_hours)),
            )
            for occ in kept_existing
            if _r(occ.block.net_hours) > 0
        ]
        for nb in [*carved_free, *preempted_new_blocks]:
            if _r(nb.net_hours) > 0:
                raw_slots.append(
                    ProposedSlot(
                        slot_index=0,
                        task_code=new_code,
                        task_title=new_title,
                        is_new_task=True,
                        start=nb.start.astimezone(tz),
                        end=nb.end.astimezone(tz),
                        local_date=nb.local_date,
                        net_hours=max(0.01, _r(nb.net_hours)),
                    )
                )
        merged_slots = self._merge_adjacent_slots(raw_slots)
        total_preempted = _r(sum(d.deferred_hours for d in deferrals))
        return ProposedSchedule(
            feasible=True,
            wip_exceeded=False,
            slotting_mode="ADVISORY_PREEMPTION",
            active_wip_before=active_wip_before,
            active_wip_after=window_tasks_after,
            parallel_wip_after=window_tasks_after,
            max_concurrent_tasks=max_wip,
            total_new_task_hours=_r(sum(s.net_hours for s in merged_slots if s.is_new_task)),
            free_slot_hours_used=_r(used_free),
            preempted_hours=total_preempted,
            preemptable_hours_available=_r(preemptable_total),
            remaining_buffer_hours_after=_r(
                max(0.0, free_total + preemptable_total - est_hours)
            ),
            slots=merged_slots,
            deferral_suggestions=tuple(deferrals),
        )

    def check_feasibility(
        self,
        requirements: TaskRequirements,
        data: EmployeeWorkforceData,
        availability: AvailabilityResult,
        *,
        as_of: datetime,
        company: Company | None = None,
        holidays: set[date] | frozenset[date] = frozenset(),
    ) -> ProposedSchedule:
        return self.plan(
            requirements,
            data,
            availability,
            as_of=as_of,
            company=company,
            holidays=holidays,
        )

    def plan_from_availability(
        self, requirements: TaskRequirements, availability: AvailabilityResult
    ) -> ProposedSchedule:
        """Fallback slot packing when only ``AvailabilityResult`` (no ``EmployeeWorkforceData``) is given."""
        max_wip = self.policy.max_concurrent_tasks
        if (
            not availability.has_schedule
            or availability.fully_on_leave
            or availability.available_working_hours <= _EPS
            or availability.workload_certainty == WorkloadCertainty.UNCERTAIN
            or availability.status == AvailabilityStatus.UNAVAILABLE
        ):
            return ProposedSchedule(
                feasible=False,
                slotting_mode="INFEASIBLE",
                max_concurrent_tasks=max_wip,
                infeasibility_reason="UNAVAILABLE_OR_UNCERTAIN",
            )
        active_wip_before = sum(
            1
            for i in availability.items
            if i.committed_hours_in_window > _EPS or (i.remaining_hours or 0.0) > _EPS
        )
        window_tasks_after = active_wip_before + 1
        if active_wip_before >= max_wip or window_tasks_after > self.policy.max_tasks_per_window:
            return ProposedSchedule(
                feasible=False,
                wip_exceeded=True,
                slotting_mode="INFEASIBLE",
                active_wip_before=active_wip_before,
                active_wip_after=window_tasks_after,
                parallel_wip_after=window_tasks_after,
                max_concurrent_tasks=max_wip,
                infeasibility_reason="MAX_CONCURRENT_TASKS_REACHED",
            )
        est_hours = requirements.estimated_hours
        required_hours = est_hours * self.eligibility_policy.capacity_buffer
        min_block = min(self.policy.min_slot_hours, est_hours)
        blocks = [
            WorkBlock(
                fb.start.astimezone(UTC),
                fb.end.astimezone(UTC),
                fb.net_hours / max(hours_between(fb.start, fb.end), 1e-6),
                fb.local_date,
                False,
            )
            for fb in availability.free_blocks
            if fb.net_hours + _EPS >= min_block and hours_between(fb.start, fb.end) > _EPS
        ]
        free_total = (
            sum(b.net_hours for b in blocks)
            if availability.free_blocks
            else availability.available_capacity_hours
        )
        if free_total + _EPS < required_hours:
            return ProposedSchedule(
                feasible=False,
                slotting_mode="INFEASIBLE",
                active_wip_before=active_wip_before,
                active_wip_after=window_tasks_after,
                parallel_wip_after=window_tasks_after,
                max_concurrent_tasks=max_wip,
                infeasibility_reason="INSUFFICIENT_SLOTTABLE_CAPACITY",
            )
        new_code = (
            f"TASK-{str(requirements.task_id)[:8].upper()}"
            if requirements.task_id is not None
            else "NEW-TASK"
        )
        carved, _, _ = _carve_hours_from_blocks(blocks, est_hours)
        tz = availability.window.start.tzinfo or UTC
        slots = self._merge_adjacent_slots(
            [
                ProposedSlot(
                    slot_index=idx,
                    task_code=new_code,
                    task_title=requirements.title,
                    is_new_task=True,
                    start=cb.start.astimezone(tz),
                    end=cb.end.astimezone(tz),
                    local_date=cb.local_date,
                    net_hours=max(0.01, _r(cb.net_hours)),
                )
                for idx, cb in enumerate(carved)
                if _r(cb.net_hours) > 0
            ]
        )
        return ProposedSchedule(
            feasible=True,
            slotting_mode="FREE_SLOTS",
            active_wip_before=active_wip_before,
            active_wip_after=window_tasks_after,
            parallel_wip_after=window_tasks_after,
            max_concurrent_tasks=max_wip,
            total_new_task_hours=_r(est_hours),
            free_slot_hours_used=_r(est_hours),
            remaining_buffer_hours_after=_r(max(0.0, free_total - est_hours)),
            slots=slots,
        )


# ===========================================================================
# Hard Eligibility Gates
# ===========================================================================

def evaluate_eligibility(
    requirements: TaskRequirements,
    profile: EmployeeProfile,
    availability: AvailabilityResult,
    assessments: dict[UUID, SkillAssessment],
    policy: EligibilityPolicy,
    as_of: date | None = None,
    *,
    workload_policy: WorkloadPolicy | None = None,
    slot_plan: ProposedSchedule | None = None,
) -> EligibilityResult:
    reasons: list[ExclusionDetail] = []
    warnings: list[str] = []
    employee = profile.employee

    if employee.employment_status != EmploymentStatus.ACTIVE:
        reasons.append(
            ExclusionDetail(
                code=ExclusionReason.EMPLOYEE_INACTIVE,
                message=f"Employment status is {employee.employment_status.value}",
            )
        )

    # Skills
    for req in requirements.mandatory_skills:
        a = assessments.get(req.skill_id) if req.skill_id else None
        if a is None or a.effective_level <= 0:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.MANDATORY_SKILL_MISSING,
                    message=f"Missing mandatory skill {req.skill_name}",
                    details={"skill": req.skill_name, "required_level": req.minimum_level},
                )
            )
            continue
        if a.effective_level < req.minimum_level:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.MANDATORY_SKILL_BELOW_THRESHOLD,
                    message=(
                        f"{req.skill_name} effective level {a.effective_level:.1f} is below the required "
                        f"{req.minimum_level}"
                    ),
                    details={
                        "skill": req.skill_name,
                        "required_level": req.minimum_level,
                        "declared_level": a.proficiency_level,
                        "effective_level": a.effective_level,
                        "verification_status": a.verification_status.value,
                        "stale": a.stale,
                    },
                )
            )
        if req.requires_verification and a.verification_status != SkillVerificationStatus.VERIFIED:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.MANDATORY_SKILL_NOT_VERIFIED,
                    message=f"{req.skill_name} must be verified for this task",
                    details={"skill": req.skill_name, "verification_status": a.verification_status.value},
                )
            )

    if not requirements.mandatory_skills and requirements.required_skills:
        covered = any(
            (a := assessments.get(r.skill_id)) is not None and a.effective_level >= r.minimum_level
            for r in requirements.required_skills
            if r.skill_id
        )
        if not covered:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.NO_REQUIRED_SKILL_COVERAGE,
                    message="Does not meet the minimum level of any required skill",
                )
            )

    # Access
    if requirements.restricted_to_team_id and employee.team_id != requirements.restricted_to_team_id:
        reasons.append(
            ExclusionDetail(
                code=ExclusionReason.TEAM_ACCESS_REQUIRED, message="Task is restricted to another team"
            )
        )
    if (
        requirements.requires_project_membership
        and requirements.project_id
        and not any(m.project_id == requirements.project_id for m in profile.memberships)
    ):
        reasons.append(
            ExclusionDetail(
                code=ExclusionReason.PROJECT_ACCESS_REQUIRED, message="Not a member of the task's project"
            )
        )

    # Required certifications (valid on the evaluation date, not rejected)
    for name in requirements.required_certifications:
        held = [
            c
            for c in profile.credentials
            if c.name.strip().lower() == name.strip().lower()
            and c.verification_status != SkillVerificationStatus.REJECTED
            and (as_of is None or c.expires_at is None or c.expires_at >= as_of)
        ]
        if not held:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.REQUIRED_CERTIFICATION_MISSING,
                    message=f"Required certification {name} is missing, expired or rejected",
                    details={"certification": name},
                )
            )

    # Availability / capacity
    required_hours = requirements.estimated_hours * policy.capacity_buffer
    workload_enabled = bool(workload_policy is not None and workload_policy.enabled)
    if employee.employment_status == EmploymentStatus.ACTIVE:
        if availability.fully_on_leave:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.ON_LEAVE_DURING_WINDOW,
                    message="Approved leave covers all working time in the execution window",
                    details={"leave_hours": availability.leave_hours},
                )
            )
        elif availability.status == AvailabilityStatus.UNAVAILABLE:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.NO_WORKING_TIME_IN_WINDOW,
                    message="No working time available in the execution window",
                )
            )
        elif availability.status == AvailabilityStatus.UNKNOWN and policy.exclude_unknown_availability:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.AVAILABILITY_UNKNOWN,
                    message="Capacity cannot be determined from the available data (data gap, not a rejection)",
                    details={
                        "has_schedule": availability.has_schedule,
                        "workload_certainty": availability.workload_certainty.value,
                    },
                )
            )
        elif workload_enabled and workload_policy is not None:
            effective_plan = slot_plan or SlotScheduler(workload_policy, policy).plan_from_availability(
                requirements, availability
            )
            if effective_plan.wip_exceeded:
                reasons.append(
                    ExclusionDetail(
                        code=ExclusionReason.INSUFFICIENT_AVAILABLE_CAPACITY,
                        message=(
                            f"Employee already holds {effective_plan.active_wip_before} active task(s), "
                            f"reaching max_concurrent_tasks={workload_policy.max_concurrent_tasks}"
                        ),
                        details={
                            "reason": "MAX_CONCURRENT_TASKS_REACHED",
                            "active_tasks": effective_plan.active_wip_before,
                            "max_concurrent_tasks": workload_policy.max_concurrent_tasks,
                            "available_capacity_hours": availability.available_capacity_hours,
                            "required_hours": round(required_hours, 2),
                        },
                    )
                )
            elif effective_plan.feasible:
                if effective_plan.slotting_mode == "ADVISORY_PREEMPTION":
                    warnings.append("ADVISORY_PREEMPTION_REQUIRED")
            else:
                reasons.append(
                    ExclusionDetail(
                        code=ExclusionReason.INSUFFICIENT_AVAILABLE_CAPACITY,
                        message=(
                            f"Available slottable capacity ({availability.available_capacity_hours:.1f}h free, "
                            f"{effective_plan.preemptable_hours_available:.1f}h preemptable) is below "
                            f"the required {required_hours:.1f}h"
                        ),
                        details={
                            "reason": effective_plan.infeasibility_reason or "INSUFFICIENT_SLOTTABLE_CAPACITY",
                            "available_capacity_hours": availability.available_capacity_hours,
                            "preemptable_hours_available": effective_plan.preemptable_hours_available,
                            "required_hours": round(required_hours, 2),
                            "committed_work_hours": availability.committed_work_hours,
                            "leave_hours": availability.leave_hours,
                        },
                    )
                )
        elif availability.status == AvailabilityStatus.BUSY:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.INSUFFICIENT_AVAILABLE_CAPACITY,
                    message=(
                        f"Employee is busy/fully committed ({availability.committed_work_hours + availability.other_commitment_hours:.1f}h committed, "
                        f"{availability.available_capacity_hours:.1f}h free)"
                    ),
                    details={
                        "available_capacity_hours": availability.available_capacity_hours,
                        "required_hours": round(required_hours, 2),
                        "committed_work_hours": availability.committed_work_hours
                        + availability.other_commitment_hours,
                    },
                )
            )
        elif availability.available_capacity_hours + 1e-6 < required_hours:
            reasons.append(
                ExclusionDetail(
                    code=ExclusionReason.INSUFFICIENT_AVAILABLE_CAPACITY,
                    message=(
                        f"Available capacity {availability.available_capacity_hours:.1f}h is below the required "
                        f"{required_hours:.1f}h"
                    ),
                    details={
                        "available_capacity_hours": availability.available_capacity_hours,
                        "required_hours": round(required_hours, 2),
                        "committed_work_hours": availability.committed_work_hours,
                        "leave_hours": availability.leave_hours,
                    },
                )
            )

    if availability.pending_leave_hours > 0:
        warnings.append("PENDING_LEAVE_IN_WINDOW")
    return EligibilityResult(
        employee_id=employee.id,
        eligible=not reasons,
        exclusion_reasons=tuple(reasons),
        warnings=tuple(warnings),
    )

# ===========================================================================
# 7 Soft Ranking Criteria
# ===========================================================================

def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _score(
    criterion: Criterion,
    raw: float | None,
    prior: float,
    *,
    evidence: Sequence[str] = (),
    details: dict[str, object] | None = None,
    applicable: bool = True,
) -> CriterionScore:
    used = _clamp(raw) if raw is not None else prior
    return CriterionScore(
        criterion=criterion,
        applicable=applicable,
        has_evidence=raw is not None,
        raw_score=round(_clamp(raw), 2) if raw is not None else None,
        score_used=round(used, 2),
        weight=0.0,
        weighted_score=0.0,
        evidence=tuple(evidence),
        details=details or {},
    )


# 1. Skill match
def skill_requirement_score(effective: float, minimum: int, met_base: float) -> float:
    """met exactly -> met_base; surplus up to 100 -> up to 100; below minimum -> proportional share of met_base."""
    if minimum <= 0:
        return met_base + (100 - met_base) * (effective / 100) if effective > 0 else 0.0
    coverage = min(effective / minimum, 1.0)
    if coverage < 1.0:
        return met_base * coverage
    surplus = (effective - minimum) / (100 - minimum) if minimum < 100 else 0.0
    return met_base + (100 - met_base) * min(max(surplus, 0.0), 1.0)


def score_skill_match(
    requirements: TaskRequirements, assessments: dict[UUID, SkillAssessment], config: ScoringConfig
) -> CriterionScore:
    total_w = 0.0
    total = 0.0
    evidence: list[str] = []
    per_skill: list[dict[str, object]] = []
    for req in requirements.required_skills:
        a = assessments.get(req.skill_id) if req.skill_id else None
        effective = a.effective_level if a else 0.0
        s = skill_requirement_score(effective, req.minimum_level, config.skills.met_base_score)
        total += req.weight * s
        total_w += req.weight
        kind = "mandatory" if req.mandatory else "optional"
        if a:
            evidence.append(f"{a.describe()} (required {req.minimum_level}, {kind})")
        else:
            evidence.append(f"{req.skill_name}: not in profile (required {req.minimum_level}, {kind})")
        per_skill.append(
            {
                "skill": req.skill_name,
                "mandatory": req.mandatory,
                "required_level": req.minimum_level,
                "effective_level": effective,
                "score": round(s, 2),
            }
        )
    raw = total / total_w if total_w else 0.0
    # Skill requirements are always evaluable: lacking a skill is real evidence, not missing data.
    return _score(Criterion.SKILL_MATCH, raw, 0.0, evidence=evidence, details={"skills": per_skill})


# 2. Relevant experience
def _relevant_years(profile: EmployeeProfile, skill_ids: set[UUID], as_of: date) -> float:
    intervals = sorted(
        (e.start_date, e.end_date or as_of)
        for e in profile.experiences
        if skill_ids & set(e.skill_ids) and (e.end_date or as_of) > e.start_date
    )
    total_days = 0
    cur_s: date | None = None
    cur_e: date | None = None
    for s, e in intervals:
        if cur_e is None or s > cur_e:
            if cur_s is not None and cur_e is not None:
                total_days += (cur_e - cur_s).days
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_s is not None and cur_e is not None:
        total_days += (cur_e - cur_s).days
    return total_days / 365.25


def score_experience(
    requirements: TaskRequirements,
    profile: EmployeeProfile,
    outcomes: Sequence[TaskOutcomeRecord],
    as_of: datetime,
    config: ScoringConfig,
    *,
    matched_similar: Sequence[MatchedPastTask] | None = None,
) -> CriterionScore:
    p = config.experience
    skill_ids = {s.skill_id for s in requirements.required_skills if s.skill_id}
    merged_history = merge_past_tasks(outcomes, profile.completed_tasks)
    has_history = bool(merged_history)
    has_records = bool(profile.experiences)
    if not has_history and not has_records:
        return _score(
            Criterion.EXPERIENCE,
            None,
            p.neutral_prior,
            evidence=["No task history or experience records available"],
        )
    similar = (
        list(matched_similar)
        if matched_similar is not None
        else rank_similar_past_tasks(
            requirements,
            outcomes,
            profile.completed_tasks,
            threshold=config.performance.similarity_threshold,
        )
    )
    years = _relevant_years(profile, skill_ids, as_of.date()) if has_records else None
    sim_component = (
        min(sum(m.similarity_score for m in similar) / p.similar_tasks_for_full_score, 1.0) * 100
        if has_history
        else None
    )
    years_component = min(years / p.relevant_years_for_full_score, 1.0) * 100 if years is not None else None
    raw: float | None
    if sim_component is not None and years_component is not None:
        raw = p.similar_tasks_share * sim_component + (1 - p.similar_tasks_share) * years_component
    else:
        raw = sim_component if sim_component is not None else years_component
    evidence = []
    if has_history:
        evidence.append(f"{len(similar)} completed similar task(s) out of {len(merged_history)} reviewed")
    if years is not None:
        evidence.append(f"{years:.1f} year(s) of experience with the required technologies")
    return _score(
        Criterion.EXPERIENCE,
        raw,
        p.neutral_prior,
        evidence=evidence,
        details={
            "similar_task_count": len(similar),
            "similar_task_codes": [m.task_code for m in similar][:10],
            "similar_task_similarity_sum": round(sum(m.similarity_score for m in similar), 4),
            "relevant_years": round(years, 2) if years is not None else None,
        },
    )


# 3. Historical quality
def score_quality(summary: PerformanceSummary, config: ScoringConfig) -> CriterionScore:
    p = config.performance
    if summary.quality_sample_count == 0 or summary.raw_quality_mean is None:
        return _score(
            Criterion.QUALITY,
            None,
            p.neutral_quality_prior,
            evidence=["No reviewed task outcomes with a quality score"],
        )
    adjusted = shrink(
        summary.raw_quality_mean, summary.quality_sample_count, p.neutral_quality_prior, p.shrinkage_samples
    )
    evidence = [
        f"Mean reviewed quality {summary.raw_quality_mean:.1f} over {summary.quality_sample_count} outcome(s)"
        f" (similar tasks weighted x{p.similar_task_weight:g})"
    ]
    if summary.acceptance_rate is not None:
        evidence.append(
            f"Acceptance rate {summary.acceptance_rate:.0%}, average rework {summary.average_rework}"
        )
    return _score(
        Criterion.QUALITY,
        adjusted,
        p.neutral_quality_prior,
        evidence=evidence,
        details={
            "raw_mean": summary.raw_quality_mean,
            "samples": summary.quality_sample_count,
            "shrinkage_pseudo_count": p.shrinkage_samples,
        },
    )


# 4. Delivery reliability
def score_reliability(summary: PerformanceSummary, config: ScoringConfig) -> CriterionScore:
    p = config.performance
    if summary.reliability_sample_count == 0 or summary.on_time_rate is None:
        note = "No delivery history"
        if summary.excused_delays:
            note += f" (only {summary.excused_delays} externally caused delay(s), excluded)"
        return _score(Criterion.RELIABILITY, None, p.neutral_reliability_prior * 100, evidence=[note])
    adjusted = shrink(
        summary.on_time_rate,
        summary.reliability_sample_count,
        p.neutral_reliability_prior,
        p.shrinkage_samples,
    )
    evidence = [
        f"On time in {summary.on_time_rate:.0%} of {summary.reliability_sample_count} attributable deliveries",
    ]
    if summary.excused_delays:
        evidence.append(
            f"{summary.excused_delays} delay(s) caused by external blockers/dependencies excluded"
        )
    return _score(
        Criterion.RELIABILITY,
        adjusted * 100,
        p.neutral_reliability_prior * 100,
        evidence=evidence,
        details={
            "on_time_rate": summary.on_time_rate,
            "samples": summary.reliability_sample_count,
            "attributable_delays": summary.attributable_delays,
            "excused_delays": summary.excused_delays,
        },
    )


# 5. Available capacity
def score_capacity(
    requirements: TaskRequirements,
    availability: AvailabilityResult,
    config: ScoringConfig,
    *,
    snapshot: EmployeeWorkloadSnapshot | None = None,
    slot_plan: ProposedSchedule | None = None,
) -> CriterionScore:
    required = requirements.estimated_hours
    capacity = availability.available_capacity_hours
    if not config.workload.enabled:
        ratio = capacity / required
        if ratio >= 1.0:
            raw = 50 + 50 * min((ratio - 1.0) / (config.capacity_full_score_ratio - 1.0), 1.0)
        else:
            raw = 50 * ratio
        evidence = [
            f"{capacity:.1f}h free of {availability.available_working_hours:.1f}h working time in window "
            f"for a {required:g}h task",
        ]
        if availability.workload_certainty.value != "CERTAIN":
            evidence.append(f"Workload estimate is {availability.workload_certainty.value.lower()}")
        return _score(
            Criterion.CAPACITY,
            raw if availability.has_schedule else None,
            50.0,
            evidence=evidence,
            details={
                "capacity_ratio": round(ratio, 3),
                "available_capacity_hours": capacity,
                "required_hours": required,
                "workload_certainty": availability.workload_certainty.value,
            },
        )

    wp = config.workload
    h_free = (
        sum(b.net_hours for b in availability.free_blocks)
        if availability.free_blocks
        else capacity
    )
    h_preempted = slot_plan.preempted_hours if (slot_plan is not None and slot_plan.feasible) else 0.0
    effective_ratio = (h_free + 0.5 * h_preempted) / required
    if effective_ratio >= 1.0:
        s_base = 50.0 + 50.0 * min((effective_ratio - 1.0) / (config.capacity_full_score_ratio - 1.0), 1.0)
    else:
        s_base = 50.0 * effective_ratio

    n_active = (
        snapshot.active_wip_count
        if snapshot is not None
        else (
            slot_plan.active_wip_before
            if slot_plan is not None
            else sum(
                1
                for i in availability.items
                if i.committed_hours_in_window > _EPS or (i.remaining_hours or 0.0) > _EPS
            )
        )
    )
    p_switch = max(0, n_active) * wp.context_switch_penalty_per_task
    p_defer = (
        wp.preemption_base_penalty + wp.preemption_ratio_penalty * (h_preempted / required)
        if h_preempted > _EPS
        else 0.0
    )
    n_at_risk = (
        snapshot.at_risk_count
        if snapshot is not None
        else sum(1 for i in availability.items if i.is_at_risk)
    )
    n_stale = (
        snapshot.stale_count
        if snapshot is not None
        else sum(1 for i in availability.items if i.is_stale)
    )
    p_health = (n_at_risk * wp.at_risk_in_flight_penalty) + (n_stale * wp.stale_in_flight_penalty)
    raw = _clamp(s_base - p_switch - p_defer - p_health, 0.0, 100.0)

    evidence = [
        f"{_r(h_free):.1f}h free of {availability.available_working_hours:.1f}h working time in window "
        f"for a {required:g}h task",
    ]
    if n_active > 0:
        evidence.append(f"{n_active} active in-flight task(s) in window (-{p_switch:.1f} context-switch penalty)")
    if h_preempted > _EPS:
        evidence.append(
            f"Requires {h_preempted:.1f}h advisory deferral of lower-priority work (-{p_defer:.1f} preemption penalty)"
        )
    if p_health > _EPS:
        evidence.append(
            f"In-flight workload risk adjustment (-{p_health:.1f} for {n_at_risk} at-risk / {n_stale} stale task(s))"
        )
    if availability.workload_certainty.value != "CERTAIN":
        evidence.append(f"Workload estimate is {availability.workload_certainty.value.lower()}")

    return _score(
        Criterion.CAPACITY,
        raw if availability.has_schedule else None,
        50.0,
        evidence=evidence,
        details={
            "capacity_ratio": round(effective_ratio, 3),
            "available_capacity_hours": capacity,
            "free_slot_hours": _r(h_free),
            "preempted_hours": _r(h_preempted),
            "required_hours": required,
            "active_wip_count": n_active,
            "base_score": round(s_base, 2),
            "context_switch_penalty": round(p_switch, 2),
            "preemption_penalty": round(p_defer, 2),
            "health_penalty": round(p_health, 2),
            "slotting_mode": slot_plan.slotting_mode if slot_plan is not None else "FREE_SLOTS",
            "workload_certainty": availability.workload_certainty.value,
        },
    )


# 6. Complexity fit
def seniority_tier(experience_years: float | None, thresholds: Sequence[float]) -> int | None:
    if experience_years is None:
        return None
    return 1 + sum(1 for t in thresholds if experience_years >= t)


def score_complexity_fit(
    requirements: TaskRequirements,
    profile: EmployeeProfile,
    outcomes: Sequence[TaskOutcomeRecord],
    config: ScoringConfig,
) -> CriterionScore:
    p = config.complexity
    tier = seniority_tier(profile.employee.experience_years, p.seniority_year_thresholds)
    has_any_quality = any(o.quality_score is not None for o in outcomes)
    demonstrated_levels = [
        o.complexity.level
        for o in outcomes
        if o.complexity is not None
        and o.accepted is not False
        and (
            (o.quality_score is not None and o.quality_score >= p.demonstrated_quality_threshold)
            or (not has_any_quality and o.accepted is True)
        )
    ]
    demonstrated = max(demonstrated_levels) if demonstrated_levels else None
    if tier is None and demonstrated is None:
        return _score(
            Criterion.COMPLEXITY_FIT, None, p.neutral_prior, evidence=["No seniority or complexity history"]
        )
    effective = max(tier or 0, demonstrated or 0)
    required = requirements.complexity.level
    gap = required - effective
    if gap > 0:
        raw = 100 - p.underqualified_penalty_per_level * gap
    elif gap >= -1:
        raw = 100.0
    else:
        raw = p.overqualified_score
    names = {c.level: c.value for c in TaskComplexity}
    evidence = [
        f"Task complexity {requirements.complexity.value}; capability level {names.get(min(effective, 4))}"
    ]
    if demonstrated is not None:
        evidence.append(f"Has delivered {names[demonstrated]}-complexity work with good quality")
    return _score(
        Criterion.COMPLEXITY_FIT,
        raw,
        p.neutral_prior,
        evidence=evidence,
        details={"seniority_tier": tier, "demonstrated_level": demonstrated, "required_level": required},
    )


# 7. Project familiarity
def score_project_familiarity(
    requirements: TaskRequirements, profile: EmployeeProfile, project_history: dict[UUID, int]
) -> CriterionScore:
    if requirements.project_id is None:
        return _score(
            Criterion.PROJECT_FAMILIARITY, None, 0.0, evidence=["Task has no project"], applicable=False
        )
    completed = project_history.get(requirements.project_id, 0)
    member = any(m.project_id == requirements.project_id for m in profile.memberships)
    raw = {0: 0.0, 1: 50.0, 2: 75.0}.get(completed, 100.0)
    if completed == 0 and member:
        raw = 25.0
    evidence = [
        f"{completed} completed task(s) on this project" + (", current project member" if member else "")
    ]
    return _score(
        Criterion.PROJECT_FAMILIARITY,
        raw,
        0.0,
        evidence=evidence,
        details={"completed_project_tasks": completed, "project_member": member},
    )

# ===========================================================================
# Recommendation Engine
# ===========================================================================

class CandidateInput(DomainModel):
    profile: EmployeeProfile
    availability: AvailabilityResult
    outcomes: tuple[TaskOutcomeRecord, ...] = ()
    project_history: dict[UUID, int] = Field(default_factory=dict)
    workforce_data: EmployeeWorkforceData | None = None
    workload_snapshot: EmployeeWorkloadSnapshot | None = None
    slot_plan: ProposedSchedule | None = None


class RecommendationEngine:
    def __init__(self, config: ScoringConfig | None = None) -> None:
        self.config = config or ScoringConfig()
        self.scheduler = SlotScheduler(self.config.workload, self.config.eligibility)

    # building blocks (also used individually by the LangGraph nodes)
    def assess_skills(self, profile: EmployeeProfile, as_of: datetime) -> dict[UUID, SkillAssessment]:
        return {s.skill_id: assess_skill(s, as_of, self.config.skills) for s in profile.skills}

    def _resolve_slot_plan(
        self, requirements: TaskRequirements, candidate: CandidateInput, as_of: datetime
    ) -> ProposedSchedule | None:
        if candidate.slot_plan is not None:
            return candidate.slot_plan
        if not self.config.workload.enabled:
            return None
        if candidate.workforce_data is not None:
            return self.scheduler.plan(
                requirements, candidate.workforce_data, candidate.availability, as_of=as_of
            )
        return self.scheduler.plan_from_availability(requirements, candidate.availability)

    def _resolve_snapshot(
        self, candidate: CandidateInput, as_of: datetime
    ) -> EmployeeWorkloadSnapshot | None:
        if candidate.workload_snapshot is not None:
            return candidate.workload_snapshot
        if not self.config.workload.enabled or candidate.workforce_data is None:
            return None
        return self.scheduler.build_snapshot(
            candidate.workforce_data,
            candidate.availability,
            as_of=as_of,
            profile=candidate.profile,
        )

    def check_eligibility(
        self, requirements: TaskRequirements, candidate: CandidateInput, as_of: datetime
    ) -> EligibilityResult:
        slot_plan = self._resolve_slot_plan(requirements, candidate, as_of)
        return evaluate_eligibility(
            requirements,
            candidate.profile,
            candidate.availability,
            self.assess_skills(candidate.profile, as_of),
            self.config.eligibility,
            as_of.date(),
            workload_policy=self.config.workload if self.config.workload.enabled else None,
            slot_plan=slot_plan,
        )

    def score_candidate(
        self,
        requirements: TaskRequirements,
        candidate: CandidateInput,
        eligibility: EligibilityResult,
        as_of: datetime,
    ) -> CandidateEvaluation:
        cfg = self.config
        profile = candidate.profile
        assessments = self.assess_skills(profile, as_of)
        similar_matches = rank_similar_past_tasks(
            requirements,
            candidate.outcomes,
            profile.completed_tasks,
            threshold=cfg.performance.similarity_threshold,
        )
        summary = summarize_performance(
            profile.employee.id, candidate.outcomes, cfg.performance, requirements
        )
        if profile.completed_tasks and len(similar_matches) > summary.similar_task_count:
            summary = summary.model_copy(update={"similar_task_count": len(similar_matches)})
        snapshot = self._resolve_snapshot(candidate, as_of)
        slot_plan = self._resolve_slot_plan(requirements, candidate, as_of)
        raw_scores = [
            score_skill_match(requirements, assessments, cfg),
            score_experience(
                requirements,
                profile,
                candidate.outcomes,
                as_of,
                cfg,
                matched_similar=similar_matches,
            ),
            score_quality(summary, cfg),
            score_reliability(summary, cfg),
            score_capacity(
                requirements,
                candidate.availability,
                cfg,
                snapshot=snapshot,
                slot_plan=slot_plan,
            ),
            score_complexity_fit(requirements, profile, candidate.outcomes, cfg),
            score_project_familiarity(requirements, profile, candidate.project_history),
        ]
        scored = self._apply_weights(raw_scores)
        applicable_weight = sum(c.weight for c in scored if c.applicable)
        coverage = (
            sum(c.weight for c in scored if c.applicable and c.has_evidence) / applicable_weight
            if applicable_weight
            else 0.0
        )
        certainty = candidate.availability.workload_certainty
        confidence = coverage * cfg.confidence.certainty_factors.get(certainty.value, 0.6)
        missing = [f"NO_EVIDENCE:{c.criterion.value}" for c in scored if c.applicable and not c.has_evidence]
        if certainty != WorkloadCertainty.CERTAIN:
            missing.append(f"WORKLOAD_{certainty.value}")
        final = round(sum(c.weighted_score for c in scored), 2) if eligibility.eligible else None
        attached_workload = (
            snapshot.active_tasks
            if (cfg.workload.enabled and snapshot is not None)
            else ()
        )
        attached_schedule = (
            slot_plan
            if (cfg.workload.enabled and eligibility.eligible and slot_plan is not None and slot_plan.feasible)
            else None
        )
        return CandidateEvaluation(
            employee_id=profile.employee.id,
            employee_code=profile.employee.employee_code,
            full_name=profile.employee.full_name,
            eligible=eligibility.eligible,
            suitability_score=final,
            criteria=tuple(scored),
            exclusion_reasons=eligibility.exclusion_reasons,
            availability_status=candidate.availability.status,
            presence=candidate.availability.presence,
            available_capacity_hours=candidate.availability.available_capacity_hours,
            workload_certainty=certainty,
            data_coverage=round(coverage, 4),
            confidence=round(confidence, 4),
            confidence_level=self._confidence_level(confidence),
            missing_information=tuple(missing),
            warnings=tuple(dict.fromkeys(eligibility.warnings + candidate.availability.warnings)),
            current_workload=attached_workload,
            proposed_schedule=attached_schedule,
            similar_past_tasks=tuple(similar_matches[:5]),
        )

    def rank(
        self,
        requirements: TaskRequirements,
        evaluations: Sequence[CandidateEvaluation],
        availabilities: Sequence[AvailabilityResult] = (),
        *,
        team_workloads: Sequence[TeamLoadSummary] = (),
    ) -> EngineResult:
        eligible = sorted(
            (e for e in evaluations if e.eligible),
            key=lambda e: (
                -(e.suitability_score or 0.0),
                -e.data_coverage,
                -e.available_capacity_hours,
                e.employee_code,
            ),
        )
        ranked = tuple(e.model_copy(update={"rank": i}) for i, e in enumerate(eligible, start=1))
        excluded = tuple(sorted((e for e in evaluations if not e.eligible), key=lambda e: e.employee_code))

        warnings: list[str] = []
        if len(ranked) >= 2 and (ranked[0].suitability_score or 0) - (ranked[1].suitability_score or 0) <= (
            self.config.close_candidates_margin
        ):
            warnings.append("CLOSE_CANDIDATES")
        if not ranked:
            max_working = max((a.available_working_hours for a in availabilities), default=0.0)
            if requirements.estimated_hours * self.config.eligibility.capacity_buffer > max_working:
                warnings.append("DEADLINE_INFEASIBLE")
            if any(
                e.exclusion_reasons and all(r.code.is_data_gap for r in e.exclusion_reasons) for e in excluded
            ):
                warnings.append("SOME_CANDIDATES_EXCLUDED_FOR_MISSING_DATA")
            # Intelligent nearest alternative discovery
            active_excluded = [e for e in excluded if e.availability_status != AvailabilityStatus.UNKNOWN]
            if active_excluded:
                best_near = max(active_excluded, key=lambda e: sum(c.weighted_score for c in e.criteria))
                best_pts = round(sum(c.weighted_score for c in best_near.criteria), 1)
                missing = [r.message for r in best_near.exclusion_reasons]
                warnings.append(
                    f"NEAREST_MATCH_INSIGHT:{best_near.employee_code}:{best_near.full_name} (Fit: {best_pts}%, Gap: {'; '.join(missing[:2])})"
                )

        if not ranked:
            status = RecommendationStatus.NO_SUITABLE_CANDIDATE
        elif (
            ranked[0].data_coverage < self.config.partial_data_coverage_threshold
            or ranked[0].workload_certainty == WorkloadCertainty.UNCERTAIN
        ):
            status = RecommendationStatus.PARTIAL_DATA
        else:
            status = RecommendationStatus.SUCCESS

        quality = DataQuality(
            coverage=ranked[0].data_coverage if ranked else 0.0,
            candidates_evaluated=len(evaluations),
            eligible_candidates=len(ranked),
            employees_with_unknown_availability=sum(
                1 for e in evaluations if e.availability_status == AvailabilityStatus.UNKNOWN
            ),
            employees_without_performance_history=sum(
                1
                for e in evaluations
                if (q := e.criterion(Criterion.QUALITY)) is not None and not q.has_evidence
            ),
        )
        return EngineResult(
            status=status,
            algorithm_version=self.config.algorithm_version,
            scoring_config_fingerprint=self.config.fingerprint(),
            ranked=ranked,
            excluded=excluded,
            data_quality=quality,
            warnings=tuple(warnings),
            team_workloads=tuple(team_workloads),
        )

    # one-shot convenience
    def evaluate(
        self, requirements: TaskRequirements, candidates: Sequence[CandidateInput], as_of: datetime
    ) -> EngineResult:
        evaluations = []
        for c in sorted(candidates, key=lambda c: c.profile.employee.employee_code):
            eligibility = self.check_eligibility(requirements, c, as_of)
            evaluations.append(self.score_candidate(requirements, c, eligibility, as_of))
        active_availability = [
            c.availability
            for c in candidates
            if c.profile.employee.employment_status == EmploymentStatus.ACTIVE
        ]
        return self.rank(requirements, evaluations, active_availability)

    # helpers
    def _apply_weights(self, scores: list[CriterionScore]) -> list[CriterionScore]:
        """Normalize configured weights over *applicable* criteria (N/A criteria give their weight away)."""
        applicable_total = sum(self.config.weights[s.criterion] for s in scores if s.applicable)
        result = []
        for s in scores:
            w = (
                self.config.weights[s.criterion] / applicable_total
                if s.applicable and applicable_total
                else 0.0
            )
            result.append(
                s.model_copy(update={"weight": round(w, 6), "weighted_score": round(w * s.score_used, 4)})
            )
        return result

    def _confidence_level(self, confidence: float) -> ConfidenceLevel:
        p = self.config.confidence
        if confidence >= p.high_threshold:
            return ConfidenceLevel.HIGH
        if confidence >= p.medium_threshold:
            return ConfidenceLevel.MEDIUM
        return ConfidenceLevel.LOW

# ===========================================================================
# Deterministic & Grounded Explanations
# ===========================================================================

_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")

_CRITERION_LABEL = {
    Criterion.SKILL_MATCH: "Skills",
    Criterion.EXPERIENCE: "Relevant experience",
    Criterion.QUALITY: "Historical quality",
    Criterion.RELIABILITY: "Delivery reliability",
    Criterion.CAPACITY: "Available capacity",
    Criterion.COMPLEXITY_FIT: "Complexity fit",
    Criterion.PROJECT_FAMILIARITY: "Project familiarity",
}

_CRITERION_LABEL_AR = {
    Criterion.SKILL_MATCH: "المهارات والتقنيات المطلوبة",
    Criterion.EXPERIENCE: "الخبرة السابقة والمهام المماثلة",
    Criterion.QUALITY: "جودة العمل والتسليمات السابقة",
    Criterion.RELIABILITY: "الالتزام بمواعيد التسليم والموثوقية",
    Criterion.CAPACITY: "الساعات المتاحة وعبء العمل في الـ Sprint",
    Criterion.COMPLEXITY_FIT: "ملاءمة مستوى الأقدمية والصعوبة",
    Criterion.PROJECT_FAMILIARITY: "الإلمام بالمشروع وفريق العمل",
}

_EXCLUSION_CODE_AR = {
    "INSUFFICIENT_AVAILABLE_CAPACITY": "عدم توفر ساعات عمل كافية في الـ Sprint",
    "NO_REQUIRED_SKILL_COVERAGE": "عدم تغطية المهارات الأساسية المطلوبة",
    "ON_LEAVE_DURING_WINDOW": "الموظف في إجازة رسمية خلال فترة الـ Sprint",
    "MISSING_MANDATORY_SKILL": "نقص مهارة إلزامية مطلوبة للمهمة",
    "INACTIVE_EMPLOYEE": "الموظف غير نشط حالياً في الشركة",
    "OUTSIDE_DEPARTMENT": "الموظف ليس ضمن القسم المخصص للمهمة",
    "OVERLAPPING_COMMITTED_TASKS": "تضارب مع مهام حرجة أخرى ملتزم بها الموظف",
}

_AVAILABILITY_STATUS_AR = {
    "AVAILABLE": "متاح بالكامل (Available)",
    "PARTIALLY_AVAILABLE": "متاح جزئياً (Partially Available)",
    "BUSY": "مشغول بكامل طاقته (Busy)",
    "ON_LEAVE": "في إجازة رسمية (On Leave)",
    "UNKNOWN": "غير محدد جدول العمل",
}

_CONFIDENCE_AR = {
    "HIGH": "عالية",
    "MEDIUM": "متوسطة",
    "LOW": "منخفضة",
}


def is_arabic(text: str | None) -> bool:
    """Returns True if the string contains Arabic characters."""
    if not text:
        return False
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def translate_evidence_ar(text: str) -> str:
    """Translates individual criteria evidence metrics into clear, professional Arabic."""
    # 1. Delivery reliability
    m = re.match(r"On time in (\d+(?:\.\d+)?%) of (\d+) attributable deliveries", text)
    if m:
        return f"الالتزام التام بمواعيد التسليم بنسبة {m.group(1)} من إجمالي {m.group(2)} تسليم(ات) منسوبة للمطور"
    m = re.match(r"(\d+) delay\(s\) caused by external blockers/dependencies excluded", text)
    if m:
        return f"تم استبعاد {m.group(1)} تأخير(ات) ناتجة عن معوقات أو اعتمادات خارجية"
    if text.startswith("No delivery history"):
        return "لا يوجد سجل تسليمات سابقة للمطور"

    # 2. Experience
    m = re.match(r"(\d+) completed similar task\(s\) out of (\d+) reviewed", text)
    if m:
        return f"أنجز {m.group(1)} مهمة/مهام مماثلة بنجاح من أصل {m.group(2)} مهمة تمت مراجعتها"
    m = re.match(r"(\d+(?:\.\d+)?) year\(s\) of experience with the required technologies", text)
    if m:
        return f"خبرة عملية موثقة تبلغ {m.group(1)} سنة/سنوات في التقنيات المطلوبة"
    if text == "No task history or experience records available":
        return "لا يوجد سجل مهام سابقة أو خبرات مسجلة في ملف الموظف"

    # 3. Quality
    m = re.match(r"Mean reviewed quality (\d+(?:\.\d+)?) over (\d+) outcome\(s\)(.*)", text)
    if m:
        return f"متوسط جودة المراجعة الفنية {m.group(1)} من 100 عبر {m.group(2)} تسليم(ات) سابقة"
    m = re.match(r"Acceptance rate (\d+(?:\.\d+)?%), average rework (\d+(?:\.\d+)?)", text)
    if m:
        return f"معدل قبول التسليمات من أول مرة {m.group(1)}، ومتوسط طلبات إعادة العمل {m.group(2)}"
    if text == "No reviewed task outcomes with a quality score":
        return "لا توجد تسليمات سابقة خضعت لتقييم الجودة البرمجية"

    # 4. Capacity
    m = re.match(
        r"(\d+(?:\.\d+)?)h free of (\d+(?:\.\d+)?)h working time in window for a (\d+(?:\.\d+)?)h task", text
    )
    if m:
        return f"سعة عمل متاحة تبلغ {m.group(1)} ساعة من أصل {m.group(2)} ساعة عمل في نافذة الـ Sprint لمهمة تتطلب {m.group(3)} ساعة"
    m = re.match(r"Workload estimate is (.+)", text)
    if m:
        val = m.group(1).lower()
        ar_val = {"certain": "مؤكد", "estimated": "تقديري", "approximate": "تقريبي", "unknown": "غير محدد"}.get(
            val, val
        )
        return f"تقدير عبء العمل: {ar_val}"
    m = re.match(r"(\d+) active in-flight task\(s\) in window \(-([\d.]+) context-switch penalty\)", text)
    if m:
        return f"{m.group(1)} مهمة/مهام نشطة حالياً في نفس النافذة (خصم تعدد المهام -{m.group(2)})"
    m = re.match(
        r"Requires ([\d.]+)h advisory deferral of lower-priority work \(-([\d.]+) preemption penalty\)", text
    )
    if m:
        return f"يتطلب ترحيلاً استشارياً لمقدار {m.group(1)} ساعة من مهام أقل أولوية (خصم إزاحة -{m.group(2)})"
    m = re.match(
        r"In-flight workload risk adjustment \(-([\d.]+) for (\d+) at-risk / (\d+) stale task\(s\)\)", text
    )
    if m:
        return f"تعديل مخاطر المهام الجارية (-{m.group(1)} لوجود {m.group(2)} مهمة حرجة / {m.group(3)} متوقفة)"

    # 5. Complexity fit
    m = re.match(r"Task complexity (\w+); capability level (\w+)", text)
    if m:
        comp_ar = {"low": "منخفض", "medium": "متوسط", "high": "مرتفع", "critical": "حرج"}.get(
            m.group(1).lower(), m.group(1)
        )
        cap_ar = {"low": "مبتدئ", "medium": "متوسط", "high": "متقدم", "critical": "خبير"}.get(
            m.group(2).lower(), m.group(2)
        )
        return f"صعوبة المهمة: {comp_ar}؛ ومستوى قدرة المطور المثبتة: {cap_ar}"
    m = re.match(r"Has delivered (\w+)-complexity work with good quality", text)
    if m:
        comp_ar = {"low": "منخفضة التعقيد", "medium": "متوسطة التعقيد", "high": "عالية التعقيد"}.get(
            m.group(1).lower(), m.group(1)
        )
        return f"أنجز بنجاح أعمالاً {comp_ar} بجودة برمجية عالية معتمدة"
    if text == "No seniority or complexity history":
        return "لا توجد بيانات سابقة عن مستوى الأقدمية أو سوابق التعقيد"

    # 6. Project familiarity
    m = re.match(r"(\d+) completed task\(s\) on this project(, current project member)?", text)
    if m:
        extra = " (وهو عضو نشط في فريق المشروع حالياً)" if m.group(2) else ""
        return f"أنجز {m.group(1)} مهمة/مهام سابقة في هذا المشروع{extra}"
    if text == "Task has no project":
        return "المهمة غير مرتبطة بمشروع محدد"

    # 7. Skills
    m = re.match(
        r"(.+): declared (\d+), (\w+)(?:, last assessed (\d+) months ago)?(?:, effective ([\d.]+))? \(required (\d+), (\w+)\)",
        text,
    )
    if m:
        skill = m.group(1)
        decl = m.group(2)
        v_status = {"verified": "مُعتمد ومُوثق", "self_declared": "مُعلن ذاتياً"}.get(m.group(3), m.group(3))
        req_level = m.group(6)
        kind = {"mandatory": "إلزامي", "optional": "اختياري"}.get(m.group(7), m.group(7))
        eff = f"، والفعلي {m.group(5)}" if m.group(5) else ""
        return f"{skill}: المستوى المُعلن {decl} ({v_status}{eff}) [المطلوب: {req_level}، {kind}]"

    m = re.match(r"(.+): not in profile \(required (\d+), (\w+)\)", text)
    if m:
        skill = m.group(1)
        req_level = m.group(2)
        kind = {"mandatory": "إلزامي", "optional": "اختياري"}.get(m.group(3), m.group(3))
        return f"{skill}: غير مسجلة في ملف الموظف [المطلوب: {req_level}، {kind}]"

    return text


def _reason_summary(excluded: tuple[CandidateEvaluation, ...]) -> str:
    # Number of employees per reason (an employee missing two skills counts once).
    counts = Counter(
        code for e in excluded for code in dict.fromkeys(r.code.value for r in e.exclusion_reasons)
    )
    return ", ".join(f"{code} ({n})" for code, n in counts.most_common())


def _reason_summary_ar(excluded: tuple[CandidateEvaluation, ...]) -> str:
    counts = Counter(
        code for e in excluded for code in dict.fromkeys(r.code.value for r in e.exclusion_reasons)
    )
    return ", ".join(f"{_EXCLUSION_CODE_AR.get(code, code)} ({n})" for code, n in counts.most_common())


def _runner_up_advantages(
    primary: CandidateEvaluation, runner: CandidateEvaluation
) -> list[dict[str, Any]]:
    """Top applicable criteria where the primary match outscores the runner-up."""
    runner_map = {c.criterion: c for c in runner.criteria if c.applicable}
    edges: list[dict[str, Any]] = []
    for c in primary.criteria:
        if not c.applicable:
            continue
        rc = runner_map.get(c.criterion)
        if rc is None:
            continue
        delta = round(c.score_used - rc.score_used, 1)
        if delta >= 3.0:
            edges.append(
                {
                    "criterion": c.criterion,
                    "label_en": _CRITERION_LABEL[c.criterion],
                    "label_ar": _CRITERION_LABEL_AR[c.criterion],
                    "delta": delta,
                    "weighted_delta": round(c.weighted_score - rc.weighted_score, 2),
                }
            )
    edges.sort(key=lambda item: (-float(item["weighted_delta"]), -float(item["delta"])))
    return edges[:2]


def _normalize_workload_items(
    raw: Sequence[ActiveTaskSummary | Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    if not raw:
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        d = item.model_dump(mode="json") if isinstance(item, DomainModel) else dict(item)
        out.append(
            {
                "task_code": d.get("task_code", ""),
                "title": d.get("title", ""),
                "priority": d.get("priority", "medium"),
                "task_status": d.get("task_status", "IN_PROGRESS"),
                "progress_percent": int(d.get("progress_percent", 0) or 0),
                "remaining_hours": _r(float(d["remaining_hours"]))
                if d.get("remaining_hours") is not None
                else None,
                "allocated_hours": _r(float(d["allocated_hours"]))
                if d.get("allocated_hours") is not None
                else None,
                "estimated_hours": _r(float(d["estimated_hours"]))
                if d.get("estimated_hours") is not None
                else None,
                "logged_hours": _r(float(d.get("logged_hours", 0.0) or 0.0)),
                "is_blocked": bool(d.get("is_blocked", False)),
                "is_stale": bool(d.get("is_stale", False)),
                "is_at_risk": bool(d.get("is_at_risk", False)),
            }
        )
    return out


def _normalize_proposed_schedule(
    raw: ProposedSchedule | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if raw is None:
        return None
    d = raw.model_dump(mode="json") if isinstance(raw, DomainModel) else dict(raw)
    if d.get("feasible") is False or d.get("slotting_mode") == "INFEASIBLE":
        return None
    slots_out: list[dict[str, Any]] = []
    for s in d.get("slots") or []:
        sd = s.model_dump(mode="json") if isinstance(s, DomainModel) else dict(s)
        start_val = sd.get("start")
        end_val = sd.get("end")
        start_dt = (
            start_val
            if isinstance(start_val, datetime)
            else (datetime.fromisoformat(str(start_val)) if start_val else None)
        )
        end_dt = (
            end_val
            if isinstance(end_val, datetime)
            else (datetime.fromisoformat(str(end_val)) if end_val else None)
        )
        slots_out.append(
            {
                "slot_index": int(sd.get("slot_index", 0) or 0),
                "task_code": sd.get("task_code", ""),
                "task_title": sd.get("task_title", ""),
                "is_new_task": bool(sd.get("is_new_task", False)),
                "local_date": str(sd.get("local_date", "")),
                "start_local": start_dt.strftime("%H:%M") if start_dt else "",
                "end_local": end_dt.strftime("%H:%M") if end_dt else "",
                "net_hours": _r(float(sd.get("net_hours", 0.0) or 0.0)),
            }
        )
    deferrals_out: list[dict[str, Any]] = []
    for df in d.get("deferral_suggestions") or []:
        dfd = df.model_dump(mode="json") if isinstance(df, DomainModel) else dict(df)
        deferrals_out.append(
            {
                "task_code": dfd.get("task_code", ""),
                "task_title": dfd.get("task_title", ""),
                "current_priority": dfd.get("current_priority", "medium"),
                "deferred_hours": _r(float(dfd.get("deferred_hours", 0.0) or 0.0)),
                "suggested_new_end": str(dfd["suggested_new_end"])
                if dfd.get("suggested_new_end") is not None
                else None,
                "advisory_only": True,
            }
        )
    return {
        "slotting_mode": d.get("slotting_mode", "FREE_SLOTS"),
        "active_wip_before": int(d.get("active_wip_before", 0) or 0),
        "active_wip_after": int(d.get("active_wip_after", 1) or 1),
        "max_concurrent_tasks": int(d.get("max_concurrent_tasks", 3) or 3),
        "total_new_task_hours": _r(float(d.get("total_new_task_hours", 0.0) or 0.0)),
        "remaining_buffer_hours_after": _r(float(d.get("remaining_buffer_hours_after", 0.0) or 0.0)),
        "slots": slots_out,
        "deferral_suggestions": deferrals_out,
    }


def _normalize_team_context(
    raw: Sequence[TeamLoadSummary | Mapping[str, Any]] | Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if not raw:
        return []
    items: list[Any] = (
        ([raw] if "team_name" in raw else list(raw.values()))
        if isinstance(raw, Mapping)
        else list(raw)
    )
    out: list[dict[str, Any]] = []
    for item in items:
        d = item.model_dump(mode="json") if isinstance(item, DomainModel) else dict(item)
        util = d.get("utilization")
        util_pct = round(float(util) * 100.0, 1) if util is not None else None
        out.append(
            {
                "team_name": d.get("team_name", ""),
                "department_name": d.get("department_name"),
                "member_count": int(d.get("member_count", 0) or 0),
                "available_count": int(d.get("available_count", 0) or 0),
                "busy_count": int(d.get("busy_count", 0) or 0),
                "available_work_hours": _r(float(d.get("available_work_hours", 0.0) or 0.0)),
                "committed_hours": _r(float(d.get("committed_hours", 0.0) or 0.0)),
                "free_capacity_hours": _r(float(d.get("free_capacity_hours", 0.0) or 0.0)),
                "utilization": util,
                "utilization_percent": util_pct,
                "is_saturated": bool(d.get("is_saturated", False)),
                "active_tasks_count": int(d.get("active_tasks_count", 0) or 0),
            }
        )
    return out


def _deterministic_explanation_en(
    requirements: TaskRequirements,
    result: EngineResult,
    *,
    current_workload: Sequence[ActiveTaskSummary | Mapping[str, Any]] | None = None,
    proposed_schedule: ProposedSchedule | Mapping[str, Any] | None = None,
    team_context: Sequence[TeamLoadSummary | Mapping[str, Any]] | Mapping[str, Any] | None = None,
) -> str:
    primary = result.primary
    lines: list[str] = []
    if primary is None:
        lines.append(f'No employee satisfies all hard constraints for "{requirements.title}".')
        if result.excluded:
            lines.append(f"- Exclusion reasons: {_reason_summary(result.excluded)}.")
        if "DEADLINE_INFEASIBLE" in result.warnings:
            lines.append(
                f"- The task needs {requirements.estimated_hours:g}h but no employee has that much working time in "
                "the execution window; extend the deadline or split the task."
            )
        for w in result.warnings:
            if w.startswith("NEAREST_MATCH_INSIGHT:"):
                insight = w.split(":", 1)[1]
                lines.append(f"- Smart Advisory: Nearest potential candidate is {insight}.")
        lines.append("- No employee was forced into a recommendation.")
        return "\n".join(lines)

    lines.append(
        f'{primary.full_name} ({primary.employee_code}) is recommended for "{requirements.title}" with a '
        f"suitability score of {primary.suitability_score:.1f}/100 "
        f"(confidence {primary.confidence_level.value.lower()}, data coverage {primary.data_coverage:.0%})."
    )
    if requirements.mandatory_skills:
        lines.append("- Satisfies every mandatory skill requirement.")
    for c in primary.criteria:
        if not c.applicable or not c.evidence:
            continue
        label = _CRITERION_LABEL[c.criterion]
        suffix = "" if c.has_evidence else " (no evidence; neutral default used)"
        lines.append(f"- {label}: {'; '.join(c.evidence)}{suffix}.")
    if primary.similar_past_tasks:
        top_tasks = []
        for m in primary.similar_past_tasks[:2]:
            sim_pct = round(m.similarity_score * 100)
            qual_txt = f", quality {m.quality_score:.0f}" if m.quality_score is not None else ""
            top_tasks.append(f'{m.task_code} "{m.title}" ({sim_pct}% match{qual_txt})')
        lines.append(f"- Related past tasks in profile: {'; '.join(top_tasks)}.")
    lines.append(f"- Availability status in the execution window: {primary.availability_status.value}.")

    cw = _normalize_workload_items(
        current_workload if current_workload is not None else primary.current_workload
    )
    ps = _normalize_proposed_schedule(
        proposed_schedule if proposed_schedule is not None else primary.proposed_schedule
    )
    tc = _normalize_team_context(team_context if team_context is not None else result.team_workloads)
    if cw:
        parts = []
        for t in cw[:3]:
            rem_txt = f", {t['remaining_hours']:.1f}h remaining" if t["remaining_hours"] is not None else ""
            parts.append(f"{t['task_code']} ({t['progress_percent']}% complete{rem_txt})")
        lines.append(f"- Current in-flight workload: {'; '.join(parts)}.")
    if ps:
        new_slots = [s for s in ps["slots"] if s["is_new_task"]]
        if new_slots:
            slot_parts = [
                f"{s['local_date']} {s['start_local']}–{s['end_local']} ({s['net_hours']:.1f}h)"
                for s in new_slots[:4]
            ]
            lines.append(
                f"- Proposed execution schedule ({ps['slotting_mode']}, WIP "
                f"{ps['active_wip_after']}/{ps['max_concurrent_tasks']}): "
                f"{'; '.join(slot_parts)}."
            )
        for df in ps["deferral_suggestions"]:
            lines.append(
                f"- Advisory deferral suggestion: consider shifting {df['deferred_hours']:.1f}h of "
                f"{df['current_priority']}-priority task {df['task_code']} after the current window."
            )
    saturated_teams = [t for t in tc if t["is_saturated"] and t["utilization_percent"] is not None]
    if saturated_teams:
        st = saturated_teams[0]
        lines.append(
            f"- Team load context: {st['team_name']} is at {st['utilization_percent']:.1f}% utilization "
            f"({st['busy_count']}/{st['member_count']} busy)."
        )

    if len(result.ranked) > 1:
        runner = result.ranked[1]
        lines.append(
            f"- Next best eligible candidate: {runner.full_name} ({runner.suitability_score:.1f}/100)."
            + (
                " Scores are close; manager judgement is advised."
                if "CLOSE_CANDIDATES" in result.warnings
                else ""
            )
        )
        edges = _runner_up_advantages(primary, runner)
        if edges:
            parts = [f"{e['label_en']} (+{e['delta']:.1f})" for e in edges]
            lines.append(
                f"- Deciding edge over {runner.full_name}: stronger {' and '.join(parts)}."
            )
    if result.excluded:
        lines.append(f"- {len(result.excluded)} employee(s) excluded: {_reason_summary(result.excluded)}.")
    if primary.missing_information:
        lines.append(f"- Data gaps: {', '.join(primary.missing_information)}.")
    lines.append("- This is a recommendation only; the project manager decides the assignment.")
    return "\n".join(lines)


def _deterministic_explanation_ar(
    requirements: TaskRequirements,
    result: EngineResult,
    *,
    current_workload: Sequence[ActiveTaskSummary | Mapping[str, Any]] | None = None,
    proposed_schedule: ProposedSchedule | Mapping[str, Any] | None = None,
    team_context: Sequence[TeamLoadSummary | Mapping[str, Any]] | Mapping[str, Any] | None = None,
) -> str:
    primary = result.primary
    lines: list[str] = []
    if primary is None:
        lines.append(f'لا يوجد موظف يستوفي كافة الشروط الإلزامية لمهمة "{requirements.title}".')
        if result.excluded:
            lines.append(f"- أسباب الاستبعاد الرئيسية: {_reason_summary_ar(result.excluded)}.")
        if "DEADLINE_INFEASIBLE" in result.warnings:
            lines.append(
                f"- تتطلب المهمة {requirements.estimated_hours:g} ساعة عمل، ولا يتوفر أي مطور لديه هذه الساعات ضمن نافذة الـ Sprint المحددة؛ يُرجى تمديد المهلة أو تجزئة المهمة."
            )
        for w in result.warnings:
            if w.startswith("NEAREST_MATCH_INSIGHT:"):
                insight = w.split(":", 1)[1]
                lines.append(f"- استشارة ذكية للمدير: أقرب مرشح بديل مناسب هو {insight}.")
        lines.append("- لم يتم فرض أي مرشح غير مؤهل حفاظاً على معايير الجودة والتسليم.")
        return "\n".join(lines)

    conf_label = _CONFIDENCE_AR.get(primary.confidence_level.value, primary.confidence_level.value)
    lines.append(
        f'تم ترشيح المطور {primary.full_name} ({primary.employee_code}) لتنفيذ مهمة "{requirements.title}" '
        f"بنسبة ملاءمة وتوافق بلغت {primary.suitability_score:.1f}/100 "
        f"(مستوى الثقة: {conf_label}، اكتمال بيانات التقييم: {primary.data_coverage:.0%})."
    )
    if requirements.mandatory_skills:
        lines.append("- يستوفي جميع المهارات الإلزامية المطلوبة للمهمة بنجاح.")
    for c in primary.criteria:
        if not c.applicable or not c.evidence:
            continue
        label = _CRITERION_LABEL_AR.get(c.criterion, c.criterion.value)
        translated_items = [translate_evidence_ar(ev) for ev in c.evidence]
        suffix = "" if c.has_evidence else " (لا توجد بيانات سابقة؛ تم استخدام التقييم المحايد الافتراضي)"
        lines.append(f"- {label}: {'; '.join(translated_items)}{suffix}.")
    if primary.similar_past_tasks:
        top_tasks_ar = []
        for m in primary.similar_past_tasks[:2]:
            sim_pct = round(m.similarity_score * 100)
            qual_txt = f"، جودة {m.quality_score:.0f}" if m.quality_score is not None else ""
            top_tasks_ar.append(f'{m.task_code} "{m.title}" (تشابه {sim_pct}%{qual_txt})')
        lines.append(f"- المهام السابقة المرتبطة في ملف الموظف: {'؛ '.join(top_tasks_ar)}.")
    avail_status = _AVAILABILITY_STATUS_AR.get(
        primary.availability_status.value, primary.availability_status.value
    )
    lines.append(f"- حالة التوفر في فترة التنفيذ: {avail_status}.")

    cw = _normalize_workload_items(
        current_workload if current_workload is not None else primary.current_workload
    )
    ps = _normalize_proposed_schedule(
        proposed_schedule if proposed_schedule is not None else primary.proposed_schedule
    )
    tc = _normalize_team_context(team_context if team_context is not None else result.team_workloads)
    if cw:
        parts = []
        for t in cw[:3]:
            rem_txt = f"، متبقي {t['remaining_hours']:.1f} ساعة" if t["remaining_hours"] is not None else ""
            parts.append(f"{t['task_code']} (أنجز {t['progress_percent']}%{rem_txt})")
        lines.append(f"- حمل العمل الحالي: {'؛ '.join(parts)}.")
    if ps:
        new_slots = [s for s in ps["slots"] if s["is_new_task"]]
        if new_slots:
            slot_parts = [
                f"{s['local_date']} ({s['net_hours']:.1f} ساعة: {s['start_local']}–{s['end_local']})"
                for s in new_slots[:4]
            ]
            lines.append(
                f"- الجدول الزمني المقترح للتنفيذ (المهام المتزامنة "
                f"{ps['active_wip_after']}/{ps['max_concurrent_tasks']}): "
                f"{'، '.join(slot_parts)}."
            )
        for df in ps["deferral_suggestions"]:
            lines.append(
                f"- توصية استشارية لمدير المشروع: يُقترح ترحيل {df['deferred_hours']:.1f} ساعة من المهمة "
                f"{df['task_code']} إلى ما بعد نافذة التنفيذ الحالية."
            )
    saturated_teams = [t for t in tc if t["is_saturated"] and t["utilization_percent"] is not None]
    if saturated_teams:
        st = saturated_teams[0]
        lines.append(
            f"- حالة ضغط الفريق: فريق {st['team_name']} يعمل بنسبة إشغال {st['utilization_percent']:.1f}% "
            f"({st['busy_count']}/{st['member_count']} مشغولون)."
        )

    if len(result.ranked) > 1:
        runner = result.ranked[1]
        lines.append(
            f"- البديل الأنسب التالي: {runner.full_name} (بنسبة توافق {runner.suitability_score:.1f}/100)."
            + (
                " الفارق بين المرشحين متقارب؛ يُنصح بتقدير مدير المشروع."
                if "CLOSE_CANDIDATES" in result.warnings
                else ""
            )
        )
        edges = _runner_up_advantages(primary, runner)
        if edges:
            parts = [f"{e['label_ar']} (+{e['delta']:.1f})" for e in edges]
            lines.append(
                f"- نقطة التفوق الحاسمة أمام {runner.full_name}: تفوق في {' و'.join(parts)}."
            )
    if result.excluded:
        lines.append(f"- تم استبعاد {len(result.excluded)} موظف(ين): {_reason_summary_ar(result.excluded)}.")
    if primary.missing_information:
        lines.append(f"- فجوات البيانات الإحصائية: {', '.join(primary.missing_information)}.")
    lines.append("- هذا التقرير استرشادي لدعم القرار؛ والاعتماد النهائي يخضع لتقدير مدير المشروع.")
    return "\n".join(lines)


def deterministic_explanation(
    requirements: TaskRequirements,
    result: EngineResult,
    *,
    lang: str | None = None,
    current_workload: Sequence[ActiveTaskSummary | Mapping[str, Any]] | None = None,
    proposed_schedule: ProposedSchedule | Mapping[str, Any] | None = None,
    team_context: Sequence[TeamLoadSummary | Mapping[str, Any]] | Mapping[str, Any] | None = None,
) -> str:
    use_ar = (lang == "ar") or (lang in (None, "auto") and is_arabic(requirements.title))
    if use_ar:
        return _deterministic_explanation_ar(
            requirements,
            result,
            current_workload=current_workload,
            proposed_schedule=proposed_schedule,
            team_context=team_context,
        )
    return _deterministic_explanation_en(
        requirements,
        result,
        current_workload=current_workload,
        proposed_schedule=proposed_schedule,
        team_context=team_context,
    )


def explanation_evidence(
    requirements: TaskRequirements,
    result: EngineResult,
    *,
    research_summary: Mapping[str, Any] | None = None,
    current_workload: Sequence[ActiveTaskSummary | Mapping[str, Any]] | None = None,
    proposed_schedule: ProposedSchedule | Mapping[str, Any] | None = None,
    team_context: Sequence[TeamLoadSummary | Mapping[str, Any]] | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    primary = result.primary
    evidence: dict[str, Any] = {
        "task": {
            "title": requirements.title,
            "estimated_hours": requirements.estimated_hours,
            "complexity": requirements.complexity.value,
            "priority": requirements.priority.value,
            "required_skills": [
                {
                    "skill": s.skill_name,
                    "minimum_level": s.minimum_level,
                    "kind": "mandatory" if s.mandatory else "optional",
                }
                for s in requirements.required_skills
            ],
        },
        "status": result.status.value,
        "warnings": list(result.warnings),
    }
    if primary is not None:
        rec_payload: dict[str, Any] = {
            "name": primary.full_name,
            "employee_code": primary.employee_code,
            "suitability_score": primary.suitability_score,
            "confidence_level": primary.confidence_level.value,
            "availability_status": primary.availability_status.value,
            "available_capacity_hours": primary.available_capacity_hours,
            "data_coverage": primary.data_coverage,
            "criteria": {
                c.criterion.value: {"score": c.score_used, "evidence": list(c.evidence)}
                for c in primary.criteria
                if c.applicable
            },
        }
        cw = _normalize_workload_items(
            current_workload if current_workload is not None else primary.current_workload
        )
        if cw:
            rec_payload["current_workload"] = cw
        ps = _normalize_proposed_schedule(
            proposed_schedule if proposed_schedule is not None else primary.proposed_schedule
        )
        if ps is not None:
            rec_payload["proposed_schedule"] = ps
        if primary.similar_past_tasks:
            rec_payload["similar_past_tasks"] = [
                {
                    "task_code": m.task_code,
                    "title": m.title,
                    "project_name": m.project_name,
                    "similarity_score": m.similarity_score,
                    "similarity_percent": round(m.similarity_score * 100),
                    "matched_skills": list(m.matched_skills),
                    "shared_keywords": list(m.shared_keywords),
                    "quality_score": m.quality_score,
                    "on_time": m.on_time,
                }
                for m in primary.similar_past_tasks
            ]
        evidence["recommended"] = rec_payload
        evidence["alternatives"] = [
            {
                "name": c.full_name,
                "employee_code": c.employee_code,
                "suitability_score": c.suitability_score,
            }
            for c in result.ranked[1:4]
        ]
        if len(result.ranked) > 1:
            evidence["runner_up_advantages"] = [
                {"criterion": e["criterion"].value, "label": e["label_en"], "delta": e["delta"]}
                for e in _runner_up_advantages(primary, result.ranked[1])
            ]
    tc = _normalize_team_context(team_context if team_context is not None else result.team_workloads)
    if tc:
        evidence["team_context"] = tc
    evidence["eligible_count"] = len(result.ranked)
    evidence["excluded_count"] = len(result.excluded)
    evidence["excluded_reasons"] = _reason_summary(result.excluded)
    if result.excluded:
        top_excluded = sorted(
            result.excluded,
            key=lambda c: (
                -(sc.score_used if (sc := c.criterion(Criterion.SKILL_MATCH)) is not None else 0.0),
                c.employee_code,
            ),
        )[:3]
        evidence["notable_excluded"] = [
            {
                "name": c.full_name,
                "employee_code": c.employee_code,
                "availability_status": c.availability_status.value,
                "available_capacity_hours": c.available_capacity_hours,
                "reasons": [r.code.value for r in c.exclusion_reasons],
            }
            for c in top_excluded
        ]
    if research_summary:
        findings = research_summary.get("findings") or []
        risks = research_summary.get("risks") or []
        if findings or risks:
            evidence["research_context"] = {
                "findings": list(findings)[:5],
                "risks": list(risks)[:5],
            }
    return evidence


def is_grounded(text: str, evidence: dict[str, Any], required_name: str | None) -> bool:
    if not text.strip():
        return False
    if required_name and required_name not in text:
        return False
    allowed = {float(n) for n in _NUMBER.findall(json.dumps(evidence, default=str))}
    allowed |= {a * 100 for a in allowed if 0 < a <= 1}  # coverage/rate ratios rendered as percentages
    allowed |= {float(round(a)) for a in allowed} | {round(a, 1) for a in allowed}
    for raw in _NUMBER.findall(text):
        value = float(raw)
        if value <= 6 and value.is_integer():  # list numbering
            continue
        if not any(abs(value - a) <= 0.051 for a in allowed):
            return False
    return True


def generate_explanation(
    requirements: TaskRequirements,
    result: EngineResult,
    llm: LLMProvider | None,
    *,
    use_llm: bool,
    lang: str | None = None,
    research_summary: Mapping[str, Any] | None = None,
    current_workload: Sequence[ActiveTaskSummary | Mapping[str, Any]] | None = None,
    proposed_schedule: ProposedSchedule | Mapping[str, Any] | None = None,
    team_context: Sequence[TeamLoadSummary | Mapping[str, Any]] | Mapping[str, Any] | None = None,
) -> tuple[str, str, list[str]]:
    """Returns (text, source, warnings) where source is 'deterministic' or 'llm'."""
    fallback = deterministic_explanation(
        requirements,
        result,
        lang=lang,
        current_workload=current_workload,
        proposed_schedule=proposed_schedule,
        team_context=team_context,
    )
    if not use_llm or llm is None:
        return fallback, "deterministic", []
    evidence = explanation_evidence(
        requirements,
        result,
        research_summary=research_summary,
        current_workload=current_workload,
        proposed_schedule=proposed_schedule,
        team_context=team_context,
    )
    use_ar = (lang == "ar") or (lang in (None, "auto") and is_arabic(requirements.title))
    target_lang = "ar" if use_ar else "en"
    try:
        text = llm.generate_text(explanation_messages(evidence, lang=target_lang)).value
    except LLMError as exc:
        return fallback, "deterministic", [f"LLM_EXPLANATION_UNAVAILABLE:{exc.code}"]
    primary_name = result.primary.full_name if result.primary else None
    if not is_grounded(text, evidence, primary_name):
        return fallback, "deterministic", ["LLM_EXPLANATION_REJECTED_UNGROUNDED"]
    return text, "llm", []


# ===========================================================================
# Request Context
# ===========================================================================

@dataclass(frozen=True)
class RequestContext:
    """Who is asking, for which tenant. Every service call is scoped to ``company``."""

    company: Company
    actor: str
    role: Role
    request_id: str

# ===========================================================================
# Employee Service
# ===========================================================================

class EmployeeService:
    def __init__(self, uow: UnitOfWork, workforce: WorkforceService, config: ScoringConfig) -> None:
        self.uow = uow
        self.workforce = workforce
        self.config = config

    def list_employees(
        self,
        company: Company,
        *,
        status: EmploymentStatus | None = None,
        department_id: UUID | None = None,
        skill: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Page[Employee]:
        return self.uow.employees.list_employees(
            company.id,
            status=status,
            department_id=department_id,
            skill_name=skill,
            limit=limit,
            offset=offset,
        )

    def get(self, company: Company, employee_id: UUID) -> Employee:
        employee = self.uow.employees.get_employee(company.id, employee_id)
        if employee is None:
            raise NotFoundError("Employee not found")
        return employee

    def get_profile(self, company: Company, employee_id: UUID) -> EmployeeProfile:
        profile = self.uow.employees.get_profiles(company.id, [employee_id]).get(employee_id)
        if profile is None:
            raise NotFoundError("Employee not found")
        return profile

    def update_employee(
        self,
        company: Company,
        employee_id: UUID,
        *,
        full_name: str | None = None,
        job_title: str | None = None,
        experience_years: float | None = None,
        employment_status: EmploymentStatus | None = None,
        email: str | None = None,
    ) -> Employee:
        self.get(company, employee_id)
        emp = self.uow.employees.update_employee(
            company.id,
            employee_id,
            full_name=full_name,
            job_title=job_title,
            experience_years=experience_years,
            employment_status=employment_status,
            email=email,
        )
        self.uow.commit()
        return emp

    def performance(self, company: Company, employee_id: UUID) -> EmployeePerformance:
        self.get(company, employee_id)
        outcomes = self.uow.performance.get_outcomes(company.id, [employee_id]).get(employee_id, [])
        return EmployeePerformance(
            summary=summarize_performance(employee_id, outcomes, self.config.performance),
            outcomes=tuple(outcomes),
        )

    def availability(
        self, company: Company, employee_id: UUID, window: ExecutionWindow, as_of: datetime
    ) -> AvailabilityResult:
        self.get(company, employee_id)
        return self.workforce.availability(company, [employee_id], window, as_of)[employee_id]

    def get_360(
        self, company: Company, employee_id: UUID, *, as_of: datetime, window: ExecutionWindow
    ) -> Employee360:
        profile = self.uow.employees.get_profiles(company.id, [employee_id]).get(employee_id)
        if profile is None:
            raise NotFoundError("Employee not found")
        data, holidays = self.workforce.workforce_data(company, [employee_id], window, as_of)
        wf = data[employee_id]
        availability = self.workforce.calculate(data, window, as_of, holidays)[employee_id]
        outcomes = self.uow.performance.get_outcomes(company.id, [employee_id]).get(employee_id, [])
        weekly = (
            round(
                sum(
                    hours_between(
                        datetime.combine(as_of.date(), d.start_time),
                        datetime.combine(as_of.date(), d.end_time),
                    )
                    - d.break_minutes / 60
                    for d in wf.schedule
                ),
                2,
            )
            if wf.schedule
            else None
        )
        emp_tz = ZoneInfo(wf.timezone)
        today_local = as_of.astimezone(emp_tz).date()
        cutoff_local = today_local - timedelta(days=13)
        epoch = datetime.min.replace(tzinfo=UTC)
        recent_attendance = tuple(
            sorted(
                (r for r in wf.attendance if cutoff_local <= r.work_date <= today_local),
                key=lambda r: (
                    r.work_date,
                    r.check_in.astimezone(UTC) if r.check_in is not None else epoch,
                    r.check_out.astimezone(UTC) if r.check_out is not None else epoch,
                ),
                reverse=True,
            )
        )
        return Employee360(
            profile=profile,
            skill_assessments=tuple(assess_skill(s, as_of, self.config.skills) for s in profile.skills),
            performance=summarize_performance(employee_id, outcomes, self.config.performance),
            project_history=self.uow.performance.get_project_history(company.id, [employee_id]).get(
                employee_id, {}
            ),
            weekly_scheduled_hours=weekly,
            current_assignments=wf.assignments,
            availability=availability,
            recent_attendance=recent_attendance,
        )

# ===========================================================================
# Task Service
# ===========================================================================

def task_input_from_record(task: TaskRecord) -> TaskInput:
    return TaskInput(
        task_id=task.id,
        title=task.title,
        description=task.description,
        project_id=task.project_id,
        sprint_id=task.sprint_id,
        priority=task.priority,
        complexity=task.complexity,
        estimated_hours=task.remaining_estimated_hours or task.estimated_hours,
        planned_start=task.planned_start,
        deadline=task.deadline,
        task_category=task.task_category,
        acceptance_criteria=task.acceptance_criteria,
        required_skills=tuple(
            SkillRequirementInput(
                skill_name=s.skill_name,
                minimum_level=s.minimum_level,
                mandatory=s.mandatory,
                weight=s.weight,
                requires_verification=s.requires_verification,
            )
            for s in task.required_skills
        ),
        required_certifications=task.required_certifications,
        dependencies=tuple(d.task_code for d in task.dependencies),
        restricted_to_team_id=task.restricted_to_team_id,
        requires_project_membership=task.requires_project_membership,
        requirements_source=RequirementSource.TASK_RECORD,
    )


class TaskService:
    def __init__(self, uow: UnitOfWork, analyzer: TaskAnalyzer) -> None:
        self.uow = uow
        self.analyzer = analyzer

    def get(
        self, company: Company, *, task_id: UUID | None = None, task_code: str | None = None
    ) -> TaskRecord:
        task = (
            self.uow.tasks.get_task(company.id, task_id)
            if task_id
            else self.uow.tasks.get_task_by_code(company.id, task_code or "")
        )
        if task is None:
            raise NotFoundError("Task not found")
        return task

    def list(
        self,
        company: Company,
        *,
        status: TaskStatus | None = None,
        project_id: UUID | None = None,
        sprint_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Page[TaskRecord]:
        return self.uow.tasks.list_tasks(
            company.id, status=status, project_id=project_id, sprint_id=sprint_id, limit=limit, offset=offset
        )

    def create(self, company: Company, task_code: str, spec: TaskInput) -> TaskRecord:
        if spec.project_id and not self.uow.tasks.project_exists(company.id, spec.project_id):
            raise InputValidationError("Unknown project_id")
        catalog = {s.name.lower(): s for s in self.uow.tasks.get_skill_catalog(company.id)}
        skills = []
        for req in spec.required_skills:
            skill = catalog.get(req.skill_name.lower())
            if skill is None:
                raise InputValidationError(
                    f"Unknown skill {req.skill_name!r}", details={"skill": req.skill_name}
                )
            skills.append(
                RequiredSkill(
                    skill_id=skill.id,
                    skill_name=skill.name,
                    minimum_level=req.minimum_level,
                    mandatory=req.mandatory,
                    weight=req.weight or (1.0 if req.mandatory else 0.5),
                    requires_verification=req.requires_verification,
                )
            )
        return self.uow.tasks.create_task(
            company.id,
            NewTask(
                task_code=task_code,
                title=spec.title,
                description=spec.description,
                project_id=spec.project_id,
                sprint_id=spec.sprint_id,
                complexity=spec.complexity.value if spec.complexity else None,
                priority=spec.priority.value if spec.priority else None,
                estimated_hours=spec.estimated_hours,
                planned_start=spec.planned_start,
                deadline=spec.deadline,
                task_category=spec.task_category.value if spec.task_category else None,
                acceptance_criteria=spec.acceptance_criteria,
                required_skills=tuple(skills),
                required_certifications=spec.required_certifications,
            ),
        )

    def analyze(self, company: Company, task: TaskInput, *, persist: bool = True) -> TaskAnalysis:
        analysis = self.analyzer.analyze(task, self.uow.tasks.get_skill_catalog(company.id))
        if persist:
            self.uow.recommendations.save_task_analysis(
                company.id, task.task_id, analysis.model_dump(mode="json"), ANALYZER_VERSION
            )
        return analysis

# ===========================================================================
# Workforce Service
# ===========================================================================

ATTENDANCE_LOOKBACK = timedelta(days=14)


class WorkforceService:
    def __init__(
        self, uow: UnitOfWork, calculator: WorkforceCalculator, default_horizon_days: int = 5
    ) -> None:
        self.uow = uow
        self.calculator = calculator
        self.default_horizon_days = default_horizon_days

    def holidays(self, company: Company, start: date, end: date) -> set[date]:
        return {h.holiday_date for h in self.uow.workforce.get_holidays(company.id, start, end)}

    def resolve_window(
        self,
        company: Company,
        as_of: datetime,
        request: ExecutionWindowRequest | None = None,
        *,
        planned_start: datetime | None = None,
        deadline: datetime | None = None,
        sprint_id: UUID | None = None,
    ) -> tuple[ExecutionWindow, list[str]]:
        """Window precedence: explicit request > requested preset > task plan > task sprint > default horizon."""
        holidays = self.holidays(
            company, as_of.date() - timedelta(days=1), as_of.date() + timedelta(days=400)
        )
        sprint = self.uow.tasks.get_sprint(company.id, sprint_id) if sprint_id else None
        if (
            request is not None
            and (request.start or request.deadline)
            and request.preset in (None, WindowPreset.EXPLICIT)
        ):
            return resolve_window(
                WindowPreset.EXPLICIT,
                as_of=as_of,
                company=company,
                holidays=holidays,
                start=request.start,
                end=request.deadline,
            )
        if request is not None and request.preset is not None:
            return resolve_window(
                request.preset,
                as_of=as_of,
                company=company,
                holidays=holidays,
                working_days=request.working_days or self.default_horizon_days,
                sprint=sprint,
                start=request.start or planned_start,
                end=request.deadline or deadline,
            )
        if deadline is not None:
            return resolve_window(
                WindowPreset.TASK_PLANNED,
                as_of=as_of,
                company=company,
                holidays=holidays,
                start=planned_start,
                end=deadline,
            )
        if sprint is not None:
            return resolve_window(
                WindowPreset.CURRENT_SPRINT, as_of=as_of, company=company, holidays=holidays, sprint=sprint
            )
        return resolve_window(
            WindowPreset.NEXT_WORKING_DAYS,
            as_of=as_of,
            company=company,
            holidays=holidays,
            working_days=self.default_horizon_days,
        )

    def workforce_data(
        self, company: Company, employee_ids: list[UUID], window: ExecutionWindow, as_of: datetime
    ) -> tuple[dict[UUID, EmployeeWorkforceData], set[date]]:
        data = self.uow.workforce.get_workforce_data(
            company.id,
            employee_ids,
            window_start=window.start,
            window_end=window.end,
            attendance_since=as_of - ATTENDANCE_LOOKBACK,
        )
        horizon = max(
            [window.end, *(a.planned_end for d in data.values() for a in d.assignments if a.planned_end)]
        )
        holidays = self.holidays(
            company, (as_of - ATTENDANCE_LOOKBACK).date(), horizon.date() + timedelta(days=1)
        )
        return data, holidays

    def availability(
        self, company: Company, employee_ids: list[UUID], window: ExecutionWindow, as_of: datetime
    ) -> dict[UUID, AvailabilityResult]:
        data, holidays = self.workforce_data(company, employee_ids, window, as_of)
        return self.calculate(data, window, as_of, holidays)

    def calculate(
        self,
        data: dict[UUID, EmployeeWorkforceData],
        window: ExecutionWindow,
        as_of: datetime,
        holidays: set[date],
    ) -> dict[UUID, AvailabilityResult]:
        return {
            eid: self.calculator.calculate(d, window, as_of=as_of, holidays=holidays)
            for eid, d in sorted(data.items(), key=lambda kv: str(kv[0]))
        }

    def team_workloads(
        self,
        company: Company,
        window: ExecutionWindow,
        as_of: datetime,
        *,
        team_filter: str | UUID | None = None,
        department_filter: str | None = None,
        min_slot_hours: float = 1.0,
        workload_policy: WorkloadPolicy | None = None,
    ) -> tuple[
        list[TeamLoadSummary],
        dict[UUID, EmployeeWorkloadSnapshot],
        dict[UUID, AvailabilityResult],
        dict[UUID, EmployeeProfile],
    ]:
        teams = self.uow.workforce.list_teams(company.id)
        if department_filter:
            wanted_dept = department_filter.strip().lower()
            teams = [t for t in teams if (t.department_name or "").strip().lower() == wanted_dept]
        if team_filter is not None:
            if isinstance(team_filter, UUID):
                teams = [t for t in teams if t.team_id == team_filter]
            else:
                tf = team_filter.strip()
                try:
                    tf_uid = UUID(tf)
                except ValueError:
                    tf_uid = None
                teams = [
                    t
                    for t in teams
                    if (tf_uid is not None and t.team_id == tf_uid)
                    or t.team_name.strip().lower() == tf.lower()
                ]
        member_ids = sorted({eid for t in teams for eid in t.member_ids}, key=str)
        if not member_ids:
            return [], {}, {}, {}
        profiles = self.uow.employees.get_profiles(company.id, member_ids)
        wf_data, holidays = self.workforce_data(company, member_ids, window, as_of)
        avail = self.calculate(wf_data, window, as_of, holidays)
        scheduler = SlotScheduler(workload_policy or WorkloadPolicy())
        snapshots = {
            eid: scheduler.build_snapshot(
                wf_data[eid],
                avail[eid],
                as_of=as_of,
                company=company,
                profile=profiles.get(eid),
                holidays=holidays,
            )
            for eid in member_ids
            if eid in wf_data and eid in avail
        }
        summaries = [
            summarize_team_load(
                t.team_id,
                t.team_name,
                [avail[eid] for eid in t.member_ids if eid in avail],
                snapshots,
                department_name=t.department_name,
                min_slot_hours=min_slot_hours,
            )
            for t in teams
        ]
        return summaries, snapshots, avail, profiles

# ===========================================================================
# Application DI Container
# ===========================================================================

@dataclass(frozen=True)
class Services:
    uow: UnitOfWork
    workforce: WorkforceService
    employees: EmployeeService
    tasks: TaskService
    engine: RecommendationEngine


class AppContainer:
    def __init__(
        self,
        settings: Settings,
        uow_factory: UnitOfWorkFactory,
        llm: LLMProvider | None,
        config: ScoringConfig | None = None,
        *,
        internal_uow_factory: UnitOfWorkFactory | None = None,
        adapter_kind: str = "native",
        schema_mapping: SchemaMapping | None = None,
    ) -> None:
        self.settings = settings
        # Business-data source (may be an adapted external system).
        self.uow_factory = uow_factory
        # The application's own store (runs, audit, checkpoints). Same as the source when native.
        self.internal_uow_factory = internal_uow_factory or uow_factory
        self.adapter_kind = adapter_kind
        self.schema_mapping = schema_mapping
        self.llm = llm
        if config is not None:
            self.config = config
        else:
            self.config = ScoringConfig(
                workload=WorkloadPolicy(
                    enabled=settings.workload_tracking_enabled,
                    max_concurrent_tasks=settings.max_concurrent_tasks,
                    max_tasks_per_window=max(3, settings.max_concurrent_tasks),
                    allow_advisory_preemption=settings.allow_advisory_preemption,
                )
            )
        self.engine = RecommendationEngine(self.config)
        self.calculator = WorkforceCalculator(
            self.config.availability,
            stale_working_days=self.config.workload.stale_progress_working_days,
        )
        self.analyzer = TaskAnalyzer(
            self.config, llm, accept_llm_estimates=settings.accept_llm_effort_estimates
        )
        # Used inside agent tools: deterministic only, so a tool can never trigger a nested LLM call.
        self.deterministic_analyzer = TaskAnalyzer(self.config, None)
        # Set by the composition root (create_app / scripts / tests): app.agent.AgentRuntime.
        self.agent_runtime: Any = None

    def services(self, uow: UnitOfWork) -> Services:
        workforce = WorkforceService(uow, self.calculator, self.settings.default_horizon_working_days)
        return Services(
            uow=uow,
            workforce=workforce,
            employees=EmployeeService(uow, workforce, self.config),
            tasks=TaskService(uow, self.analyzer),
            engine=self.engine,
        )

# ===========================================================================
# Deterministic Recommendation Pipeline
# ===========================================================================

@dataclass(frozen=True)
class PerformanceData:
    outcomes: dict[UUID, tuple[TaskOutcomeRecord, ...]]
    project_history: dict[UUID, dict[UUID, int]]


@dataclass(frozen=True)
class WorkloadTrackingResult:
    snapshots: dict[UUID, EmployeeWorkloadSnapshot]
    team_workloads: dict[str, TeamLoadSummary]
    slot_feasibility: dict[UUID, ProposedSchedule]
    warnings: tuple[str, ...]


class RecommendationPipeline:
    def __init__(self, services: Services, company: Company) -> None:
        self.s = services
        self.company = company

    def employee_ids(self) -> list[UUID]:
        return self.s.uow.employees.list_employee_ids(self.company.id, active_only=True)

    def profiles(self, ids: list[UUID]) -> dict[UUID, EmployeeProfile]:
        return self.s.uow.employees.get_profiles(self.company.id, ids)

    def workforce(
        self, ids: list[UUID], window: ExecutionWindow, as_of: datetime
    ) -> tuple[dict[UUID, EmployeeWorkforceData], set[date]]:
        return self.s.workforce.workforce_data(self.company, ids, window, as_of)

    def availability(
        self,
        data: dict[UUID, EmployeeWorkforceData],
        window: ExecutionWindow,
        as_of: datetime,
        holidays: set[date],
    ) -> dict[UUID, AvailabilityResult]:
        return self.s.workforce.calculate(data, window, as_of, holidays)

    def performance(self, ids: list[UUID]) -> PerformanceData:
        outcomes = self.s.uow.performance.get_outcomes(self.company.id, ids)
        return PerformanceData(
            outcomes={k: tuple(v) for k, v in outcomes.items()},
            project_history=self.s.uow.performance.get_project_history(self.company.id, ids),
        )

    def track_work(
        self,
        profiles: dict[UUID, EmployeeProfile],
        workforce_data: dict[UUID, EmployeeWorkforceData],
        availability: dict[UUID, AvailabilityResult],
        *,
        as_of: datetime,
        holidays: set[date] | frozenset[date] = frozenset(),
        requirements: TaskRequirements | None = None,
    ) -> WorkloadTrackingResult:
        scheduler = self.s.engine.scheduler
        snapshots: dict[UUID, EmployeeWorkloadSnapshot] = {}
        slot_feasibility: dict[UUID, ProposedSchedule] = {}
        warnings: list[str] = []
        at_risk_total = 0
        stale_total = 0

        for eid in sorted(workforce_data, key=str):
            if eid not in availability:
                continue
            snap = scheduler.build_snapshot(
                workforce_data[eid],
                availability[eid],
                as_of=as_of,
                company=self.company,
                profile=profiles.get(eid),
                holidays=holidays,
            )
            snapshots[eid] = snap
            at_risk_total += snap.at_risk_count
            stale_total += snap.stale_count
            warnings.extend(snap.warnings)
            if requirements is not None:
                slot_feasibility[eid] = scheduler.plan(
                    requirements,
                    workforce_data[eid],
                    availability[eid],
                    as_of=as_of,
                    company=self.company,
                    holidays=holidays,
                )

        team_records = self.s.uow.workforce.list_teams(self.company.id)
        team_summaries: dict[str, TeamLoadSummary] = {}
        if team_records:
            for tr in team_records:
                members_avail = [availability[eid] for eid in tr.member_ids if eid in availability]
                if not members_avail:
                    continue
                summary = summarize_team_load(
                    tr.team_id,
                    tr.team_name,
                    members_avail,
                    snapshots,
                    department_name=tr.department_name,
                    min_slot_hours=scheduler.policy.min_slot_hours,
                )
                key = str(tr.team_id)
                team_summaries[key] = summary
                if summary.is_saturated:
                    warnings.append(f"TEAM_SATURATED:{tr.team_name}")
        else:
            by_team: dict[str, tuple[UUID | None, str | None, list[AvailabilityResult]]] = {}
            for eid, prof in profiles.items():
                if eid not in availability or not prof.employee.team_name:
                    continue
                tname = prof.employee.team_name
                if tname not in by_team:
                    by_team[tname] = (prof.employee.team_id, prof.employee.department_name, [])
                by_team[tname][2].append(availability[eid])
            for tname, (tid, dname, m_avail) in sorted(by_team.items()):
                summary = summarize_team_load(
                    tid,
                    tname,
                    m_avail,
                    snapshots,
                    department_name=dname,
                    min_slot_hours=scheduler.policy.min_slot_hours,
                )
                team_summaries[str(tid or tname)] = summary
                if summary.is_saturated:
                    warnings.append(f"TEAM_SATURATED:{tname}")

        if at_risk_total:
            warnings.append(f"AT_RISK_ACTIVE_TASKS:{at_risk_total}")
        if stale_total:
            warnings.append(f"STALE_ACTIVE_TASKS:{stale_total}")

        return WorkloadTrackingResult(
            snapshots=snapshots,
            team_workloads=team_summaries,
            slot_feasibility=slot_feasibility,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def plan_schedules(
        self,
        requirements: TaskRequirements,
        ranked: Sequence[CandidateEvaluation],
        workforce_data: dict[UUID, EmployeeWorkforceData],
        availability: dict[UUID, AvailabilityResult],
        *,
        as_of: datetime,
        holidays: set[date] | frozenset[date] = frozenset(),
        max_candidates: int = 4,
    ) -> dict[UUID, ProposedSchedule]:
        scheduler = self.s.engine.scheduler
        out: dict[UUID, ProposedSchedule] = {}
        for cand in ranked[:max_candidates]:
            eid = cand.employee_id
            if eid in workforce_data and eid in availability:
                plan = scheduler.plan(
                    requirements,
                    workforce_data[eid],
                    availability[eid],
                    as_of=as_of,
                    company=self.company,
                    holidays=holidays,
                )
                if plan.feasible:
                    out[eid] = plan
            elif eid in availability:
                plan = scheduler.plan_from_availability(requirements, availability[eid])
                if plan.feasible:
                    out[eid] = plan
        return out

    @staticmethod
    def candidates(
        ids: list[UUID],
        profiles: dict[UUID, EmployeeProfile],
        availability: dict[UUID, AvailabilityResult],
        performance: PerformanceData | None,
        *,
        workforce_data: dict[UUID, EmployeeWorkforceData] | None = None,
        snapshots: dict[UUID, EmployeeWorkloadSnapshot] | None = None,
        slot_plans: dict[UUID, ProposedSchedule] | None = None,
    ) -> tuple[CandidateInput, ...]:
        return tuple(
            CandidateInput(
                profile=profiles[eid],
                availability=availability[eid],
                outcomes=performance.outcomes.get(eid, ()) if performance else (),
                project_history=performance.project_history.get(eid, {}) if performance else {},
                workforce_data=workforce_data.get(eid) if workforce_data else None,
                workload_snapshot=snapshots.get(eid) if snapshots else None,
                slot_plan=slot_plans.get(eid) if slot_plans else None,
            )
            for eid in ids
            if eid in profiles and eid in availability
        )

    def eligibility(
        self, requirements: TaskRequirements, candidates: tuple[CandidateInput, ...], as_of: datetime
    ) -> dict[UUID, EligibilityResult]:
        return {
            c.profile.employee.id: self.s.engine.check_eligibility(requirements, c, as_of) for c in candidates
        }

    def rank(
        self,
        requirements: TaskRequirements,
        candidates: tuple[CandidateInput, ...],
        eligibility: dict[UUID, EligibilityResult],
        as_of: datetime,
        *,
        team_workloads: Sequence[TeamLoadSummary] = (),
    ) -> EngineResult:
        engine = self.s.engine
        evaluations = [
            engine.score_candidate(requirements, c, eligibility[c.profile.employee.id], as_of)
            for c in sorted(candidates, key=lambda c: c.profile.employee.employee_code)
        ]
        active = [
            c.availability
            for c in candidates
            if c.profile.employee.employment_status == EmploymentStatus.ACTIVE
        ]
        return engine.rank(requirements, evaluations, active, team_workloads=team_workloads)

    def evaluate(
        self, requirements: TaskRequirements, window: ExecutionWindow, as_of: datetime
    ) -> EngineResult:
        """The complete official evaluation (same steps, same order as the graph)."""
        ids = self.employee_ids()
        profiles = self.profiles(ids)
        data, holidays = self.workforce(ids, window, as_of)
        availability = self.availability(data, window, as_of, holidays)
        if not self.s.engine.config.workload.enabled:
            base = self.candidates(ids, profiles, availability, None)
            eligibility = self.eligibility(requirements, base, as_of)
            perf = self.performance(ids) if any(r.eligible for r in eligibility.values()) else None
            return self.rank(
                requirements, self.candidates(ids, profiles, availability, perf), eligibility, as_of
            )

        tracked = self.track_work(
            profiles,
            data,
            availability,
            as_of=as_of,
            holidays=holidays,
            requirements=requirements,
        )
        base = self.candidates(
            ids,
            profiles,
            availability,
            None,
            workforce_data=data,
            snapshots=tracked.snapshots,
            slot_plans=tracked.slot_feasibility,
        )
        eligibility = self.eligibility(requirements, base, as_of)
        perf = self.performance(ids) if any(r.eligible for r in eligibility.values()) else None
        scored_candidates = self.candidates(
            ids,
            profiles,
            availability,
            perf,
            workforce_data=data,
            snapshots=tracked.snapshots,
            slot_plans=tracked.slot_feasibility,
        )
        return self.rank(
            requirements,
            scored_candidates,
            eligibility,
            as_of,
            team_workloads=tuple(tracked.team_workloads.values()),
        )
