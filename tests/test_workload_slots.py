"""Unit tests for Phases 0, 2, and 3: WorkloadPolicy, progress/risk tracking, TeamLoad, SlotScheduler, and grounding."""

from __future__ import annotations

import itertools
import uuid
from datetime import date, timedelta

import pytest

from app.core import Settings
from app.domain import (
    ALGORITHM_VERSION,
    WORKLOAD_ALGORITHM_VERSION,
    Assignment,
    AssignmentStatus,
    AvailabilityStatus,
    Criterion,
    ExclusionReason,
    RecommendationStatus,
    RemainingEffortBasis,
    ScoringConfig,
    TaskComplexity,
    TaskPriority,
    TaskStatus,
    WorkloadCertainty,
    WorkloadPolicy,
)
from app.engine import (
    AppContainer,
    CandidateInput,
    RecommendationEngine,
    SlotScheduler,
    WorkforceCalculator,
    build_work_blocks,
    deterministic_explanation,
    explanation_evidence,
    generate_explanation,
    is_at_risk,
    is_grounded,
    is_stale,
    resolve_remaining_effort,
    resolve_remaining_effort_details,
    score_capacity,
    subtract_intervals,
    summarize_team_load,
    working_days_between,
)
from app.llm import MockLLMProvider
from tests.helpers import (
    AS_OF,
    COMPANY,
    SUN_THU,
    employee,
    leave,
    local,
    outcome,
    profile,
    requirements,
    skill,
    standard_schedule,
    window,
    workforce,
)

# 3 working days in Sun-Thu calendar: Wed Nov 4, Thu Nov 5, (Fri/Sat weekend), Sun Nov 8 -> 21.0h net.
WED = date(2026, 11, 4)
THU = date(2026, 11, 5)
SUN = date(2026, 11, 8)
W = window(local(WED), local(date(2026, 11, 9)))
BASELINE_FINGERPRINT = "62608022624eaffb"


def _assign(
    code: str = "A-MOB-01",
    *,
    allocated: float | None = 20.0,
    remaining: float | None = None,
    task_remaining: float | None = None,
    task_estimated: float | None = 20.0,
    logged: float = 0.0,
    progress_percent: int | None = None,
    task_progress_percent: int | None = None,
    priority: TaskPriority = TaskPriority.MEDIUM,
    task_status: TaskStatus = TaskStatus.IN_PROGRESS,
    assignment_status: AssignmentStatus = AssignmentStatus.ACTIVE,
    planned_start=None,  # type: ignore[no-untyped-def]
    planned_end=None,  # type: ignore[no-untyped-def]
    deadline=None,  # type: ignore[no-untyped-def]
    is_blocked: bool = False,
    assigned_at=None,  # type: ignore[no-untyped-def]
    started_at=None,  # type: ignore[no-untyped-def]
    last_progress_at=None,  # type: ignore[no-untyped-def]
    latest_timesheet_at=None,  # type: ignore[no-untyped-def]
    assignees: int = 1,
) -> Assignment:
    p_start = local(WED, 9) if planned_start is None else planned_start
    p_end = local(SUN, 17) if planned_end is None else planned_end
    return Assignment(
        id=uuid.uuid5(uuid.NAMESPACE_DNS, f"assign-{code}"),
        task_id=uuid.uuid5(uuid.NAMESPACE_DNS, f"task-{code}"),
        task_code=code,
        task_title=f"Task {code}",
        assignment_status=assignment_status,
        planned_start=p_start,
        planned_end=p_end,
        allocated_hours=allocated,
        remaining_estimated_hours=remaining,
        task_remaining_estimated_hours=task_remaining,
        active_assignee_count=assignees,
        logged_hours=logged,
        task_status=task_status,
        task_priority=priority,
        task_estimated_hours=task_estimated,
        deadline=deadline or p_end,
        progress_percent=progress_percent,
        task_progress_percent=task_progress_percent,
        is_blocked=is_blocked,
        assigned_at=assigned_at,
        started_at=started_at,
        last_progress_at=last_progress_at,
        latest_timesheet_at=latest_timesheet_at,
    )


# ===========================================================================
# Phase 0: Priority Rank, Policy Fingerprint Invariance & Settings Wiring
# ===========================================================================


def test_task_priority_rank_ordering() -> None:
    assert TaskPriority.LOW.rank == 1
    assert TaskPriority.MEDIUM.rank == 2
    assert TaskPriority.HIGH.rank == 3
    assert TaskPriority.URGENT.rank == 4
    assert TaskPriority.LOW.rank < TaskPriority.MEDIUM.rank < TaskPriority.HIGH.rank < TaskPriority.URGENT.rank


def test_scoring_config_fingerprint_and_version_backward_compatibility() -> None:
    default_cfg = ScoringConfig()
    assert default_cfg.workload.enabled is False
    assert default_cfg.algorithm_version == ALGORITHM_VERSION == "sprintmatch-scoring-1.1.0"
    assert default_cfg.fingerprint() == BASELINE_FINGERPRINT

    # Changing inactive workload parameters while enabled=False MUST keep the exact 1.1.0 digest.
    inactive_custom = ScoringConfig(
        workload=WorkloadPolicy(enabled=False, max_concurrent_tasks=2, allow_advisory_preemption=False)
    )
    assert inactive_custom.fingerprint() == BASELINE_FINGERPRINT
    assert inactive_custom.algorithm_version == "sprintmatch-scoring-1.1.0"

    # Enabling workload tracking shifts version to 1.2.0 and includes workload policy in fingerprint.
    enabled_cfg = ScoringConfig(workload=WorkloadPolicy(enabled=True))
    enabled_strict = ScoringConfig(workload=WorkloadPolicy(enabled=True, max_concurrent_tasks=2))
    assert enabled_cfg.algorithm_version == WORKLOAD_ALGORITHM_VERSION == "sprintmatch-scoring-1.2.0"
    assert enabled_cfg.fingerprint() != BASELINE_FINGERPRINT
    assert enabled_cfg.fingerprint() != enabled_strict.fingerprint()


def test_settings_wire_into_app_container_scoring_config() -> None:
    s_off = Settings(_env_file=None, llm_provider="none")  # type: ignore[call-arg]
    c_off = AppContainer(s_off, lambda **_: None, None)  # type: ignore[arg-type, return-value]
    assert c_off.config.workload.enabled is False
    assert c_off.config.fingerprint() == BASELINE_FINGERPRINT

    s_on = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="none",
        workload_tracking_enabled=True,
        max_concurrent_tasks=2,
        allow_advisory_preemption=False,
    )
    c_on = AppContainer(s_on, lambda **_: None, None)  # type: ignore[arg-type, return-value]
    assert c_on.config.workload.enabled is True
    assert c_on.config.workload.max_concurrent_tasks == 2
    assert c_on.config.workload.allow_advisory_preemption is False
    assert c_on.config.algorithm_version == "sprintmatch-scoring-1.2.0"


# ===========================================================================
# Phase 2: Progress Resolution, Divergence, Staleness, Risk & Team Load
# ===========================================================================


def test_resolve_remaining_effort_done_and_progress_percent() -> None:
    done_task = _assign("T-DONE", allocated=16.0, remaining=12.0, task_status=TaskStatus.DONE)
    assert resolve_remaining_effort(done_task) == (
        0.0,
        RemainingEffortBasis.TASK_COMPLETED,
        WorkloadCertainty.CERTAIN,
    )

    pct_100 = _assign("T-100", allocated=16.0, remaining=None, progress_percent=100)
    assert resolve_remaining_effort(pct_100) == (
        0.0,
        RemainingEffortBasis.TASK_COMPLETED,
        WorkloadCertainty.CERTAIN,
    )

    # 80% progress on 20h task -> 4.0h remaining with PROGRESS_PERCENT basis.
    pct_80 = _assign(
        "A-MOB-01",
        allocated=20.0,
        remaining=None,
        progress_percent=80,
        last_progress_at=AS_OF - timedelta(hours=2),
    )
    rem, basis, cert = resolve_remaining_effort(
        pct_80, as_of=AS_OF, working_weekdays=SUN_THU, timezone=COMPANY.timezone
    )
    assert rem == pytest.approx(4.0)
    assert basis == RemainingEffortBasis.PROGRESS_PERCENT
    assert cert == WorkloadCertainty.CERTAIN

    # Stale progress_percent downgrades certainty from CERTAIN to ESTIMATED.
    stale_80 = _assign(
        "A-STALE",
        allocated=20.0,
        remaining=None,
        progress_percent=80,
        last_progress_at=AS_OF - timedelta(days=10),
    )
    _, basis_s, cert_s = resolve_remaining_effort(
        stale_80, as_of=AS_OF, working_weekdays=SUN_THU, timezone=COMPANY.timezone
    )
    assert basis_s == RemainingEffortBasis.PROGRESS_PERCENT
    assert cert_s == WorkloadCertainty.ESTIMATED


def test_progress_estimate_divergence_warning_and_resolution() -> None:
    # Newer progress update (80% of 20h -> 4h) vs outdated remaining_estimated_hours=18h.
    newer_progress = _assign(
        "A-DIV-1",
        allocated=20.0,
        remaining=18.0,
        progress_percent=80,
        assigned_at=AS_OF - timedelta(days=3),
        last_progress_at=AS_OF - timedelta(hours=1),
    )
    res_newer = resolve_remaining_effort_details(newer_progress, as_of=AS_OF)
    assert "PROGRESS_ESTIMATE_DIVERGENCE:A-DIV-1" in res_newer.warnings
    assert res_newer.remaining_hours == pytest.approx(4.0)

    # Without timestamps, conservative max(remaining, derived) is kept.
    no_ts = _assign("A-DIV-2", allocated=20.0, remaining=18.0, progress_percent=80)
    res_conservative = resolve_remaining_effort_details(no_ts, as_of=AS_OF)
    assert "PROGRESS_ESTIMATE_DIVERGENCE:A-DIV-2" in res_conservative.warnings
    assert res_conservative.remaining_hours == pytest.approx(18.0)


def test_staleness_skips_weekends_and_holidays_and_at_risk_math() -> None:
    # AS_OF is Tuesday 2026-11-03 (Sun-Thu workweek: Fri Oct 30 & Sat Oct 31 are weekend).
    # Thursday 2026-10-29 -> Sun Nov 1 (1), Mon Nov 2 (2), Tue Nov 3 (3) = 3 working days -> STALE.
    thu_oct_29 = local(date(2026, 10, 29), 16)
    assert working_days_between(thu_oct_29, AS_OF, SUN_THU, timezone=COMPANY.timezone) == 3

    a_stale = _assign("A-1", remaining=6.0, last_progress_at=thu_oct_29)
    assert is_stale(a_stale, as_of=AS_OF, working_weekdays=SUN_THU, timezone=COMPANY.timezone)

    # If Sunday Nov 1 was a company holiday, only 2 working days elapsed -> NOT stale.
    assert not is_stale(
        a_stale,
        as_of=AS_OF,
        working_weekdays=SUN_THU,
        holidays={date(2026, 11, 1)},
        timezone=COMPANY.timezone,
    )

    # At-risk math: 12h remaining, deadline tomorrow (Wed 17:00 = 7h working time after Tue 10:00 + Tue 6.12h).
    # Let's test exact deficit: due Wed 17:00 from Wed 09:00 -> 7h available, remaining 12h -> 5h deficit.
    calc = WorkforceCalculator()
    tight = _assign(
        "A-TIGHT",
        remaining=18.0,
        planned_start=local(date(2026, 11, 3), 9),
        planned_end=local(WED, 17),
        deadline=local(WED, 17),
    )
    avail = calc.calculate(workforce(assignments=(tight,)), W, as_of=AS_OF)
    assert avail.items[0].is_at_risk is True
    assert avail.items[0].risk_deficit_hours > 0

    blocked = _assign("A-BLK", remaining=2.0, is_blocked=True)
    at_risk_blk, _ = is_at_risk(blocked, 2.0, as_of=AS_OF)
    assert at_risk_blk is True


def test_subtract_intervals_and_free_blocks_conservation() -> None:
    blocks = build_work_blocks(standard_schedule(), COMPANY.timezone, W.start, W.end)
    assert sum(b.net_hours for b in blocks) == pytest.approx(21.0)

    # Subtract Wednesday morning 09:00-13:00 (4 gross hours * 7/8 net_factor = 3.5h net).
    remaining = subtract_intervals(blocks, [(local(WED, 9), local(WED, 13))])
    assert sum(b.net_hours for b in remaining) == pytest.approx(17.5)
    assert remaining[0].start == local(WED, 13).astimezone(remaining[0].start.tzinfo)

    # WorkforceCalculator free_blocks match available_capacity_hours.
    a = _assign("A-MOB-01", allocated=20.0, remaining=None, progress_percent=80)
    avail = WorkforceCalculator().calculate(
        workforce(assignments=(a,), leaves=(leave(local(SUN), local(date(2026, 11, 9))),)),
        W,
        as_of=AS_OF,
    )
    # 14h working (Wed+Thu; Sun on leave) - 4h remaining = 10h free.
    assert avail.available_capacity_hours == pytest.approx(10.0)
    assert sum(b.net_hours for b in avail.free_blocks) == pytest.approx(10.0)


def test_team_load_summary_saturation_and_earliest_slot() -> None:
    calc = WorkforceCalculator()
    e1 = employee("EMP-010")
    e2 = employee("EMP-019")
    wf1 = workforce(e1.id, assignments=(_assign("A-1", allocated=20.0, progress_percent=80),))
    wf2 = workforce(e2.id, assignments=(_assign("A-2", allocated=21.0, remaining=19.0),))
    av1 = calc.calculate(wf1, W, as_of=AS_OF)  # 17h free -> AVAILABLE
    av2 = calc.calculate(wf2, W, as_of=AS_OF)  # 2h free -> BUSY

    scheduler = SlotScheduler()
    snaps = {
        e1.id: scheduler.build_snapshot(wf1, av1, as_of=AS_OF, company=COMPANY),
        e2.id: scheduler.build_snapshot(wf2, av2, as_of=AS_OF, company=COMPANY),
    }
    team_id = uuid.uuid4()
    summary = summarize_team_load(team_id, "Mobile Apps", [av1, av2], snaps, department_name="Frontend & Mobile")
    assert summary.member_count == 2
    assert summary.available_count == 1
    assert summary.busy_count == 1
    assert summary.available_work_hours == pytest.approx(42.0)
    assert summary.committed_hours == pytest.approx(23.0)
    assert summary.free_capacity_hours == pytest.approx(19.0)
    assert summary.active_tasks_count == 2
    assert summary.earliest_free_slot_start is not None

    # Both members busy/partially available -> available_count == 0 -> is_saturated == True.
    wf1_busy = workforce(e1.id, assignments=(_assign("A-1B", allocated=20.0, remaining=16.0),))
    av1_busy = calc.calculate(wf1_busy, W, as_of=AS_OF)
    sat = summarize_team_load(team_id, "Mobile Apps", [av1_busy, av2])
    assert sat.is_saturated is True


# ===========================================================================
# Phase 3: SlotScheduler, WIP Limits, Preemption & Capacity Scoring
# ===========================================================================


def test_slot_scheduler_free_slots_after_near_complete_task() -> None:
    calc = WorkforceCalculator()
    scheduler = SlotScheduler(WorkloadPolicy(enabled=True))
    a_rania = _assign("A-MOB-01", allocated=20.0, remaining=None, progress_percent=80)
    wf = workforce(assignments=(a_rania,))
    avail = calc.calculate(wf, W, as_of=AS_OF)
    req = requirements(hours=10.0)

    plan = scheduler.plan(req, wf, avail, as_of=AS_OF, company=COMPANY)
    assert plan.feasible is True
    assert plan.slotting_mode == "FREE_SLOTS"
    assert plan.active_wip_before == 1
    assert plan.active_wip_after == 2
    assert plan.parallel_wip_after == 1  # starts strictly after A-MOB-01 finishes on Wed afternoon!
    assert plan.total_new_task_hours == pytest.approx(10.0)
    assert plan.deferral_suggestions == ()

    new_slots = [s for s in plan.slots if s.is_new_task]
    old_slots = [s for s in plan.slots if not s.is_new_task]
    assert sum(s.net_hours for s in new_slots) == pytest.approx(10.0)
    assert len(old_slots) == 1 and old_slots[0].net_hours == pytest.approx(4.0)
    # Zero overlap between existing task finishing block and new task slots.
    for os in old_slots:
        for ns in new_slots:
            assert ns.start >= os.end or ns.end <= os.start
            assert W.start <= ns.start < ns.end <= W.end


def test_slot_scheduler_advisory_preemption_and_priority_guards() -> None:
    calc = WorkforceCalculator()
    scheduler = SlotScheduler(WorkloadPolicy(enabled=True))
    # Yasmin: 25h task at 40% complete -> 15h remaining in 21h window -> 6h free (< 10h required).
    a_yasmin = _assign(
        "A-MOB-02",
        allocated=25.0,
        remaining=None,
        progress_percent=40,
        priority=TaskPriority.MEDIUM,
        planned_end=local(date(2026, 11, 11), 17),
        deadline=local(date(2026, 11, 11), 17),
    )
    # Make all 15h fall inside W by setting planned_end to SUN 17:00, with generous deadline next week so not at-risk.
    a_yasmin = a_yasmin.model_copy(update={"planned_end": local(SUN, 17)})
    wf = workforce(assignments=(a_yasmin,))
    avail = calc.calculate(wf, W, as_of=AS_OF)
    assert avail.available_capacity_hours == pytest.approx(6.0)

    # HIGH priority new task (10h) can preempt 4.0h from MEDIUM task A-MOB-02.
    high_req = requirements(hours=10.0).model_copy(update={"priority": TaskPriority.HIGH})
    plan = scheduler.plan(high_req, wf, avail, as_of=AS_OF, company=COMPANY)
    assert plan.feasible is True
    assert plan.slotting_mode == "ADVISORY_PREEMPTION"
    assert plan.free_slot_hours_used == pytest.approx(6.0)
    assert plan.preempted_hours == pytest.approx(4.0)
    assert plan.total_new_task_hours == pytest.approx(10.0)
    assert len(plan.deferral_suggestions) == 1
    deferral = plan.deferral_suggestions[0]
    assert deferral.task_code == "A-MOB-02"
    assert deferral.deferred_hours == pytest.approx(4.0)
    assert deferral.advisory_only is True
    assert deferral.suggested_new_end is not None and deferral.suggested_new_end > W.end

    # Non-overlap invariant across ALL slots in the proposed schedule.
    ordered = sorted(plan.slots, key=lambda s: s.start)
    for prev_s, next_s in itertools.pairwise(ordered):
        assert prev_s.end <= next_s.start

    # MEDIUM priority new task CANNOT preempt MEDIUM active task -> infeasible.
    med_req = high_req.model_copy(update={"priority": TaskPriority.MEDIUM})
    med_plan = scheduler.plan(med_req, wf, avail, as_of=AS_OF, company=COMPANY)
    assert med_plan.feasible is False

    # Blocked active task CANNOT be preempted even by HIGH priority task.
    wf_blocked = workforce(assignments=(a_yasmin.model_copy(update={"is_blocked": True}),))
    avail_blocked = calc.calculate(wf_blocked, W, as_of=AS_OF)
    blk_plan = scheduler.plan(high_req, wf_blocked, avail_blocked, as_of=AS_OF, company=COMPANY)
    assert blk_plan.feasible is False


def test_wip_limit_cap_rejects_fourth_concurrent_task() -> None:
    calc = WorkforceCalculator()
    cfg = ScoringConfig(workload=WorkloadPolicy(enabled=True, max_concurrent_tasks=3))
    eng = RecommendationEngine(cfg)

    three_tasks = (
        _assign("A-1", allocated=4.0, remaining=2.0),
        _assign("A-2", allocated=4.0, remaining=2.0),
        _assign("A-3", allocated=4.0, remaining=2.0),
    )
    emp = employee("EMP-WIP3")
    wf = workforce(emp.id, assignments=three_tasks)
    avail = calc.calculate(wf, W, as_of=AS_OF)
    assert avail.available_capacity_hours == pytest.approx(15.0)  # plenty of hours, but 3 tasks active!

    cand = CandidateInput(
        profile=profile(emp, (skill("Python", 90), skill("FastAPI", 90))),
        availability=avail,
        workforce_data=wf,
    )
    res = eng.evaluate(requirements(hours=4.0), [cand], AS_OF)
    assert res.status == RecommendationStatus.NO_SUITABLE_CANDIDATE
    assert len(res.excluded) == 1
    excl = res.excluded[0].exclusion_reasons[0]
    assert excl.code == ExclusionReason.INSUFFICIENT_AVAILABLE_CAPACITY
    assert excl.details["reason"] == "MAX_CONCURRENT_TASKS_REACHED"
    assert excl.details["active_tasks"] == 3
    assert excl.details["max_concurrent_tasks"] == 3


def test_busy_team_ranking_prefers_free_slots_over_preemption_and_lower_wip() -> None:
    calc = WorkforceCalculator()
    cfg = ScoringConfig(workload=WorkloadPolicy(enabled=True))
    eng_on = RecommendationEngine(cfg)
    eng_off = RecommendationEngine(ScoringConfig(workload=WorkloadPolicy(enabled=False)))

    req = requirements(hours=10.0, complexity=TaskComplexity.HIGH).model_copy(
        update={"priority": TaskPriority.HIGH}
    )

    # Candidate 1 (Rania-like): 80% complete on 20h task -> 4h remaining, 17h free -> FREE_SLOTS.
    e_rania = employee("EMP-010", years=7.0)
    wf_rania = workforce(
        e_rania.id,
        assignments=(_assign("A-MOB-01", allocated=20.0, progress_percent=80, priority=TaskPriority.MEDIUM),),
    )
    av_rania = calc.calculate(wf_rania, W, as_of=AS_OF)

    # Candidate 2 (Yasmin-like): 8h remaining? Wait: make her BUSY in legacy (20h remaining on 25h task -> 1h free)!
    e_yasmin = employee("EMP-019", years=7.0)
    a_yasmin = _assign(
        "A-MOB-02",
        allocated=25.0,
        progress_percent=20,  # 20h remaining -> 1.0h free in 21h window -> BUSY status!
        priority=TaskPriority.MEDIUM,
        planned_end=local(SUN, 17),
        deadline=local(date(2026, 11, 12), 17),
    )
    wf_yasmin = workforce(e_yasmin.id, assignments=(a_yasmin,))
    av_yasmin = calc.calculate(wf_yasmin, W, as_of=AS_OF)
    assert av_yasmin.status == AvailabilityStatus.BUSY

    skills = (skill("Python", 90), skill("FastAPI", 90))
    outs = (outcome(92),) * 4
    c_rania = CandidateInput(
        profile=profile(e_rania, skills), availability=av_rania, outcomes=outs, workforce_data=wf_rania
    )
    c_yasmin = CandidateInput(
        profile=profile(e_yasmin, skills), availability=av_yasmin, outcomes=outs, workforce_data=wf_yasmin
    )

    # Legacy mode (enabled=False): BUSY candidate Yasmin is strictly excluded!
    res_legacy = eng_off.evaluate(req, [c_yasmin], AS_OF)
    assert res_legacy.status == RecommendationStatus.NO_SUITABLE_CANDIDATE
    assert res_legacy.algorithm_version == "sprintmatch-scoring-1.1.0"

    # Workload mode (enabled=True): BOTH are eligible, Rania (FREE_SLOTS) outranks Yasmin (ADVISORY_PREEMPTION)!
    res_on = eng_on.evaluate(req, [c_yasmin, c_rania], AS_OF)
    assert res_on.status == RecommendationStatus.SUCCESS
    assert res_on.algorithm_version == "sprintmatch-scoring-1.2.0"
    assert [c.employee_code for c in res_on.ranked] == ["EMP-010", "EMP-019"]
    assert res_on.ranked[0].proposed_schedule is not None
    assert res_on.ranked[0].proposed_schedule.slotting_mode == "FREE_SLOTS"
    assert res_on.ranked[1].proposed_schedule is not None
    assert res_on.ranked[1].proposed_schedule.slotting_mode == "ADVISORY_PREEMPTION"
    assert (
        res_on.ranked[0].criterion(Criterion.CAPACITY).score_used  # type: ignore[union-attr]
        > res_on.ranked[1].criterion(Criterion.CAPACITY).score_used  # type: ignore[union-attr]
    )

    # Score ordering across WIP=0 > WIP=1 > WIP=2 with identical free hours.
    av_wip0 = calc.calculate(workforce(), W, as_of=AS_OF)
    av_wip1 = calc.calculate(workforce(assignments=(_assign("W1", remaining=2.0),)), W, as_of=AS_OF)
    av_wip2 = calc.calculate(
        workforce(assignments=(_assign("W1", remaining=1.0), _assign("W2", remaining=1.0))),
        W,
        as_of=AS_OF,
    )
    s0 = score_capacity(req, av_wip0, cfg).score_used
    s1 = score_capacity(req, av_wip1, cfg).score_used
    s2 = score_capacity(req, av_wip2, cfg).score_used
    assert s0 > s1 > s2


def test_explanation_grounding_with_progress_percent_slots_and_deferrals() -> None:
    calc = WorkforceCalculator()
    cfg = ScoringConfig(workload=WorkloadPolicy(enabled=True))
    eng = RecommendationEngine(cfg)
    req = requirements(hours=10.0).model_copy(update={"priority": TaskPriority.HIGH})

    emp = employee("EMP-019", years=6.0)
    a_med = _assign(
        "A-MOB-02",
        allocated=25.0,
        progress_percent=40,
        priority=TaskPriority.MEDIUM,
        planned_end=local(SUN, 17),
        deadline=local(date(2026, 11, 12), 17),
    )
    wf = workforce(emp.id, assignments=(a_med,))
    av = calc.calculate(wf, W, as_of=AS_OF)
    team = summarize_team_load(uuid.uuid4(), "Mobile Apps", [av])
    cand = CandidateInput(
        profile=profile(emp, (skill("Python", 92), skill("FastAPI", 88))),
        availability=av,
        outcomes=(outcome(90),) * 4,
        workforce_data=wf,
    )
    ev = eng.score_candidate(req, cand, eng.check_eligibility(req, cand, AS_OF), AS_OF)
    result = eng.rank(req, [ev], [av], team_workloads=[team])

    evidence = explanation_evidence(req, result)
    assert "current_workload" in evidence["recommended"]
    assert "proposed_schedule" in evidence["recommended"]
    assert "team_context" in evidence

    # Deterministic explanations (EN & AR) are 100% grounded against evidence.
    en_text = deterministic_explanation(req, result, lang="en")
    ar_text = deterministic_explanation(req, result, lang="ar")
    assert "40%" in en_text and "4.0h" in en_text
    assert "40%" in ar_text and "4.0" in ar_text
    assert is_grounded(en_text, evidence, emp.full_name)
    assert is_grounded(ar_text, evidence, emp.full_name)

    # LLM explanation citing progress_percent (40%), remaining (15.0h), new task (10.0h), deferred (4.0h) is accepted.
    llm_good = (
        f"{emp.full_name} is at 40% on A-MOB-02 (15.0h remaining of 25.0h) and can deliver the 10.0h task "
        "using 6.0h free capacity plus an advisory 4.0h deferral."
    )
    txt, src, warns = generate_explanation(req, result, MockLLMProvider([llm_good]), use_llm=True)
    assert src == "llm" and txt == llm_good and warns == []

    # Hallucinated numbers (e.g. 87% progress or 33h free) are still rejected.
    llm_bad = f"{emp.full_name} is at 87% progress with 33.0h free."
    _, src_bad, warns_bad = generate_explanation(req, result, MockLLMProvider([llm_bad]), use_llm=True)
    assert src_bad == "deterministic" and warns_bad == ["LLM_EXPLANATION_REJECTED_UNGROUNDED"]
