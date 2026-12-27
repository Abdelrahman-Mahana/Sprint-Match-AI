from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.domain import (
    AvailabilityStatus,
    ConfidenceLevel,
    Criterion,
    DelayReason,
    EmploymentStatus,
    ExclusionReason,
    RecommendationStatus,
    ScoringConfig,
    SkillVerificationStatus,
    TaskComplexity,
)
from app.engine import (
    CandidateInput,
    RecommendationEngine,
    WorkforceCalculator,
    assess_skill,
    skill_requirement_score,
    summarize_performance,
)
from tests.helpers import (
    AS_OF,
    PROJECT_ID,
    assignment,
    employee,
    experience,
    leave,
    local,
    outcome,
    profile,
    requirements,
    skill,
    window,
    workforce,
)

W = window(local(date(2026, 11, 4)), local(date(2026, 11, 9)))  # 21 working hours
engine = RecommendationEngine()
calc = WorkforceCalculator()


def candidate(
    code: str,
    skills,
    *,
    outcomes=(),
    wf_kwargs=None,
    years=5.0,
    history=None,
    experiences=(),
    status=EmploymentStatus.ACTIVE,
) -> CandidateInput:
    emp = employee(code, years=years, status=status)
    wf = workforce(emp.id, status=status, **(wf_kwargs or {}))
    return CandidateInput(
        profile=profile(emp, tuple(skills), experiences=experiences),
        availability=calc.calculate(wf, W, as_of=AS_OF),
        outcomes=tuple(outcomes),
        project_history=history or {},
    )


# skill matching
def test_skill_requirement_score_curve() -> None:
    assert skill_requirement_score(75, 75, 85) == 85
    assert skill_requirement_score(100, 75, 85) == 100
    assert skill_requirement_score(37.5, 75, 85) == pytest.approx(42.5)
    assert skill_requirement_score(0, 75, 85) == 0


def test_effective_level_discounts_unverified_and_stale_skills() -> None:
    cfg = ScoringConfig().skills
    fresh = assess_skill(skill("Python", 80), AS_OF, cfg)
    assert fresh.effective_level == 80 and not fresh.stale
    old = assess_skill(
        skill("Python", 85, SkillVerificationStatus.SELF_DECLARED, assessed=AS_OF - timedelta(days=4 * 365)),
        AS_OF,
        cfg,
    )
    assert old.stale and old.effective_level == pytest.approx(85 * 0.8 * 0.7)
    rejected = assess_skill(skill("Python", 90, SkillVerificationStatus.REJECTED), AS_OF, cfg)
    assert rejected.effective_level == 0


def test_unrelated_skills_do_not_inflate_score() -> None:
    base = candidate("A", [skill("Python", 80), skill("FastAPI", 80)])
    many = candidate(
        "B",
        [
            skill("Python", 80),
            skill("FastAPI", 80),
            skill("React", 95),
            skill("Docker", 95),
            skill("Kubernetes", 95),
        ],
    )
    result = engine.evaluate(requirements(), [base, many], AS_OF)
    a, b = (next(c for c in result.ranked if c.employee_code == code) for code in ("A", "B"))
    assert a.criterion(Criterion.SKILL_MATCH).score_used == b.criterion(Criterion.SKILL_MATCH).score_used


# eligibility
def test_exclusion_reasons_are_explicit() -> None:
    missing = candidate("MISS", [skill("Python", 90)])
    below = candidate("LOW", [skill("Python", 60), skill("FastAPI", 80)])
    busy = candidate(
        "BUSY",
        [skill("Python", 90), skill("FastAPI", 90)],
        wf_kwargs={
            "assignments": (
                assignment(
                    remaining=20,
                    planned_start=local(date(2026, 11, 4), 9),
                    planned_end=local(date(2026, 11, 8), 17),
                ),
            )
        },
    )
    away = candidate(
        "AWAY",
        [skill("Python", 90), skill("FastAPI", 90)],
        wf_kwargs={"leaves": (leave(local(date(2026, 11, 4)), local(date(2026, 11, 9))),)},
    )
    gone = candidate("GONE", [skill("Python", 90), skill("FastAPI", 90)], status=EmploymentStatus.INACTIVE)
    result = engine.evaluate(requirements(), [missing, below, busy, away, gone], AS_OF)
    reasons = {e.employee_code: {r.code for r in e.exclusion_reasons} for e in result.excluded}
    assert reasons["MISS"] == {ExclusionReason.MANDATORY_SKILL_MISSING}
    assert reasons["LOW"] == {ExclusionReason.MANDATORY_SKILL_BELOW_THRESHOLD}
    assert reasons["BUSY"] == {ExclusionReason.INSUFFICIENT_AVAILABLE_CAPACITY}
    assert reasons["AWAY"] == {ExclusionReason.ON_LEAVE_DURING_WINDOW}
    assert reasons["GONE"] == {ExclusionReason.EMPLOYEE_INACTIVE}
    assert result.status == RecommendationStatus.NO_SUITABLE_CANDIDATE
    assert result.primary is None
    assert all(e.suitability_score is None for e in result.excluded)


def test_other_tasks_do_not_disqualify_when_capacity_suffices() -> None:
    c = candidate(
        "OK",
        [skill("Python", 90), skill("FastAPI", 90)],
        wf_kwargs={
            "assignments": (
                assignment(
                    remaining=4,
                    planned_start=local(date(2026, 11, 4), 9),
                    planned_end=local(date(2026, 11, 8), 17),
                ),
            )
        },
    )
    result = engine.evaluate(requirements(), [c], AS_OF)
    assert result.primary is not None and result.primary.available_capacity_hours == 17


def test_requires_verification_and_unknown_availability() -> None:
    req = requirements()
    req = req.model_copy(
        update={
            "required_skills": tuple(
                s.model_copy(update={"requires_verification": True}) for s in req.required_skills
            )
        }
    )
    # 99 * 0.8 (self-declared) = 79.2 >= 75, so only the verification requirement fails.
    unverified = candidate(
        "U", [skill("Python", 99, SkillVerificationStatus.SELF_DECLARED), skill("FastAPI", 90)]
    )
    unknown = candidate("X", [skill("Python", 90), skill("FastAPI", 90)], wf_kwargs={"schedule": ()})
    result = engine.evaluate(req, [unverified, unknown], AS_OF)
    reasons = {e.employee_code: [r.code for r in e.exclusion_reasons] for e in result.excluded}
    assert reasons["U"] == [ExclusionReason.MANDATORY_SKILL_NOT_VERIFIED]
    assert reasons["X"] == [ExclusionReason.AVAILABILITY_UNKNOWN]
    assert ExclusionReason.AVAILABILITY_UNKNOWN.is_data_gap


def test_optional_only_requirements_need_some_coverage() -> None:
    req = requirements(skills=(("Python", 60, False), ("PostgreSQL", 60, False)))
    none = candidate("N", [skill("React", 90)])
    some = candidate("S", [skill("PostgreSQL", 70)])
    result = engine.evaluate(req, [none, some], AS_OF)
    assert [c.employee_code for c in result.ranked] == ["S"]
    assert result.excluded[0].exclusion_reasons[0].code == ExclusionReason.NO_REQUIRED_SKILL_COVERAGE


# performance & missing data
def test_missing_history_uses_neutral_prior_and_lowers_coverage() -> None:
    veteran = candidate(
        "V", [skill("Python", 85), skill("FastAPI", 85)], outcomes=[outcome(80)] * 4, history={PROJECT_ID: 2}
    )
    newbie = candidate("N", [skill("Python", 85), skill("FastAPI", 85)])
    result = engine.evaluate(requirements(), [veteran, newbie], AS_OF)
    n = next(c for c in result.ranked if c.employee_code == "N")
    q = n.criterion(Criterion.QUALITY)
    assert q.raw_score is None and not q.has_evidence
    assert q.score_used == ScoringConfig().performance.neutral_quality_prior  # never zero
    assert "NO_EVIDENCE:QUALITY" in n.missing_information
    v = next(c for c in result.ranked if c.employee_code == "V")
    assert n.data_coverage < v.data_coverage
    assert n.confidence_level in (ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM)


def test_external_delays_excluded_from_reliability() -> None:
    cfg = ScoringConfig().performance
    outs = [
        outcome(on_time=True),
        outcome(on_time=False, delay=DelayReason.EXTERNAL_BLOCKER),
        outcome(on_time=False, delay=DelayReason.EMPLOYEE),
    ]
    s = summarize_performance(employee().id, outs, cfg)
    assert (s.reliability_sample_count, s.on_time_rate, s.excused_delays) == (2, 0.5, 1)


def test_quality_penalizes_rework_and_rejection_and_shrinks_small_samples() -> None:
    cfg = ScoringConfig().performance
    s = summarize_performance(employee().id, [outcome(90, rework=2)], cfg)
    assert s.raw_quality_mean == 70
    rejected = summarize_performance(employee().id, [outcome(90, accepted=False)], cfg)
    assert rejected.raw_quality_mean == cfg.rejected_quality_cap
    one = candidate("ONE", [skill("Python", 85), skill("FastAPI", 85)], outcomes=[outcome(100)])
    q = engine.evaluate(requirements(), [one], AS_OF).ranked[0].criterion(Criterion.QUALITY)
    assert q.score_used == pytest.approx((100 + 3 * 60) / 4)


def test_experience_counts_similar_tasks_and_relevant_years() -> None:
    c = candidate(
        "E",
        [skill("Python", 85), skill("FastAPI", 85)],
        outcomes=[outcome()] * 5 + [outcome(skills=("React",))],
        experiences=(experience(("Python",), 5),),
    )
    e = engine.evaluate(requirements(), [c], AS_OF).ranked[0].criterion(Criterion.EXPERIENCE)
    assert e.details["similar_task_count"] == 5
    assert e.score_used == pytest.approx(100, abs=0.1)


def test_complexity_fit_penalizes_underqualification() -> None:
    junior = candidate("J", [skill("Python", 85), skill("FastAPI", 85)], years=1)
    senior = candidate("S", [skill("Python", 85), skill("FastAPI", 85)], years=6)
    r = engine.evaluate(requirements(complexity=TaskComplexity.HIGH), [junior, senior], AS_OF)
    scores = {c.employee_code: c.criterion(Criterion.COMPLEXITY_FIT).score_used for c in r.ranked}
    assert scores == {"J": 30, "S": 100}


# weighting & ranking
def test_not_applicable_criterion_weight_is_redistributed() -> None:
    c = candidate("A", [skill("Python", 85), skill("FastAPI", 85)])
    r = engine.evaluate(requirements(project_id=None), [c], AS_OF).ranked[0]
    pf = r.criterion(Criterion.PROJECT_FAMILIARITY)
    assert not pf.applicable and pf.weight == 0
    assert sum(x.weight for x in r.criteria) == pytest.approx(1.0)
    assert r.suitability_score == pytest.approx(sum(x.weight * x.score_used for x in r.criteria), abs=0.01)


def test_deterministic_tie_breaking_and_close_candidates() -> None:
    twins = [candidate(code, [skill("Python", 85), skill("FastAPI", 85)]) for code in ("EMP-2", "EMP-1")]
    first = engine.evaluate(requirements(), twins, AS_OF)
    second = engine.evaluate(requirements(), list(reversed(twins)), AS_OF)
    assert [c.employee_code for c in first.ranked] == ["EMP-1", "EMP-2"]
    assert first.model_dump() == second.model_dump()
    assert "CLOSE_CANDIDATES" in first.warnings
    assert [c.rank for c in first.ranked] == [1, 2]


def test_better_candidate_ranks_first_and_success_status() -> None:
    strong = candidate(
        "S", [skill("Python", 95), skill("FastAPI", 92)], outcomes=[outcome(92)] * 5, history={PROJECT_ID: 3}
    )
    ok = candidate("O", [skill("Python", 78), skill("FastAPI", 72)], outcomes=[outcome(70)] * 2)
    result = engine.evaluate(requirements(), [ok, strong], AS_OF)
    assert result.status == RecommendationStatus.SUCCESS
    assert result.primary.employee_code == "S"
    assert result.ranked[0].suitability_score > result.ranked[1].suitability_score
    assert result.primary.availability_status == AvailabilityStatus.AVAILABLE


def test_deadline_infeasible_warning_when_nobody_can_fit_the_effort() -> None:
    c = candidate("A", [skill("Python", 90), skill("FastAPI", 90)])
    result = engine.evaluate(requirements(hours=40), [c], AS_OF)  # window has 21h
    assert result.status == RecommendationStatus.NO_SUITABLE_CANDIDATE
    assert "DEADLINE_INFEASIBLE" in result.warnings


def test_partial_data_status_for_low_coverage_primary() -> None:
    cfg = ScoringConfig(partial_data_coverage_threshold=0.9)
    c = candidate("N", [skill("Python", 85), skill("FastAPI", 85)], years=None)
    result = RecommendationEngine(cfg).evaluate(requirements(), [c], AS_OF)
    assert result.status == RecommendationStatus.PARTIAL_DATA


def test_scoring_config_validation_and_fingerprint() -> None:
    with pytest.raises(ValueError):
        ScoringConfig(weights={Criterion.SKILL_MATCH: 1.0})
    a, b = ScoringConfig(), ScoringConfig(close_candidates_margin=5)
    assert a.fingerprint() == ScoringConfig().fingerprint() != b.fingerprint()


def test_workload_policy_unblocks_busy_candidate_only_when_enabled() -> None:
    from app.domain import TaskPriority, TaskStatus, WorkloadPolicy

    busy_assign = assignment(
        remaining=None,
        allocated=25.0,
        planned_start=local(date(2026, 11, 4), 9),
        planned_end=local(date(2026, 11, 8), 17),
    ).model_copy(
        update={
            "progress_percent": 20,  # 20h remaining -> 1h free in 21h window -> BUSY
            "task_priority": TaskPriority.MEDIUM,
            "task_status": TaskStatus.IN_PROGRESS,
            "deadline": local(date(2026, 11, 12), 17),
        }
    )
    emp = employee("BUSY-1")
    wf = workforce(emp.id, assignments=(busy_assign,))
    cand = CandidateInput(
        profile=profile(emp, (skill("Python", 90), skill("FastAPI", 90))),
        availability=calc.calculate(wf, W, as_of=AS_OF),
        workforce_data=wf,
    )
    assert cand.availability.status == AvailabilityStatus.BUSY

    # Disabled (default): excluded
    assert engine.evaluate(requirements(hours=8), [cand], AS_OF).primary is None

    # Enabled: eligible via ADVISORY_PREEMPTION (HIGH task over MEDIUM active work)
    enabled_engine = RecommendationEngine(ScoringConfig(workload=WorkloadPolicy(enabled=True)))
    res = enabled_engine.evaluate(requirements(hours=8), [cand], AS_OF)
    assert res.primary is not None and res.primary.employee_code == "BUSY-1"
    assert res.primary.proposed_schedule is not None
    assert res.primary.proposed_schedule.slotting_mode == "ADVISORY_PREEMPTION"


def test_multi_signal_past_task_similarity_and_profile_completed_tasks_ranking() -> None:
    import uuid

    from app.domain import CompletedTaskRecord, TaskCategory
    from app.engine import deterministic_explanation, explanation_evidence, is_grounded, match_past_task
    from tests.helpers import SKILL_IDS

    req = requirements(
        skills=(("Python", 75, True), ("FastAPI", 70, True), ("PostgreSQL", 50, False)),
        hours=12,
    ).model_copy(
        update={
            "title": "Build payment refund webhook API",
            "description": "Expose idempotent FastAPI refund webhook endpoint with PostgreSQL persistence",
        }
    )

    # Candidate 1: profile completed task closely matches skills + category + refund/webhook semantics
    close_past = CompletedTaskRecord(
        task_id=uuid.uuid4(),
        task_code="H-PAY-101",
        title="Implement payment refund webhook handler",
        description="Idempotent refund webhook service in FastAPI and PostgreSQL",
        project_name="Payments Gateway",
        task_category=TaskCategory.BACKEND_DEVELOPMENT,
        complexity=TaskComplexity.HIGH,
        required_skill_ids=(SKILL_IDS["Python"], SKILL_IDS["FastAPI"]),
        required_skills=("Python", "FastAPI"),
        quality_score=93.0,
        on_time=True,
        completed_at=AS_OF - timedelta(days=15),
    )
    # Candidate 2: partial skill only, unrelated topic & category
    distant_past = CompletedTaskRecord(
        task_id=uuid.uuid4(),
        task_code="H-HRP-202",
        title="Export annual leave CSV report",
        description="Batch script for HR leave balance archive",
        project_name="HR Portal",
        task_category=TaskCategory.DATA_ENGINEERING,
        complexity=TaskComplexity.LOW,
        required_skill_ids=(SKILL_IDS["Python"],),
        required_skills=("Python",),
        quality_score=85.0,
        on_time=True,
        completed_at=AS_OF - timedelta(days=20),
    )
    # Cross-lingual Arabic past task matching English refund task via bilingual domain concepts + hinted skills
    arabic_past = CompletedTaskRecord(
        task_id=uuid.uuid4(),
        task_code="H-PAY-303",
        title="تطوير واجهة برمجة استرداد المدفوعات مع FastAPI",
        description="معالجة طلبات المرتجعات وحفظها في قاعدة بيانات PostgreSQL",
        project_name="Payments Gateway",
        task_category=TaskCategory.BACKEND_DEVELOPMENT,
        complexity=TaskComplexity.MEDIUM,
        required_skill_ids=(),
        required_skills=(),
        quality_score=91.0,
        on_time=True,
        completed_at=AS_OF - timedelta(days=10),
    )

    m_close = match_past_task(close_past, req)
    m_distant = match_past_task(distant_past, req)
    m_arabic = match_past_task(arabic_past, req)

    assert m_close.similarity_score > m_distant.similarity_score
    assert m_close.similarity_score >= 0.85
    assert "title_semantics" in m_close.match_reasons
    assert {"refund", "webhook"} & set(m_close.shared_keywords)
    assert m_arabic.similarity_score >= 0.5
    assert "FastAPI" in m_arabic.matched_skills

    # Verify profile.completed_tasks (even with empty outcomes=()) drives score_experience & similar_past_tasks
    emp1 = employee("EMP-CLOSE", years=5.0)
    emp2 = employee("EMP-DIST", years=5.0)
    base_skills = (skill("Python", 88), skill("FastAPI", 86), skill("PostgreSQL", 80))
    c1 = CandidateInput(
        profile=profile(emp1, base_skills).model_copy(update={"completed_tasks": (close_past, arabic_past)}),
        availability=calc.calculate(workforce(emp1.id), W, as_of=AS_OF),
        outcomes=(),
    )
    c2 = CandidateInput(
        profile=profile(emp2, base_skills).model_copy(update={"completed_tasks": (distant_past,)}),
        availability=calc.calculate(workforce(emp2.id), W, as_of=AS_OF),
        outcomes=(),
    )
    res = engine.evaluate(req, [c2, c1], AS_OF)
    assert res.primary is not None and res.primary.employee_code == "EMP-CLOSE"
    assert len(res.primary.similar_past_tasks) == 2
    assert res.primary.similar_past_tasks[0].task_code == "H-PAY-101"
    exp1 = res.primary.criterion(Criterion.EXPERIENCE)
    exp2 = res.ranked[1].criterion(Criterion.EXPERIENCE)
    assert exp1 is not None and exp2 is not None and exp1.score_used > exp2.score_used

    # Grounding check on deterministic explanations (EN & AR) when similar_past_tasks are rendered
    ev = explanation_evidence(req, res)
    assert ev["recommended"]["similar_past_tasks"]
    en_txt = deterministic_explanation(req, res, lang="en")
    assert "H-PAY-101" in en_txt and is_grounded(en_txt, ev, emp1.full_name)
    ar_txt = deterministic_explanation(req, res, lang="ar")
    assert "H-PAY-101" in ar_txt and is_grounded(ar_txt, ev, emp1.full_name)
