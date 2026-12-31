"""Native PostgreSQL layer: SQLAlchemy engine/session factories, ORM models, repositories, and Unit of Work."""

from __future__ import annotations

import os
import uuid
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time
from decimal import Decimal
from enum import StrEnum
from types import TracebackType
from typing import Any, Self
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Engine,
    Enum,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    Select,
    SmallInteger,
    String,
    Text,
    Time,
    UniqueConstraint,
    and_,
    create_engine,
    delete,
    exists,
    false,
    func,
    or_,
    select,
    text,
)
from sqlalchemy import (
    exc as sa_exc,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import NullPool

from app.core import (
    ConflictError,
    DataSourceUnavailableError,
    InputValidationError,
    NotFoundError,
    Settings,
)
from app.domain import (
    AgentMode,
    Assignment,
    AssignmentStatus,
    AttendanceRecord,
    AttendanceStatus,
    AuditRepository,
    AvailabilityStatus,
    Commitment,
    Company,
    CompanyRepository,
    CompletedTaskRecord,
    Credential,
    CredentialType,
    Criterion,
    DelayReason,
    DependencyType,
    Employee,
    EmployeeProfile,
    EmployeeRepository,
    EmployeeSkill,
    EmployeeWorkforceData,
    EmploymentStatus,
    ErrorCategory,
    EvaluationSummary,
    EvidenceType,
    ExecutionTraceEntry,
    Experience,
    Holiday,
    LeaveRecord,
    LeaveStatus,
    LeaveType,
    NewTask,
    NewTaskOutcome,
    Page,
    PerformanceEvaluation,
    PerformanceMetricSnapshot,
    PerformanceRepository,
    ProjectMembership,
    ProjectStatus,
    RecommendationRepository,
    RecommendationRunRecord,
    RecommendationStatus,
    RequiredSkill,
    RequirementSource,
    RunErrorRecord,
    ScheduleDay,
    ScheduleSlotRecord,
    Skill,
    SkillEvidence,
    SkillVerificationStatus,
    Sprint,
    SprintStatus,
    StoredRecommendation,
    TaskCategory,
    TaskComplexity,
    TaskDependencyRef,
    TaskOutcomeRecord,
    TaskPriority,
    TaskProgressHistoryEntry,
    TaskProgressUpdateResult,
    TaskRecord,
    TaskRepository,
    TaskStatus,
    TeamRecord,
    ToolExecutionRecord,
    ToolExecutionStatus,
    WorkforceRepository,
)

# ===========================================================================
# SQLAlchemy Engine, Session Factories & ORM Models
# ===========================================================================

# ===========================================================================
# Engine & Session Factory
# ===========================================================================

def normalize_sqlalchemy_url(url: str) -> str:
    """Normalize cloud Postgres URLs (postgres://, postgresql://) to postgresql+psycopg://."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def create_db_engine(settings: Settings, *, url: str | None = None) -> Engine:
    target = normalize_sqlalchemy_url(url or settings.database_url.get_secret_value())
    if target.startswith("sqlite"):
        return create_engine(
            target,
            echo=settings.database_echo,
            pool_pre_ping=True,
            connect_args={"check_same_thread": False},
        )
    is_vercel = bool(os.environ.get("VERCEL"))
    is_pg = "postgresql" in target
    is_pooler = is_pg and (":6543" in target or "pooler.supabase.com" in target)
    pool_kwargs: dict[str, Any] = (
        {"poolclass": NullPool}
        if is_vercel
        else {"pool_size": settings.database_pool_size, "pool_pre_ping": True}
    )
    connect_args: dict[str, Any] = {}
    if is_pg:
        connect_args["connect_timeout"] = settings.database_connect_timeout_seconds
        if is_vercel or is_pooler:
            connect_args["prepare_threshold"] = None
    return create_engine(
        target,
        echo=settings.database_echo,
        **pool_kwargs,
        connect_args=connect_args,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

# ===========================================================================
# ORM Base
# ===========================================================================

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, server_default=text("gen_random_uuid()")
    )


def enum_column(enum_cls: type[StrEnum], name: str) -> Enum:
    """VARCHAR + CHECK constraint storing enum *values* (portable, migration-friendly)."""
    return Enum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=32,
        validate_strings=True,
        values_callable=lambda e: [m.value for m in e],
    )


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

# ===========================================================================
# Organization Models
# ===========================================================================

class CompanyModel(TimestampMixin, Base):
    """Tenant boundary. Every top-level entity references a company."""

    __tablename__ = "companies"

    id: Mapped[uuid.UUID] = uuid_pk()
    code: Mapped[str] = mapped_column(String(20), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    timezone: Mapped[str] = mapped_column(String(64))
    working_weekdays: Mapped[list[int]] = mapped_column(ARRAY(SmallInteger))

    __table_args__ = (
        CheckConstraint("cardinality(working_weekdays) > 0", name="working_weekdays_not_empty"),
    )


class DepartmentModel(Base):
    __tablename__ = "departments"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))

    __table_args__ = (UniqueConstraint("company_id", "name"),)


class TeamModel(Base):
    __tablename__ = "teams"

    id: Mapped[uuid.UUID] = uuid_pk()
    department_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("departments.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(120))

    __table_args__ = (UniqueConstraint("department_id", "name"),)


class CalendarHolidayModel(Base):
    """Company-wide non-working days."""

    __tablename__ = "calendar_holidays"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    holiday_date: Mapped[date] = mapped_column(Date)
    name: Mapped[str] = mapped_column(String(120))

    __table_args__ = (UniqueConstraint("company_id", "holiday_date"),)

# ===========================================================================
# Employee & Skill Models
# ===========================================================================

class EmployeeModel(TimestampMixin, Base):
    """Professional profile only. No protected/sensitive personal attributes are stored by design.

    Weekly capacity is *derived* from ``work_schedule_days`` (single source of truth), not stored here.
    """

    __tablename__ = "employees"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    employee_code: Mapped[str] = mapped_column(String(32))
    full_name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str | None] = mapped_column(String(254))
    job_title: Mapped[str] = mapped_column(String(120))
    department_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("departments.id", ondelete="SET NULL"))
    team_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("teams.id", ondelete="SET NULL"), index=True)
    hire_date: Mapped[date | None] = mapped_column(Date)
    experience_years: Mapped[float | None] = mapped_column(Numeric(4, 1))
    employment_status: Mapped[EmploymentStatus] = mapped_column(
        enum_column(EmploymentStatus, "employment_status")
    )
    timezone: Mapped[str] = mapped_column(String(64))

    __table_args__ = (
        UniqueConstraint("company_id", "employee_code"),
        UniqueConstraint("company_id", "email"),
        CheckConstraint(
            "experience_years IS NULL OR experience_years >= 0", name="experience_years_non_negative"
        ),
        Index("ix_employees_company_status", "company_id", "employment_status"),
        Index("ix_employees_department", "department_id"),
    )


class SkillModel(Base):
    __tablename__ = "skills"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(100))
    category: Mapped[str] = mapped_column(String(60))
    description: Mapped[str | None] = mapped_column(Text)
    aliases: Mapped[list[str]] = mapped_column(ARRAY(String(60)), server_default="{}")

    __table_args__ = (UniqueConstraint("company_id", "name"),)


class EmployeeSkillModel(Base):
    __tablename__ = "employee_skills"

    id: Mapped[uuid.UUID] = uuid_pk()
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"))
    skill_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("skills.id", ondelete="CASCADE"), index=True)
    proficiency_level: Mapped[int] = mapped_column(SmallInteger)
    verification_status: Mapped[SkillVerificationStatus] = mapped_column(
        enum_column(SkillVerificationStatus, "skill_verification_status")
    )
    verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_assessed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        UniqueConstraint("employee_id", "skill_id"),
        CheckConstraint("proficiency_level BETWEEN 0 AND 100", name="proficiency_range"),
        CheckConstraint(
            "verification_status <> 'VERIFIED' OR verified_at IS NOT NULL", name="verified_requires_timestamp"
        ),
    )


class EmployeeSkillEvidenceModel(Base):
    __tablename__ = "employee_skill_evidence"

    id: Mapped[uuid.UUID] = uuid_pk()
    employee_skill_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("employee_skills.id", ondelete="CASCADE"), index=True
    )
    evidence_type: Mapped[EvidenceType] = mapped_column(enum_column(EvidenceType, "evidence_type"))
    project_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("projects.id", ondelete="SET NULL"))
    task_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("tasks.id", ondelete="SET NULL"))
    verification_status: Mapped[SkillVerificationStatus] = mapped_column(
        enum_column(SkillVerificationStatus, "evidence_verification_status")
    )
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EmployeeExperienceModel(Base):
    __tablename__ = "employee_experiences"

    id: Mapped[uuid.UUID] = uuid_pk()
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"), index=True)
    organization_or_project: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(120))
    description: Mapped[str | None] = mapped_column(Text)
    relevant_start_date: Mapped[date] = mapped_column(Date)
    relevant_end_date: Mapped[date | None] = mapped_column(Date)

    __table_args__ = (
        CheckConstraint(
            "relevant_end_date IS NULL OR relevant_end_date >= relevant_start_date", name="experience_dates"
        ),
    )


class EmployeeExperienceSkillModel(Base):
    """Normalized 'technologies' of an experience record."""

    __tablename__ = "employee_experience_skills"

    experience_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("employee_experiences.id", ondelete="CASCADE"), primary_key=True
    )
    skill_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True)


class EmployeeCredentialModel(Base):
    """Certifications and trainings."""

    __tablename__ = "employee_credentials"

    id: Mapped[uuid.UUID] = uuid_pk()
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    issuer: Mapped[str | None] = mapped_column(String(200))
    credential_type: Mapped[CredentialType] = mapped_column(enum_column(CredentialType, "credential_type"))
    skill_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("skills.id", ondelete="SET NULL"))
    issued_at: Mapped[date | None] = mapped_column(Date)
    expires_at: Mapped[date | None] = mapped_column(Date)
    verification_status: Mapped[SkillVerificationStatus] = mapped_column(
        enum_column(SkillVerificationStatus, "credential_verification_status")
    )

    __table_args__ = (
        CheckConstraint(
            "expires_at IS NULL OR issued_at IS NULL OR expires_at > issued_at", name="credential_dates"
        ),
    )

# ===========================================================================
# Project & Task Models
# ===========================================================================

class ProjectModel(TimestampMixin, Base):
    __tablename__ = "projects"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    code: Mapped[str] = mapped_column(String(20))
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    status: Mapped[ProjectStatus] = mapped_column(enum_column(ProjectStatus, "project_status"))
    project_manager_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("employees.id", ondelete="SET NULL")
    )

    __table_args__ = (UniqueConstraint("company_id", "code"),)


class ProjectMemberModel(Base):
    __tablename__ = "project_members"

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True
    )
    employee_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("employees.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    role: Mapped[str] = mapped_column(String(60))


class SprintModel(Base):
    __tablename__ = "sprints"

    id: Mapped[uuid.UUID] = uuid_pk()
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    goal: Mapped[str | None] = mapped_column(Text)
    start_date: Mapped[date] = mapped_column(Date)
    end_date: Mapped[date] = mapped_column(Date)
    status: Mapped[SprintStatus] = mapped_column(enum_column(SprintStatus, "sprint_status"))

    __table_args__ = (
        UniqueConstraint("project_id", "name"),
        CheckConstraint("end_date >= start_date", name="sprint_dates"),
    )


class TaskModel(TimestampMixin, Base):
    """A Scrum task.

    ``remaining_estimated_hours`` is the task-level aggregate. Per-employee remaining effort lives on
    ``task_assignments`` and is authoritative for workload (see docs/SCORING.md, workload rules).
    """

    __tablename__ = "tasks"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    task_code: Mapped[str] = mapped_column(String(32))
    project_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("projects.id", ondelete="SET NULL"))
    sprint_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("sprints.id", ondelete="SET NULL"), index=True
    )
    title: Mapped[str] = mapped_column(String(300))
    description: Mapped[str | None] = mapped_column(Text)
    acceptance_criteria: Mapped[str | None] = mapped_column(Text)
    complexity: Mapped[TaskComplexity | None] = mapped_column(enum_column(TaskComplexity, "task_complexity"))
    priority: Mapped[TaskPriority | None] = mapped_column(enum_column(TaskPriority, "task_priority"))
    status: Mapped[TaskStatus] = mapped_column(enum_column(TaskStatus, "task_status"))
    estimated_hours: Mapped[float | None] = mapped_column(Numeric(7, 2))
    remaining_estimated_hours: Mapped[float | None] = mapped_column(Numeric(7, 2))
    planned_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    task_category: Mapped[TaskCategory | None] = mapped_column(
        enum_column(TaskCategory, "task_category"), nullable=True
    )
    restricted_to_team_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("teams.id", ondelete="SET NULL")
    )
    requires_project_membership: Mapped[bool] = mapped_column(Boolean, server_default=false())
    # Hard constraint: names of certifications an assignee must hold (valid, not rejected) - see eligibility.
    required_certifications: Mapped[list[str]] = mapped_column(ARRAY(String(120)), server_default="{}")
    progress_percent: Mapped[int] = mapped_column(SmallInteger, default=0, server_default="0")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_progress_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    is_blocked: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    blocker_reason: Mapped[str | None] = mapped_column(String(500))

    __table_args__ = (
        UniqueConstraint("company_id", "task_code"),
        CheckConstraint("estimated_hours IS NULL OR estimated_hours > 0", name="estimated_hours_positive"),
        CheckConstraint(
            "remaining_estimated_hours IS NULL OR remaining_estimated_hours >= 0",
            name="remaining_non_negative",
        ),
        CheckConstraint(
            "deadline IS NULL OR planned_start IS NULL OR deadline > planned_start", name="task_dates"
        ),
        CheckConstraint("progress_percent BETWEEN 0 AND 100", name="progress_percent_range"),
        Index("ix_tasks_company_status", "company_id", "status"),
        Index("ix_tasks_project", "project_id"),
    )


class TaskRequiredSkillModel(Base):
    __tablename__ = "task_required_skills"

    id: Mapped[uuid.UUID] = uuid_pk()
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"))
    skill_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("skills.id", ondelete="CASCADE"), index=True)
    minimum_level: Mapped[int] = mapped_column(SmallInteger)
    is_mandatory: Mapped[bool] = mapped_column(Boolean)
    requires_verification: Mapped[bool] = mapped_column(Boolean, server_default=false())
    weight: Mapped[float] = mapped_column(Numeric(4, 2), server_default="1.0")

    __table_args__ = (
        UniqueConstraint("task_id", "skill_id"),
        CheckConstraint("minimum_level BETWEEN 0 AND 100", name="minimum_level_range"),
        CheckConstraint("weight > 0", name="weight_positive"),
    )


class TaskDependencyModel(Base):
    """``task_id`` depends on ``depends_on_task_id`` (informational for recommendations, never a score input)."""

    __tablename__ = "task_dependencies"

    id: Mapped[uuid.UUID] = uuid_pk()
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), index=True)
    depends_on_task_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tasks.id", ondelete="CASCADE"), index=True
    )
    dependency_type: Mapped[DependencyType] = mapped_column(enum_column(DependencyType, "dependency_type"))

    __table_args__ = (
        UniqueConstraint("task_id", "depends_on_task_id"),
        CheckConstraint("task_id <> depends_on_task_id", name="no_self_dependency"),
    )

# ===========================================================================
# Workforce & Schedule Models
# ===========================================================================

class WorkScheduleDayModel(Base):
    """Recurring weekly schedule. Times are interpreted in the employee's timezone (employees.timezone)."""

    __tablename__ = "work_schedule_days"

    id: Mapped[uuid.UUID] = uuid_pk()
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"))
    weekday: Mapped[int] = mapped_column(SmallInteger)  # Monday=0 ... Sunday=6
    start_time: Mapped[time] = mapped_column(Time)
    end_time: Mapped[time] = mapped_column(Time)
    break_minutes: Mapped[int] = mapped_column(SmallInteger, server_default="0")

    __table_args__ = (
        UniqueConstraint("employee_id", "weekday"),
        CheckConstraint("weekday BETWEEN 0 AND 6", name="weekday_range"),
        CheckConstraint("break_minutes BETWEEN 0 AND 240", name="break_range"),
        CheckConstraint("start_time <> end_time", name="non_empty_shift"),
    )


class AttendanceRecordModel(Base):
    __tablename__ = "attendance_records"

    id: Mapped[uuid.UUID] = uuid_pk()
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"))
    work_date: Mapped[date] = mapped_column(Date)
    check_in: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    check_out: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attendance_status: Mapped[AttendanceStatus] = mapped_column(
        enum_column(AttendanceStatus, "attendance_status")
    )

    __table_args__ = (
        UniqueConstraint("employee_id", "work_date"),
        CheckConstraint("check_out IS NULL OR check_in IS NOT NULL", name="checkout_requires_checkin"),
        CheckConstraint("check_out IS NULL OR check_out > check_in", name="checkout_after_checkin"),
        CheckConstraint(
            "attendance_status NOT IN ('PRESENT','REMOTE') OR check_in IS NOT NULL",
            name="present_requires_checkin",
        ),
    )


class LeaveRecordModel(Base):
    __tablename__ = "leave_records"

    id: Mapped[uuid.UUID] = uuid_pk()
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"))
    leave_type: Mapped[LeaveType] = mapped_column(enum_column(LeaveType, "leave_type"))
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[LeaveStatus] = mapped_column(enum_column(LeaveStatus, "leave_status"))

    __table_args__ = (
        CheckConstraint("end_at > start_at", name="leave_dates"),
        Index("ix_leave_records_employee_period", "employee_id", "start_at", "end_at"),
    )


class TaskAssignmentModel(Base):
    """Employee-level allocation of a task. ``remaining_estimated_hours`` here is per employee."""

    __tablename__ = "task_assignments"

    id: Mapped[uuid.UUID] = uuid_pk()
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"))
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"))
    assignment_status: Mapped[AssignmentStatus] = mapped_column(
        enum_column(AssignmentStatus, "assignment_status")
    )
    planned_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    planned_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    allocated_hours: Mapped[float | None] = mapped_column(Numeric(7, 2))
    remaining_estimated_hours: Mapped[float | None] = mapped_column(Numeric(7, 2))
    assigned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    progress_percent: Mapped[int | None] = mapped_column(SmallInteger)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_progress_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        UniqueConstraint("task_id", "employee_id"),
        CheckConstraint("allocated_hours IS NULL OR allocated_hours >= 0", name="allocated_non_negative"),
        CheckConstraint(
            "remaining_estimated_hours IS NULL OR remaining_estimated_hours >= 0",
            name="remaining_non_negative",
        ),
        CheckConstraint(
            "planned_end IS NULL OR planned_start IS NULL OR planned_end > planned_start",
            name="assignment_dates",
        ),
        CheckConstraint(
            "progress_percent IS NULL OR progress_percent BETWEEN 0 AND 100",
            name="progress_percent_range",
        ),
        Index("ix_task_assignments_employee_status", "employee_id", "assignment_status"),
    )


class TaskScheduleSlotModel(Base):
    """Scheduled execution time slot for one employee's task assignment."""

    __tablename__ = "task_schedule_slots"

    id: Mapped[uuid.UUID] = uuid_pk()
    assignment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("task_assignments.id", ondelete="CASCADE"), index=True
    )
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), index=True)
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"))
    slot_index: Mapped[int] = mapped_column(SmallInteger, default=0, server_default="0")
    slot_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    slot_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    net_hours: Mapped[float] = mapped_column(Numeric(6, 2))
    slot_status: Mapped[str] = mapped_column(String(24), default="PLANNED", server_default="PLANNED")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        CheckConstraint("slot_end > slot_start", name="window"),
        CheckConstraint("net_hours > 0", name="hours_pos"),
        CheckConstraint("slot_index >= 0", name="idx"),
        UniqueConstraint("assignment_id", "slot_index"),
        Index("ix_task_schedule_slots_emp_window", "employee_id", "slot_start", "slot_end"),
    )


class TaskProgressHistoryModel(Base):
    """Append-only audit trail of task status and completion progress updates."""

    __tablename__ = "task_progress_history"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("companies.id", ondelete="CASCADE"), index=True
    )
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"))
    assignment_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("task_assignments.id", ondelete="SET NULL")
    )
    employee_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("employees.id", ondelete="SET NULL")
    )
    recorded_by: Mapped[str] = mapped_column(String(120))
    previous_status: Mapped[str | None] = mapped_column(String(32))
    new_status: Mapped[str] = mapped_column(String(32))
    previous_progress_percent: Mapped[int | None] = mapped_column(SmallInteger)
    new_progress_percent: Mapped[int] = mapped_column(SmallInteger)
    remaining_estimated_hours: Mapped[float | None] = mapped_column(Numeric(7, 2))
    logged_hours_delta: Mapped[float] = mapped_column(Numeric(5, 2), default=0.0, server_default="0")
    is_blocked: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    note: Mapped[str | None] = mapped_column(Text)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        CheckConstraint("new_progress_percent BETWEEN 0 AND 100", name="new_pct"),
        Index("ix_task_progress_history_task_time", "task_id", "recorded_at"),
    )


class TimesheetEntryModel(Base):
    """Historical time consumption. Never interpreted as remaining work."""

    __tablename__ = "timesheet_entries"

    id: Mapped[uuid.UUID] = uuid_pk()
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"))
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"))
    entry_date: Mapped[date] = mapped_column(Date)
    hours: Mapped[float] = mapped_column(Numeric(5, 2))
    description: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        CheckConstraint("hours > 0 AND hours <= 24", name="hours_range"),
        Index("ix_timesheet_entries_employee_task", "employee_id", "task_id"),
    )


class EmployeeCommitmentModel(Base):
    """Other known commitments that consume capacity (support rotation, release duty, training)."""

    __tablename__ = "employee_commitments"

    id: Mapped[uuid.UUID] = uuid_pk()
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(200))
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    hours: Mapped[float] = mapped_column(Numeric(6, 2))

    __table_args__ = (
        CheckConstraint("end_at > start_at", name="commitment_dates"),
        CheckConstraint("hours >= 0", name="commitment_hours_non_negative"),
        Index("ix_employee_commitments_employee_period", "employee_id", "start_at", "end_at"),
    )

# ===========================================================================
# Performance Models
# ===========================================================================

class TaskOutcomeModel(Base):
    """Reviewed, task-related evidence of performance. The only source for quality/reliability scores."""

    __tablename__ = "task_outcomes"

    id: Mapped[uuid.UUID] = uuid_pk()
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"))
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"), index=True)
    quality_score: Mapped[float | None] = mapped_column(Numeric(5, 2))
    accepted: Mapped[bool | None] = mapped_column(Boolean)
    rework_count: Mapped[int] = mapped_column(SmallInteger, server_default="0")
    on_time: Mapped[bool | None] = mapped_column(Boolean)
    delay_reason: Mapped[DelayReason | None] = mapped_column(
        enum_column(DelayReason, "delay_reason"), nullable=True
    )
    blocker_hours: Mapped[float] = mapped_column(Numeric(6, 2), server_default="0")
    reviewer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("employees.id", ondelete="SET NULL"))
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        UniqueConstraint("task_id", "employee_id"),
        CheckConstraint("quality_score IS NULL OR quality_score BETWEEN 0 AND 100", name="quality_range"),
        CheckConstraint("rework_count >= 0", name="rework_non_negative"),
        CheckConstraint("blocker_hours >= 0", name="blocker_non_negative"),
        CheckConstraint("reviewer_id IS NULL OR reviewer_id <> employee_id", name="no_self_review"),
    )


class PerformanceEvaluationModel(Base):
    """Periodic, work-related technical review of an employee (e.g. per sprint), written by a reviewer.

    Informational context for the Employee 360 view and the research agent. Not a scoring input: scores use
    reviewed ``task_outcomes`` only (task-specific evidence). Contains no HR/compensation data.
    """

    __tablename__ = "performance_evaluations"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"), index=True)
    sprint_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("sprints.id", ondelete="SET NULL"))
    reviewer_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("employees.id", ondelete="SET NULL"))
    period_start: Mapped[date] = mapped_column(Date)
    period_end: Mapped[date] = mapped_column(Date)
    technical_quality: Mapped[float | None] = mapped_column(Numeric(5, 2))
    delivery: Mapped[float | None] = mapped_column(Numeric(5, 2))
    collaboration: Mapped[float | None] = mapped_column(Numeric(5, 2))
    summary: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        UniqueConstraint("employee_id", "period_start", "period_end"),
        CheckConstraint("period_end >= period_start", name="period_order"),
        CheckConstraint(
            "(technical_quality IS NULL OR technical_quality BETWEEN 0 AND 100)"
            " AND (delivery IS NULL OR delivery BETWEEN 0 AND 100)"
            " AND (collaboration IS NULL OR collaboration BETWEEN 0 AND 100)",
            name="ratings_range",
        ),
        CheckConstraint("reviewer_id IS NULL OR reviewer_id <> employee_id", name="no_self_evaluation"),
    )


class PerformanceMetricModel(Base):
    """Historical snapshot of a delivery metric for one employee and period (trend reporting).

    Snapshots record what a metric *was* at the end of a period; the recommendation engine always recomputes
    from ``task_outcomes`` and never reads these rows. ``sample_size`` is the number of reviewed outcomes.
    """

    __tablename__ = "performance_metrics"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"))
    metric: Mapped[str] = mapped_column(String(40))
    period_start: Mapped[date] = mapped_column(Date)
    period_end: Mapped[date] = mapped_column(Date)
    value: Mapped[float | None] = mapped_column(Numeric(7, 2))
    sample_size: Mapped[int] = mapped_column(Integer)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        UniqueConstraint("employee_id", "metric", "period_start", "period_end"),
        CheckConstraint(
            "metric IN ('avg_quality', 'on_time_rate', 'acceptance_rate', 'rework_rate', 'tasks_completed')",
            name="metric_name",
        ),
        CheckConstraint("sample_size >= 0", name="sample_non_negative"),
        CheckConstraint("period_end >= period_start", name="period_order"),
        Index("ix_performance_metrics_employee_period", "employee_id", "period_end"),
    )

# ===========================================================================
# AI Agent & Recommendation Models
# ===========================================================================

class TaskAnalysisModel(Base):
    __tablename__ = "task_analyses"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    task_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("tasks.id", ondelete="SET NULL"), index=True)
    analyzer_version: Mapped[str] = mapped_column(String(40))
    analysis: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RecommendationRunModel(Base):
    """One execution of the recommendation workflow.

    ``result_snapshot`` is the immutable API response as returned at generation time (audit artifact);
    candidates and score components are additionally normalized for querying and evaluation.
    """

    __tablename__ = "recommendation_runs"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    task_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("tasks.id", ondelete="SET NULL"))
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[RecommendationStatus] = mapped_column(
        enum_column(RecommendationStatus, "recommendation_status")
    )
    requested_by: Mapped[str] = mapped_column(String(120))
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    request_payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    task_analysis: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    algorithm_version: Mapped[str] = mapped_column(String(40))
    scoring_config_fingerprint: Mapped[str | None] = mapped_column(String(32))
    prompt_version: Mapped[str | None] = mapped_column(String(40))
    llm_provider: Mapped[str | None] = mapped_column(String(40))
    llm_model: Mapped[str | None] = mapped_column(String(120))
    primary_employee_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("employees.id", ondelete="SET NULL")
    )
    data_coverage: Mapped[float | None] = mapped_column(Numeric(5, 4))
    explanation: Mapped[str | None] = mapped_column(Text)
    explanation_source: Mapped[str | None] = mapped_column(String(20))
    warnings: Mapped[list[str]] = mapped_column(ARRAY(String(80)), server_default="{}")
    revalidated_from_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("recommendation_runs.id", ondelete="SET NULL")
    )
    result_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    execution_time_ms: Mapped[int] = mapped_column(Integer)
    error_details: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # agent execution metadata
    thread_id: Mapped[str | None] = mapped_column(String(80), index=True)  # LangGraph checkpoint thread
    idempotency_key: Mapped[str | None] = mapped_column(String(120))
    agent_mode: Mapped[AgentMode | None] = mapped_column(enum_column(AgentMode, "agent_mode"), nullable=True)
    research_summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    llm_calls: Mapped[int] = mapped_column(Integer, server_default="0")
    llm_prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    llm_completion_tokens: Mapped[int | None] = mapped_column(Integer)
    tool_calls_count: Mapped[int] = mapped_column(Integer, server_default="0")
    error_category: Mapped[ErrorCategory | None] = mapped_column(
        enum_column(ErrorCategory, "error_category"), nullable=True
    )
    resumable: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    retry_of_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("recommendation_runs.id", ondelete="SET NULL")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        Index("ix_recommendation_runs_company_task", "company_id", "task_id", "generated_at"),
        CheckConstraint("data_coverage IS NULL OR data_coverage BETWEEN 0 AND 1", name="coverage_range"),
        UniqueConstraint("company_id", "idempotency_key", name="uq_recommendation_runs_idempotency"),
        CheckConstraint("status <> 'FAILED' OR error_category IS NOT NULL", name="failed_has_category"),
        CheckConstraint("NOT resumable OR status = 'FAILED'", name="only_failed_resumable"),
    )


class RecommendationCandidateModel(Base):
    __tablename__ = "recommendation_candidates"

    id: Mapped[uuid.UUID] = uuid_pk()
    recommendation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("recommendation_runs.id", ondelete="CASCADE"), index=True
    )
    employee_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("employees.id", ondelete="CASCADE"), index=True)
    rank: Mapped[int | None] = mapped_column(SmallInteger)
    suitability_score: Mapped[float | None] = mapped_column(Numeric(6, 2))
    eligible: Mapped[bool] = mapped_column(Boolean)
    confidence: Mapped[float] = mapped_column(Numeric(5, 4))
    data_coverage: Mapped[float] = mapped_column(Numeric(5, 4))
    availability_status: Mapped[AvailabilityStatus] = mapped_column(
        enum_column(AvailabilityStatus, "availability_status")
    )
    available_capacity_hours: Mapped[float] = mapped_column(Numeric(7, 2))
    exclusion_reasons: Mapped[list[str]] = mapped_column(ARRAY(String(60)), server_default="{}")

    __table_args__ = (
        CheckConstraint("rank IS NULL OR rank >= 1", name="rank_positive"),
        CheckConstraint("eligible OR rank IS NULL", name="only_eligible_ranked"),
    )


class RecommendationScoreComponentModel(Base):
    __tablename__ = "recommendation_score_components"

    id: Mapped[uuid.UUID] = uuid_pk()
    candidate_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("recommendation_candidates.id", ondelete="CASCADE"), index=True
    )
    criterion: Mapped[Criterion] = mapped_column(enum_column(Criterion, "criterion"))
    raw_score: Mapped[float | None] = mapped_column(Numeric(6, 2))
    score_used: Mapped[float] = mapped_column(Numeric(6, 2))
    weight: Mapped[float] = mapped_column(Numeric(5, 4))
    weighted_score: Mapped[float] = mapped_column(Numeric(6, 2))
    has_evidence: Mapped[bool] = mapped_column(Boolean)
    evidence_reference: Mapped[dict[str, Any]] = mapped_column(JSONB)


class AgentExecutionLogModel(Base):
    __tablename__ = "agent_execution_logs"

    id: Mapped[uuid.UUID] = uuid_pk()
    recommendation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("recommendation_runs.id", ondelete="CASCADE"), index=True
    )
    sequence: Mapped[int] = mapped_column(SmallInteger)
    node_name: Mapped[str] = mapped_column(String(60))
    execution_status: Mapped[str] = mapped_column(String(20))
    duration_ms: Mapped[int] = mapped_column(Integer)
    attempts: Mapped[int] = mapped_column(SmallInteger, server_default="1")
    sanitized_input_summary: Mapped[dict[str, Any]] = mapped_column(JSONB)
    sanitized_output_summary: Mapped[dict[str, Any]] = mapped_column(JSONB)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    llm_prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    llm_completion_tokens: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AgentToolExecutionModel(Base):
    """One tool call requested by the research agent and handled by the LangGraph ToolNode.

    Arguments and results are stored as sanitized summaries (identifiers, counts, statuses), never as full
    employee records.
    """

    __tablename__ = "agent_tool_executions"

    id: Mapped[uuid.UUID] = uuid_pk()
    recommendation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("recommendation_runs.id", ondelete="CASCADE"), index=True
    )
    sequence: Mapped[int] = mapped_column(SmallInteger)
    research_round: Mapped[int] = mapped_column(SmallInteger)
    tool_call_id: Mapped[str] = mapped_column(String(80))
    tool_name: Mapped[str] = mapped_column(String(80))
    status: Mapped[ToolExecutionStatus] = mapped_column(enum_column(ToolExecutionStatus, "tool_status"))
    arguments_summary: Mapped[dict[str, Any]] = mapped_column(JSONB)
    result_summary: Mapped[dict[str, Any]] = mapped_column(JSONB)
    error_code: Mapped[str | None] = mapped_column(String(60))
    duration_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("recommendation_id", "sequence"),)


class AgentRunErrorModel(Base):
    __tablename__ = "agent_run_errors"

    id: Mapped[uuid.UUID] = uuid_pk()
    recommendation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("recommendation_runs.id", ondelete="CASCADE"), index=True
    )
    node_name: Mapped[str | None] = mapped_column(String(60))
    code: Mapped[str] = mapped_column(String(60))
    category: Mapped[ErrorCategory] = mapped_column(enum_column(ErrorCategory, "error_category"))
    message: Mapped[str] = mapped_column(Text)
    retryable: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuditEventModel(Base):
    __tablename__ = "audit_events"

    id: Mapped[uuid.UUID] = uuid_pk()
    company_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("companies.id", ondelete="SET NULL"))
    actor: Mapped[str] = mapped_column(String(120))
    action: Mapped[str] = mapped_column(String(80))
    entity_type: Mapped[str] = mapped_column(String(60))
    entity_id: Mapped[str | None] = mapped_column(String(64))
    event_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (Index("ix_audit_events_entity", "entity_type", "entity_id"),)


# ===========================================================================
# SQLAlchemy Repositories & Unit of Work
# ===========================================================================

# ===========================================================================
# Base Helpers
# ===========================================================================

def to_float(value: Decimal | float | int | None) -> float | None:
    return float(value) if value is not None else None


@contextmanager
def translate_db_errors() -> Iterator[None]:
    """Map driver-level connectivity failures to the data-source-agnostic DataSourceUnavailableError."""
    try:
        yield
    except (sa_exc.OperationalError, sa_exc.InterfaceError) as exc:
        raise DataSourceUnavailableError(
            "The database is unavailable",
            details={"error": type(exc.orig).__name__ if exc.orig else "unknown"},
        ) from exc
    except sa_exc.DisconnectionError as exc:
        raise DataSourceUnavailableError("The database connection was lost") from exc


class SqlRepository:
    def __init__(self, session: Session) -> None:
        self._s = session

    def _execute(self, stmt: Any, params: dict[str, Any] | None = None) -> Any:
        with translate_db_errors():
            return self._s.execute(stmt, params or {})

# ===========================================================================
# Employee Repository
# ===========================================================================

class SqlCompanyRepository(SqlRepository):
    @staticmethod
    def _to_domain(m: CompanyModel) -> Company:
        return Company(
            id=m.id, code=m.code, name=m.name, timezone=m.timezone, working_weekdays=tuple(m.working_weekdays)
        )

    def get_by_code(self, code: str) -> Company | None:
        m = self._execute(select(CompanyModel).where(CompanyModel.code == code)).scalar_one_or_none()
        return self._to_domain(m) if m else None

    def get(self, company_id: UUID) -> Company | None:
        m = self._execute(select(CompanyModel).where(CompanyModel.id == company_id)).scalar_one_or_none()
        return self._to_domain(m) if m else None


class SqlEmployeeRepository(SqlRepository):
    def _base(self, company_id: UUID) -> Select[EmployeeModel, str, str]:
        return (
            select(EmployeeModel, DepartmentModel.name, TeamModel.name)
            .outerjoin(DepartmentModel, DepartmentModel.id == EmployeeModel.department_id)
            .outerjoin(TeamModel, TeamModel.id == EmployeeModel.team_id)
            .where(EmployeeModel.company_id == company_id)
        )

    @staticmethod
    def _to_domain(m: EmployeeModel, dept: str | None, team: str | None) -> Employee:
        return Employee(
            id=m.id,
            company_id=m.company_id,
            employee_code=m.employee_code,
            full_name=m.full_name,
            email=m.email,
            job_title=m.job_title,
            department_id=m.department_id,
            department_name=dept,
            team_id=m.team_id,
            team_name=team,
            hire_date=m.hire_date,
            experience_years=to_float(m.experience_years),
            employment_status=m.employment_status,
            timezone=m.timezone,
        )

    def list_employees(
        self,
        company_id: UUID,
        *,
        status: EmploymentStatus | None = None,
        department_id: UUID | None = None,
        skill_name: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Page[Employee]:
        stmt = self._base(company_id)
        if status is not None:
            stmt = stmt.where(EmployeeModel.employment_status == status)
        if department_id is not None:
            stmt = stmt.where(EmployeeModel.department_id == department_id)
        if skill_name:
            stmt = stmt.where(
                exists()
                .where(EmployeeSkillModel.employee_id == EmployeeModel.id)
                .where(EmployeeSkillModel.skill_id == SkillModel.id)
                .where(func.lower(SkillModel.name) == skill_name.lower())
            )
        total = self._execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        rows = self._execute(stmt.order_by(EmployeeModel.employee_code).limit(limit).offset(offset)).all()
        return Page[Employee](
            items=tuple(self._to_domain(*r) for r in rows), total=total, limit=limit, offset=offset
        )

    def list_employee_ids(self, company_id: UUID, *, active_only: bool = False) -> list[UUID]:
        stmt = select(EmployeeModel.id).where(EmployeeModel.company_id == company_id)
        if active_only:
            stmt = stmt.where(EmployeeModel.employment_status == EmploymentStatus.ACTIVE)
        return list(self._execute(stmt.order_by(EmployeeModel.employee_code)).scalars())

    def get_employee(self, company_id: UUID, employee_id: UUID) -> Employee | None:
        row = self._execute(self._base(company_id).where(EmployeeModel.id == employee_id)).one_or_none()
        return self._to_domain(*row) if row else None

    def update_employee(
        self,
        company_id: UUID,
        employee_id: UUID,
        *,
        full_name: str | None = None,
        job_title: str | None = None,
        experience_years: float | None = None,
        employment_status: EmploymentStatus | None = None,
        email: str | None = None,
    ) -> Employee:
        m = self._execute(
            select(EmployeeModel)
            .where(EmployeeModel.company_id == company_id)
            .where(EmployeeModel.id == employee_id)
        ).scalar_one_or_none()
        if m is None:
            raise NotFoundError("Employee not found")
        if full_name is not None:
            m.full_name = full_name.strip()
        if job_title is not None:
            m.job_title = job_title.strip()
        if experience_years is not None:
            m.experience_years = experience_years
        if employment_status is not None:
            m.employment_status = employment_status
        if email is not None:
            m.email = email.strip()
        self._s.flush()
        emp = self.get_employee(company_id, employee_id)
        assert emp is not None
        return emp

    def get_employee_by_code(self, company_id: UUID, employee_code: str) -> Employee | None:
        row = self._execute(
            self._base(company_id).where(func.upper(EmployeeModel.employee_code) == employee_code.upper())
        ).one_or_none()
        return self._to_domain(*row) if row else None

    def search_employees(
        self,
        company_id: UUID,
        *,
        department: str | None = None,
        team: str | None = None,
        job_title: str | None = None,
        skill_names: tuple[str, ...] = (),
        status: EmploymentStatus | None = None,
        limit: int = 25,
    ) -> Page[Employee]:
        """Case-insensitive filters; every listed skill must be held (any level, any verification)."""
        stmt = self._base(company_id)
        if department:
            stmt = stmt.where(func.lower(DepartmentModel.name) == department.strip().lower())
        if team:
            stmt = stmt.where(func.lower(TeamModel.name) == team.strip().lower())
        if job_title:
            stmt = stmt.where(EmployeeModel.job_title.ilike(f"%{job_title.strip()}%"))
        if status is not None:
            stmt = stmt.where(EmployeeModel.employment_status == status)
        for name in skill_names:
            stmt = stmt.where(
                exists()
                .where(EmployeeSkillModel.employee_id == EmployeeModel.id)
                .where(EmployeeSkillModel.skill_id == SkillModel.id)
                .where(func.lower(SkillModel.name) == name.strip().lower())
            )
        total = self._execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        rows = self._execute(stmt.order_by(EmployeeModel.employee_code).limit(limit)).all()
        return Page[Employee](
            items=tuple(self._to_domain(*r) for r in rows), total=total, limit=limit, offset=0
        )

    def get_profiles(self, company_id: UUID, employee_ids: list[UUID]) -> dict[UUID, EmployeeProfile]:
        if not employee_ids:
            return {}
        rows = self._execute(self._base(company_id).where(EmployeeModel.id.in_(employee_ids))).all()
        employees = {r[0].id: self._to_domain(*r) for r in rows}
        ids = list(employees)
        if not ids:
            return {}

        skills: dict[UUID, list[EmployeeSkill]] = defaultdict(list)
        for es, name in self._execute(
            select(EmployeeSkillModel, SkillModel.name)
            .join(SkillModel, SkillModel.id == EmployeeSkillModel.skill_id)
            .where(EmployeeSkillModel.employee_id.in_(ids))
            .order_by(SkillModel.name)
        ).all():
            skills[es.employee_id].append(
                EmployeeSkill(
                    skill_id=es.skill_id,
                    skill_name=name,
                    proficiency_level=es.proficiency_level,
                    verification_status=es.verification_status,
                    verified_at=es.verified_at,
                    last_assessed_at=es.last_assessed_at,
                )
            )

        evidence: dict[UUID, list[SkillEvidence]] = defaultdict(list)
        for ev, emp_id, skill_id in self._execute(
            select(EmployeeSkillEvidenceModel, EmployeeSkillModel.employee_id, EmployeeSkillModel.skill_id)
            .join(EmployeeSkillModel, EmployeeSkillModel.id == EmployeeSkillEvidenceModel.employee_skill_id)
            .where(EmployeeSkillModel.employee_id.in_(ids))
            .order_by(EmployeeSkillEvidenceModel.created_at)
        ).all():
            evidence[emp_id].append(
                SkillEvidence(
                    skill_id=skill_id,
                    evidence_type=ev.evidence_type,
                    verification_status=ev.verification_status,
                    project_id=ev.project_id,
                    task_id=ev.task_id,
                    notes=ev.notes,
                    created_at=ev.created_at,
                )
            )

        exp_skills: dict[UUID, list[tuple[UUID, str]]] = defaultdict(list)
        for exp_id, skill_id, name in self._execute(
            select(EmployeeExperienceSkillModel.experience_id, SkillModel.id, SkillModel.name)
            .join(SkillModel, SkillModel.id == EmployeeExperienceSkillModel.skill_id)
            .join(
                EmployeeExperienceModel,
                EmployeeExperienceModel.id == EmployeeExperienceSkillModel.experience_id,
            )
            .where(EmployeeExperienceModel.employee_id.in_(ids))
            .order_by(SkillModel.name)
        ).all():
            exp_skills[exp_id].append((skill_id, name))
        experiences: dict[UUID, list[Experience]] = defaultdict(list)
        for ex in self._execute(
            select(EmployeeExperienceModel)
            .where(EmployeeExperienceModel.employee_id.in_(ids))
            .order_by(EmployeeExperienceModel.relevant_start_date)
        ).scalars():
            sk = exp_skills.get(ex.id, [])
            experiences[ex.employee_id].append(
                Experience(
                    id=ex.id,
                    organization_or_project=ex.organization_or_project,
                    role=ex.role,
                    description=ex.description,
                    start_date=ex.relevant_start_date,
                    end_date=ex.relevant_end_date,
                    skill_ids=tuple(s for s, _ in sk),
                    skill_names=tuple(n for _, n in sk),
                )
            )

        credentials: dict[UUID, list[Credential]] = defaultdict(list)
        for c in self._execute(
            select(EmployeeCredentialModel)
            .where(EmployeeCredentialModel.employee_id.in_(ids))
            .order_by(EmployeeCredentialModel.issued_at)
        ).scalars():
            credentials[c.employee_id].append(
                Credential(
                    name=c.name,
                    issuer=c.issuer,
                    credential_type=c.credential_type,
                    skill_id=c.skill_id,
                    issued_at=c.issued_at,
                    expires_at=c.expires_at,
                    verification_status=c.verification_status,
                )
            )

        memberships: dict[UUID, list[ProjectMembership]] = defaultdict(list)
        for pm, pname in self._execute(
            select(ProjectMemberModel, ProjectModel.name)
            .join(ProjectModel, ProjectModel.id == ProjectMemberModel.project_id)
            .where(ProjectMemberModel.employee_id.in_(ids))
            .order_by(ProjectModel.name)
        ).all():
            memberships[pm.employee_id].append(
                ProjectMembership(project_id=pm.project_id, project_name=pname, role=pm.role)
            )

        completed_tasks_map = self._load_completed_tasks(company_id, ids)

        return {
            eid: EmployeeProfile(
                employee=emp,
                skills=tuple(skills.get(eid, [])),
                evidence=tuple(evidence.get(eid, [])),
                experiences=tuple(experiences.get(eid, [])),
                credentials=tuple(credentials.get(eid, [])),
                memberships=tuple(memberships.get(eid, [])),
                completed_tasks=tuple(completed_tasks_map.get(eid, [])),
            )
            for eid, emp in employees.items()
        }

    def _load_completed_tasks(
        self, company_id: UUID, employee_ids: list[UUID]
    ) -> dict[UUID, list[CompletedTaskRecord]]:
        if not employee_ids:
            return {}
        done_assign_rows = self._execute(
            select(
                TaskAssignmentModel.employee_id,
                TaskAssignmentModel.completed_at,
                TaskModel,
                ProjectModel.name,
                TaskOutcomeModel,
            )
            .join(TaskModel, TaskModel.id == TaskAssignmentModel.task_id)
            .outerjoin(ProjectModel, ProjectModel.id == TaskModel.project_id)
            .outerjoin(
                TaskOutcomeModel,
                and_(
                    TaskOutcomeModel.task_id == TaskModel.id,
                    TaskOutcomeModel.employee_id == TaskAssignmentModel.employee_id,
                ),
            )
            .where(
                TaskModel.company_id == company_id,
                TaskModel.status == TaskStatus.DONE,
                TaskAssignmentModel.employee_id.in_(employee_ids),
                or_(
                    TaskAssignmentModel.assignment_status == AssignmentStatus.COMPLETED,
                    TaskOutcomeModel.id.is_not(None),
                ),
            )
        ).all()

        seen_pairs = {(emp_id, t.id) for emp_id, _, t, _, _ in done_assign_rows}
        outcome_only_rows = self._execute(
            select(
                TaskOutcomeModel.employee_id,
                TaskOutcomeModel.reviewed_at,
                TaskModel,
                ProjectModel.name,
                TaskOutcomeModel,
            )
            .join(TaskModel, TaskModel.id == TaskOutcomeModel.task_id)
            .outerjoin(ProjectModel, ProjectModel.id == TaskModel.project_id)
            .where(
                TaskModel.company_id == company_id,
                TaskModel.status == TaskStatus.DONE,
                TaskOutcomeModel.employee_id.in_(employee_ids),
            )
        ).all()

        combined_rows = list(done_assign_rows)
        for row in outcome_only_rows:
            if (row[0], row[2].id) not in seen_pairs:
                combined_rows.append(row)
                seen_pairs.add((row[0], row[2].id))

        if not combined_rows:
            return {}

        task_ids = list({r[2].id for r in combined_rows})
        task_skills: dict[UUID, list[tuple[UUID, str]]] = defaultdict(list)
        for task_id, skill_id, skill_name in self._execute(
            select(TaskRequiredSkillModel.task_id, SkillModel.id, SkillModel.name)
            .join(SkillModel, SkillModel.id == TaskRequiredSkillModel.skill_id)
            .where(TaskRequiredSkillModel.task_id.in_(task_ids))
            .order_by(TaskRequiredSkillModel.is_mandatory.desc(), SkillModel.name)
        ).all():
            task_skills[task_id].append((skill_id, skill_name))

        grouped: dict[UUID, list[CompletedTaskRecord]] = defaultdict(list)
        epoch = datetime.min.replace(tzinfo=UTC)
        for emp_id, assign_completed_at, t, pname, outcome in combined_rows:
            comp_at = (
                assign_completed_at
                or t.completed_at
                or (outcome.reviewed_at if outcome is not None else None)
            )
            sk_pairs = task_skills.get(t.id, [])
            grouped[emp_id].append(
                CompletedTaskRecord(
                    task_id=t.id,
                    task_code=t.task_code,
                    title=t.title,
                    description=t.description,
                    project_id=t.project_id,
                    project_name=pname,
                    task_category=t.task_category,
                    complexity=t.complexity,
                    estimated_hours=to_float(t.estimated_hours),
                    required_skill_ids=tuple(sid for sid, _ in sk_pairs),
                    required_skills=tuple(sname for _, sname in sk_pairs),
                    completed_at=comp_at,
                    quality_score=to_float(outcome.quality_score) if outcome is not None else None,
                    accepted=outcome.accepted if outcome is not None else True,
                    rework_count=outcome.rework_count if outcome is not None else 0,
                    on_time=outcome.on_time if outcome is not None else None,
                )
            )

        for emp_id, items in grouped.items():
            items.sort(
                key=lambda item: (
                    (item.completed_at.astimezone(UTC) if item.completed_at is not None else epoch),
                    item.task_code,
                ),
                reverse=True,
            )
            grouped[emp_id] = items
        return dict(grouped)

# ===========================================================================
# Task Repository
# ===========================================================================

class SqlTaskRepository(SqlRepository):
    def _required_skills(self, task_ids: list[UUID]) -> dict[UUID, list[RequiredSkill]]:
        result: dict[UUID, list[RequiredSkill]] = defaultdict(list)
        if not task_ids:
            return result
        for rs, name in self._execute(
            select(TaskRequiredSkillModel, SkillModel.name)
            .join(SkillModel, SkillModel.id == TaskRequiredSkillModel.skill_id)
            .where(TaskRequiredSkillModel.task_id.in_(task_ids))
            .order_by(TaskRequiredSkillModel.is_mandatory.desc(), SkillModel.name)
        ).all():
            result[rs.task_id].append(
                RequiredSkill(
                    skill_id=rs.skill_id,
                    skill_name=name,
                    minimum_level=rs.minimum_level,
                    mandatory=rs.is_mandatory,
                    weight=float(rs.weight),
                    requires_verification=rs.requires_verification,
                    source=RequirementSource.TASK_RECORD,
                )
            )
        return result

    def _dependencies(self, task_ids: list[UUID]) -> dict[UUID, list[TaskDependencyRef]]:
        result: dict[UUID, list[TaskDependencyRef]] = defaultdict(list)
        if not task_ids:
            return result
        for dep, other in self._execute(
            select(TaskDependencyModel, TaskModel)
            .join(TaskModel, TaskModel.id == TaskDependencyModel.depends_on_task_id)
            .where(TaskDependencyModel.task_id.in_(task_ids))
            .order_by(TaskModel.task_code)
        ).all():
            result[dep.task_id].append(
                TaskDependencyRef(
                    task_id=other.id,
                    task_code=other.task_code,
                    title=other.title,
                    status=other.status,
                    dependency_type=dep.dependency_type,
                )
            )
        return result

    @staticmethod
    def _to_domain(
        m: TaskModel,
        project_name: str | None,
        skills: list[RequiredSkill],
        dependencies: list[TaskDependencyRef] | None = None,
    ) -> TaskRecord:
        return TaskRecord(
            id=m.id,
            company_id=m.company_id,
            task_code=m.task_code,
            project_id=m.project_id,
            project_name=project_name,
            sprint_id=m.sprint_id,
            title=m.title,
            description=m.description,
            complexity=m.complexity,
            priority=m.priority,
            status=m.status,
            estimated_hours=to_float(m.estimated_hours),
            remaining_estimated_hours=to_float(m.remaining_estimated_hours),
            planned_start=m.planned_start,
            deadline=m.deadline,
            task_category=m.task_category,
            restricted_to_team_id=m.restricted_to_team_id,
            requires_project_membership=m.requires_project_membership,
            acceptance_criteria=m.acceptance_criteria,
            required_skills=tuple(skills),
            required_certifications=tuple(m.required_certifications or ()),
            dependencies=tuple(dependencies or ()),
            progress_percent=int(m.progress_percent or 0),
            started_at=m.started_at,
            completed_at=m.completed_at,
            last_progress_at=m.last_progress_at,
            is_blocked=bool(m.is_blocked),
            blocker_reason=m.blocker_reason,
        )

    def _select(self, company_id: UUID) -> Select[TaskModel, str]:
        return (
            select(TaskModel, ProjectModel.name)
            .outerjoin(ProjectModel, ProjectModel.id == TaskModel.project_id)
            .where(TaskModel.company_id == company_id)
        )

    def _one(self, stmt: Select[TaskModel, str]) -> TaskRecord | None:
        row = self._execute(stmt).one_or_none()
        if row is None:
            return None
        task_id = row[0].id
        return self._to_domain(
            row[0],
            row[1],
            self._required_skills([task_id]).get(task_id, []),
            self._dependencies([task_id]).get(task_id, []),
        )

    def get_task(self, company_id: UUID, task_id: UUID) -> TaskRecord | None:
        return self._one(self._select(company_id).where(TaskModel.id == task_id))

    def get_task_by_code(self, company_id: UUID, task_code: str) -> TaskRecord | None:
        return self._one(self._select(company_id).where(TaskModel.task_code == task_code))

    def list_tasks(
        self,
        company_id: UUID,
        *,
        status: TaskStatus | None = None,
        project_id: UUID | None = None,
        sprint_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Page[TaskRecord]:
        stmt = self._select(company_id)
        if status is not None:
            stmt = stmt.where(TaskModel.status == status)
        if project_id is not None:
            stmt = stmt.where(TaskModel.project_id == project_id)
        if sprint_id is not None:
            stmt = stmt.where(TaskModel.sprint_id == sprint_id)
        total = self._execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        rows = self._execute(stmt.order_by(TaskModel.task_code).limit(limit).offset(offset)).all()
        ids = [r[0].id for r in rows]
        skills, deps = self._required_skills(ids), self._dependencies(ids)
        return Page[TaskRecord](
            items=tuple(
                self._to_domain(r[0], r[1], skills.get(r[0].id, []), deps.get(r[0].id, [])) for r in rows
            ),
            total=total,
            limit=limit,
            offset=offset,
        )

    def create_task(self, company_id: UUID, task: NewTask) -> TaskRecord:
        model = TaskModel(
            company_id=company_id,
            task_code=task.task_code,
            project_id=task.project_id,
            sprint_id=task.sprint_id,
            title=task.title,
            description=task.description,
            acceptance_criteria=task.acceptance_criteria,
            complexity=TaskComplexity(task.complexity) if task.complexity else None,
            priority=TaskPriority(task.priority) if task.priority else None,
            status=TaskStatus.TODO,
            estimated_hours=task.estimated_hours,
            remaining_estimated_hours=task.estimated_hours,
            planned_start=task.planned_start,
            deadline=task.deadline,
            task_category=TaskCategory(task.task_category) if task.task_category else None,
            restricted_to_team_id=task.restricted_to_team_id,
            requires_project_membership=task.requires_project_membership,
            required_certifications=list(task.required_certifications),
        )
        try:
            with translate_db_errors():
                self._s.add(model)
                self._s.flush()
                for rs in task.required_skills:
                    self._s.add(
                        TaskRequiredSkillModel(
                            task_id=model.id,
                            skill_id=rs.skill_id,
                            minimum_level=rs.minimum_level,
                            is_mandatory=rs.mandatory,
                            requires_verification=rs.requires_verification,
                            weight=rs.weight,
                        )
                    )
                self._s.flush()
        except sa_exc.IntegrityError as exc:
            raise ConflictError(
                f"Task code {task.task_code!r} already exists or references invalid data"
            ) from exc
        created = self.get_task(company_id, model.id)
        assert created is not None
        return created

    def _resolve_task_model(self, company_id: UUID, task_ref: UUID | str) -> TaskModel:
        if isinstance(task_ref, UUID):
            stmt = select(TaskModel).where(TaskModel.company_id == company_id, TaskModel.id == task_ref)
            found = self._execute(stmt).scalar_one_or_none()
            if found is not None:
                return found
            raise NotFoundError(f"Task {str(task_ref)!r} not found")

        ref_text = task_ref.strip()
        if not ref_text:
            raise NotFoundError("Task reference cannot be empty")
        try:
            parsed_uid = UUID(ref_text)
        except ValueError:
            parsed_uid = None

        if parsed_uid is not None:
            found = self._execute(
                select(TaskModel).where(TaskModel.company_id == company_id, TaskModel.id == parsed_uid)
            ).scalar_one_or_none()
            if found is not None:
                return found

        found = self._execute(
            select(TaskModel).where(
                TaskModel.company_id == company_id,
                func.upper(TaskModel.task_code) == ref_text.upper(),
            )
        ).scalar_one_or_none()
        if found is None:
            raise NotFoundError(f"Task {ref_text!r} not found")
        return found

    def update_progress(
        self,
        company_id: UUID,
        task_ref: UUID | str,
        *,
        recorded_by: str,
        progress_percent: int | None = None,
        status: TaskStatus | None = None,
        remaining_estimated_hours: float | None = None,
        employee_id: UUID | None = None,
        logged_hours_delta: float = 0.0,
        entry_date: date | None = None,
        is_blocked: bool | None = None,
        blocker_reason: str | None = None,
        note: str | None = None,
        as_of: datetime | None = None,
    ) -> TaskProgressUpdateResult:
        if progress_percent is not None and not (0 <= progress_percent <= 100):
            raise InputValidationError("progress_percent must be between 0 and 100")
        if remaining_estimated_hours is not None and remaining_estimated_hours < 0:
            raise InputValidationError("remaining_estimated_hours must be >= 0")
        if logged_hours_delta < 0 or logged_hours_delta > 24:
            raise InputValidationError("logged_hours_delta must be between 0 and 24")

        task = self._resolve_task_model(company_id, task_ref)
        now = as_of or datetime.now(UTC)
        prev_status = task.status
        prev_pct = int(task.progress_percent or 0)

        all_assignments = list(
            self._execute(
                select(TaskAssignmentModel)
                .where(TaskAssignmentModel.task_id == task.id)
                .order_by(TaskAssignmentModel.assigned_at.desc())
            ).scalars()
        )
        active_assignments = [
            a for a in all_assignments if a.assignment_status in (AssignmentStatus.PLANNED, AssignmentStatus.ACTIVE)
        ]

        target_assignment: TaskAssignmentModel | None = None
        if employee_id is not None:
            target_assignment = next((a for a in all_assignments if a.employee_id == employee_id), None)
            if target_assignment is None:
                raise NotFoundError("Assignment for the specified employee was not found on this task")
        elif len(active_assignments) == 1:
            target_assignment = active_assignments[0]
        elif len(all_assignments) == 1:
            target_assignment = all_assignments[0]

        if status == TaskStatus.DONE or progress_percent == 100:
            new_status = TaskStatus.DONE
            new_pct = 100
        else:
            new_pct = progress_percent if progress_percent is not None else prev_pct
            if status is not None:
                new_status = status
            elif (new_pct > 0 and prev_status in (TaskStatus.BACKLOG, TaskStatus.TODO)) or (
                prev_status == TaskStatus.DONE and new_pct < 100
            ):
                new_status = TaskStatus.IN_PROGRESS
            else:
                new_status = prev_status

        base_hours = (
            to_float(target_assignment.allocated_hours)
            if target_assignment is not None and target_assignment.allocated_hours is not None
            else to_float(task.estimated_hours)
        )
        if new_status == TaskStatus.DONE or new_pct == 100:
            new_remaining: float | None = 0.0
            task.completed_at = task.completed_at or now
        elif remaining_estimated_hours is not None:
            new_remaining = round(max(0.0, float(remaining_estimated_hours)), 2)
            if progress_percent is None and base_hours and base_hours > 0:
                new_pct = min(99, max(0, round((1.0 - min(new_remaining / base_hours, 1.0)) * 100)))
        elif progress_percent is not None:
            if base_hours is not None and base_hours > 0:
                new_remaining = round(max(0.0, base_hours * (1.0 - new_pct / 100.0)), 2)
            else:
                new_remaining = to_float(task.remaining_estimated_hours)
        else:
            cur_rem = to_float(
                target_assignment.remaining_estimated_hours
                if target_assignment is not None and target_assignment.remaining_estimated_hours is not None
                else task.remaining_estimated_hours
            )
            if logged_hours_delta > 0 and cur_rem is not None:
                new_remaining = round(max(0.0, cur_rem - logged_hours_delta), 2)
                if base_hours and base_hours > 0:
                    new_pct = min(99, max(new_pct, round((1.0 - min(new_remaining / base_hours, 1.0)) * 100)))
            else:
                new_remaining = cur_rem

        task.status = new_status
        task.progress_percent = new_pct
        task.last_progress_at = now
        if new_status != TaskStatus.DONE and prev_status == TaskStatus.DONE:
            task.completed_at = None
        if new_pct > 0 or new_status in (TaskStatus.IN_PROGRESS, TaskStatus.IN_REVIEW, TaskStatus.DONE):
            task.started_at = task.started_at or now
        if is_blocked is not None:
            task.is_blocked = is_blocked
            if not is_blocked and blocker_reason is None:
                task.blocker_reason = None
        if blocker_reason is not None:
            task.blocker_reason = blocker_reason

        if new_status == TaskStatus.DONE:
            task.remaining_estimated_hours = 0.0
            to_close = [target_assignment] if (employee_id is not None and target_assignment) else active_assignments
            if not to_close and target_assignment is not None:
                to_close = [target_assignment]
            closed_ids: list[UUID] = []
            closed_emp_ids: list[UUID] = []
            for a in to_close:
                a.assignment_status = AssignmentStatus.COMPLETED
                a.progress_percent = 100
                a.remaining_estimated_hours = 0.0
                a.started_at = a.started_at or now
                a.completed_at = a.completed_at or now
                a.last_progress_at = now
                closed_ids.append(a.id)
                closed_emp_ids.append(a.employee_id)
            if closed_ids:
                for slot in self._execute(
                    select(TaskScheduleSlotModel).where(
                        TaskScheduleSlotModel.assignment_id.in_(closed_ids),
                        TaskScheduleSlotModel.slot_status.in_(("PLANNED", "ACTIVE")),
                    )
                ).scalars():
                    slot.slot_status = "COMPLETED"
            if closed_emp_ids:
                self._sync_auto_completed_outcomes(task, to_close, now)
        else:
            if prev_status == TaskStatus.DONE:
                reopen_emp_ids = (
                    [target_assignment.employee_id]
                    if (employee_id is not None and target_assignment is not None)
                    else [a.employee_id for a in all_assignments]
                )
                if reopen_emp_ids:
                    self._cleanup_auto_completed_outcomes(task.id, reopen_emp_ids)
            if target_assignment is not None:
                if target_assignment.assignment_status in (
                    AssignmentStatus.PLANNED,
                    AssignmentStatus.COMPLETED,
                ) and (new_pct > 0 or new_status in (TaskStatus.IN_PROGRESS, TaskStatus.IN_REVIEW)):
                    target_assignment.assignment_status = AssignmentStatus.ACTIVE
                    target_assignment.completed_at = None
                target_assignment.progress_percent = new_pct
                if remaining_estimated_hours is not None:
                    target_assignment.remaining_estimated_hours = new_remaining
                elif progress_percent is not None and target_assignment.allocated_hours is not None:
                    target_assignment.remaining_estimated_hours = round(
                        max(0.0, float(target_assignment.allocated_hours) * (1.0 - new_pct / 100.0)), 2
                    )
                elif logged_hours_delta > 0 and target_assignment.remaining_estimated_hours is not None:
                    target_assignment.remaining_estimated_hours = round(
                        max(0.0, float(target_assignment.remaining_estimated_hours) - logged_hours_delta), 2
                    )
                if new_pct > 0 or new_status in (TaskStatus.IN_PROGRESS, TaskStatus.IN_REVIEW):
                    target_assignment.started_at = target_assignment.started_at or now
                target_assignment.last_progress_at = now

            open_assignments = [
                a for a in all_assignments if a.assignment_status in (AssignmentStatus.PLANNED, AssignmentStatus.ACTIVE)
            ]
            if len(open_assignments) > 1 and all(
                a.remaining_estimated_hours is not None for a in open_assignments
            ):
                task.remaining_estimated_hours = round(
                    sum(float(a.remaining_estimated_hours or 0.0) for a in open_assignments), 2
                )
            elif new_remaining is not None or remaining_estimated_hours is not None:
                task.remaining_estimated_hours = new_remaining

        ts_employee_id = employee_id or (target_assignment.employee_id if target_assignment is not None else None)
        if logged_hours_delta > 0:
            if ts_employee_id is None:
                raise InputValidationError(
                    "employee_id is required when logging hours on a task without a sole assignee"
                )
            self._s.add(
                TimesheetEntryModel(
                    task_id=task.id,
                    employee_id=ts_employee_id,
                    entry_date=entry_date or now.date(),
                    hours=round(logged_hours_delta, 2),
                    description=note or "Progress update",
                )
            )

        history_entry = TaskProgressHistoryModel(
            company_id=company_id,
            task_id=task.id,
            assignment_id=target_assignment.id if target_assignment is not None else None,
            employee_id=ts_employee_id,
            recorded_by=recorded_by,
            previous_status=prev_status.value,
            new_status=new_status.value,
            previous_progress_percent=prev_pct,
            new_progress_percent=new_pct,
            remaining_estimated_hours=to_float(task.remaining_estimated_hours),
            logged_hours_delta=round(logged_hours_delta, 2),
            is_blocked=bool(task.is_blocked),
            note=note,
            recorded_at=now,
        )
        with translate_db_errors():
            self._s.add(history_entry)
            self._s.flush()

        refreshed = self.get_task(company_id, task.id)
        assert refreshed is not None
        return TaskProgressUpdateResult(
            task=refreshed,
            assignment_id=target_assignment.id if target_assignment is not None else None,
            employee_id=ts_employee_id,
            previous_status=prev_status,
            new_status=new_status,
            previous_progress_percent=prev_pct,
            new_progress_percent=new_pct,
            remaining_estimated_hours=refreshed.remaining_estimated_hours,
            logged_hours_delta=round(logged_hours_delta, 2),
            is_blocked=refreshed.is_blocked,
            blocker_reason=refreshed.blocker_reason,
            last_progress_at=now,
            history_entry_id=history_entry.id,
        )

    def _sync_auto_completed_outcomes(
        self, task: TaskModel, closed_assignments: list[TaskAssignmentModel], now: datetime
    ) -> None:
        """Auto-record unreviewed outcome & skill evidence when an assigned task completes."""
        emp_ids = list({a.employee_id for a in closed_assignments})
        if not emp_ids:
            return
        existing_outcome_emps = set(
            self._execute(
                select(TaskOutcomeModel.employee_id).where(
                    TaskOutcomeModel.task_id == task.id,
                    TaskOutcomeModel.employee_id.in_(emp_ids),
                )
            ).scalars()
        )
        for a in closed_assignments:
            if a.employee_id in existing_outcome_emps:
                continue
            comp_dt = a.completed_at or task.completed_at or now
            on_time = (
                comp_dt.astimezone(UTC) <= task.deadline.astimezone(UTC)
                if task.deadline is not None
                else True
            )
            self._s.add(
                TaskOutcomeModel(
                    task_id=task.id,
                    employee_id=a.employee_id,
                    quality_score=None,
                    accepted=True,
                    rework_count=0,
                    on_time=on_time,
                    delay_reason=DelayReason.NONE if on_time else DelayReason.UNSPECIFIED,
                    blocker_hours=0.0,
                    reviewer_id=None,
                    reviewed_at=now,
                )
            )
            existing_outcome_emps.add(a.employee_id)

        req_skill_ids = list(
            self._execute(
                select(TaskRequiredSkillModel.skill_id).where(TaskRequiredSkillModel.task_id == task.id)
            ).scalars()
        )
        if not req_skill_ids:
            return
        emp_skill_rows = self._execute(
            select(EmployeeSkillModel).where(
                EmployeeSkillModel.employee_id.in_(emp_ids),
                EmployeeSkillModel.skill_id.in_(req_skill_ids),
            )
        ).scalars().all()
        if not emp_skill_rows:
            return
        es_ids = [es.id for es in emp_skill_rows]
        existing_ev_es_ids = set(
            self._execute(
                select(EmployeeSkillEvidenceModel.employee_skill_id).where(
                    EmployeeSkillEvidenceModel.employee_skill_id.in_(es_ids),
                    EmployeeSkillEvidenceModel.task_id == task.id,
                    EmployeeSkillEvidenceModel.evidence_type == EvidenceType.TASK_OUTCOME,
                )
            ).scalars()
        )
        for es in emp_skill_rows:
            if es.id in existing_ev_es_ids:
                continue
            self._s.add(
                EmployeeSkillEvidenceModel(
                    employee_skill_id=es.id,
                    evidence_type=EvidenceType.TASK_OUTCOME,
                    project_id=task.project_id,
                    task_id=task.id,
                    verification_status=es.verification_status,
                    notes=f"Auto-recorded on task completion ({task.task_code})",
                    created_at=now,
                )
            )

    def _cleanup_auto_completed_outcomes(self, task_id: UUID, emp_ids: list[UUID]) -> None:
        """Delete auto-created unreviewed outcome & skill evidence rows when reopening/unassigning."""
        if not emp_ids:
            return
        auto_emps = list(
            self._execute(
                select(TaskOutcomeModel.employee_id).where(
                    TaskOutcomeModel.task_id == task_id,
                    TaskOutcomeModel.employee_id.in_(emp_ids),
                    TaskOutcomeModel.quality_score.is_(None),
                    TaskOutcomeModel.reviewer_id.is_(None),
                )
            ).scalars()
        )
        if not auto_emps:
            return
        self._s.execute(
            delete(TaskOutcomeModel).where(
                TaskOutcomeModel.task_id == task_id,
                TaskOutcomeModel.employee_id.in_(auto_emps),
                TaskOutcomeModel.quality_score.is_(None),
                TaskOutcomeModel.reviewer_id.is_(None),
            )
        )
        es_ids = list(
            self._execute(
                select(EmployeeSkillModel.id).where(EmployeeSkillModel.employee_id.in_(auto_emps))
            ).scalars()
        )
        if es_ids:
            self._s.execute(
                delete(EmployeeSkillEvidenceModel).where(
                    EmployeeSkillEvidenceModel.task_id == task_id,
                    EmployeeSkillEvidenceModel.employee_skill_id.in_(es_ids),
                    EmployeeSkillEvidenceModel.evidence_type == EvidenceType.TASK_OUTCOME,
                )
            )

    def get_progress_history(
        self, company_id: UUID, task_ref: UUID | str, *, limit: int = 10
    ) -> tuple[TaskRecord, list[TaskProgressHistoryEntry]]:
        task_model = self._resolve_task_model(company_id, task_ref)
        record = self.get_task(company_id, task_model.id)
        assert record is not None
        rows = self._execute(
            select(TaskProgressHistoryModel)
            .where(
                TaskProgressHistoryModel.company_id == company_id,
                TaskProgressHistoryModel.task_id == task_model.id,
            )
            .order_by(TaskProgressHistoryModel.recorded_at.desc(), TaskProgressHistoryModel.id.desc())
            .limit(max(1, limit))
        ).scalars()
        entries = [
            TaskProgressHistoryEntry(
                id=h.id,
                company_id=h.company_id,
                task_id=h.task_id,
                assignment_id=h.assignment_id,
                employee_id=h.employee_id,
                recorded_by=h.recorded_by,
                previous_status=h.previous_status,
                new_status=h.new_status,
                previous_progress_percent=h.previous_progress_percent,
                new_progress_percent=h.new_progress_percent,
                remaining_estimated_hours=to_float(h.remaining_estimated_hours),
                logged_hours_delta=float(h.logged_hours_delta or 0.0),
                is_blocked=bool(h.is_blocked),
                note=h.note,
                recorded_at=h.recorded_at,
            )
            for h in rows
        ]
        return record, entries

    def get_skill_catalog(self, company_id: UUID) -> list[Skill]:
        return [
            Skill(id=m.id, name=m.name, category=m.category, aliases=tuple(m.aliases or ()))
            for m in self._execute(
                select(SkillModel).where(SkillModel.company_id == company_id).order_by(SkillModel.name)
            ).scalars()
        ]

    def get_sprint(self, company_id: UUID, sprint_id: UUID) -> Sprint | None:
        m = self._execute(
            select(SprintModel)
            .join(ProjectModel, ProjectModel.id == SprintModel.project_id)
            .where(SprintModel.id == sprint_id, ProjectModel.company_id == company_id)
        ).scalar_one_or_none()
        if m is None:
            return None
        return Sprint(
            id=m.id,
            project_id=m.project_id,
            name=m.name,
            start_date=m.start_date,
            end_date=m.end_date,
            status=m.status.value,
        )

    def project_exists(self, company_id: UUID, project_id: UUID) -> bool:
        return (
            self._execute(
                select(func.count()).where(
                    ProjectModel.id == project_id, ProjectModel.company_id == company_id
                )
            ).scalar_one()
            > 0
        )

# ===========================================================================
# Workforce Repository
# ===========================================================================

_ACTIVE = (AssignmentStatus.PLANNED, AssignmentStatus.ACTIVE)


class SqlWorkforceRepository(SqlRepository):
    def get_workforce_data(
        self,
        company_id: UUID,
        employee_ids: list[UUID],
        *,
        window_start: datetime,
        window_end: datetime,
        attendance_since: datetime,
    ) -> dict[UUID, EmployeeWorkforceData]:
        if not employee_ids:
            return {}
        emps = self._execute(
            select(EmployeeModel.id, EmployeeModel.timezone, EmployeeModel.employment_status).where(
                EmployeeModel.company_id == company_id, EmployeeModel.id.in_(employee_ids)
            )
        ).all()
        ids = [e.id for e in emps]
        if not ids:
            return {}

        schedules: dict[UUID, list[ScheduleDay]] = defaultdict(list)
        for s in self._execute(
            select(WorkScheduleDayModel)
            .where(WorkScheduleDayModel.employee_id.in_(ids))
            .order_by(WorkScheduleDayModel.weekday)
        ).scalars():
            schedules[s.employee_id].append(
                ScheduleDay(
                    weekday=s.weekday,
                    start_time=s.start_time,
                    end_time=s.end_time,
                    break_minutes=s.break_minutes,
                )
            )

        attendance: dict[UUID, list[AttendanceRecord]] = defaultdict(list)
        for a in self._execute(
            select(AttendanceRecordModel)
            .where(
                AttendanceRecordModel.employee_id.in_(ids),
                AttendanceRecordModel.work_date >= attendance_since.date(),
            )
            .order_by(AttendanceRecordModel.work_date)
        ).scalars():
            attendance[a.employee_id].append(
                AttendanceRecord(
                    work_date=a.work_date,
                    check_in=a.check_in,
                    check_out=a.check_out,
                    status=a.attendance_status,
                )
            )

        # Leaves from attendance_since onward: needed for the window and for prorating assignment plans.
        leaves: dict[UUID, list[LeaveRecord]] = defaultdict(list)
        for lv in self._execute(
            select(LeaveRecordModel)
            .where(
                LeaveRecordModel.employee_id.in_(ids),
                LeaveRecordModel.end_at > attendance_since,
                LeaveRecordModel.status.in_((LeaveStatus.APPROVED, LeaveStatus.REQUESTED)),
            )
            .order_by(LeaveRecordModel.start_at)
        ).scalars():
            leaves[lv.employee_id].append(
                LeaveRecord(
                    id=lv.id,
                    leave_type=lv.leave_type,
                    start_at=lv.start_at,
                    end_at=lv.end_at,
                    status=lv.status,
                )
            )

        assignee_count = (
            select(TaskAssignmentModel.task_id, func.count().label("n"))
            .where(TaskAssignmentModel.assignment_status.in_(_ACTIVE))
            .group_by(TaskAssignmentModel.task_id)
            .subquery()
        )
        logged = (
            select(
                TimesheetEntryModel.task_id,
                TimesheetEntryModel.employee_id,
                func.sum(TimesheetEntryModel.hours).label("hours"),
                func.max(TimesheetEntryModel.entry_date).label("latest_entry_date"),
            )
            .group_by(TimesheetEntryModel.task_id, TimesheetEntryModel.employee_id)
            .subquery()
        )
        emp_tz_by_id = {e.id: e.timezone for e in emps}
        assignment_rows = self._execute(
            select(
                TaskAssignmentModel,
                TaskModel,
                assignee_count.c.n,
                logged.c.hours,
                logged.c.latest_entry_date,
            )
            .join(TaskModel, TaskModel.id == TaskAssignmentModel.task_id)
            .outerjoin(assignee_count, assignee_count.c.task_id == TaskAssignmentModel.task_id)
            .outerjoin(
                logged,
                (logged.c.task_id == TaskAssignmentModel.task_id)
                & (logged.c.employee_id == TaskAssignmentModel.employee_id),
            )
            .where(
                TaskAssignmentModel.employee_id.in_(ids),
                or_(
                    TaskAssignmentModel.assignment_status.in_(_ACTIVE),
                    and_(
                        TaskAssignmentModel.assignment_status == AssignmentStatus.COMPLETED,
                        or_(
                            TaskAssignmentModel.completed_at >= window_start,
                            TaskAssignmentModel.planned_end >= window_start,
                        ),
                    ),
                ),
            )
            .order_by(TaskModel.task_code)
        ).all()

        assignment_ids = [r[0].id for r in assignment_rows]
        slots_by_assignment: dict[UUID, list[ScheduleSlotRecord]] = defaultdict(list)
        if assignment_ids:
            for sl in self._execute(
                select(TaskScheduleSlotModel)
                .where(
                    TaskScheduleSlotModel.assignment_id.in_(assignment_ids),
                    TaskScheduleSlotModel.slot_status != "DEFERRED",
                )
                .order_by(TaskScheduleSlotModel.assignment_id, TaskScheduleSlotModel.slot_index)
            ).scalars():
                slots_by_assignment[sl.assignment_id].append(
                    ScheduleSlotRecord(
                        id=sl.id,
                        assignment_id=sl.assignment_id,
                        task_id=sl.task_id,
                        employee_id=sl.employee_id,
                        slot_index=sl.slot_index,
                        slot_start=sl.slot_start,
                        slot_end=sl.slot_end,
                        net_hours=float(sl.net_hours),
                        slot_status=sl.slot_status,
                    )
                )

        assignments: dict[UUID, list[Assignment]] = defaultdict(list)
        for ta, task, n, hours, latest_entry_date in assignment_rows:
            latest_ts_at: datetime | None = None
            if latest_entry_date is not None:
                tz_name = emp_tz_by_id.get(ta.employee_id, "UTC")
                try:
                    tz_obj = ZoneInfo(tz_name)
                except Exception:
                    tz_obj = ZoneInfo("UTC")
                latest_ts_at = datetime.combine(latest_entry_date, time(17, 0), tzinfo=tz_obj)
            assignments[ta.employee_id].append(
                Assignment(
                    id=ta.id,
                    task_id=task.id,
                    task_code=task.task_code,
                    task_title=task.title,
                    project_id=task.project_id,
                    assignment_status=ta.assignment_status,
                    planned_start=ta.planned_start,
                    planned_end=ta.planned_end,
                    allocated_hours=to_float(ta.allocated_hours),
                    remaining_estimated_hours=to_float(ta.remaining_estimated_hours),
                    task_remaining_estimated_hours=to_float(task.remaining_estimated_hours),
                    active_assignee_count=int(n or 1),
                    logged_hours=float(hours or 0),
                    task_status=task.status,
                    task_priority=task.priority,
                    task_estimated_hours=to_float(task.estimated_hours),
                    deadline=task.deadline,
                    progress_percent=ta.progress_percent,
                    task_progress_percent=int(task.progress_percent)
                    if task.progress_percent is not None
                    else None,
                    is_blocked=bool(task.is_blocked),
                    blocker_reason=task.blocker_reason,
                    assigned_at=ta.assigned_at,
                    started_at=ta.started_at or task.started_at,
                    completed_at=ta.completed_at or task.completed_at,
                    last_progress_at=ta.last_progress_at or task.last_progress_at,
                    latest_timesheet_at=latest_ts_at,
                    scheduled_slots=tuple(slots_by_assignment.get(ta.id, ())),
                )
            )

        commitments: dict[UUID, list[Commitment]] = defaultdict(list)
        for c in self._execute(
            select(EmployeeCommitmentModel).where(
                EmployeeCommitmentModel.employee_id.in_(ids),
                EmployeeCommitmentModel.end_at > window_start,
                EmployeeCommitmentModel.start_at < window_end,
            )
        ).scalars():
            commitments[c.employee_id].append(
                Commitment(id=c.id, title=c.title, start_at=c.start_at, end_at=c.end_at, hours=float(c.hours))
            )

        return {
            e.id: EmployeeWorkforceData(
                employee_id=e.id,
                timezone=e.timezone,
                employment_status=e.employment_status,
                schedule=tuple(schedules.get(e.id, [])),
                attendance=tuple(attendance.get(e.id, [])),
                leaves=tuple(leaves.get(e.id, [])),
                assignments=tuple(assignments.get(e.id, [])),
                commitments=tuple(commitments.get(e.id, [])),
            )
            for e in emps
        }

    def get_holidays(self, company_id: UUID, start: date, end: date) -> list[Holiday]:
        return [
            Holiday(holiday_date=h.holiday_date, name=h.name)
            for h in self._execute(
                select(CalendarHolidayModel)
                .where(
                    CalendarHolidayModel.company_id == company_id,
                    CalendarHolidayModel.holiday_date >= start,
                    CalendarHolidayModel.holiday_date <= end,
                )
                .order_by(CalendarHolidayModel.holiday_date)
            ).scalars()
        ]

    def list_teams(self, company_id: UUID) -> list[TeamRecord]:
        team_rows = self._execute(
            select(TeamModel.id, TeamModel.name, DepartmentModel.id, DepartmentModel.name)
            .join(DepartmentModel, DepartmentModel.id == TeamModel.department_id)
            .where(DepartmentModel.company_id == company_id)
            .order_by(TeamModel.name)
        ).all()
        members_by_team: dict[UUID, list[UUID]] = defaultdict(list)
        for emp_id, t_id in self._execute(
            select(EmployeeModel.id, EmployeeModel.team_id)
            .where(
                EmployeeModel.company_id == company_id,
                EmployeeModel.team_id.is_not(None),
            )
            .order_by(EmployeeModel.employee_code)
        ).all():
            if t_id is not None:
                members_by_team[t_id].append(emp_id)
        return [
            TeamRecord(
                team_id=tid,
                team_name=tname,
                department_id=did,
                department_name=dname,
                member_ids=tuple(members_by_team.get(tid, ())),
            )
            for tid, tname, did, dname in team_rows
        ]

# ===========================================================================
# Performance Repository
# ===========================================================================

class SqlPerformanceRepository(SqlRepository):
    def get_outcomes(self, company_id: UUID, employee_ids: list[UUID]) -> dict[UUID, list[TaskOutcomeRecord]]:
        if not employee_ids:
            return {}
        rows = self._execute(
            select(
                TaskOutcomeModel,
                TaskModel,
                ProjectModel.name,
                TaskAssignmentModel.completed_at,
            )
            .join(TaskModel, TaskModel.id == TaskOutcomeModel.task_id)
            .outerjoin(ProjectModel, ProjectModel.id == TaskModel.project_id)
            .outerjoin(
                TaskAssignmentModel,
                and_(
                    TaskAssignmentModel.task_id == TaskModel.id,
                    TaskAssignmentModel.employee_id == TaskOutcomeModel.employee_id,
                ),
            )
            .where(TaskModel.company_id == company_id, TaskOutcomeModel.employee_id.in_(employee_ids))
            .order_by(TaskOutcomeModel.reviewed_at, TaskModel.task_code)
        ).all()
        task_ids = list({t.id for _, t, _, _ in rows})
        skills: dict[UUID, list[tuple[UUID, str]]] = defaultdict(list)
        if task_ids:
            for task_id, skill_id, skill_name in self._execute(
                select(TaskRequiredSkillModel.task_id, SkillModel.id, SkillModel.name)
                .join(SkillModel, SkillModel.id == TaskRequiredSkillModel.skill_id)
                .where(TaskRequiredSkillModel.task_id.in_(task_ids))
                .order_by(TaskRequiredSkillModel.is_mandatory.desc(), SkillModel.name)
            ).all():
                skills[task_id].append((skill_id, skill_name))
        result: dict[UUID, list[TaskOutcomeRecord]] = defaultdict(list)
        for o, t, pname, assign_completed_at in rows:
            sk_pairs = skills.get(t.id, [])
            result[o.employee_id].append(
                TaskOutcomeRecord(
                    task_id=t.id,
                    task_code=t.task_code,
                    title=t.title,
                    description=t.description,
                    project_id=t.project_id,
                    project_name=pname,
                    task_category=t.task_category,
                    complexity=t.complexity,
                    required_skill_ids=tuple(sorted(sid for sid, _ in sk_pairs)),
                    required_skill_names=tuple(sname for _, sname in sk_pairs),
                    quality_score=to_float(o.quality_score),
                    accepted=o.accepted,
                    rework_count=o.rework_count,
                    on_time=o.on_time,
                    delay_reason=o.delay_reason,
                    blocker_hours=float(o.blocker_hours or 0),
                    reviewed_at=o.reviewed_at,
                    completed_at=assign_completed_at or t.completed_at or o.reviewed_at,
                )
            )
        return dict(result)

    def get_project_history(self, company_id: UUID, employee_ids: list[UUID]) -> dict[UUID, dict[UUID, int]]:
        if not employee_ids:
            return {}
        result: dict[UUID, dict[UUID, int]] = defaultdict(dict)
        for emp_id, project_id, n in self._execute(
            select(TaskAssignmentModel.employee_id, TaskModel.project_id, func.count())
            .join(TaskModel, TaskModel.id == TaskAssignmentModel.task_id)
            .where(
                TaskModel.company_id == company_id,
                TaskModel.project_id.is_not(None),
                TaskAssignmentModel.employee_id.in_(employee_ids),
                TaskAssignmentModel.assignment_status == AssignmentStatus.COMPLETED,
            )
            .group_by(TaskAssignmentModel.employee_id, TaskModel.project_id)
        ).all():
            result[emp_id][project_id] = int(n)
        return dict(result)

    def record_outcome(self, company_id: UUID, outcome: NewTaskOutcome) -> UUID:
        task_status = self._execute(
            select(TaskModel.status).where(
                TaskModel.id == outcome.task_id, TaskModel.company_id == company_id
            )
        ).scalar_one_or_none()
        emp_ok = self._execute(
            select(func.count()).where(
                EmployeeModel.id == outcome.employee_id, EmployeeModel.company_id == company_id
            )
        ).scalar_one()
        if task_status is None or not emp_ok:
            raise NotFoundError("Task or employee not found")
        # Outcomes are task evidence: only for completed tasks, only for employees who worked on them.
        if task_status != TaskStatus.DONE:
            raise InputValidationError("Outcomes can only be recorded for DONE tasks")
        assigned = self._execute(
            select(func.count()).where(
                TaskAssignmentModel.task_id == outcome.task_id,
                TaskAssignmentModel.employee_id == outcome.employee_id,
            )
        ).scalar_one()
        if not assigned:
            raise InputValidationError("The employee was not assigned to this task")
        existing = self._execute(
            select(TaskOutcomeModel).where(
                TaskOutcomeModel.task_id == outcome.task_id,
                TaskOutcomeModel.employee_id == outcome.employee_id,
            )
        ).scalar_one_or_none()
        if existing is not None:
            if existing.quality_score is not None or existing.reviewer_id is not None:
                raise ConflictError("An outcome for this task and employee already exists")
            for field_name, val in outcome.model_dump().items():
                setattr(existing, field_name, val)
            with translate_db_errors():
                self._s.flush()
            return existing.id
        model = TaskOutcomeModel(**outcome.model_dump())
        try:
            with translate_db_errors():
                self._s.add(model)
                self._s.flush()
        except sa_exc.IntegrityError as exc:
            raise ConflictError("An outcome for this task and employee already exists") from exc
        return model.id

    def evaluation_summary(self, company_id: UUID) -> EvaluationSummary:
        by_status = {
            str(s.value): int(n)
            for s, n in self._execute(
                select(RecommendationRunModel.status, func.count())
                .where(RecommendationRunModel.company_id == company_id)
                .group_by(RecommendationRunModel.status)
            ).all()
        }
        avg_cov = self._execute(
            select(func.avg(RecommendationRunModel.data_coverage)).where(
                RecommendationRunModel.company_id == company_id,
                RecommendationRunModel.primary_employee_id.is_not(None),
            )
        ).scalar_one()
        # Latest recommendation per task, to compare against who actually delivered it.
        latest = (
            select(
                RecommendationRunModel.task_id,
                RecommendationRunModel.primary_employee_id,
                func.row_number()
                .over(
                    partition_by=RecommendationRunModel.task_id,
                    order_by=RecommendationRunModel.generated_at.desc(),
                )
                .label("rn"),
            )
            .where(
                RecommendationRunModel.company_id == company_id, RecommendationRunModel.task_id.is_not(None)
            )
            .subquery()
        )
        rows = self._execute(
            select(TaskOutcomeModel.employee_id, TaskOutcomeModel.quality_score, latest.c.primary_employee_id)
            .join(TaskModel, TaskModel.id == TaskOutcomeModel.task_id)
            .join(latest, (latest.c.task_id == TaskOutcomeModel.task_id) & (latest.c.rn == 1))
            .where(TaskModel.company_id == company_id)
        ).all()
        matched = [float(q) for emp, q, primary in rows if emp == primary and q is not None]
        others = [float(q) for emp, q, primary in rows if emp != primary and q is not None]
        total_outcomes = self._execute(
            select(func.count())
            .select_from(TaskOutcomeModel)
            .join(TaskModel, TaskModel.id == TaskOutcomeModel.task_id)
            .where(TaskModel.company_id == company_id)
        ).scalar_one()
        return EvaluationSummary(
            recommendations_by_status=by_status,
            average_primary_coverage=round(float(avg_cov), 4) if avg_cov is not None else None,
            outcomes_recorded=int(total_outcomes),
            outcomes_for_recommended_primary=len([1 for emp, _, primary in rows if emp == primary]),
            average_quality_recommended_primary=round(sum(matched) / len(matched), 2) if matched else None,
            average_quality_other_assignees=round(sum(others) / len(others), 2) if others else None,
        )

    def get_evaluations(
        self, company_id: UUID, employee_id: UUID, *, limit: int = 12
    ) -> list[PerformanceEvaluation]:
        rows = self._execute(
            select(PerformanceEvaluationModel)
            .where(
                PerformanceEvaluationModel.company_id == company_id,
                PerformanceEvaluationModel.employee_id == employee_id,
            )
            .order_by(PerformanceEvaluationModel.period_end.desc())
            .limit(limit)
        ).scalars()
        return [
            PerformanceEvaluation(
                period_start=m.period_start,
                period_end=m.period_end,
                technical_quality=to_float(m.technical_quality),
                delivery=to_float(m.delivery),
                collaboration=to_float(m.collaboration),
                summary=m.summary,
            )
            for m in rows
        ]

    def get_metric_snapshots(
        self, company_id: UUID, employee_id: UUID, *, limit: int = 60
    ) -> list[PerformanceMetricSnapshot]:
        rows = self._execute(
            select(PerformanceMetricModel)
            .where(
                PerformanceMetricModel.company_id == company_id,
                PerformanceMetricModel.employee_id == employee_id,
            )
            .order_by(PerformanceMetricModel.period_end.desc(), PerformanceMetricModel.metric)
            .limit(limit)
        ).scalars()
        return [
            PerformanceMetricSnapshot(
                metric=m.metric,
                period_start=m.period_start,
                period_end=m.period_end,
                value=to_float(m.value),
                sample_size=m.sample_size,
            )
            for m in rows
        ]

# ===========================================================================
# Recommendation Repository
# ===========================================================================

class SqlRecommendationRepository(SqlRepository):
    _RUN_FIELDS = (
        "task_id",
        "request_id",
        "status",
        "requested_by",
        "as_of",
        "window_start",
        "window_end",
        "task_analysis",
        "algorithm_version",
        "scoring_config_fingerprint",
        "prompt_version",
        "llm_provider",
        "llm_model",
        "primary_employee_id",
        "data_coverage",
        "explanation",
        "explanation_source",
        "revalidated_from_id",
        "result_snapshot",
        "execution_time_ms",
        "error_details",
        "thread_id",
        "idempotency_key",
        "agent_mode",
        "research_summary",
        "llm_calls",
        "llm_prompt_tokens",
        "llm_completion_tokens",
        "tool_calls_count",
        "error_category",
        "resumable",
        "retry_of_id",
    )

    def save_run(self, run: RecommendationRunRecord, request_payload: dict[str, Any]) -> None:
        values: dict[str, Any] = {f: getattr(run, f) for f in self._RUN_FIELDS}
        values["warnings"] = list(run.warnings)
        with translate_db_errors():
            existing = self._s.get(RecommendationRunModel, run.id)
            if existing is not None:
                if existing.company_id != run.company_id:
                    raise ConflictError("Recommendation id belongs to another company")
                # A resumed/retried run replaces its earlier (failed) record and children atomically.
                for model in (
                    RecommendationCandidateModel,
                    AgentExecutionLogModel,
                    AgentToolExecutionModel,
                    AgentRunErrorModel,
                ):
                    self._s.execute(delete(model).where(model.recommendation_id == run.id))
                for key, value in values.items():
                    setattr(existing, key, value)
                existing.request_payload = request_payload
            else:
                self._s.add(
                    RecommendationRunModel(
                        id=run.id, company_id=run.company_id, request_payload=request_payload, **values
                    )
                )
            self._s.flush()
            self._save_children(run)
            self._s.flush()

    def _save_children(self, run: RecommendationRunRecord) -> None:
        for cand in run.candidates:
            cm = RecommendationCandidateModel(
                recommendation_id=run.id,
                employee_id=cand.employee_id,
                rank=cand.rank,
                suitability_score=cand.suitability_score,
                eligible=cand.eligible,
                confidence=cand.confidence,
                data_coverage=cand.data_coverage,
                availability_status=cand.availability_status,
                available_capacity_hours=cand.available_capacity_hours,
                exclusion_reasons=[r.code.value for r in cand.exclusion_reasons],
            )
            self._s.add(cm)
            self._s.flush()
            for c in cand.criteria:
                self._s.add(
                    RecommendationScoreComponentModel(
                        candidate_id=cm.id,
                        criterion=c.criterion,
                        raw_score=c.raw_score,
                        score_used=c.score_used,
                        weight=c.weight,
                        weighted_score=round(c.weighted_score, 2),
                        has_evidence=c.has_evidence,
                        evidence_reference={"evidence": list(c.evidence), "details": c.details},
                    )
                )
        for seq, t in enumerate(run.trace, start=1):
            self._s.add(
                AgentExecutionLogModel(
                    recommendation_id=run.id,
                    sequence=seq,
                    node_name=t.node_name,
                    execution_status=t.execution_status,
                    duration_ms=t.duration_ms,
                    attempts=t.attempts,
                    sanitized_input_summary=t.input_summary,
                    sanitized_output_summary=t.output_summary,
                    error_message=t.error_message,
                    started_at=t.started_at,
                    finished_at=t.finished_at,
                    llm_prompt_tokens=t.llm_prompt_tokens,
                    llm_completion_tokens=t.llm_completion_tokens,
                )
            )
        for te in run.tool_executions:
            self._s.add(
                AgentToolExecutionModel(
                    recommendation_id=run.id,
                    sequence=te.sequence,
                    research_round=te.research_round,
                    tool_call_id=te.tool_call_id[:80],
                    tool_name=te.tool_name[:80],
                    status=te.status,
                    arguments_summary=te.arguments_summary,
                    result_summary=te.result_summary,
                    error_code=te.error_code,
                    duration_ms=te.duration_ms,
                )
            )
        for err in run.errors:
            self._s.add(
                AgentRunErrorModel(
                    recommendation_id=run.id,
                    node_name=err.node_name,
                    code=err.code[:60],
                    category=err.category,
                    message=err.message,
                    retryable=err.retryable,
                )
            )

    @staticmethod
    def _stored(m: RecommendationRunModel) -> StoredRecommendation:
        return StoredRecommendation(
            id=m.id,
            company_id=m.company_id,
            status=m.status,
            task_id=m.task_id,
            generated_at=m.generated_at,
            result_snapshot=m.result_snapshot,
            request_payload=m.request_payload,
            request_id=m.request_id,
            requested_by=m.requested_by,
            updated_at=m.updated_at,
            execution_time_ms=m.execution_time_ms,
            thread_id=m.thread_id,
            idempotency_key=m.idempotency_key,
            agent_mode=m.agent_mode,
            llm_provider=m.llm_provider,
            llm_model=m.llm_model,
            llm_calls=m.llm_calls,
            llm_prompt_tokens=m.llm_prompt_tokens,
            llm_completion_tokens=m.llm_completion_tokens,
            tool_calls_count=m.tool_calls_count,
            error_category=m.error_category,
            resumable=m.resumable,
            retry_of_id=m.retry_of_id,
        )

    def get_run(self, company_id: UUID, recommendation_id: UUID) -> StoredRecommendation | None:
        m = self._execute(
            select(RecommendationRunModel).where(
                RecommendationRunModel.id == recommendation_id,
                RecommendationRunModel.company_id == company_id,
            )
        ).scalar_one_or_none()
        return self._stored(m) if m else None

    def find_by_idempotency_key(self, company_id: UUID, key: str) -> StoredRecommendation | None:
        m = self._execute(
            select(RecommendationRunModel).where(
                RecommendationRunModel.company_id == company_id,
                RecommendationRunModel.idempotency_key == key,
            )
        ).scalar_one_or_none()
        return self._stored(m) if m else None

    @staticmethod
    def _owned(company_id: UUID, recommendation_id: UUID) -> Select[UUID]:
        return select(RecommendationRunModel.id).where(
            RecommendationRunModel.id == recommendation_id, RecommendationRunModel.company_id == company_id
        )

    def list_node_logs(self, company_id: UUID, recommendation_id: UUID) -> list[ExecutionTraceEntry]:
        rows = self._execute(
            select(AgentExecutionLogModel)
            .where(AgentExecutionLogModel.recommendation_id.in_(self._owned(company_id, recommendation_id)))
            .order_by(AgentExecutionLogModel.sequence)
        ).scalars()
        return [
            ExecutionTraceEntry(
                node_name=m.node_name,
                execution_status=m.execution_status,
                duration_ms=m.duration_ms,
                attempts=m.attempts,
                input_summary=m.sanitized_input_summary,
                output_summary=m.sanitized_output_summary,
                error_message=m.error_message,
                started_at=m.started_at,
                finished_at=m.finished_at,
                llm_prompt_tokens=m.llm_prompt_tokens,
                llm_completion_tokens=m.llm_completion_tokens,
            )
            for m in rows
        ]

    def list_tool_executions(self, company_id: UUID, recommendation_id: UUID) -> list[ToolExecutionRecord]:
        rows = self._execute(
            select(AgentToolExecutionModel)
            .where(AgentToolExecutionModel.recommendation_id.in_(self._owned(company_id, recommendation_id)))
            .order_by(AgentToolExecutionModel.sequence)
        ).scalars()
        return [
            ToolExecutionRecord(
                sequence=m.sequence,
                research_round=m.research_round,
                tool_call_id=m.tool_call_id,
                tool_name=m.tool_name,
                status=m.status,
                arguments_summary=m.arguments_summary,
                result_summary=m.result_summary,
                error_code=m.error_code,
                duration_ms=m.duration_ms,
            )
            for m in rows
        ]

    def list_run_errors(self, company_id: UUID, recommendation_id: UUID) -> list[RunErrorRecord]:
        rows = self._execute(
            select(AgentRunErrorModel)
            .where(AgentRunErrorModel.recommendation_id.in_(self._owned(company_id, recommendation_id)))
            .order_by(AgentRunErrorModel.created_at, AgentRunErrorModel.code)
        ).scalars()
        return [
            RunErrorRecord(
                node_name=m.node_name,
                code=m.code,
                category=m.category,
                message=m.message,
                retryable=m.retryable,
            )
            for m in rows
        ]

    def list_run_ids_before(self, cutoff: datetime) -> list[UUID]:
        return list(
            self._execute(
                select(RecommendationRunModel.id).where(RecommendationRunModel.updated_at < cutoff)
            ).scalars()
        )

    def save_task_analysis(
        self, company_id: UUID, task_id: UUID | None, analysis: dict[str, Any], analyzer_version: str
    ) -> UUID:
        m = TaskAnalysisModel(
            company_id=company_id, task_id=task_id, analysis=analysis, analyzer_version=analyzer_version
        )
        with translate_db_errors():
            self._s.add(m)
            self._s.flush()
        return m.id


class SqlAuditRepository(SqlRepository):
    def record(
        self,
        company_id: UUID | None,
        actor: str,
        action: str,
        entity_type: str,
        entity_id: str | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with translate_db_errors():
            self._s.add(
                AuditEventModel(
                    company_id=company_id,
                    actor=actor,
                    action=action,
                    entity_type=entity_type,
                    entity_id=entity_id,
                    event_metadata=metadata or {},
                )
            )
            self._s.flush()

# ===========================================================================
# SQLAlchemy Unit of Work
# ===========================================================================

class SqlAlchemyUnitOfWork:
    """PostgreSQL implementation of ``app.domain.interfaces.UnitOfWork``. Rolls back unless committed.

    ``read_only`` opens the transaction with ``SET TRANSACTION READ ONLY`` (PostgreSQL rejects any write), and
    ``statement_timeout_ms`` bounds every statement server-side. Agent tools always use both.
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        read_only: bool = False,
        statement_timeout_ms: int | None = None,
    ) -> None:
        self._factory = session_factory
        self.read_only = read_only
        self._statement_timeout_ms = statement_timeout_ms

    companies: CompanyRepository
    employees: EmployeeRepository
    tasks: TaskRepository
    workforce: WorkforceRepository
    performance: PerformanceRepository
    recommendations: RecommendationRepository
    audit: AuditRepository

    def __enter__(self) -> Self:
        self.session = self._factory()
        self.companies = SqlCompanyRepository(self.session)
        self.employees = SqlEmployeeRepository(self.session)
        self.tasks = SqlTaskRepository(self.session)
        self.workforce = SqlWorkforceRepository(self.session)
        self.performance = SqlPerformanceRepository(self.session)
        self.recommendations = SqlRecommendationRepository(self.session)
        self.audit = SqlAuditRepository(self.session)
        if self.read_only or self._statement_timeout_ms:
            try:
                with translate_db_errors():
                    if self.read_only:
                        self.session.execute(text("SET TRANSACTION READ ONLY"))
                    if self._statement_timeout_ms:
                        ms = int(self._statement_timeout_ms)
                        self.session.execute(text(f"SET LOCAL statement_timeout = {ms}"))
            except Exception:
                self.session.close()
                raise
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        try:
            self.session.rollback()  # no-op after a successful commit
        except Exception:  # noqa: S110 - closing must never mask the original error
            pass
        finally:
            self.session.close()

    def commit(self) -> None:
        with translate_db_errors():
            self.session.commit()

    def rollback(self) -> None:
        self.session.rollback()

    def ping(self) -> None:
        with translate_db_errors():
            self.session.execute(text("SELECT 1"))


class SqlAlchemyUnitOfWorkFactory:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def __call__(
        self, *, read_only: bool = False, statement_timeout_ms: int | None = None
    ) -> SqlAlchemyUnitOfWork:
        return SqlAlchemyUnitOfWork(
            self._session_factory, read_only=read_only, statement_timeout_ms=statement_timeout_ms
        )
