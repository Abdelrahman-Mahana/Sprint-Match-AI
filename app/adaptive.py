"""Read-only adaptive repositories, Unit of Work, and native-vs-adaptive data source resolver."""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import math
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TypeVar
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import SQLAlchemyError

from app.core import NotFoundError, Settings
from app.database import SqlAlchemyUnitOfWorkFactory, create_session_factory
from app.discovery import (
    _EXCLUDED_PG_SCHEMAS,
    _EXCLUDED_PG_SCHEMAS_SQL,
    DISCOVERY_VERSION,
    MappingError,
    ReadOnlySourceError,
    SchemaDiscovery,
    SchemaMapping,
    TableMapping,
    _strip_prefix,
    dialect_of,
    is_excluded_pg_schema,
    load_mapping,
    quote,
    quote_table,
    run,
    run_one,
    save_mapping,
    split_table_ref,
)
from app.domain import (
    Assignment,
    AssignmentStatus,
    AttendanceRecord,
    AttendanceStatus,
    AuditRepository,
    Company,
    CompanyRepository,
    CompletedTaskRecord,
    Employee,
    EmployeeProfile,
    EmployeeRepository,
    EmployeeSkill,
    EmployeeWorkforceData,
    EmploymentStatus,
    EvaluationSummary,
    ExecutionTraceEntry,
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
    PresenceStatus,
    ProjectMembership,
    RecommendationRepository,
    RecommendationRunRecord,
    RequiredSkill,
    RequirementSource,
    RunErrorRecord,
    ScheduleDay,
    Skill,
    SkillVerificationStatus,
    Sprint,
    StoredRecommendation,
    TaskCategory,
    TaskComplexity,
    TaskOutcomeRecord,
    TaskPriority,
    TaskProgressHistoryEntry,
    TaskProgressUpdateResult,
    TaskRecord,
    TaskRepository,
    TaskStatus,
    TeamRecord,
    ToolExecutionRecord,
    UnitOfWork,
    UnitOfWorkFactory,
    WorkforceRepository,
)
from app.llm import LLMProvider

logger = logging.getLogger(__name__)

# ===========================================================================
# Deterministic External ID Registry
# ===========================================================================

_MAX_REGISTRY_ENTRIES = 200_000


def raw_to_uuid(concept: str, raw: Any) -> UUID | None:
    if raw is None:
        return None
    if isinstance(raw, UUID):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    try:
        return UUID(text)
    except (ValueError, AttributeError):
        return uuid5(NAMESPACE_URL, f"foreign-db/{concept}/{text}")




class IdRegistry:
    """Thread-safe ``UUID -> raw id`` map per concept, filled as rows are read."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._maps: dict[str, dict[UUID, str]] = {}

    def remember(self, concept: str, raw: Any) -> UUID | None:
        uid = raw_to_uuid(concept, raw)
        if uid is None:
            return None
        text = str(raw).strip()
        with self._lock:
            mapping = self._maps.setdefault(concept, {})
            if len(mapping) >= _MAX_REGISTRY_ENTRIES:
                # Bounded: drop the oldest half rather than grow without limit.
                for key in list(mapping)[: _MAX_REGISTRY_ENTRIES // 2]:
                    del mapping[key]
            mapping[uid] = text
        return uid

    def resolve(self, concept: str, uid: UUID | None) -> str | None:
        if uid is None:
            return None
        with self._lock:
            return self._maps.get(concept, {}).get(uid)

    def resolve_or_str(self, concept: str, uid: UUID | None) -> str | None:
        if uid is None:
            return None
        return self.resolve(concept, uid) or str(uid)

    def clear(self) -> None:
        with self._lock:
            self._maps.clear()

# ===========================================================================
# Value & Enum Coercion
# ===========================================================================

E = TypeVar("E")

_TRUE = {"1", "true", "t", "yes", "y", "on", "active", "enabled"}


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def as_int(value: Any, default: int | None = None) -> int | None:
    f = as_float(value)
    return round(f) if f is not None else default


def as_bool(value: Any, default: bool | None = None) -> bool | None:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in {"0", "false", "f", "no", "n", "off", "inactive", "disabled"}:
        return False
    return default


_LOCALE_KEY_RE = re.compile(r"^[a-z]{2}(?:_[A-Za-z0-9]{2,4})?$")


def _extract_translated_dict(mapping: dict[Any, Any]) -> str | None:
    picked: Any = None
    for lang in ("en_US", "en_GB", "en"):
        candidate = mapping.get(lang)
        if isinstance(candidate, str) and candidate.strip():
            picked = candidate
            break
    if picked is None:
        for candidate in mapping.values():
            if isinstance(candidate, str) and candidate.strip():
                picked = candidate
                break
    return str(picked).strip() if picked is not None else None


def as_text(value: Any, max_len: int | None = 500) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        # Handle Odoo/ERP JSONB translatable dicts such as {"en_US": "Development", "ar_001": "..."}
        picked = _extract_translated_dict(value)
        if picked is None:
            return None
        value = picked
    text = str(value).strip()
    if not text:
        return None
    if text.startswith("{") and text.endswith("}"):
        try:
            loaded = json.loads(text)
        except ValueError:
            loaded = None
        if (
            isinstance(loaded, dict)
            and loaded
            and all(isinstance(k, str) and _LOCALE_KEY_RE.match(k) and isinstance(v, str) for k, v in loaded.items())
        ):
            picked = _extract_translated_dict(loaded)
            if not picked:
                return None
            text = picked
    return text[:max_len] if max_len else text


# Datetime handling (naive values are assumed to be UTC, which is safe for ordering)

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%m/%d/%Y",
    "%Y%m%d",
    "%d.%m.%Y",
)

_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M",
    "%d/%m/%Y %H:%M",
    "%Y/%m/%d %H:%M:%S",
)


def _epoch_to_datetime(num: float) -> datetime | None:
    """Convert Unix epoch seconds (9-10 digits) or milliseconds (12-13 digits) to UTC datetime.

    Safely ignores 8-digit %Y%m%d integers (max 99_999_999) so date-as-integer formats stay intact.
    """
    if 100_000_000 <= num <= 4_102_444_800:
        return datetime.fromtimestamp(num, tz=UTC)
    if 100_000_000_000 <= num <= 4_102_444_800_000:
        return datetime.fromtimestamp(num / 1000.0, tz=UTC)
    return None


def as_datetime(value: Any) -> datetime | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    if isinstance(value, (int, float)):
        ep = _epoch_to_datetime(float(value))
        if ep is not None:
            return ep
    text_val = str(value).strip()
    if not text_val:
        return None
    # Check numeric epoch string (9+ integer digits; leaves 8-digit YYYYMMDD to strptime below).
    if re.fullmatch(r"\d{9,13}(?:\.\d+)?", text_val):
        try:
            ep = _epoch_to_datetime(float(text_val))
            if ep is not None:
                return ep
        except (ValueError, OSError, OverflowError):
            pass
    iso_text = text_val.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(iso_text)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        pass
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(text_val, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    for fmt in _DATE_FORMATS:
        try:
            d = datetime.strptime(text_val, fmt).replace(tzinfo=UTC).date()
            return datetime(d.year, d.month, d.day, tzinfo=UTC)
        except ValueError:
            continue
    return None


def as_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    dt = as_datetime(value)
    return dt.date() if dt else None


def as_time(value: Any) -> time | None:
    if value is None or value == "":
        return None
    if isinstance(value, time):
        return value
    if isinstance(value, datetime):
        return value.time()
    text = str(value).strip()
    for fmt in ("%H:%M:%S", "%H:%M", "%I:%M %p", "%I:%M%p"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC).time()
        except ValueError:
            continue
    return None


# Enum coercion


def _enum_by_value[E](enum_cls: type[E], value: str) -> E | None:
    try:
        return enum_cls(value)  # type: ignore[call-arg]
    except ValueError:
        return None


def employment_status(
    value: Any,
    *,
    default_if_missing: EmploymentStatus = EmploymentStatus.INACTIVE,
) -> EmploymentStatus:
    raw = as_text(value, 40)
    if raw is None:
        return default_if_missing
    text = raw.upper()
    if text in EmploymentStatus.__members__:
        return EmploymentStatus[text]
    low = text.lower()
    if (
        low in {"active", "employed", "1", "true", "on", "working", "enabled", "available", "نشط", "متاح", "يعمل"}
        or as_bool(value) is True
    ):
        return EmploymentStatus.ACTIVE
    if low in {"suspended", "on_hold", "hold", "leave", "on_leave", "maternity", "parental", "إجازة", "موقوف"}:
        return EmploymentStatus.SUSPENDED
    if low in {
        "inactive",
        "terminated",
        "left",
        "resigned",
        "dismissed",
        "retired",
        "archived",
        "0",
        "false",
        "disabled",
        "غير نشط",
        "مستقيل",
        "منتهي",
    }:
        return EmploymentStatus.INACTIVE
    # Unknown text: never grant capacity on an interpretation we cannot justify.
    return EmploymentStatus.INACTIVE


_TASK_STATUS_ALIASES: dict[str, TaskStatus] = {
    "new": TaskStatus.BACKLOG,
    "backlog": TaskStatus.BACKLOG,
    "triage": TaskStatus.BACKLOG,
    "icebox": TaskStatus.BACKLOG,
    "unscheduled": TaskStatus.BACKLOG,
    "draft": TaskStatus.BACKLOG,
    "جديد": TaskStatus.BACKLOG,
    "open": TaskStatus.TODO,
    "to_do": TaskStatus.TODO,
    "todo": TaskStatus.TODO,
    "ready": TaskStatus.TODO,
    "planned": TaskStatus.TODO,
    "pending": TaskStatus.TODO,
    "queued": TaskStatus.TODO,
    "selected": TaskStatus.TODO,
    "scheduled": TaskStatus.TODO,
    "not_started": TaskStatus.TODO,
    "waiting": TaskStatus.TODO,
    "on_hold": TaskStatus.TODO,
    "04_waiting_normal": TaskStatus.TODO,
    "معلق": TaskStatus.TODO,
    "مجدول": TaskStatus.TODO,
    "in_progress": TaskStatus.IN_PROGRESS,
    "in_development": TaskStatus.IN_PROGRESS,
    "in_dev": TaskStatus.IN_PROGRESS,
    "active": TaskStatus.IN_PROGRESS,
    "wip": TaskStatus.IN_PROGRESS,
    "work_in_progress": TaskStatus.IN_PROGRESS,
    "working": TaskStatus.IN_PROGRESS,
    "started": TaskStatus.IN_PROGRESS,
    "developing": TaskStatus.IN_PROGRESS,
    "implementing": TaskStatus.IN_PROGRESS,
    "blocked": TaskStatus.IN_PROGRESS,
    "doing": TaskStatus.IN_PROGRESS,
    "01_in_progress": TaskStatus.IN_PROGRESS,
    "قيد_التنفيذ": TaskStatus.IN_PROGRESS,
    "جاري_العمل": TaskStatus.IN_PROGRESS,
    "in_review": TaskStatus.IN_REVIEW,
    "review": TaskStatus.IN_REVIEW,
    "code_review": TaskStatus.IN_REVIEW,
    "peer_review": TaskStatus.IN_REVIEW,
    "pr_review": TaskStatus.IN_REVIEW,
    "qa": TaskStatus.IN_REVIEW,
    "in_qa": TaskStatus.IN_REVIEW,
    "uat": TaskStatus.IN_REVIEW,
    "testing": TaskStatus.IN_REVIEW,
    "in_testing": TaskStatus.IN_REVIEW,
    "verification": TaskStatus.IN_REVIEW,
    "verifying": TaskStatus.IN_REVIEW,
    "staging": TaskStatus.IN_REVIEW,
    "ready_for_review": TaskStatus.IN_REVIEW,
    "02_changes_requested": TaskStatus.IN_REVIEW,
    "03_approved": TaskStatus.IN_REVIEW,
    "قيد_المراجعة": TaskStatus.IN_REVIEW,
    "قيد_الاختبار": TaskStatus.IN_REVIEW,
    "done": TaskStatus.DONE,
    "closed": TaskStatus.DONE,
    "completed": TaskStatus.DONE,
    "finished": TaskStatus.DONE,
    "resolved": TaskStatus.DONE,
    "deployed": TaskStatus.DONE,
    "shipped": TaskStatus.DONE,
    "merged": TaskStatus.DONE,
    "released": TaskStatus.DONE,
    "live": TaskStatus.DONE,
    "verified": TaskStatus.DONE,
    "delivered": TaskStatus.DONE,
    "passed": TaskStatus.DONE,
    "fixed": TaskStatus.DONE,
    "1_done": TaskStatus.DONE,
    "مكتمل": TaskStatus.DONE,
    "منجز": TaskStatus.DONE,
    "مغلق": TaskStatus.DONE,
    "cancelled": TaskStatus.CANCELLED,
    "canceled": TaskStatus.CANCELLED,
    "rejected": TaskStatus.CANCELLED,
    "wont_fix": TaskStatus.CANCELLED,
    "won't_fix": TaskStatus.CANCELLED,
    "wontfix": TaskStatus.CANCELLED,
    "archived": TaskStatus.CANCELLED,
    "dropped": TaskStatus.CANCELLED,
    "duplicate": TaskStatus.CANCELLED,
    "obsolete": TaskStatus.CANCELLED,
    "invalid": TaskStatus.CANCELLED,
    "1_canceled": TaskStatus.CANCELLED,
    "1_cancelled": TaskStatus.CANCELLED,
    "ملغي": TaskStatus.CANCELLED,
    "مرفوض": TaskStatus.CANCELLED,
}


def task_status(value: Any) -> TaskStatus:
    raw = as_text(value, 60) or ""
    if not raw:
        return TaskStatus.TODO
    upper = raw.upper()
    if upper in TaskStatus.__members__:
        return TaskStatus[upper]
    norm = re.sub(r"[\s\-]+", "_", raw.lower()).strip("_")
    exact = _TASK_STATUS_ALIASES.get(norm)
    if exact is not None:
        return exact
    low = raw.lower()
    if any(k in low for k in ("cancel", "won't fix", "wont fix", "wontfix", "archive", "drop", "reject", "obsolete", "ملغي", "مرفوض")):
        return TaskStatus.CANCELLED
    if any(k in low for k in ("done", "complet", "finish", "resolv", "clos", "ship", "deploy", "merg", "releas", "deliver", "مكتمل", "منجز")):
        return TaskStatus.DONE
    if any(k in low for k in ("review", "qa", "test", "uat", "verif", "approv", "staging", "مراجعة", "اختبار")):
        return TaskStatus.IN_REVIEW
    if any(k in low for k in ("progress", "develop", "active", "wip", "doing", "working", "block", "implement", "تنفيذ")):
        return TaskStatus.IN_PROGRESS
    if any(k in low for k in ("backlog", "triage", "draft", "icebox")):
        return TaskStatus.BACKLOG
    return TaskStatus.TODO


_TASK_PRIORITY_ALIASES: dict[str, TaskPriority] = {
    "normal": TaskPriority.MEDIUM,
    "medium": TaskPriority.MEDIUM,
    "med": TaskPriority.MEDIUM,
    "moderate": TaskPriority.MEDIUM,
    "high": TaskPriority.HIGH,
    "important": TaskPriority.HIGH,
    "urgent": TaskPriority.URGENT,
    "critical": TaskPriority.URGENT,
    "blocker": TaskPriority.URGENT,
    "highest": TaskPriority.URGENT,
    "emergency": TaskPriority.URGENT,
    "immediate": TaskPriority.URGENT,
    "low": TaskPriority.LOW,
    "minor": TaskPriority.LOW,
    "lowest": TaskPriority.LOW,
    "trivial": TaskPriority.LOW,
    "p0": TaskPriority.URGENT,
    "p1": TaskPriority.HIGH,
    "p2": TaskPriority.MEDIUM,
    "p3": TaskPriority.LOW,
    "p4": TaskPriority.LOW,
    "s0": TaskPriority.URGENT,
    "s1": TaskPriority.HIGH,
    "s2": TaskPriority.MEDIUM,
    "s3": TaskPriority.LOW,
    "s4": TaskPriority.LOW,
    "sev0": TaskPriority.URGENT,
    "sev1": TaskPriority.HIGH,
    "sev2": TaskPriority.MEDIUM,
    "sev3": TaskPriority.LOW,
    "sev4": TaskPriority.LOW,
    "0": TaskPriority.MEDIUM,
    "1": TaskPriority.URGENT,
    "2": TaskPriority.HIGH,
    "3": TaskPriority.MEDIUM,
    "4": TaskPriority.LOW,
    "5": TaskPriority.LOW,
    "عاجل": TaskPriority.URGENT,
    "حرج": TaskPriority.URGENT,
    "عالي": TaskPriority.HIGH,
    "متوسط": TaskPriority.MEDIUM,
    "منخفض": TaskPriority.LOW,
}


def task_priority(value: Any) -> TaskPriority | None:
    raw = as_text(value, 40)
    if not raw:
        return None
    low = raw.lower().strip()
    by_value = _enum_by_value(TaskPriority, low)
    if by_value is not None:
        return by_value
    compact = re.sub(r"[\s\-_]+", "", low)
    if compact in _TASK_PRIORITY_ALIASES:
        return _TASK_PRIORITY_ALIASES[compact]
    if low in _TASK_PRIORITY_ALIASES:
        return _TASK_PRIORITY_ALIASES[low]
    # Handle numeric floats such as 1.0 or 2.0
    num = as_float(value)
    if num is not None and re.fullmatch(r"\d+(?:\.0+)?", low):
        int_key = str(round(num))
        if int_key in _TASK_PRIORITY_ALIASES:
            return _TASK_PRIORITY_ALIASES[int_key]
    if any(k in low for k in ("urgent", "critical", "blocker", "p0", "sev0", "sev-0", "عاجل", "حرج")):
        return TaskPriority.URGENT
    if any(k in low for k in ("high", "important", "p1", "sev1", "sev-1", "عالي")):
        return TaskPriority.HIGH
    if any(k in low for k in ("medium", "normal", "moderate", "p2", "sev2", "sev-2", "متوسط")):
        return TaskPriority.MEDIUM
    if any(k in low for k in ("low", "minor", "trivial", "p3", "p4", "sev3", "sev-3", "منخفض")):
        return TaskPriority.LOW
    return None


def task_complexity(value: Any) -> TaskComplexity | None:
    text_val = (as_text(value, 40) or "").lower()
    if not text_val:
        return None
    # Numeric story points map onto the documented four levels.
    points = as_float(value)
    if points is not None and not any(c.isalpha() for c in text_val):
        if points <= 2:
            return TaskComplexity.LOW
        if points <= 5:
            return TaskComplexity.MEDIUM
        if points <= 13:
            return TaskComplexity.HIGH
        return TaskComplexity.CRITICAL
    aliases = {
        "trivial": TaskComplexity.LOW,
        "easy": TaskComplexity.LOW,
        "simple": TaskComplexity.LOW,
        "xs": TaskComplexity.LOW,
        "xsmall": TaskComplexity.LOW,
        "x-small": TaskComplexity.LOW,
        "extra_small": TaskComplexity.LOW,
        "s": TaskComplexity.LOW,
        "small": TaskComplexity.LOW,
        "m": TaskComplexity.MEDIUM,
        "med": TaskComplexity.MEDIUM,
        "medium": TaskComplexity.MEDIUM,
        "normal": TaskComplexity.MEDIUM,
        "moderate": TaskComplexity.MEDIUM,
        "l": TaskComplexity.HIGH,
        "large": TaskComplexity.HIGH,
        "hard": TaskComplexity.HIGH,
        "high": TaskComplexity.HIGH,
        "complex": TaskComplexity.HIGH,
        "xl": TaskComplexity.CRITICAL,
        "xlarge": TaskComplexity.CRITICAL,
        "x-large": TaskComplexity.CRITICAL,
        "extra_large": TaskComplexity.CRITICAL,
        "xxl": TaskComplexity.CRITICAL,
        "2xl": TaskComplexity.CRITICAL,
        "xx-large": TaskComplexity.CRITICAL,
        "critical": TaskComplexity.CRITICAL,
        "very_high": TaskComplexity.CRITICAL,
        "blocker": TaskComplexity.CRITICAL,
    }
    return _enum_by_value(TaskComplexity, text_val) or aliases.get(text_val)


def task_category(value: Any) -> TaskCategory | None:
    text_val = (as_text(value, 60) or "").lower().replace("-", "_").replace(" ", "_")
    return _enum_by_value(TaskCategory, text_val)


def assignment_status(value: Any) -> AssignmentStatus:
    text_val = (as_text(value, 40) or "").upper()
    if text_val in AssignmentStatus.__members__:
        return AssignmentStatus[text_val]
    low = text_val.lower()
    if low in {"active", "in_progress", "doing", "started", "running", "open", "wip"}:
        return AssignmentStatus.ACTIVE
    if low in {"completed", "done", "closed", "finished", "delivered", "shipped", "merged"}:
        return AssignmentStatus.COMPLETED
    if low in {"cancelled", "canceled", "rejected", "dropped"}:
        return AssignmentStatus.CANCELLED
    return AssignmentStatus.PLANNED


def leave_status(value: Any) -> LeaveStatus:
    text_val = (as_text(value, 40) or "").upper()
    if text_val in LeaveStatus.__members__:
        return LeaveStatus[text_val]
    low = text_val.lower()
    if low in {"approved", "accepted", "confirmed", "validate", "validate1", "validated", "granted", "taken", "مقبول", "معتمد", "موافق"}:
        return LeaveStatus.APPROVED
    if low in {"rejected", "refused", "refuse", "denied", "declined", "مرفوض"}:
        return LeaveStatus.REJECTED
    if low in {"cancelled", "canceled", "withdrawn", "revoked", "void", "ملغي"}:
        return LeaveStatus.CANCELLED
    return LeaveStatus.REQUESTED


def leave_type(value: Any) -> LeaveType:
    raw = as_text(value, 60) or ""
    if not raw:
        return LeaveType.OTHER
    upper = raw.upper()
    if upper in LeaveType.__members__:
        return LeaveType[upper]
    low = raw.lower()
    aliases = {
        "vacation": LeaveType.ANNUAL,
        "annual": LeaveType.ANNUAL,
        "holiday": LeaveType.ANNUAL,
        "paid": LeaveType.ANNUAL,
        "pto": LeaveType.ANNUAL,
        "sick": LeaveType.SICK,
        "sick_leave": LeaveType.SICK,
        "illness": LeaveType.SICK,
        "casual": LeaveType.CASUAL,
        "personal": LeaveType.CASUAL,
        "training": LeaveType.TRAINING,
        "education": LeaveType.TRAINING,
    }
    if low in aliases:
        return aliases[low]
    if any(k in low for k in ("unpaid", "without pay", "بدون راتب")):
        return LeaveType.OTHER
    if any(k in low for k in ("sick", "medical", "illness", "health", "مرضي")):
        return LeaveType.SICK
    if any(k in low for k in ("annual", "vacation", "paid time off", "paid_time_off", "pto", "holiday", "سنوي")):
        return LeaveType.ANNUAL
    if any(k in low for k in ("casual", "personal", "emergency", "عارض", "شخصي")):
        return LeaveType.CASUAL
    if any(k in low for k in ("training", "education", "study", "conference", "تدريب")):
        return LeaveType.TRAINING
    return LeaveType.OTHER


_WEEKDAY_NAMES: dict[str, int] = {
    "mon": 0,
    "monday": 0,
    "الاثنين": 0,
    "الإثنين": 0,
    "اثنين": 0,
    "tue": 1,
    "tues": 1,
    "tuesday": 1,
    "الثلاثاء": 1,
    "ثلاثاء": 1,
    "wed": 2,
    "weds": 2,
    "wednesday": 2,
    "الأربعاء": 2,
    "الاربعاء": 2,
    "أربعاء": 2,
    "اربعاء": 2,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "thursday": 3,
    "الخميس": 3,
    "خميس": 3,
    "fri": 4,
    "friday": 4,
    "الجمعة": 4,
    "جمعة": 4,
    "sat": 5,
    "saturday": 5,
    "السبت": 5,
    "سبت": 5,
    "sun": 6,
    "sunday": 6,
    "الأحد": 6,
    "الاحد": 6,
    "أحد": 6,
    "احد": 6,
}


def _parse_weekday(value: Any) -> int | None:
    """Parse integer (0=Mon..6=Sun, ISO 7=Sun) or string weekday name (English/Arabic)."""
    if value is None or isinstance(value, bool):
        return None
    n = as_int(value)
    if n is not None:
        if 0 <= n <= 6:
            return n
        if n == 7:
            return 6
        return None
    raw = as_text(value, 40)
    if not raw:
        return None
    clean = raw.strip().rstrip(".").lower()
    if clean in _WEEKDAY_NAMES:
        return _WEEKDAY_NAMES[clean]
    if len(clean) >= 3 and clean[:3] in _WEEKDAY_NAMES:
        return _WEEKDAY_NAMES[clean[:3]]
    return None


def attendance_status(value: Any) -> AttendanceStatus:
    text = (as_text(value, 40) or "").upper()
    if text in AttendanceStatus.__members__:
        return AttendanceStatus[text]
    low = text.lower()
    if low in {"present", "in", "checked_in", "office"}:
        return AttendanceStatus.PRESENT
    if low in {"remote", "wfh", "telework", "home"}:
        return AttendanceStatus.REMOTE
    if low in {"leave", "on_leave", "vacation"}:
        return AttendanceStatus.ON_LEAVE
    return AttendanceStatus.ABSENT


def skill_verification(value: Any) -> SkillVerificationStatus:
    text = (as_text(value, 40) or "").upper()
    if text in SkillVerificationStatus.__members__:
        return SkillVerificationStatus[text]
    low = text.lower()
    if low in {"verified", "validated", "certified"}:
        return SkillVerificationStatus.VERIFIED
    if low in {"rejected", "invalid"}:
        return SkillVerificationStatus.REJECTED
    if low in {"pending", "pending_review", "in_review", "to_review"}:
        return SkillVerificationStatus.PENDING_REVIEW
    return SkillVerificationStatus.SELF_DECLARED



# ===========================================================================
# Adaptive Read-Only Repositories
# ===========================================================================

MAX_ROWS = 20_000
DEFAULT_SKILL_LEVEL = 50
DEFAULT_TIMEZONE = "UTC"
DEFAULT_WORKING_WEEKDAYS = (0, 1, 2, 3, 4)

SYNTHETIC_COMPANY_ID = uuid5(NAMESPACE_URL, "foreign-db/company/default")


def _or_null(expr: str | None) -> str:
    return expr if expr is not None else "NULL"


_ROLE_SYNONYM_DROPS: dict[str, str] = {
    "Odoo": "Odoo Development",
    "Microservices Architecture": "Microservices",
    "Kafka & Event-Driven": "Kafka",
}


@dataclass(frozen=True, slots=True)
class _TaskSkillEvidence:
    skill_name: str
    task_count: int
    done_count: int
    latest_at: datetime | None
    latest_done_at: datetime | None


@dataclass(frozen=True, slots=True)
class _CachedDoneTask:
    task_id: UUID
    task_code: str
    title: str
    description: str | None
    project_id: UUID | None
    project_name: str | None
    task_category: TaskCategory | None
    complexity: TaskComplexity | None
    estimated_hours: float | None
    skill_names: tuple[str, ...]
    completed_at: datetime | None
    on_time: bool | None
    quality_score: float | None


@dataclass(frozen=True, slots=True)
class _TaskSkillSnapshot:
    watermark: tuple[Any, ...]
    task_skills: dict[UUID, tuple[str, ...]]
    all_skill_names: tuple[str, ...]
    employee_skills: dict[UUID, tuple[_TaskSkillEvidence, ...]]
    employee_done_tasks: dict[UUID, tuple[_CachedDoneTask, ...]]
    project_history: dict[UUID, dict[UUID, int]]


_EMPTY_TASK_SKILL_SNAPSHOT = _TaskSkillSnapshot(
    watermark=(),
    task_skills={},
    all_skill_names=(),
    employee_skills={},
    employee_done_tasks={},
    project_history={},
)


class AdaptiveTaskSkillCache:
    """Thread-safe watermark-invalidated cache of employee<->task links and extracted task skills."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._watermark: tuple[Any, ...] | None = None
        self._snapshot: _TaskSkillSnapshot | None = None

    def invalidate(self) -> None:
        """Clear cached snapshot so subsequent reads immediately see fresh writes."""
        with self._lock:
            self._watermark = None
            self._snapshot = None

    @staticmethod
    def _query_watermark(
        conn: Connection, mapping: SchemaMapping, *, dialect: str | None = None
    ) -> tuple[Any, ...] | None:
        tasks_tm = mapping.tasks
        task_pk = tasks_tm.col("id")
        if tasks_tm.actual_table is None or not task_pk:
            return None
        d = dialect or dialect_of(conn.engine)
        t_table = quote_table(tasks_tm.actual_table, dialect=d)
        t_pk_q = quote(task_pk, dialect=d)
        upd_col = (
            tasks_tm.col("updated_at")
            or tasks_tm.col("completed_at")
            or tasks_tm.col("started_at")
        )
        upd_expr = f"(SELECT MAX({quote(upd_col, dialect=d)}) FROM {t_table})" if upd_col else "NULL"
        ta_table = mapping.task_assignments.actual_table
        ta_expr = f"(SELECT COUNT(*) FROM {quote_table(ta_table, dialect=d)})" if ta_table else "0"
        ts_table = mapping.timesheets.actual_table
        ts_expr = f"(SELECT COUNT(*) FROM {quote_table(ts_table, dialect=d)})" if ts_table else "0"
        es_table = mapping.employee_skills.actual_table
        es_expr = f"(SELECT COUNT(*) FROM {quote_table(es_table, dialect=d)})" if es_table else "0"
        sql = (
            f"SELECT "
            f"(SELECT COUNT(*) FROM {t_table}) AS t_cnt, "
            f"(SELECT MAX({t_pk_q}) FROM {t_table}) AS t_max_id, "
            f"{upd_expr} AS t_max_upd, "
            f"{ta_expr} AS ta_cnt, "
            f"{ts_expr} AS ts_cnt, "
            f"{es_expr} AS es_cnt"
        )
        row = run_one(conn, sql)
        if row is None:
            return (0, None, None, 0, 0, 0)
        return (
            int(row.get("t_cnt") or 0),
            str(row["t_max_id"]) if row.get("t_max_id") is not None else None,
            str(row["t_max_upd"]) if row.get("t_max_upd") is not None else None,
            int(row.get("ta_cnt") or 0),
            int(row.get("ts_cnt") or 0),
            int(row.get("es_cnt") or 0),
        )

    def get_snapshot(
        self,
        conn: Connection,
        mapping: SchemaMapping,
        registry: IdRegistry,
        emp_repo: AdaptiveEmployeeRepository,
        *,
        dialect: str,
    ) -> _TaskSkillSnapshot:
        wm = self._query_watermark(conn, mapping, dialect=dialect)
        if wm is None or wm[0] == 0:
            return _EMPTY_TASK_SKILL_SNAPSHOT
        with self._lock:
            if self._watermark == wm and self._snapshot is not None:
                return self._snapshot
        built = self._build_snapshot(conn, mapping, registry, emp_repo, wm=wm, dialect=dialect)
        with self._lock:
            self._watermark = wm
            self._snapshot = built
        return built

    @staticmethod
    def _build_snapshot(
        conn: Connection,
        mapping: SchemaMapping,
        registry: IdRegistry,
        emp_repo: AdaptiveEmployeeRepository,
        *,
        wm: tuple[Any, ...],
        dialect: str,
    ) -> _TaskSkillSnapshot:
        from app.analyzer import TaskAnalyzer, clean_task_text_prefix, extract_task_skills_batch

        tasks_tm = mapping.tasks
        task_pk = tasks_tm.col("id")
        if tasks_tm.actual_table is None or not task_pk:
            return _EMPTY_TASK_SKILL_SNAPSHOT

        def _q(ident: str) -> str:
            return quote(ident, dialect=dialect)

        def _qt(tbl: str) -> str:
            return quote_table(tbl, dialect=dialect)

        # 1. Collect employee <-> task links from task_assignments and timesheets.
        emp_task_links: dict[UUID, set[UUID]] = defaultdict(set)
        ta_tm = mapping.task_assignments
        if ta_tm.actual_table is not None and ta_tm.col("task_id") and ta_tm.col("employee_id"):
            ta_task_col = ta_tm.col("task_id") or ""
            ta_emp_col = ta_tm.col("employee_id") or ""
            ta_status_col = ta_tm.col("assignment_status")
            ta_sql = (
                f"SELECT {_q(ta_task_col)} AS task_rid, {_q(ta_emp_col)} AS emp_ref, "
                f"{_or_null(_q(ta_status_col) if ta_status_col else None)} AS a_status "
                f"FROM {_qt(ta_tm.actual_table)} LIMIT {MAX_ROWS * 2}"
            )
            for r in run(conn, ta_sql):
                if r.get("a_status") is not None and assignment_status(r["a_status"]) == AssignmentStatus.CANCELLED:
                    continue
                t_uid = registry.remember("tasks", r.get("task_rid"))
                e_uid = emp_repo.resolve_employee_ref(
                    r.get("emp_ref"), col_name=ta_emp_col, table_name=ta_tm.actual_table
                )
                if t_uid is not None and e_uid is not None:
                    emp_task_links[e_uid].add(t_uid)

        ts_tm = mapping.timesheets
        if ts_tm.actual_table is not None and ts_tm.col("task_id") and ts_tm.col("employee_id"):
            ts_task_col = ts_tm.col("task_id") or ""
            ts_emp_col = ts_tm.col("employee_id") or ""
            ts_sql = (
                f"SELECT DISTINCT {_q(ts_task_col)} AS task_rid, {_q(ts_emp_col)} AS emp_ref "
                f"FROM {_qt(ts_tm.actual_table)} "
                f"WHERE {_q(ts_task_col)} IS NOT NULL AND {_q(ts_emp_col)} IS NOT NULL "
                f"LIMIT {MAX_ROWS}"
            )
            for r in run(conn, ts_sql):
                t_uid = registry.remember("tasks", r.get("task_rid"))
                e_uid = emp_repo.resolve_employee_ref(
                    r.get("emp_ref"), col_name=ts_emp_col, table_name=ts_tm.actual_table
                )
                if t_uid is not None and e_uid is not None:
                    emp_task_links[e_uid].add(t_uid)

        # 2. Optional explicit task_required_skills junction rows (supports both skills and tag lookup tables).
        explicit_req_skills: dict[UUID, list[str]] = defaultdict(list)
        trs_tm = mapping.task_required_skills
        skills_tm = mapping.skills
        if (
            trs_tm.actual_table is not None
            and trs_tm.col("task_id")
            and trs_tm.col("skill_id")
        ):
            trs_task_c = trs_tm.col("task_id") or ""
            trs_skill_c = trs_tm.col("skill_id") or ""
            trs_lkp = emp_repo._resolve_lookup_join(
                trs_tm.actual_table,
                trs_skill_c,
                value_col_candidates=_LOOKUP_LABEL_COLS,
                alias="lkp_trs",
                src_alias="trs",
            )
            trs_sql: str | None = None
            if trs_lkp is not None:
                trs_sql = (
                    f"SELECT trs.{_q(trs_task_c)} AS task_rid, {trs_lkp[1]} AS skill_name "
                    f"FROM {_qt(trs_tm.actual_table)} AS trs {trs_lkp[0]}"
                )
            elif (
                skills_tm.actual_table is not None
                and skills_tm.col("id")
                and skills_tm.col("name")
            ):
                trs_sql = (
                    f"SELECT trs.{_q(trs_task_c)} AS task_rid, "
                    f"s.{_q(skills_tm.col('name') or '')} AS skill_name "
                    f"FROM {_qt(trs_tm.actual_table)} AS trs "
                    f"JOIN {_qt(skills_tm.actual_table)} AS s "
                    f"ON s.{_q(skills_tm.col('id') or '')} = trs.{_q(trs_skill_c)}"
                )
            if trs_sql:
                for r in run(conn, trs_sql):
                    t_uid = registry.remember("tasks", r.get("task_rid"))
                    sname = as_text(r.get("skill_name"), 100)
                    if t_uid is not None and sname:
                        explicit_req_skills[t_uid].append(sname)

        # 3. Fetch lightweight task rows (capping description prefix in SQL to avoid multi-MB HTML detoast).
        alias = "t"
        desc_col = tasks_tm.col("description")
        if desc_col:
            desc_q = f"{alias}.{_q(desc_col)}"
            if dialect == "postgresql":
                desc_expr = f"SUBSTRING(CAST({desc_q} AS TEXT) FROM 1 FOR 1500)"
            elif dialect == "sqlite":
                desc_expr = f"SUBSTR({desc_q}, 1, 1500)"
            else:
                desc_expr = desc_q
        else:
            desc_expr = "NULL"

        def _t_expr(field: str) -> str:
            c = tasks_tm.col(field)
            return f"{alias}.{_q(c)}" if c else "NULL"

        joins_list: list[str] = []
        status_expr = _t_expr("status")
        status_lkp = emp_repo._resolve_lookup_join(
            tasks_tm.actual_table,
            tasks_tm.col("status"),
            value_col_candidates=_LOOKUP_LABEL_COLS,
            alias="lkp_st",
            src_alias=alias,
        )
        if status_lkp is not None:
            joins_list.append(status_lkp[0])
            status_expr = status_lkp[1]

        task_schema_cols = emp_repo._schema_columns_for_tables((tasks_tm.actual_table,)).get(
            tasks_tm.actual_table, {}
        )
        stage_upd_col = task_schema_cols.get("date_last_stage_update")
        stage_upd_expr = f"{alias}.{_q(stage_upd_col)}" if stage_upd_col else "NULL"

        select_cols = [
            f"{alias}.{_q(task_pk)} AS rid",
            f"{_t_expr('task_code')} AS task_code",
            f"{_t_expr('title')} AS title",
            f"{desc_expr} AS description_prefix",
            f"{status_expr} AS status",
            f"{_t_expr('complexity')} AS complexity",
            f"{_t_expr('estimated_hours')} AS estimated_hours",
            f"{_t_expr('planned_start')} AS planned_start",
            f"{_t_expr('deadline')} AS deadline",
            f"{_t_expr('project_id')} AS project_id",
            f"{_t_expr('task_category')} AS task_category",
            f"{_t_expr('assignee_id')} AS assignee_id",
            f"{_t_expr('skills_text')} AS skills_text",
            f"{_t_expr('started_at')} AS started_at",
            f"{_t_expr('completed_at')} AS completed_at",
            f"{_t_expr('updated_at')} AS updated_at",
            f"{stage_upd_expr} AS stage_updated_at",
            f"{_t_expr('quality_score')} AS quality_score",
        ]
        proj_tm = mapping.projects
        if proj_tm.actual_table is not None and tasks_tm.col("project_id") and proj_tm.col("id") and proj_tm.col("name"):
            joins_list.append(
                f"LEFT JOIN {_qt(proj_tm.actual_table)} AS pr "
                f"ON pr.{_q(proj_tm.col('id') or '')} = {alias}.{_q(tasks_tm.col('project_id') or '')}"
            )
            select_cols.append(f"pr.{_q(proj_tm.col('name') or '')} AS project_name")

        joins_sql = (" " + " ".join(joins_list)) if joins_list else ""
        task_sql = f"SELECT {', '.join(select_cols)} FROM {_qt(tasks_tm.actual_table)} AS {alias}{joins_sql} LIMIT {MAX_ROWS}"
        task_rows = run(conn, task_sql)

        assignee_col = tasks_tm.col("assignee_id")
        quality_col = (tasks_tm.col("quality_score") or "").lower()
        is_rating_col = "rating" in quality_col

        task_meta_by_uid: dict[UUID, dict[str, Any]] = {}
        batch_inputs: list[tuple[str | None, str | None]] = []
        batch_uids: list[UUID] = []

        for row in task_rows:
            t_uid = registry.remember("tasks", row.get("rid"))
            if t_uid is None:
                continue
            task_meta_by_uid[t_uid] = row
            if assignee_col and row.get("assignee_id") is not None:
                e_uid = emp_repo.resolve_employee_ref(
                    row["assignee_id"], col_name=assignee_col, table_name=tasks_tm.actual_table
                )
                if e_uid is not None:
                    emp_task_links[e_uid].add(t_uid)
            title_txt = as_text(row.get("title"), 300)
            raw_desc = row.get("description_prefix")
            desc_txt = raw_desc if isinstance(raw_desc, str) else as_text(raw_desc, 1500)
            batch_uids.append(t_uid)
            batch_inputs.append((title_txt, desc_txt))

        # 4. Single-pass batched skill extraction across all tasks.
        extracted_batch = extract_task_skills_batch(batch_inputs, desc_max_chars=500)
        task_skills: dict[UUID, tuple[str, ...]] = {}
        all_skills_seen: dict[str, str] = {}

        skills_text_col = tasks_tm.col("skills_text")
        use_skills_text = bool(
            skills_text_col and (not desc_col or skills_text_col.casefold() != desc_col.casefold())
        )

        for t_uid, fast_skills in zip(batch_uids, extracted_batch, strict=False):
            row = task_meta_by_uid[t_uid]
            merged: list[str] = []
            seen_low: set[str] = set()
            for sname in explicit_req_skills.get(t_uid, ()):
                k = sname.strip().casefold()
                if k and k not in seen_low:
                    seen_low.add(k)
                    merged.append(sname.strip())
            raw_st = row.get("skills_text") if use_skills_text else None
            if raw_st is not None:
                for sname in _split_skill_text(raw_st):
                    k = sname.strip().casefold()
                    if k and k not in seen_low:
                        seen_low.add(k)
                        merged.append(sname.strip())
            for sname in fast_skills:
                k = sname.strip().casefold()
                if k and k not in seen_low:
                    seen_low.add(k)
                    merged.append(sname)
            if merged:
                tup = tuple(merged)
                task_skills[t_uid] = tup
                for sname in tup:
                    all_skills_seen.setdefault(sname.casefold(), sname)

        # 5. Aggregate per-employee skill evidence, completed tasks, and project history.
        employee_skills: dict[UUID, tuple[_TaskSkillEvidence, ...]] = {}
        employee_done_tasks: dict[UUID, tuple[_CachedDoneTask, ...]] = {}
        project_history: dict[UUID, dict[UUID, int]] = {}
        done_task_cache: dict[UUID, _CachedDoneTask] = {}
        epoch = datetime.min.replace(tzinfo=UTC)

        for emp_uid, t_uids in emp_task_links.items():
            counts: dict[str, int] = defaultdict(int)
            done_counts: dict[str, int] = defaultdict(int)
            canon_for_key: dict[str, str] = {}
            latest_ts: dict[str, datetime] = {}
            latest_done_ts: dict[str, datetime] = {}
            done_candidates: list[tuple[bool, datetime, str, UUID, UUID | None, datetime | None]] = []
            emp_projects: dict[UUID, int] = defaultdict(int)

            for t_uid in t_uids:
                t_row = task_meta_by_uid.get(t_uid)
                if t_row is None:
                    continue
                row = t_row
                t_stat = task_status(row.get("status"))
                if t_stat == TaskStatus.CANCELLED:
                    continue

                raw_proj = row.get("project_id")
                proj_uid = registry.remember("projects", raw_proj) if raw_proj is not None else None
                if proj_uid is not None:
                    emp_projects[proj_uid] += 1

                explicit_comp = as_datetime(row.get("completed_at"))
                upd_dt = as_datetime(row.get("updated_at"))
                best_dt = (
                    explicit_comp
                    or upd_dt
                    or as_datetime(row.get("started_at"))
                    or as_datetime(row.get("planned_start"))
                    or as_datetime(row.get("deadline"))
                )
                is_done = t_stat == TaskStatus.DONE
                t_skills = task_skills.get(t_uid, ())

                for sname in t_skills:
                    skey = sname.casefold()
                    canon_for_key.setdefault(skey, sname)
                    counts[skey] += 1
                    if best_dt is not None:
                        prev_dt = latest_ts.get(skey)
                        if prev_dt is None or best_dt > prev_dt:
                            latest_ts[skey] = best_dt
                    if is_done:
                        done_counts[skey] += 1
                        done_dt = explicit_comp or upd_dt or best_dt
                        if done_dt is not None:
                            prev_done = latest_done_ts.get(skey)
                            if prev_done is None or done_dt > prev_done:
                                latest_done_ts[skey] = done_dt

                if is_done:
                    comp_val = explicit_comp or upd_dt
                    sort_dt = comp_val.astimezone(UTC) if comp_val is not None else epoch
                    code_str = as_text(row.get("task_code"), 80) or str(row.get("rid"))
                    done_candidates.append((bool(t_skills), sort_dt, code_str, t_uid, proj_uid, explicit_comp))

            if counts:
                ordered_keys = sorted(
                    counts,
                    key=lambda k: (-done_counts.get(k, 0), -counts[k], canon_for_key[k]),
                )
                employee_skills[emp_uid] = tuple(
                    _TaskSkillEvidence(
                        skill_name=canon_for_key[k],
                        task_count=counts[k],
                        done_count=done_counts.get(k, 0),
                        latest_at=latest_ts.get(k),
                        latest_done_at=latest_done_ts.get(k),
                    )
                    for k in ordered_keys
                )
            if done_candidates:
                done_candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                emp_done_list: list[_CachedDoneTask] = []
                for _, _, code_str, t_uid, proj_uid, explicit_comp in done_candidates[:40]:
                    cached_dt = done_task_cache.get(t_uid)
                    if cached_dt is None:
                        row = task_meta_by_uid[t_uid]
                        stage_upd_dt = as_datetime(row.get("stage_updated_at"))
                        upd_dt = as_datetime(row.get("updated_at"))
                        deadline_dt = as_datetime(row.get("deadline"))
                        comp_for_timing = explicit_comp or stage_upd_dt or upd_dt
                        on_time = (
                            (comp_for_timing <= deadline_dt)
                            if (comp_for_timing is not None and deadline_dt is not None)
                            else None
                        )
                        qual = as_float(row.get("quality_score"))
                        if qual is not None:
                            if qual <= 0.0 and is_rating_col:
                                qual = None
                            elif 0.0 < qual <= 5.0:
                                qual = round(qual * 20.0, 2)
                            else:
                                qual = max(0.0, min(100.0, qual))
                        title_str = as_text(row.get("title"), 300) or ""
                        raw_d = row.get("description_prefix")
                        clean_d = clean_task_text_prefix(
                            raw_d if isinstance(raw_d, str) else as_text(raw_d, 1500),
                            max_chars=500,
                        )
                        raw_cat = row.get("task_category")
                        t_skills = task_skills.get(t_uid, ())
                        if raw_cat is not None:
                            t_cat = task_category(raw_cat)
                        else:
                            cat_corpus = " ".join(p for p in (title_str, clean_d or "", *t_skills) if p)
                            t_cat = (
                                TaskAnalyzer._infer_category(cat_corpus, [], [])
                                if cat_corpus.strip()
                                else None
                            )
                        est_h = as_float(row.get("estimated_hours"))
                        norm_est_h = max(0.0, est_h) if est_h is not None else None
                        t_comp = task_complexity(row.get("complexity"))
                        if t_comp is None and norm_est_h is not None and norm_est_h > 0.0:
                            if norm_est_h <= 4.0:
                                t_comp = TaskComplexity.LOW
                            elif norm_est_h <= 12.0:
                                t_comp = TaskComplexity.MEDIUM
                            elif norm_est_h <= 24.0:
                                t_comp = TaskComplexity.HIGH
                            else:
                                t_comp = TaskComplexity.CRITICAL
                        cached_dt = _CachedDoneTask(
                            task_id=t_uid,
                            task_code=code_str,
                            title=title_str,
                            description=clean_d,
                            project_id=proj_uid,
                            project_name=as_text(row.get("project_name"), 200),
                            task_category=t_cat,
                            complexity=t_comp,
                            estimated_hours=norm_est_h,
                            skill_names=t_skills,
                            completed_at=comp_for_timing,
                            on_time=on_time,
                            quality_score=qual,
                        )
                        done_task_cache[t_uid] = cached_dt
                    emp_done_list.append(cached_dt)
                employee_done_tasks[emp_uid] = tuple(emp_done_list)
            if emp_projects:
                project_history[emp_uid] = dict(emp_projects)

        return _TaskSkillSnapshot(
            watermark=wm,
            task_skills=task_skills,
            all_skill_names=tuple(sorted(all_skills_seen.values())),
            employee_skills=employee_skills,
            employee_done_tasks=employee_done_tasks,
            project_history=project_history,
        )


_LOOKUP_LABEL_COLS: tuple[str, ...] = (
    "name",
    "title",
    "label",
    "code",
    "slug",
    "status",
    "stage",
    "priority",
)

_SKILL_LEVEL_LOOKUP_COLS: tuple[str, ...] = (
    "level_progress",
    "progress",
    "score",
    "value",
    "level",
    "rating",
    "name",
    "label",
    "title",
)


class AdaptiveSchemaMetadataCache:
    """Thread-safe factory-scoped cache for catalog tables, columns, and FK graph lookups."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.catalog_tables: list[str] | None = None
        self.table_cols: dict[str, dict[str, str]] = {}
        self.outgoing_fks: dict[str, list[tuple[str, str, str]]] = {}
        self.incoming_fks: dict[str, list[tuple[str, str, str]]] = {}


class AdaptiveRepository:
    """Shared plumbing: mapping lookups, dialect-safe identifier quoting, and FK-graph helpers."""

    def __init__(
        self,
        conn: Connection,
        mapping: SchemaMapping,
        registry: IdRegistry,
        *,
        dialect: str,
        company_code: str = "default",
        default_timezone: str = DEFAULT_TIMEZONE,
        default_working_weekdays: tuple[int, ...] = DEFAULT_WORKING_WEEKDAYS,
        assume_default_schedule: bool = True,
        default_daily_hours: float = 8.0,
        employee_repo: AdaptiveEmployeeRepository | None = None,
        task_skill_cache: AdaptiveTaskSkillCache | None = None,
        schema_meta_cache: AdaptiveSchemaMetadataCache | None = None,
    ) -> None:
        self._c = conn
        self._m = mapping
        self._ids = registry
        self._dialect = dialect
        self._company_code = company_code
        self._tz = default_timezone
        self._weekdays = default_working_weekdays
        self._assume_schedule = assume_default_schedule
        self._daily_hours = default_daily_hours
        self._employee_repo = employee_repo
        inherited_cache: AdaptiveTaskSkillCache | None = (
            employee_repo._task_skill_cache if employee_repo is not None else None
        )
        self._task_skill_cache: AdaptiveTaskSkillCache = (
            task_skill_cache or inherited_cache or AdaptiveTaskSkillCache()
        )
        inherited_meta: AdaptiveSchemaMetadataCache | None = (
            employee_repo._schema_meta_cache if employee_repo is not None else None
        )
        self._schema_meta_cache: AdaptiveSchemaMetadataCache = (
            schema_meta_cache or inherited_meta or AdaptiveSchemaMetadataCache()
        )

    def _q(self, ident: str) -> str:
        return quote(ident, dialect=self._dialect)

    def _qt(self, table_ref: str) -> str:
        return quote_table(table_ref, dialect=self._dialect)

    def _safe_rollback(self) -> None:
        with contextlib.suppress(Exception):
            self._c.rollback()

    def _run_optional(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
        *,
        context: str = "auxiliary query",
    ) -> list[dict[str, Any]]:
        try:
            return run(self._c, sql, params)
        except SQLAlchemyError as exc:
            logger.warning("Skipping %s after SQL error: %s", context, exc)
            self._safe_rollback()
            return []

    # mapping helpers
    def _tm(self, concept: str) -> TableMapping:
        return getattr(self._m, concept)

    def _has(self, concept: str) -> bool:
        return self._tm(concept).actual_table is not None

    def _table(self, concept: str) -> str:
        tm = self._tm(concept)
        if tm.actual_table is None:
            raise MappingError(f"The connected database has no table for {concept!r}")
        return tm.actual_table

    def _col(self, concept: str, field: str) -> str | None:
        return self._tm(concept).col(field)

    def _expr(self, concept: str, field: str, alias: str | None = None) -> str | None:
        column = self._col(concept, field)
        if column is None:
            return None
        return f"{self._q(alias)}.{self._q(column)}" if alias else self._q(column)

    def _expr_or_null(self, concept: str, field: str, alias: str | None = None) -> str:
        return _or_null(self._expr(concept, field, alias))

    def _employees(self) -> AdaptiveEmployeeRepository:
        if self._employee_repo is None:
            self._employee_repo = AdaptiveEmployeeRepository(
                self._c,
                self._m,
                self._ids,
                dialect=self._dialect,
                company_code=self._company_code,
                default_timezone=self._tz,
                default_working_weekdays=self._weekdays,
                assume_default_schedule=self._assume_schedule,
                default_daily_hours=self._daily_hours,
                task_skill_cache=self._task_skill_cache,
                schema_meta_cache=self._schema_meta_cache,
            )
        return self._employee_repo

    def _skill_snapshot(self) -> _TaskSkillSnapshot:
        emp_repo = self._employees()
        if emp_repo._snapshot_memo is None:
            emp_repo._snapshot_memo = self._task_skill_cache.get_snapshot(
                self._c,
                self._m,
                self._ids,
                emp_repo,
                dialect=self._dialect,
            )
        return emp_repo._snapshot_memo

    def _catalog_tables(self) -> list[str]:
        """Return all non-system tables/views (multi-schema qualified on PG), cached per factory."""
        cache = self._schema_meta_cache
        with cache._lock:
            if cache.catalog_tables is not None:
                return list(cache.catalog_tables)
        if self._dialect == "postgresql":
            rows = run(
                self._c,
                f"""
                SELECT
                    CASE WHEN n.nspname = current_schema() THEN c.relname
                         ELSE n.nspname || '.' || c.relname END AS table_name
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname NOT IN ({_EXCLUDED_PG_SCHEMAS_SQL})
                  AND n.nspname NOT LIKE 'pg_temp_%'
                  AND n.nspname NOT LIKE 'pg_toast_temp_%'
                  AND has_schema_privilege(n.oid, 'USAGE')
                  AND c.relkind IN ('r', 'p', 'v', 'm')
                  AND has_table_privilege(c.oid, 'SELECT')
                ORDER BY (n.nspname <> current_schema()), n.nspname, c.relname
                """,
            )
            found = [str(r["table_name"]) for r in rows]
        else:
            insp = inspect(self._c)
            found = list(insp.get_table_names())
            try:
                for v in insp.get_view_names():
                    if v not in found:
                        found.append(v)
            except Exception:
                pass
        out = [
            t
            for t in found
            if not is_excluded_pg_schema(split_table_ref(t)[0])
            and not split_table_ref(t)[1].startswith(("alembic_", "pg_", "sqlite_", "information_schema"))
            and split_table_ref(t)[1] != "spatial_ref_sys"
        ]
        with cache._lock:
            cache.catalog_tables = list(out)
        return out

    def _schema_columns_for_tables(self, table_names: tuple[str, ...]) -> dict[str, dict[str, str]]:
        """Batch-fetch {table_ref: {col_lower: actual_col_name}} supporting 'schema.table' (cached per factory)."""
        cache = self._schema_meta_cache
        with cache._lock:
            missing = [t for t in dict.fromkeys(table_names) if t and t not in cache.table_cols]
        if missing:
            fetched: dict[str, dict[str, str]] = {t: {} for t in missing}
            if self._dialect == "postgresql":
                clauses: list[str] = []
                params: dict[str, Any] = {}
                for i, t_ref in enumerate(missing):
                    sch, tbl = split_table_ref(t_ref)
                    params[f"tbl_{i}"] = tbl
                    if sch is None:
                        clauses.append(f"(n.nspname = current_schema() AND c.relname = :tbl_{i})")
                    else:
                        params[f"sch_{i}"] = sch
                        clauses.append(f"(n.nspname = :sch_{i} AND c.relname = :tbl_{i})")
                sql = (
                    "SELECT "
                    "  CASE WHEN n.nspname = current_schema() THEN c.relname "
                    "       ELSE n.nspname || '.' || c.relname END AS table_name, "
                    "  a.attname AS column_name "
                    "FROM pg_attribute a "
                    "JOIN pg_class c ON c.oid = a.attrelid "
                    "JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE c.relkind IN ('r', 'p', 'v', 'm') "
                    "  AND a.attnum > 0 "
                    "  AND NOT a.attisdropped "
                    f"  AND ({' OR '.join(clauses)})"
                )
                for row in run(self._c, sql, params):
                    t_name = str(row["table_name"])
                    c_name = str(row["column_name"])
                    fetched.setdefault(t_name, {})[c_name.lower()] = c_name
            else:
                insp = inspect(self._c)
                tables_by_schema: dict[str | None, set[str]] = {}
                for t_ref in missing:
                    sch, tbl = split_table_ref(t_ref)
                    if sch not in tables_by_schema:
                        names = set(insp.get_table_names(schema=sch))
                        try:
                            names |= set(insp.get_view_names(schema=sch))
                        except Exception:
                            pass
                        tables_by_schema[sch] = names
                    if tbl in tables_by_schema[sch]:
                        try:
                            fetched[t_ref] = {
                                str(c["name"]).lower(): str(c["name"])
                                for c in insp.get_columns(tbl, schema=sch)
                            }
                        except Exception:
                            fetched[t_ref] = {}
            with cache._lock:
                for t_ref, cols_d in fetched.items():
                    cache.table_cols[t_ref] = cols_d
        with cache._lock:
            return {t: dict(cache.table_cols.get(t, {})) for t in table_names if t}

    def _outgoing_fks(self, table_name: str) -> list[tuple[str, str, str]]:
        """Return cached [(local_col, ref_table, ref_col), ...] for all FKs originating on table_name."""
        cache = self._schema_meta_cache
        with cache._lock:
            if table_name in cache.outgoing_fks:
                return list(cache.outgoing_fks[table_name])
        sch, tbl = split_table_ref(table_name)
        out: list[tuple[str, str, str]] = []
        if self._dialect == "postgresql":
            if sch is None:
                sch_clause = "n.nspname = current_schema()"
                params: dict[str, Any] = {"tbl": tbl}
            else:
                sch_clause = "n.nspname = :sch"
                params = {"sch": sch, "tbl": tbl}
            rows = run(
                self._c,
                f"""
                SELECT
                    a_src.attname AS local_col,
                    CASE WHEN n_ref.nspname = current_schema() THEN ref.relname
                         ELSE n_ref.nspname || '.' || ref.relname END AS ref_table,
                    a_ref.attname AS ref_col
                FROM pg_constraint con
                JOIN pg_class src ON src.oid = con.conrelid
                JOIN pg_namespace n ON n.oid = src.relnamespace
                JOIN pg_class ref ON ref.oid = con.confrelid
                JOIN pg_namespace n_ref ON n_ref.oid = ref.relnamespace
                CROSS JOIN LATERAL unnest(con.conkey, con.confkey)
                    WITH ORDINALITY AS k(src_attnum, ref_attnum, ord)
                JOIN pg_attribute a_src
                    ON a_src.attrelid = con.conrelid AND a_src.attnum = k.src_attnum
                JOIN pg_attribute a_ref
                    ON a_ref.attrelid = con.confrelid AND a_ref.attnum = k.ref_attnum
                WHERE con.contype = 'f'
                  AND {sch_clause}
                  AND src.relname = :tbl
                  AND n_ref.nspname NOT IN ({_EXCLUDED_PG_SCHEMAS_SQL})
                  AND n_ref.nspname NOT LIKE 'pg_temp_%'
                  AND n_ref.nspname NOT LIKE 'pg_toast_temp_%'
                  AND has_schema_privilege(n_ref.oid, 'USAGE')
                  AND has_table_privilege(ref.oid, 'SELECT')
                ORDER BY con.conname, k.ord
                """,
                params,
            )
            for row in rows:
                if row.get("local_col") and row.get("ref_table") and row.get("ref_col"):
                    out.append((str(row["local_col"]), str(row["ref_table"]), str(row["ref_col"])))
        else:
            insp = inspect(self._c)
            default_schema = getattr(insp, "default_schema_name", None)
            try:
                fks = insp.get_foreign_keys(tbl, schema=sch)
            except Exception:
                fks = []
            for fk in fks:
                locals_ = fk.get("constrained_columns") or []
                remotes_ = fk.get("referred_columns") or []
                ref_tbl = fk.get("referred_table")
                ref_sch = fk.get("referred_schema")
                if ref_tbl and ref_sch and ref_sch != default_schema:
                    ref_tbl = f"{ref_sch}.{ref_tbl}"
                if ref_tbl and len(locals_) == len(remotes_):
                    for loc, rem in zip(locals_, remotes_, strict=False):
                        out.append((str(loc), str(ref_tbl), str(rem)))
        with cache._lock:
            cache.outgoing_fks[table_name] = list(out)
        return out

    def _incoming_fks(self, target_table: str) -> list[tuple[str, str, str]]:
        """Return cached [(src_table, local_col, ref_col), ...] for all FKs pointing TO target_table."""
        cache = self._schema_meta_cache
        with cache._lock:
            if target_table in cache.incoming_fks:
                return list(cache.incoming_fks[target_table])
        sch, tbl = split_table_ref(target_table)
        out: list[tuple[str, str, str]] = []
        if self._dialect == "postgresql":
            if sch is None:
                sch_clause = "n_ref.nspname = current_schema()"
                params: dict[str, Any] = {"tbl": tbl}
            else:
                sch_clause = "n_ref.nspname = :sch"
                params = {"sch": sch, "tbl": tbl}
            rows = run(
                self._c,
                f"""
                SELECT
                    CASE WHEN n.nspname = current_schema() THEN src.relname
                         ELSE n.nspname || '.' || src.relname END AS src_table,
                    a_src.attname AS local_col,
                    a_ref.attname AS ref_col
                FROM pg_constraint con
                JOIN pg_class src ON src.oid = con.conrelid
                JOIN pg_namespace n ON n.oid = src.relnamespace
                JOIN pg_class ref ON ref.oid = con.confrelid
                JOIN pg_namespace n_ref ON n_ref.oid = ref.relnamespace
                CROSS JOIN LATERAL unnest(con.conkey, con.confkey)
                    WITH ORDINALITY AS k(src_attnum, ref_attnum, ord)
                JOIN pg_attribute a_src
                    ON a_src.attrelid = con.conrelid AND a_src.attnum = k.src_attnum
                JOIN pg_attribute a_ref
                    ON a_ref.attrelid = con.confrelid AND a_ref.attnum = k.ref_attnum
                WHERE con.contype = 'f'
                  AND {sch_clause}
                  AND ref.relname = :tbl
                  AND n.nspname NOT IN ({_EXCLUDED_PG_SCHEMAS_SQL})
                  AND n.nspname NOT LIKE 'pg_temp_%'
                  AND n.nspname NOT LIKE 'pg_toast_temp_%'
                  AND has_schema_privilege(n.oid, 'USAGE')
                  AND has_table_privilege(src.oid, 'SELECT')
                ORDER BY src.relname, con.conname, k.ord
                """,
                params,
            )
            for row in rows:
                if row.get("src_table") and row.get("local_col") and row.get("ref_col"):
                    out.append((str(row["src_table"]), str(row["local_col"]), str(row["ref_col"])))
        else:
            for cand in self._catalog_tables():
                if cand == target_table:
                    continue
                for loc, ref_t, ref_c in self._outgoing_fks(cand):
                    if ref_t == target_table:
                        out.append((cand, loc, ref_c))
        with cache._lock:
            cache.incoming_fks[target_table] = list(out)
        return out

    def _fk_target_for_column(self, table_name: str, column_name: str) -> tuple[str, str] | None:
        """Return (referred_table, referred_column) for a single FK column, supporting schema.table."""
        col_low = column_name.lower()
        for loc, ref_tbl, ref_col in self._outgoing_fks(table_name):
            if loc.lower() == col_low:
                return ref_tbl, ref_col
        return None

    def _match_unconstrained_lookup_table(
        self,
        source_table: str,
        source_col: str,
        value_col_candidates: tuple[str, ...],
    ) -> tuple[str, str] | None:
        """When an *_id column lacks a SQL FK constraint, find a matching lookup table by stem."""
        col_low = source_col.lower()
        if not col_low.endswith("_id"):
            return None
        stem = col_low[:-3].strip("_")
        if not stem or stem in ("user", "employee", "emp", "task", "project", "company", "department", "team"):
            return None
        stems = {stem, f"{stem}s", f"{stem}es"}
        if stem.endswith("y") and len(stem) > 2:
            stems.add(f"{stem[:-1]}ies")
        if stem == "holiday_status":
            stems |= {"leave_type", "leave_types", "holiday_status", "holiday_types"}
        elif stem in ("stage", "status", "state"):
            stems |= {
                "stage",
                "stages",
                "task_stage",
                "task_stages",
                "task_type",
                "task_types",
                "status",
                "statuses",
                "task_status",
                "task_statuses",
                "workflow_stage",
                "workflow_stages",
            }
        elif stem == "priority":
            stems |= {"priority", "priorities", "task_priority", "task_priorities"}
        elif stem == "skill_level":
            stems |= {"skill_level", "skill_levels", "proficiency_level", "proficiency_levels"}

        candidates = [
            t
            for t in self._catalog_tables()
            if t != source_table
            and (_strip_prefix(t).lower() in stems or split_table_ref(t)[1].lower() in stems)
        ]
        if not candidates:
            return None
        cols_map = self._schema_columns_for_tables(tuple(candidates))
        for cand in candidates:
            cols = cols_map.get(cand, {})
            if "id" in cols and any(v in cols for v in value_col_candidates):
                return cand, cols["id"]
        return None

    def _resolve_lookup_join(
        self,
        source_table: str,
        source_col: str | None,
        *,
        value_col_candidates: tuple[str, ...],
        alias: str,
        src_alias: str,
    ) -> tuple[str, str] | None:
        """Return (LEFT JOIN sql, value_expr) when source_col is an FK (or lookup *_id) to a label table."""
        if not source_col:
            return None
        target = self._fk_target_for_column(source_table, source_col)
        if target is None and source_col.lower().endswith("_id"):
            target = self._match_unconstrained_lookup_table(source_table, source_col, value_col_candidates)
        if target is None:
            return None
        ref_table, ref_pk = target
        cols = self._schema_columns_for_tables((ref_table,)).get(ref_table, {})
        if not cols or ref_pk.lower() not in cols:
            return None
        val_col = next((cols[c] for c in value_col_candidates if c in cols), None)
        if not val_col:
            pk_low = ref_pk.lower()
            val_col = next(
                (
                    actual
                    for low, actual in cols.items()
                    if low != pk_low
                    and not low.endswith("_id")
                    and low != "id"
                    and any(tok in low for tok in ("name", "title", "label", "code", "status", "stage", "level"))
                ),
                None,
            )
        if not val_col:
            return None
        pk_actual = cols[ref_pk.lower()]
        join_sql = (
            f"LEFT JOIN {self._qt(ref_table)} AS {self._q(alias)} "
            f"ON {self._q(alias)}.{self._q(pk_actual)} = {self._q(src_alias)}.{self._q(source_col)}"
        )
        return join_sql, f"{self._q(alias)}.{self._q(val_col)}"

    def _company_id(self) -> UUID:
        return SYNTHETIC_COMPANY_ID

    def synthetic_company(self) -> Company:
        return Company(
            id=SYNTHETIC_COMPANY_ID,
            code=self._company_code,
            name="Connected database",
            timezone=self._tz,
            working_weekdays=self._weekdays,
        )


# Companies


class AdaptiveCompanyRepository(AdaptiveRepository):
    def _rows(self) -> list[dict[str, Any]]:
        if not self._has("companies"):
            return []
        c = self._qt(self._table("companies"))
        alias = "c"
        id_col = self._col("companies", "id")
        rid = f"{alias}.{self._q(id_col)}" if id_col else self._expr_or_null("companies", "code", alias)
        sql = (
            f"SELECT {rid} AS rid, "
            f"{self._expr_or_null('companies', 'code', alias)} AS company_code, "
            f"{self._expr_or_null('companies', 'name', alias)} AS company_name, "
            f"{self._expr_or_null('companies', 'timezone', alias)} AS timezone "
            f"FROM {c} AS {alias}"
        )
        return run(self._c, sql)

    def _to_domain(self, row: dict[str, Any], fallback_code: str) -> Company | None:
        uid = self._ids.remember("companies", row.get("rid") or row.get("company_code"))
        if uid is None:
            return None
        return Company(
            id=uid,
            code=as_text(row.get("company_code"), 60) or fallback_code,
            name=as_text(row.get("company_name"), 200) or "Connected database",
            timezone=as_text(row.get("timezone"), 60) or self._tz,
            working_weekdays=self._weekdays,
        )

    def get_by_code(self, code: str) -> Company | None:
        rows = self._rows()
        for row in rows:
            if (as_text(row.get("company_code"), 60) or "").lower() == code.strip().lower():
                return self._to_domain(row, code)
        if rows:
            return self._to_domain(rows[0], code)
        # Single-tenant source: one synthetic company when employees exist.
        return self.synthetic_company() if self._has("employees") else None

    def get(self, company_id: UUID) -> Company | None:
        if company_id == SYNTHETIC_COMPANY_ID:
            return self.synthetic_company()
        for row in self._rows():
            uid = self._ids.remember("companies", row.get("rid") or row.get("company_code"))
            if uid == company_id:
                return self._to_domain(row, self._company_code)
        return None


# Employees


_JOB_TITLE_COL_CANDIDATES: tuple[str, ...] = (
    "name",
    "title",
    "title_name",
    "job_title",
    "job_name",
    "designation",
    "designation_name",
    "position_name",
    "role_name",
    "occupation",
    "label",
)

_JOB_ID_COL_RE = re.compile(
    r"^(?:job|job_?position|job_?title|designation|position|role|title|grade|occupation)_?id$",
    re.IGNORECASE,
)

_JOB_TABLE_NAME_RE = re.compile(
    r"^(?:job|jobs|job_?positions?|job_?titles?|designations?|positions?|roles?|titles?|grades?|occupations?)$",
    re.IGNORECASE,
)

_CONTRACT_TABLE_NAME_RE = re.compile(
    r"(?:contract|employment|tenure|job_?history|position_?history)",
    re.IGNORECASE,
)

_CONTACT_REF_COL_RE = re.compile(
    r"(?:^|_)(?:work_?contact|contact|partner|profile|person)_?id$",
    re.IGNORECASE,
)

_CONTACT_TABLE_NAME_RE = re.compile(
    r"(?:partner|contact|person|profile)",
    re.IGNORECASE,
)

_CONTACT_TITLE_COL_CANDIDATES: tuple[str, ...] = (
    "function",
    "job_title",
    "designation",
    "occupation",
    "headline",
    "title",
    "role",
)

_TZ_REF_COL_RE = re.compile(
    r"(?:^|_)(?:resource|calendar|work_?calendar|schedule|location|office|site|branch|timezone)_?id$",
    re.IGNORECASE,
)

_TZ_COL_CANDIDATES: tuple[str, ...] = ("tz", "timezone", "time_zone")

_USERS_BRIDGE_TABLE_RE = re.compile(
    r"^(?:users?|user_?accounts?|auth_?users?|app_?users?|login_?users?|accounts)$",
    re.IGNORECASE,
)

_CALENDAR_REF_COL_RE = re.compile(
    r"(?:^|_)(?:resource_?calendar|work_?calendar|calendar|work_?schedule|shift_?group|shift_?plan|schedule_?template)_?id$",
    re.IGNORECASE,
)

_FIRST_NAME_COL_CANDIDATES: tuple[str, ...] = ("first_name", "given_name", "fname")
_LAST_NAME_COL_CANDIDATES: tuple[str, ...] = ("last_name", "family_name", "surname", "lname")

_SKILL_TO_ROLE: dict[str, str] = {
    "odoo development": "Odoo Developer",
    "odoo": "Odoo Developer",
    "flutter": "Flutter Developer",
    "dart": "Flutter Developer",
    "react native": "Mobile Developer",
    "ios": "Mobile Developer",
    "android": "Mobile Developer",
    "swift": "Mobile Developer",
    "kotlin": "Mobile Developer",
    "qa testing": "QA Engineer",
    "playwright": "QA Engineer",
    "cypress": "QA Engineer",
    "selenium": "QA Engineer",
    "automated testing": "QA Engineer",
    "machine learning": "AI / ML Engineer",
    "ai": "AI / ML Engineer",
    "deep learning": "AI / ML Engineer",
    "nlp": "AI / ML Engineer",
    "computer vision": "AI / ML Engineer",
    "langchain": "AI / ML Engineer",
    "data science": "Data Scientist",
    "api security": "Security Engineer",
    "cybersecurity": "Security Engineer",
    "security": "Security Engineer",
    "react": "Frontend Developer",
    "next.js": "Frontend Developer",
    "vue": "Frontend Developer",
    "angular": "Frontend Developer",
    "typescript": "Frontend Developer",
    "javascript": "Frontend Developer",
    "html/css": "Frontend Developer",
    "python": "Python Developer",
    "fastapi": "Backend Developer",
    "django": "Backend Developer",
    "node.js": "Backend Developer",
    "java": "Backend Developer",
    "spring": "Backend Developer",
    "go": "Backend Developer",
    "c#": "Backend Developer",
    ".net": "Backend Developer",
    "php": "Backend Developer",
    "rest apis": "Backend Developer",
    "graphql": "Backend Developer",
    "docker": "DevOps Engineer",
    "kubernetes": "DevOps Engineer",
    "aws": "Cloud / DevOps Engineer",
    "terraform": "DevOps Engineer",
    "ci/cd": "DevOps Engineer",
    "linux & bash": "DevOps Engineer",
    "postgresql": "Database Engineer",
    "sql": "Database Engineer",
    "mysql": "Database Engineer",
    "database design": "Database Engineer",
    "data import & excel": "Data Analyst",
    "ui/ux design": "UI/UX Designer",
    "figma": "UI/UX Designer",
}

_DEPT_TO_ROLE: dict[str, str] = {
    "development": "Software Developer",
    "engineering": "Software Engineer",
    "software": "Software Developer",
    "pmo": "Project Coordinator",
    "qa": "QA Engineer",
    "qa and qc": "QA Engineer",
    "quality": "QA Engineer",
    "quality assurance": "QA Engineer",
    "security": "Security Specialist",
    "cybersecurity": "Security Specialist",
    "r&d": "R&D Specialist",
    "research": "R&D Specialist",
    "research & development": "R&D Specialist",
    "ai": "AI Specialist",
    "artificial intelligence": "AI Specialist",
    "erp": "ERP Specialist",
    "administration": "Operations & Admin",
    "admin": "Operations & Admin",
    "call center": "Support Specialist",
    "support": "Support Specialist",
}


def _role_from_skills(skill_names: list[str], dept_name: str | None) -> str | None:
    if not skill_names:
        return None
    # Prefer specific technical roles among top 3 skills before functional domain tags.
    for sname in skill_names[:3]:
        mapped = _SKILL_TO_ROLE.get(sname.strip().casefold())
        if mapped:
            return mapped
    if dept_name and dept_name.strip().lower() in ("development", "engineering", "software"):
        return "Software Developer"
    return f"{skill_names[0].strip()} Specialist"


def _role_from_department(dept_name: str) -> str:
    clean = dept_name.strip()
    mapped = _DEPT_TO_ROLE.get(clean.casefold())
    return mapped or f"{clean} Specialist"


class AdaptiveEmployeeRepository(AdaptiveRepository):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cache: list[dict[str, Any]] | None = None
        self._pk_map: dict[str, UUID] = {}
        self._user_id_map: dict[str, UUID] = {}
        self._email_map: dict[str, UUID] = {}
        self._code_map: dict[str, UUID] = {}
        self._name_map: dict[str, UUID] = {}
        self._users_bridge_tables: set[str] = set()
        self._user_contact_map: dict[str, str] = {}
        self._user_contact_fk_target: tuple[str, str] | None = None
        self._aux_ref_cols: dict[str, str] = {}
        self._managed_dept_by_emp: dict[UUID, tuple[UUID | None, str]] = {}
        self._managed_projects_by_emp: dict[UUID, int] = {}
        self._explicit_skills_memo: dict[str, Skill] | None = None
        self._explicit_alias_memo: dict[str, Skill] | None = None
        self._skills_memo: dict[UUID, list[EmployeeSkill]] | None = None
        self._snapshot_memo: _TaskSkillSnapshot | None = None

    def _resolve_full_name(self, row: dict[str, Any], code: str) -> str:
        first_txt = as_text(row.get("first_name"), 100)
        last_txt = as_text(row.get("last_name"), 100)
        raw_full = as_text(row.get("full_name"), 200)
        full_col = self._col("employees", "full_name")
        first_col = self._col("employees", "first_name")
        if first_txt and last_txt and (
            raw_full is None
            or (full_col and first_col and full_col.lower() == first_col.lower())
            or raw_full.lower() == first_txt.lower()
        ):
            return f"{first_txt} {last_txt}"
        return raw_full or " ".join(p for p in (first_txt, last_txt) if p) or code

    # rows
    def rows(self) -> list[dict[str, Any]]:
        if self._cache is not None:
            return self._cache
        if not self._has("employees") or self._col("employees", "id") is None:
            self._cache = []
            return self._cache

        alias = "e"
        emp_table = self._table("employees")
        table = self._qt(emp_table)
        id_col = self._col("employees", "id")
        emp_cols = self._schema_columns_for_tables((emp_table,)).get(emp_table, {})
        job_id_col = self._col("employees", "job_id") or next(
            (actual for low, actual in emp_cols.items() if _JOB_ID_COL_RE.match(low)),
            None,
        )
        first_name_col = self._col("employees", "first_name") or next(
            (emp_cols[c] for c in _FIRST_NAME_COL_CANDIDATES if c in emp_cols),
            None,
        )
        last_name_col = self._col("employees", "last_name") or next(
            (emp_cols[c] for c in _LAST_NAME_COL_CANDIDATES if c in emp_cols),
            None,
        )

        # Discover auxiliary outgoing ref columns dynamically from FK graph + generic column patterns.
        mapped_emp_cols_low = {
            c.lower()
            for c in (
                id_col,
                job_id_col,
                self._col("employees", "department_id"),
                self._col("employees", "team_id"),
                self._col("employees", "company_id"),
                self._col("employees", "user_id"),
            )
            if c
        }
        aux_ref_cols: dict[str, str] = {}
        for local_col, _ref_tbl, _ref_col in self._outgoing_fks(emp_table):
            low = local_col.lower()
            if low not in mapped_emp_cols_low and low in emp_cols:
                aux_ref_cols[low] = emp_cols[low]
        for low, actual in emp_cols.items():
            if low in mapped_emp_cols_low or low in aux_ref_cols:
                continue
            if _CONTACT_REF_COL_RE.search(low) or _TZ_REF_COL_RE.search(low) or _CALENDAR_REF_COL_RE.search(low):
                aux_ref_cols[low] = actual
        self._aux_ref_cols = aux_ref_cols

        job_title_col = self._col("employees", "job_title")
        if job_title_col and job_id_col and job_title_col.lower() == job_id_col.lower():
            job_title_col = None

        select_parts = [f"{alias}.{self._q(id_col or 'id')} AS rid"]
        joins: list[str] = []
        for field, out_name in (
            ("employee_code", "employee_code"),
            ("full_name", "full_name"),
            ("email", "email"),
            ("job_title", "job_title"),
            ("hire_date", "hire_date"),
            ("employment_status", "employment_status"),
            ("experience_years", "experience_years"),
            ("timezone", "timezone"),
            ("department_id", "department_id"),
            ("department_name", "direct_department_name"),
            ("team_id", "team_id"),
            ("team_name", "direct_team_name"),
            ("skills_text", "skills_text"),
            ("bio", "bio"),
            ("weekly_hours", "weekly_hours"),
            ("daily_hours", "daily_hours"),
            ("rating", "rating"),
            ("user_id", "user_id"),
        ):
            if field == "job_title" and job_title_col is None:
                select_parts.append("NULL AS job_title")
            else:
                select_parts.append(f"{self._expr_or_null('employees', field, alias)} AS {out_name}")

        select_parts.append(
            f"{alias}.{self._q(first_name_col)} AS first_name" if first_name_col else "NULL AS first_name"
        )
        select_parts.append(
            f"{alias}.{self._q(last_name_col)} AS last_name" if last_name_col else "NULL AS last_name"
        )
        select_parts.append(
            f"{alias}.{self._q(job_id_col)} AS job_id" if job_id_col else "NULL AS job_id"
        )
        for low, actual in aux_ref_cols.items():
            select_parts.append(f"{alias}.{self._q(actual)} AS {self._q(f'_aux_{low}')}")

        dept = self._tm("departments")
        if self._has("departments") and self._col("employees", "department_id"):
            dept_id, dept_name = dept.col("id"), dept.col("name")
            if dept_id and dept_name:
                joins.append(
                    f"LEFT JOIN {self._qt(dept.actual_table or '')} AS d "
                    f"ON d.{self._q(dept_id)} = {alias}.{self._q(self._col('employees', 'department_id') or '')}"
                )
                select_parts.append(f"d.{self._q(dept_name)} AS department_name")

        team = self._tm("teams")
        if self._has("teams") and self._col("employees", "team_id"):
            team_id, team_name = team.col("id"), team.col("name")
            if team_id and team_name:
                joins.append(
                    f"LEFT JOIN {self._qt(team.actual_table or '')} AS tm "
                    f"ON tm.{self._q(team_id)} = {alias}.{self._q(self._col('employees', 'team_id') or '')}"
                )
                select_parts.append(f"tm.{self._q(team_name)} AS team_name")

        sql = f"SELECT {', '.join(select_parts)} FROM {table} AS {alias} {' '.join(joins)} LIMIT {MAX_ROWS}"
        rows = run(self._c, sql)
        pk_map: dict[str, UUID] = {}
        user_map: dict[str, UUID] = {}
        email_map: dict[str, UUID] = {}
        code_map: dict[str, UUID] = {}
        name_counts: dict[str, int] = defaultdict(int)
        name_candidate: dict[str, UUID] = {}

        for row in rows:
            uid = self._ids.remember("employees", row["rid"])
            row["_uid"] = uid
            if uid is None:
                continue
            rid_key = str(row["rid"]).strip()
            if rid_key:
                pk_map[rid_key] = uid
            raw_user_id = row.get("user_id")
            if raw_user_id is not None:
                u_key = str(raw_user_id).strip()
                if u_key:
                    user_map.setdefault(u_key, uid)
            email_val = as_text(row.get("email"), 254)
            if email_val:
                email_map.setdefault(email_val.lower(), uid)
            code_val = as_text(row.get("employee_code"), 60)
            if code_val:
                code_map.setdefault(code_val.lower(), uid)
            resolved_name = self._resolve_full_name(row, code_val or rid_key or str(uid))
            row["_resolved_full_name"] = resolved_name
            if resolved_name:
                n_key = resolved_name.strip().lower()
                name_counts[n_key] += 1
                name_candidate[n_key] = uid

        self._pk_map = pk_map
        self._user_id_map = user_map
        self._email_map = email_map
        self._code_map = code_map
        # Only unique full names enter _name_map so ambiguous names never mis-attribute tasks.
        self._name_map = {k: v for k, v in name_candidate.items() if name_counts[k] == 1}
        self._cache = rows

        if rows:
            self._load_users_bridge(emp_table)
            self._backfill_explicit_job_titles(rows, emp_table, job_id_col, aux_ref_cols)
            self._backfill_timezones(rows, emp_table, aux_ref_cols)
            self._load_manager_signals(rows)
        return rows

    def _load_users_bridge(self, emp_table: str) -> None:
        """Discover generic users/accounts bridge tables and map user_id -> employee UUID via FK or email."""
        candidate_tables: list[str] = []
        seen: set[str] = {emp_table}
        emp_schema, _ = split_table_ref(emp_table)

        def _is_excluded_table(tbl: str) -> bool:
            sch, _ = split_table_ref(tbl)
            return bool(sch and (sch.lower() in _EXCLUDED_PG_SCHEMAS or is_excluded_pg_schema(sch)))

        def _add_cand(tbl: str | None) -> None:
            if tbl and tbl not in seen and not _is_excluded_table(tbl):
                seen.add(tbl)
                candidate_tables.append(tbl)

        # 1. Explicit FK from employees.user_id
        emp_user_col = self._col("employees", "user_id")
        if emp_user_col:
            fk = self._fk_target_for_column(emp_table, emp_user_col)
            if fk is not None:
                _add_cand(fk[0])

        # 2. Explicit FKs from mapped task/workforce employee-ref columns pointing to a non-employee table
        for concept, field in (
            ("tasks", "assignee_id"),
            ("task_assignments", "employee_id"),
            ("timesheets", "employee_id"),
            ("leaves", "employee_id"),
            ("attendance", "employee_id"),
        ):
            tm = self._tm(concept)
            col = tm.col(field)
            if tm.actual_table and col:
                fk = self._fk_target_for_column(tm.actual_table, col)
                if fk is not None and fk[0] != emp_table:
                    _add_cand(fk[0])

        # 3. Unmapped catalog tables matching users/accounts naming (prefer same schema as employees)
        mapped_tables = {
            getattr(self._m, c).actual_table
            for c in (
                "employees",
                "companies",
                "departments",
                "teams",
                "projects",
                "tasks",
                "skills",
                "leaves",
                "attendance",
                "timesheets",
                "sprints",
                "holidays",
            )
            if getattr(self._m, c).actual_table
        }
        catalog_matches: list[str] = []
        for t in self._catalog_tables():
            if t in seen or t in mapped_tables or _is_excluded_table(t):
                continue
            if _USERS_BRIDGE_TABLE_RE.match(_strip_prefix(t).lower()):
                catalog_matches.append(t)
        catalog_matches.sort(
            key=lambda t: (0 if split_table_ref(t)[0] == emp_schema else 1, t)
        )
        for t in catalog_matches:
            _add_cand(t)

        if not candidate_tables:
            return

        cols_map = self._schema_columns_for_tables(tuple(candidate_tables))
        for u_tbl in candidate_tables:
            u_cols = cols_map.get(u_tbl, {})
            id_c = next((u_cols[c] for c in ("id", "user_id", "account_id") if c in u_cols), None)
            if not id_c:
                continue
            emp_fk_c = next(
                (u_cols[c] for c in ("employee_id", "emp_id", "staff_id", "person_id") if c in u_cols),
                None,
            )
            email_c = next((u_cols[c] for c in ("email", "work_email", "mail", "e_mail") if c in u_cols), None)
            login_c = next((u_cols[c] for c in ("username", "login", "handle") if c in u_cols), None)
            contact_c = next((actual for low, actual in u_cols.items() if _CONTACT_REF_COL_RE.search(low)), None)
            if not (emp_fk_c or email_c or login_c or contact_c):
                continue

            sql = (
                f"SELECT {self._q(id_c)} AS uid, "
                f"{_or_null(self._q(emp_fk_c) if emp_fk_c else None)} AS emp_fk, "
                f"{_or_null(self._q(email_c) if email_c else None)} AS email, "
                f"{_or_null(self._q(login_c) if login_c else None)} AS login, "
                f"{_or_null(self._q(contact_c) if contact_c else None)} AS contact_ref "
                f"FROM {self._qt(u_tbl)} LIMIT {MAX_ROWS}"
            )
            try:
                bridge_rows = run(self._c, sql)
            except SQLAlchemyError as exc:
                logger.warning("Skipping inaccessible users bridge table %s: %s", u_tbl, exc)
                self._safe_rollback()
                continue

            self._users_bridge_tables.add(u_tbl)
            if contact_c and self._user_contact_fk_target is None:
                self._user_contact_fk_target = self._fk_target_for_column(u_tbl, contact_c)

            for ur in bridge_rows:
                raw_uid = ur.get("uid")
                if raw_uid is None:
                    continue
                u_key = str(raw_uid).strip()
                if not u_key:
                    continue
                if ur.get("contact_ref") is not None:
                    self._user_contact_map.setdefault(u_key, str(ur["contact_ref"]).strip())
                if u_key in self._user_id_map:
                    continue
                matched_emp: UUID | None = None
                if ur.get("emp_fk") is not None:
                    matched_emp = self._pk_map.get(str(ur["emp_fk"]).strip())
                if matched_emp is None:
                    em = as_text(ur.get("email"), 254)
                    if em:
                        matched_emp = self._email_map.get(em.lower())
                if matched_emp is None:
                    lg = as_text(ur.get("login"), 80)
                    if lg:
                        matched_emp = self._code_map.get(lg.lower())
                if matched_emp is not None:
                    self._user_id_map[u_key] = matched_emp

    def _backfill_explicit_job_titles(
        self,
        rows: list[dict[str, Any]],
        emp_table: str,
        job_id_col: str | None,
        aux_ref_cols: dict[str, str],
    ) -> None:
        """Generically resolve explicit DB job titles via FK lookup, contract tables, or contact profiles."""
        missing_rows = [r for r in rows if as_text(r.get("job_title"), 120) is None]
        if not missing_rows:
            return

        job_map: dict[str, str] = {}
        tasks_table = self._tm("tasks").actual_table

        def _pick_job_title_col(cols: dict[str, str], pk_low: str) -> str | None:
            exact = next((cols[c] for c in _JOB_TITLE_COL_CANDIDATES if c in cols), None)
            if exact:
                return exact
            return next(
                (
                    actual
                    for low, actual in cols.items()
                    if low != pk_low
                    and not low.endswith("_id")
                    and low != "id"
                    and any(tok in low for tok in ("title", "name", "label", "designation", "role", "position"))
                ),
                None,
            )

        def _load_job_lookup(target_table: str, target_pk: str) -> dict[str, str]:
            cols = self._schema_columns_for_tables((target_table,)).get(target_table, {})
            if not cols or target_pk.lower() not in cols:
                return {}
            title_col = _pick_job_title_col(cols, target_pk.lower())
            if not title_col:
                return {}
            pk_actual = cols[target_pk.lower()]
            lookup: dict[str, str] = {}
            for jr in self._run_optional(
                f"SELECT {self._q(pk_actual)} AS jid, {self._q(title_col)} AS jname "
                f"FROM {self._qt(target_table)} LIMIT {MAX_ROWS}",
                context=f"job lookup table {target_table}",
            ):
                jid = jr.get("jid")
                jname = as_text(jr.get("jname"), 120)
                if jid is not None and jname:
                    lookup[str(jid).strip()] = jname
            return lookup

        def _find_job_lookup_table() -> tuple[str, str] | None:
            cands = [
                t
                for t in self._catalog_tables()
                if t != tasks_table
                and t != emp_table
                and _JOB_TABLE_NAME_RE.match(_strip_prefix(t).lower())
            ]
            if not cands:
                return None
            c_cols_map = self._schema_columns_for_tables(tuple(cands))
            for cand in cands:
                c_cols = c_cols_map.get(cand, {})
                pk_col = next((c_cols[c] for c in c_cols if c == "id" or c.endswith("_id")), None)
                if pk_col and _pick_job_title_col(c_cols, pk_col.lower()):
                    return cand, pk_col
            return None

        # 1. Direct FK lookup via employees.<job_id_col> -> job/designation/grade lookup table.
        if job_id_col and any(r.get("job_id") is not None for r in missing_rows):
            fk_target = self._fk_target_for_column(emp_table, job_id_col)
            if fk_target is not None:
                job_map = _load_job_lookup(fk_target[0], fk_target[1])
            if not job_map:
                fallback_target = _find_job_lookup_table()
                if fallback_target is not None:
                    job_map = _load_job_lookup(fallback_target[0], fallback_target[1])
            if job_map:
                for r in missing_rows:
                    raw_jid = r.get("job_id")
                    if raw_jid is not None:
                        title = job_map.get(str(raw_jid).strip())
                        if title:
                            r["job_title"] = title

        # 2. Secondary employment/contract table (e.g. contracts(employee_id, job_id/designation_id, state)).
        missing_rows = [r for r in rows if as_text(r.get("job_title"), 120) is None]
        if missing_rows:
            mapped_core = {
                getattr(self._m, c).actual_table
                for c in ("employees", "tasks", "task_assignments", "leaves", "attendance", "timesheets")
                if getattr(self._m, c).actual_table
            }
            contract_candidates: list[tuple[str, str | None]] = []
            seen_ct: set[str] = set()
            for src_tbl, local_col, _ref_col in self._incoming_fks(emp_table):
                if src_tbl not in mapped_core and src_tbl not in seen_ct and _CONTRACT_TABLE_NAME_RE.search(_strip_prefix(src_tbl)):
                    seen_ct.add(src_tbl)
                    contract_candidates.append((src_tbl, local_col))
            for t in self._catalog_tables():
                if t not in mapped_core and t not in seen_ct and _CONTRACT_TABLE_NAME_RE.search(_strip_prefix(t)):
                    seen_ct.add(t)
                    contract_candidates.append((t, None))

            if contract_candidates:
                ct_cols_map = self._schema_columns_for_tables(tuple(t for t, _ in contract_candidates))
                for ct_tbl, fk_emp_col in contract_candidates:
                    ct_cols = ct_cols_map.get(ct_tbl, {})
                    emp_c_name = fk_emp_col or next(
                        (ct_cols[c] for c in ("employee_id", "emp_id", "staff_id", "worker_id") if c in ct_cols),
                        None,
                    )
                    if not emp_c_name:
                        continue
                    ct_job_fk = next((actual for low, actual in ct_cols.items() if _JOB_ID_COL_RE.match(low)), None)
                    ct_title_direct = next(
                        (ct_cols[c] for c in ("job_title", "designation", "position", "role_title", "title") if c in ct_cols),
                        None,
                    )
                    if not (ct_job_fk or ct_title_direct):
                        continue

                    ct_job_map = job_map
                    if ct_job_fk:
                        ct_fk_target = self._fk_target_for_column(ct_tbl, ct_job_fk)
                        if ct_fk_target is not None:
                            ct_job_map = _load_job_lookup(ct_fk_target[0], ct_fk_target[1]) or job_map
                        elif not ct_job_map:
                            fallback_target = _find_job_lookup_table()
                            if fallback_target is not None:
                                ct_job_map = _load_job_lookup(fallback_target[0], fallback_target[1])

                    state_c = ct_cols.get("state") or ct_cols.get("status")
                    id_c = ct_cols.get("id")
                    order_parts: list[str] = []
                    if state_c:
                        order_parts.append(
                            f"CASE WHEN LOWER(CAST({self._q(state_c)} AS TEXT)) "
                            f"IN ('open', 'running', 'active', 'current') THEN 0 ELSE 1 END"
                        )
                    if id_c:
                        order_parts.append(f"{self._q(id_c)} DESC")
                    order_sql = f" ORDER BY {', '.join(order_parts)}" if order_parts else ""

                    contract_titles: dict[str, str] = {}
                    for cr in self._run_optional(
                        f"SELECT {self._q(emp_c_name)} AS emp_rid, "
                        f"{_or_null(self._q(ct_job_fk) if ct_job_fk else None)} AS job_rid, "
                        f"{_or_null(self._q(ct_title_direct) if ct_title_direct else None)} AS direct_title "
                        f"FROM {self._qt(ct_tbl)}{order_sql} LIMIT {MAX_ROWS}",
                        context=f"contract lookup table {ct_tbl}",
                    ):
                        e_key = str(cr.get("emp_rid")).strip() if cr.get("emp_rid") is not None else ""
                        if not e_key or e_key in contract_titles:
                            continue
                        title = as_text(cr.get("direct_title"), 120)
                        if not title and cr.get("job_rid") is not None and ct_job_map:
                            title = ct_job_map.get(str(cr["job_rid"]).strip())
                        if title:
                            contract_titles[e_key] = title
                    if contract_titles:
                        for r in missing_rows:
                            if as_text(r.get("job_title"), 120) is None:
                                title = contract_titles.get(str(r.get("rid")).strip())
                                if title:
                                    r["job_title"] = title
                        break

        # 3. Secondary contact/partner/profile title via direct ref column or users bridge contact ref.
        missing_rows = [r for r in rows if as_text(r.get("job_title"), 120) is None]
        if not missing_rows:
            return
        contact_ref_keys = [low for low in aux_ref_cols if _CONTACT_REF_COL_RE.search(low)]
        has_contact_vals = any(
            r.get(f"_aux_{low}") is not None for r in missing_rows for low in contact_ref_keys
        ) or bool(self._user_contact_map)
        if not has_contact_vals:
            return

        contact_targets: list[tuple[str, str]] = []
        seen_targets: set[str] = {emp_table}
        for low in contact_ref_keys:
            fk = self._fk_target_for_column(emp_table, aux_ref_cols[low])
            if fk is not None and fk[0] not in seen_targets:
                seen_targets.add(fk[0])
                contact_targets.append(fk)
        if self._user_contact_fk_target is not None and self._user_contact_fk_target[0] not in seen_targets:
            seen_targets.add(self._user_contact_fk_target[0])
            contact_targets.append(self._user_contact_fk_target)
        if not contact_targets:
            for t in self._catalog_tables():
                if t not in seen_targets and _CONTACT_TABLE_NAME_RE.search(_strip_prefix(t)):
                    seen_targets.add(t)
                    contact_targets.append((t, "id"))

        if not contact_targets:
            return
        ct_cols_map = self._schema_columns_for_tables(tuple(t for t, _ in contact_targets))
        for target_tbl, target_pk in contact_targets:
            p_cols = ct_cols_map.get(target_tbl, {})
            if target_pk.lower() not in p_cols:
                continue
            fn_col = next((p_cols[c] for c in _CONTACT_TITLE_COL_CANDIDATES if c in p_cols), None)
            if not fn_col:
                continue
            pk_actual = p_cols[target_pk.lower()]
            contact_fn: dict[str, str] = {}
            for pr in self._run_optional(
                f"SELECT {self._q(pk_actual)} AS pid, {self._q(fn_col)} AS fn "
                f"FROM {self._qt(target_tbl)} WHERE {self._q(fn_col)} IS NOT NULL LIMIT {MAX_ROWS}",
                context=f"contact lookup table {target_tbl}",
            ):
                fn = as_text(pr.get("fn"), 120)
                if pr.get("pid") is not None and fn:
                    contact_fn[str(pr["pid"]).strip()] = fn
            if not contact_fn:
                continue
            for r in missing_rows:
                if as_text(r.get("job_title"), 120) is not None:
                    continue
                contact_title: str | None = None
                for low in contact_ref_keys:
                    c_val = r.get(f"_aux_{low}")
                    if c_val is not None:
                        contact_title = contact_fn.get(str(c_val).strip())
                        if contact_title:
                            break
                if not contact_title and r.get("user_id") is not None:
                    pid = self._user_contact_map.get(str(r["user_id"]).strip())
                    if pid:
                        contact_title = contact_fn.get(pid)
                if contact_title:
                    r["job_title"] = contact_title

    def _backfill_timezones(
        self,
        rows: list[dict[str, Any]],
        emp_table: str,
        aux_ref_cols: dict[str, str],
    ) -> None:
        """Generically resolve employee timezones from any outgoing FK/ref table with a tz/timezone column."""
        missing_tz = [r for r in rows if as_text(r.get("timezone"), 60) is None]
        if not missing_tz or not aux_ref_cols:
            return

        # Order ref columns so explicit resource/office/location refs resolve before calendar defaults.
        ordered_refs = sorted(
            aux_ref_cols.items(),
            key=lambda kv: (1 if "calendar" in kv[0] else 0, kv[0]),
        )
        resolved_targets: list[tuple[str, str, str]] = []
        all_tables: list[str] | None = None
        for col_low, actual_col in ordered_refs:
            row_key = f"_aux_{col_low}"
            if not any(r.get(row_key) is not None for r in missing_tz):
                continue
            target = self._fk_target_for_column(emp_table, actual_col)
            if target is None and _TZ_REF_COL_RE.search(col_low):
                if all_tables is None:
                    all_tables = self._catalog_tables()
                stem = col_low[:-3] if col_low.endswith("_id") else col_low
                stems = {stem, f"{stem}s", f"{stem}es"}
                cand_tables = [
                    t
                    for t in all_tables
                    if t != emp_table
                    and (
                        split_table_ref(t)[1].lower() in stems
                        or _strip_prefix(t).lower() in stems
                        or split_table_ref(t)[1].lower().endswith(f"_{stem}")
                    )
                ]
                if cand_tables:
                    c_map = self._schema_columns_for_tables(tuple(cand_tables))
                    for ct in cand_tables:
                        cols = c_map.get(ct, {})
                        if "id" in cols and any(tc in cols for tc in _TZ_COL_CANDIDATES):
                            target = (ct, cols["id"])
                            break
            if target is not None:
                resolved_targets.append((row_key, target[0], target[1]))

        if not resolved_targets:
            return
        # Single batched metadata lookup across all candidate target tables.
        ref_cols_map = self._schema_columns_for_tables(tuple(t for _, t, _ in resolved_targets))

        for row_key, ref_tbl, ref_pk in resolved_targets:
            missing_tz = [r for r in rows if as_text(r.get("timezone"), 60) is None]
            if not missing_tz:
                break
            ref_cols = ref_cols_map.get(ref_tbl, {})
            if ref_pk.lower() not in ref_cols:
                continue
            tz_col = next((ref_cols[c] for c in _TZ_COL_CANDIDATES if c in ref_cols), None)
            if not tz_col:
                continue
            pk_actual = ref_cols[ref_pk.lower()]
            tz_map: dict[str, str] = {}
            for tr in self._run_optional(
                f"SELECT {self._q(pk_actual)} AS rid, {self._q(tz_col)} AS tz "
                f"FROM {self._qt(ref_tbl)} WHERE {self._q(tz_col)} IS NOT NULL LIMIT {MAX_ROWS}",
                context=f"timezone lookup table {ref_tbl}",
            ):
                tz_val = as_text(tr.get("tz"), 60)
                if tr.get("rid") is not None and tz_val:
                    tz_map[str(tr["rid"]).strip()] = tz_val
            if tz_map:
                for r in missing_tz:
                    raw_ref = r.get(row_key)
                    if raw_ref is not None:
                        tz_val = tz_map.get(str(raw_ref).strip())
                        if tz_val:
                            r["timezone"] = tz_val

    def _load_manager_signals(self, rows: list[dict[str, Any]]) -> None:
        """Batch-load department and project managers for grounded role fallback when explicit titles are NULL."""
        if not any(as_text(r.get("job_title"), 120) is None for r in rows):
            return

        if self._has("departments"):
            dept = self._tm("departments")
            dept_tbl = dept.actual_table or ""
            dept_cols = self._schema_columns_for_tables((dept_tbl,)).get(dept_tbl, {})
            d_id = dept.col("id")
            d_name = dept.col("name")
            d_mgr = dept.col("manager_id") or dept_cols.get("manager_id")
            if d_id and d_name and d_mgr:
                for dr in self._run_optional(
                    f"SELECT {self._q(d_id)} AS did, {self._q(d_name)} AS dname, {self._q(d_mgr)} AS mgr "
                    f"FROM {self._qt(dept_tbl)} WHERE {self._q(d_mgr)} IS NOT NULL LIMIT {MAX_ROWS}",
                    context=f"department manager lookup {dept_tbl}",
                ):
                    emp_uid = self.resolve_employee_ref(dr.get("mgr"), col_name=d_mgr, table_name=dept_tbl)
                    dname_txt = as_text(dr.get("dname"), 120)
                    if emp_uid is not None and dname_txt and emp_uid not in self._managed_dept_by_emp:
                        dept_uid = self._ids.remember("departments", dr.get("did"))
                        self._managed_dept_by_emp[emp_uid] = (dept_uid, dname_txt)

        if self._has("projects"):
            proj = self._tm("projects")
            proj_tbl = proj.actual_table or ""
            proj_cols = self._schema_columns_for_tables((proj_tbl,)).get(proj_tbl, {})
            p_mgr = proj.col("manager_id") or proj_cols.get("manager_id") or proj_cols.get("user_id")
            if p_mgr:
                counts: dict[UUID, int] = defaultdict(int)
                for pr in self._run_optional(
                    f"SELECT {self._q(p_mgr)} AS mgr, COUNT(*) AS cnt "
                    f"FROM {self._qt(proj_tbl)} WHERE {self._q(p_mgr)} IS NOT NULL "
                    f"GROUP BY {self._q(p_mgr)} LIMIT {MAX_ROWS}",
                    context=f"project manager lookup {proj_tbl}",
                ):
                    emp_uid = self.resolve_employee_ref(pr.get("mgr"), col_name=p_mgr, table_name=proj_tbl)
                    if emp_uid is not None:
                        counts[emp_uid] += int(pr.get("cnt") or 0)
                self._managed_projects_by_emp = dict(counts)

    def _derive_grounded_title(
        self,
        uid: UUID,
        row: dict[str, Any],
        dept_name: str | None,
    ) -> str:
        """Derive a clean DB-grounded display title only when all explicit DB title fields are NULL."""
        managed_dept = self._managed_dept_by_emp.get(uid)
        if managed_dept is not None:
            return f"{managed_dept[1]} Manager"

        managed_proj_count = self._managed_projects_by_emp.get(uid, 0)
        task_evidences: tuple[_TaskSkillEvidence, ...] = ()
        if self._has("tasks"):
            task_evidences = self._skill_snapshot().employee_skills.get(uid, ())

        if managed_proj_count > 0 and (
            (dept_name or "").strip().casefold() == "pmo"
            or not task_evidences
            or max((ev.task_count for ev in task_evidences), default=0) < 10
        ):
            return "Project Manager"

        if task_evidences:
            inferred = _role_from_skills([ev.skill_name for ev in task_evidences], dept_name)
            if inferred:
                return inferred

        if dept_name:
            return _role_from_department(dept_name)

        raw_st = row.get("skills_text")
        if raw_st is not None:
            inferred = _role_from_skills(_split_skill_text(raw_st), dept_name)
            if inferred:
                return inferred

        return "Team Member"

    def is_user_id_column(self, col_name: str | None, *, table_name: str | None = None) -> bool:
        """True when a foreign table's employee reference column bridges through user_id / users table."""
        if not col_name:
            return False
        emp_table = self._tm("employees").actual_table
        col_low = col_name.lower()
        if table_name and emp_table:
            fk = self._fk_target_for_column(table_name, col_name)
            if fk is not None:
                if fk[0] == emp_table:
                    return False
                self.rows()
                if fk[0] in self._users_bridge_tables:
                    return True
        emp_id_col = self._col("employees", "id")
        emp_user_col = self._col("employees", "user_id")
        if (
            emp_user_col
            and (not emp_id_col or emp_id_col.lower() != emp_user_col.lower())
            and col_low in {emp_user_col.lower(), "user_id", "uid", "account_id"}
        ):
            return True
        if col_low in {"user_id", "uid", "account_id"}:
            self.rows()
            if self._users_bridge_tables:
                return True
        return False

    def resolve_employee_ref(
        self,
        raw_ref: Any,
        *,
        col_name: str | None = None,
        table_name: str | None = None,
    ) -> UUID | None:
        if raw_ref is None:
            return None
        key = str(raw_ref).strip()
        if not key:
            return None
        low_key = key.lower()
        col_low = (col_name or "").lower()

        # 1. Strict isolation for user_id / users-bridge columns (prevents PK/user_id numeric collisions).
        if self.is_user_id_column(col_name, table_name=table_name):
            self.rows()
            return self._user_id_map.get(key)

        self.rows()

        # 2. Email column or email-formatted reference.
        if "email" in col_low or "mail" in col_low or "@" in key:
            return self._email_map.get(low_key)

        # 3. Name column (unique names only).
        if col_low.endswith("_name") or col_low in (
            "assignee_name",
            "developer_name",
            "employee_name",
            "owner_name",
            "staff_name",
            "full_name",
        ):
            return self._name_map.get(low_key)

        # 4. Code/badge/username column.
        if col_low.endswith(("_code", "_no", "_badge")) or col_low in (
            "emp_code",
            "employee_code",
            "assignee_code",
            "staff_code",
            "badge",
            "username",
            "handle",
        ):
            return self._code_map.get(low_key) or self._pk_map.get(key)

        # 5. Primary key first, then non-numeric code/name fallbacks (never crosses into _user_id_map!).
        matched = self._pk_map.get(key)
        if matched is not None:
            return matched
        matched = self._code_map.get(low_key)
        if matched is not None:
            return matched
        if not key.isdigit():
            matched = self._name_map.get(low_key)
            if matched is not None:
                return matched
        if not self._pk_map:
            return self._ids.remember("employees", raw_ref)
        return None

    def explicit_skills_by_key(self) -> dict[str, Skill]:
        """Load explicit skills table rows keyed by normalized casefold name."""
        if self._explicit_skills_memo is not None:
            return self._explicit_skills_memo
        by_key: dict[str, Skill] = {}
        by_alias: dict[str, Skill] = {}
        if self._has("skills"):
            s = self._tm("skills")
            skill_id, skill_name = s.col("id"), s.col("name")
            if skill_id and skill_name:
                category_col, alias_col = s.col("category"), s.col("aliases")
                sql = (
                    f"SELECT {self._q(skill_id)} AS rid, {self._q(skill_name)} AS skill_name, "
                    f"{_or_null(self._q(category_col) if category_col else None)} AS category, "
                    f"{_or_null(self._q(alias_col) if alias_col else None)} AS aliases "
                    f"FROM {self._qt(s.actual_table or '')}"
                )
                for row in run(self._c, sql):
                    uid = self._ids.remember("skills", row["rid"])
                    name = as_text(row.get("skill_name"), 100)
                    if uid is None or not name:
                        continue
                    raw_aliases = row.get("aliases")
                    aliases = (
                        tuple(a.strip() for a in str(raw_aliases).split(",") if a.strip())
                        if isinstance(raw_aliases, str)
                        else ()
                    )
                    sk = Skill(
                        id=uid,
                        name=name,
                        category=as_text(row.get("category"), 80) or "general",
                        aliases=aliases,
                    )
                    k = name.strip().casefold()
                    by_key.setdefault(k, sk)
                    for al in aliases:
                        ak = al.strip().casefold()
                        if ak:
                            by_alias.setdefault(ak, sk)
        self._explicit_skills_memo = by_key
        self._explicit_alias_memo = by_alias
        return by_key

    def resolve_canonical_skill(self, name: str) -> tuple[UUID, str]:
        """Return deterministic (skill_id, canonical_name) unified across skills table and IdRegistry."""
        clean = name.strip()
        key = clean.casefold()
        explicit = self.explicit_skills_by_key()
        if key in explicit:
            sk = explicit[key]
            return sk.id, sk.name
        if self._explicit_alias_memo and key in self._explicit_alias_memo:
            sk = self._explicit_alias_memo[key]
            return sk.id, sk.name
        uid = self._ids.remember("skills", f"by-name/{key}") or self._skill_uuid(clean)
        return uid, clean

    # domain
    def _to_domain(self, row: dict[str, Any]) -> Employee | None:
        uid = row.get("_uid") or self._ids.remember("employees", row.get("rid"))
        if uid is None:
            return None
        code = as_text(row.get("employee_code"), 60) or as_text(row.get("rid"), 60) or str(uid)
        dept_name = as_text(row.get("department_name"), 120) or as_text(
            row.get("direct_department_name"), 120
        )
        dept_id = (
            self._ids.remember("departments", row.get("department_id"))
            if row.get("department_id") is not None
            else (self._ids.remember("departments", f"name:{dept_name.lower()}") if dept_name else None)
        )
        if dept_name is None and uid in self._managed_dept_by_emp:
            managed_dept_id, managed_dept_name = self._managed_dept_by_emp[uid]
            dept_name = managed_dept_name
            dept_id = managed_dept_id or self._ids.remember("departments", f"name:{dept_name.lower()}")
        team_name = as_text(row.get("team_name"), 120) or as_text(
            row.get("direct_team_name"), 120
        )
        hire_date = as_date(row.get("hire_date"))
        exp_years = as_float(row.get("experience_years"))
        if exp_years is None and hire_date is not None:
            exp_years = round(max(0.0, (datetime.now(UTC).date() - hire_date).days / 365.25), 1)
        has_status_col = self._col("employees", "employment_status") is not None
        status = employment_status(
            row.get("employment_status"),
            default_if_missing=EmploymentStatus.ACTIVE,
        )
        if not has_status_col:
            status = EmploymentStatus.ACTIVE
        explicit_title = as_text(row.get("job_title"), 120)
        resolved_title = explicit_title or self._derive_grounded_title(uid, row, dept_name)
        if exp_years is None:
            exp_years = _infer_experience_years({**row, "job_title": resolved_title})
        resolved_name = row.get("_resolved_full_name") or self._resolve_full_name(row, code)
        return Employee(
            id=uid,
            company_id=self._company_id(),
            employee_code=code,
            full_name=resolved_name,
            email=as_text(row.get("email"), 254),
            job_title=resolved_title,
            department_id=dept_id,
            department_name=dept_name,
            team_id=self._ids.remember("teams", row.get("team_id"))
            if row.get("team_id") is not None
            else (self._ids.remember("teams", f"name:{team_name.lower()}") if team_name else None),
            team_name=team_name,
            hire_date=hire_date,
            experience_years=exp_years,
            employment_status=status,
            timezone=as_text(row.get("timezone"), 60) or self._tz,
        )

    def filtered(
        self,
        *,
        status: EmploymentStatus | None = None,
        department: str | None = None,
        team: str | None = None,
        job_title: str | None = None,
        employee_id: UUID | None = None,
        employee_code: str | None = None,
    ) -> list[Employee]:
        wanted_code = employee_code.strip().lower() if employee_code else None
        out: list[Employee] = []
        for row in self.rows():
            if employee_id is not None and row.get("_uid") != employee_id:
                continue
            emp = self._to_domain(row)
            if emp is None:
                continue
            if wanted_code and emp.employee_code.lower() != wanted_code:
                continue
            if status is not None and emp.employment_status != status:
                continue
            if department and (emp.department_name or "").strip().lower() != department.strip().lower():
                continue
            if team and (emp.team_name or "").strip().lower() != team.strip().lower():
                continue
            if job_title and job_title.strip().lower() not in emp.job_title.lower():
                continue
            out.append(emp)
        out.sort(key=lambda e: e.employee_code)
        return out

    # Protocol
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
        employees = self.filtered(status=status)
        if department_id is not None:
            employees = [e for e in employees if e.department_id == department_id]
        if skill_name:
            holders = self._ids_with_skill(skill_name)
            employees = [e for e in employees if e.id in holders]
        return Page[Employee](
            items=tuple(employees[offset : offset + limit]),
            total=len(employees),
            limit=limit,
            offset=offset,
        )

    def list_employee_ids(self, company_id: UUID, *, active_only: bool = False) -> list[UUID]:
        employees = self.filtered(status=EmploymentStatus.ACTIVE if active_only else None)
        return [e.id for e in employees]

    def get_employee(self, company_id: UUID, employee_id: UUID) -> Employee | None:
        found = self.filtered(employee_id=employee_id)
        return found[0] if found else None

    def get_employee_by_code(self, company_id: UUID, employee_code: str) -> Employee | None:
        found = self.filtered(employee_code=employee_code)
        return found[0] if found else None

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
        employees = self.filtered(status=status, department=department, team=team, job_title=job_title)
        for name in skill_names:
            holders = self._ids_with_skill(name)
            employees = [e for e in employees if e.id in holders]
        return Page[Employee](items=tuple(employees[:limit]), total=len(employees), limit=limit, offset=0)

    def update_employee(self, company_id: UUID, employee_id: UUID, **_: Any) -> Employee:
        raise ReadOnlySourceError("The connected database is read-only: employee data cannot be changed here")

    # skills
    def _ids_with_skill(self, skill_name: str) -> set[UUID]:
        wanted = skill_name.strip().lower()
        return {
            uid
            for uid, skills in self.skills_by_employee().items()
            if any(s.skill_name.lower() == wanted for s in skills)
        }

    def skills_by_employee(self) -> dict[UUID, list[EmployeeSkill]]:
        if self._skills_memo is not None:
            return self._skills_memo

        result: dict[UUID, list[EmployeeSkill]] = defaultdict(list)
        seen_keys: dict[UUID, set[str]] = defaultdict(set)
        seen_ids: dict[UUID, set[UUID]] = defaultdict(set)
        has_explicit_for_emp: set[UUID] = set()

        def _add_skill(emp_uid: UUID, item: EmployeeSkill) -> None:
            key = item.skill_name.strip().casefold()
            if not key or key in seen_keys[emp_uid] or item.skill_id in seen_ids[emp_uid]:
                return
            seen_keys[emp_uid].add(key)
            seen_ids[emp_uid].add(item.skill_id)
            result[emp_uid].append(item)

        # 1. Explicit employee_skills junction rows (highest priority: never overwritten).
        if self._has("employee_skills") and self._has("skills"):
            es, skill_table = self._tm("employee_skills"), self._tm("skills")
            emp_col, skill_fk = es.col("employee_id"), es.col("skill_id")
            skill_id, skill_name = skill_table.col("id"), skill_table.col("name")
            if emp_col and skill_fk and skill_id and skill_name and es.actual_table and skill_table.actual_table:
                self.explicit_skills_by_key()
                level_col = es.col("declared_level")
                verif_col = es.col("verification_status")
                level_expr = _or_null(f"es.{self._q(level_col)}" if level_col else None)
                extra_join = ""
                lvl_lkp = self._resolve_lookup_join(
                    es.actual_table,
                    level_col,
                    value_col_candidates=_SKILL_LEVEL_LOOKUP_COLS,
                    alias="lkp_lvl",
                    src_alias="es",
                )
                if lvl_lkp is not None:
                    extra_join = f" {lvl_lkp[0]}"
                    level_expr = lvl_lkp[1]
                sql = (
                    f"SELECT es.{self._q(emp_col)} AS emp, "
                    f"s.{self._q(skill_id)} AS skill_rid, "
                    f"s.{self._q(skill_name)} AS skill_name, "
                    f"{level_expr} AS level, "
                    f"{_or_null(f'es.{self._q(verif_col)}' if verif_col else None)} AS verification "
                    f"FROM {self._qt(es.actual_table)} AS es "
                    f"JOIN {self._qt(skill_table.actual_table)} AS s "
                    f"ON s.{self._q(skill_id)} = es.{self._q(skill_fk)}{extra_join}"
                )
                es_rows = run(self._c, sql)
                numeric_levels = [
                    lvl for r in es_rows if (lvl := as_float(r.get("level"))) is not None
                ]
                scale = _detect_level_scale(numeric_levels)
                for row in es_rows:
                    emp_uid = self.resolve_employee_ref(row["emp"], col_name=emp_col, table_name=es.actual_table)
                    name = as_text(row.get("skill_name"), 100)
                    if emp_uid is None or not name:
                        continue
                    raw_lvl = as_float(row.get("level"))
                    if raw_lvl is not None:
                        level = round(raw_lvl * scale)
                    else:
                        qual = _parse_qualitative_level(row.get("level"))
                        level = qual if qual is not None else 70
                    s_uid = self._ids.remember("skills", row["skill_rid"]) or self.resolve_canonical_skill(name)[0]
                    _add_skill(
                        emp_uid,
                        EmployeeSkill(
                            skill_id=s_uid,
                            skill_name=name,
                            proficiency_level=max(0, min(100, level)),
                            verification_status=skill_verification(row.get("verification")),
                        ),
                    )
                    has_explicit_for_emp.add(emp_uid)

        # 2. Inline structured/CSV skills_text or role/job_title synthesis for employees without junction rows.
        for row in self.rows():
            uid = row.get("_uid")
            if uid is None or uid in has_explicit_for_emp:
                continue
            exp = _infer_experience_years(row)
            default_level = min(92, max(70, round(66 + exp * 4.0)))
            entries = _parse_skill_entries(row.get("skills_text"), default_level)
            if entries:
                for token, level in entries:
                    s_uid, canon = self.resolve_canonical_skill(token)
                    _add_skill(
                        uid,
                        EmployeeSkill(
                            skill_id=s_uid,
                            skill_name=canon,
                            proficiency_level=max(0, min(100, level)),
                            verification_status=SkillVerificationStatus.SELF_DECLARED,
                        ),
                    )
                continue

            role_parts = (
                as_text(row.get("job_title"), 200),
                as_text(row.get("bio"), 500),
                as_text(row.get("direct_department_name"), 120) or as_text(row.get("department_name"), 120),
                as_text(row.get("direct_team_name"), 120) or as_text(row.get("team_name"), 120),
            )
            role_corpus = " ".join(part for part in role_parts if part)
            if role_corpus.strip():
                from app.analyzer import hinted_skill_names

                raw_inferred = hinted_skill_names(role_corpus)
                inferred_names = sorted(
                    name
                    for name in raw_inferred
                    if not (name in _ROLE_SYNONYM_DROPS and _ROLE_SYNONYM_DROPS[name] in raw_inferred)
                )
                role_level = min(90, max(70, round(64 + exp * 4.0)))
                for token in inferred_names[:12]:
                    s_uid, canon = self.resolve_canonical_skill(token)
                    _add_skill(
                        uid,
                        EmployeeSkill(
                            skill_id=s_uid,
                            skill_name=canon,
                            proficiency_level=role_level,
                            verification_status=SkillVerificationStatus.SELF_DECLARED,
                        ),
                    )

        # 3. Merge task-derived skills with strict case-insensitive & skill_id deduplication.
        snapshot = self._skill_snapshot()
        for uid, task_evidences in snapshot.employee_skills.items():
            emp_keys = seen_keys[uid]
            emp_ids = seen_ids[uid]
            for ev in task_evidences:
                s_uid, canon = self.resolve_canonical_skill(ev.skill_name)
                ckey = canon.strip().casefold()
                if ckey in emp_keys or s_uid in emp_ids:
                    continue
                if ckey == "odoo development" and "odoo" in emp_keys:
                    continue
                prof = min(88, round(68.0 + 3.0 * math.log2(ev.task_count + 1)))
                is_verified = ev.done_count > 0
                _add_skill(
                    uid,
                    EmployeeSkill(
                        skill_id=s_uid,
                        skill_name=canon,
                        proficiency_level=prof,
                        verification_status=(
                            SkillVerificationStatus.VERIFIED
                            if is_verified
                            else SkillVerificationStatus.SELF_DECLARED
                        ),
                        verified_at=ev.latest_done_at if is_verified else None,
                        last_assessed_at=ev.latest_at,
                    ),
                )

        self._skills_memo = dict(result)
        return self._skills_memo

    @staticmethod
    def _skill_uuid(name: str) -> UUID:
        return uuid5(NAMESPACE_URL, f"foreign-db/skills/by-name/{name.strip().casefold()}")

    def memberships(self) -> dict[UUID, list[ProjectMembership]]:
        result: dict[UUID, list[ProjectMembership]] = defaultdict(list)
        if not (self._has("project_members") and self._has("projects")):
            return {}
        pm, projects = self._tm("project_members"), self._tm("projects")
        emp_col, project_fk = pm.col("employee_id"), pm.col("project_id")
        project_id, project_name = projects.col("id"), projects.col("name")
        if not (emp_col and project_fk and project_id and project_name):
            return {}
        role_col = pm.col("role")
        sql = (
            f"SELECT pm.{self._q(emp_col)} AS emp, "
            f"pr.{self._q(project_id)} AS project_rid, "
            f"pr.{self._q(project_name)} AS project_name, "
            f"{_or_null(f'pm.{self._q(role_col)}' if role_col else None)} AS role "
            f"FROM {self._qt(pm.actual_table or '')} AS pm "
            f"JOIN {self._qt(projects.actual_table or '')} AS pr "
            f"ON pr.{self._q(project_id)} = pm.{self._q(project_fk)}"
        )
        for row in run(self._c, sql):
            emp_uid = self.resolve_employee_ref(row["emp"], col_name=emp_col, table_name=pm.actual_table)
            project_uid = self._ids.remember("projects", row["project_rid"])
            if emp_uid is None or project_uid is None:
                continue
            result[emp_uid].append(
                ProjectMembership(
                    project_id=project_uid,
                    project_name=as_text(row.get("project_name"), 200) or "Project",
                    role=as_text(row.get("role"), 80) or "member",
                )
            )
        return dict(result)

    def get_profiles(self, company_id: UUID, employee_ids: list[UUID]) -> dict[UUID, EmployeeProfile]:
        if not employee_ids:
            return {}
        wanted = set(employee_ids)
        skills = self.skills_by_employee()
        memberships = self.memberships()
        perf_repo = AdaptivePerformanceRepository(
            self._c,
            self._m,
            self._ids,
            dialect=self._dialect,
            company_code=self._company_code,
            default_timezone=self._tz,
            default_working_weekdays=self._weekdays,
            employee_repo=self,
            task_skill_cache=self._task_skill_cache,
        )
        completed_by_emp = perf_repo.completed_tasks_by_employee(company_id, employee_ids)
        profiles: dict[UUID, EmployeeProfile] = {}
        for row in self.rows():
            uid = row.get("_uid")
            if uid is None or uid not in wanted:
                continue
            employee = self._to_domain(row)
            if employee is None:
                continue
            profiles[uid] = EmployeeProfile(
                employee=employee,
                skills=tuple(skills.get(uid, ())),
                memberships=tuple(memberships.get(uid, ())),
                completed_tasks=tuple(completed_by_emp.get(uid, ())),
            )
        return profiles


def _infer_experience_years(row: dict[str, Any]) -> float:
    exp = as_float(row.get("experience_years"))
    if exp is not None:
        return max(0.0, exp)
    title = (as_text(row.get("job_title"), 120) or "").lower()
    if any(k in title for k in ("principal", "staff", "architect", "lead", "head", "director")):
        return 7.0
    if any(k in title for k in ("senior", "sr.", "sr ")):
        return 5.0
    if any(k in title for k in ("junior", "jr.", "jr ", "intern", "trainee")):
        return 1.5
    return 3.0


def _detect_level_scale(levels: list[float]) -> float:
    if not levels:
        return 1.0
    max_val = max(levels)
    if 0 < max_val <= 5.0:
        return 20.0
    if 5.0 < max_val <= 10.0:
        return 10.0
    return 1.0


_QUALITATIVE_LEVELS: dict[str, int] = {
    "expert": 92,
    "principal": 94,
    "master": 92,
    "lead": 90,
    "senior": 84,
    "advanced": 84,
    "mid": 72,
    "intermediate": 72,
    "competent": 70,
    "junior": 55,
    "beginner": 50,
    "basic": 50,
}


_SKILL_OBJ_NAME_KEYS: tuple[str, ...] = (
    "name",
    "skill",
    "skill_name",
    "title",
    "label",
    "tech",
    "technology",
)

_SKILL_OBJ_LEVEL_KEYS: tuple[str, ...] = (
    "level",
    "proficiency",
    "proficiency_level",
    "rating",
    "score",
    "mastery",
    "value",
)


def _parse_qualitative_level(value: Any) -> int | None:
    text_val = as_text(value, 60)
    if not text_val:
        return None
    low = text_val.strip().lower().rstrip("%")
    num = as_float(low)
    if num is not None:
        return round(num * _detect_level_scale([num]))
    if low in _QUALITATIVE_LEVELS:
        return _QUALITATIVE_LEVELS[low]
    for k, score in _QUALITATIVE_LEVELS.items():
        if re.search(rf"\b{re.escape(k)}\b", low):
            return score
    m = re.search(r"(\d+(?:\.\d+)?)\s*%?", low)
    if m:
        num = float(m.group(1))
        return round(num * _detect_level_scale([num]))
    return None


def _parse_level_hint(value: Any) -> tuple[float | None, bool]:
    """Return (level_value, already_0_to_100_scale) so qualitative labels never skew numeric scaling."""
    if value is None or isinstance(value, bool):
        return None, False
    num = as_float(value)
    if num is not None:
        return num, False
    if isinstance(value, str):
        raw_s = value.strip().lower()
        is_pct_str = raw_s.endswith("%")
        tag = raw_s.rstrip("%").strip()
        num = as_float(tag)
        if num is not None:
            return num, is_pct_str
        if tag in _QUALITATIVE_LEVELS:
            return float(_QUALITATIVE_LEVELS[tag]), True
    return None, False


def _parse_pg_array_literal(text_val: str) -> list[str] | None:
    """Parse PostgreSQL array literal strings such as '{Python,\"Node.js\",\"C++\"}'."""
    inner = text_val[1:-1].strip()
    if not inner:
        return []
    try:
        tokens = next(csv.reader([inner], delimiter=",", quotechar='"', escapechar="\\"))
    except csv.Error:
        return None
    out: list[str] = []
    for tok in tokens:
        s = tok.strip()
        if s and s.upper() != "NULL":
            out.append(s)
    return out


def _parse_skill_token(part: str) -> tuple[str, float | None, bool]:
    m_num = re.match(r"^(.+?)\s*[:=\-]\s*(\d+(?:\.\d+)?)\s*(%?)$", part)
    if m_num:
        return m_num.group(1).strip(), float(m_num.group(2)), bool(m_num.group(3))
    m_qual = re.match(r"^(.+?)\s*[:=]\s*([A-Za-z]+)\s*$", part)
    if m_qual:
        tag = m_qual.group(2).strip().lower()
        if tag in _QUALITATIVE_LEVELS:
            return m_qual.group(1).strip(), float(_QUALITATIVE_LEVELS[tag]), True
    m_paren = re.match(r"^(.+?)\s*\(([^)]+)\)\s*$", part)
    if m_paren:
        raw_tag = m_paren.group(2).strip().lower()
        is_pct_str = raw_tag.endswith("%")
        tag = raw_tag.rstrip("%").strip()
        num = as_float(tag)
        if num is not None:
            return m_paren.group(1).strip(), num, is_pct_str
        if tag in _QUALITATIVE_LEVELS:
            return m_paren.group(1).strip(), float(_QUALITATIVE_LEVELS[tag]), True
    return part, None, False


def _parse_skill_entries(raw: Any, default_level: int = 70) -> list[tuple[str, int]]:
    """Parse PG arrays, JSON lists/dicts, rated CSV pairs ('Python:90'), or delimited text into (skill, 0..100)."""
    if raw is None:
        return []
    parsed: list[tuple[str, float | None, bool]] = []
    if isinstance(raw, dict):
        for k, v in raw.items():
            name = str(k).strip()
            if name:
                lvl, is_pct = _parse_level_hint(v)
                parsed.append((name, lvl, is_pct))
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, dict):
                name_val = next((item.get(k) for k in _SKILL_OBJ_NAME_KEYS if item.get(k)), None)
                if name_val:
                    lvl_raw = next((item.get(k) for k in _SKILL_OBJ_LEVEL_KEYS if item.get(k) is not None), None)
                    lvl, is_pct = _parse_level_hint(lvl_raw)
                    parsed.append((str(name_val).strip(), lvl, is_pct))
            elif isinstance(item, str) and item.strip():
                parsed.append(_parse_skill_token(item.strip()))
    else:
        text_val = as_text(raw, 4000)
        if not text_val:
            return []
        if text_val.startswith(("{", "[")):
            try:
                loaded = json.loads(text_val)
                return _parse_skill_entries(loaded, default_level)
            except ValueError:
                pass
            if text_val.startswith("{") and text_val.endswith("}"):
                pg_items = _parse_pg_array_literal(text_val)
                if pg_items is not None:
                    return _parse_skill_entries(pg_items, default_level)
        for chunk in re.split(r"[,;|/\n]+", text_val):
            part = chunk.strip()
            if not part or _is_prose_skill_token(part):
                continue
            parsed.append(_parse_skill_token(part))

    if not parsed:
        return []
    nums = [lvl for _, lvl, is_pct in parsed if lvl is not None and not is_pct]
    scale = _detect_level_scale(nums)
    out: list[tuple[str, int]] = []
    seen: set[str] = set()
    for name, lvl, is_pct in parsed[:40]:
        key = name.lower()
        if not name or key in seen:
            continue
        seen.add(key)
        if lvl is None:
            score = default_level
        elif is_pct:
            score = round(lvl)
        else:
            score = round(lvl * scale)
        out.append((name, max(0, min(100, score))))
    return out


_PROSE_SKILL_PREFIXES: tuple[str, ...] = (
    "and ",
    "or ",
    "to ",
    "for ",
    "with ",
    "from ",
    "that ",
    "which ",
    "expose ",
    "configure ",
    "implement ",
    "build ",
    "create ",
)


def _is_prose_skill_token(part: str) -> bool:
    """Reject comma-split prose sentence fragments so they never pollute skills."""
    if len(part) > 45 or len(part.split()) > 5:
        return True
    if part[-1] in ".!?;:":
        return True
    return part.lower().startswith(_PROSE_SKILL_PREFIXES)


def _split_skill_text(raw: Any) -> list[str]:
    return [name for name, _ in _parse_skill_entries(raw)]


# Skills catalogue


class AdaptiveSkillRepository(AdaptiveRepository):
    def catalog(self) -> list[Skill]:
        emp_repo = self._employees()
        by_key: dict[str, Skill] = dict(emp_repo.explicit_skills_by_key())
        seen_ids: set[UUID] = {s.id for s in by_key.values()}

        for skills_list in emp_repo.skills_by_employee().values():
            for entry in skills_list:
                k = entry.skill_name.strip().casefold()
                if k and k not in by_key and entry.skill_id not in seen_ids:
                    by_key[k] = Skill(id=entry.skill_id, name=entry.skill_name, category="inferred")
                    seen_ids.add(entry.skill_id)

        for sname in self._skill_snapshot().all_skill_names:
            s_uid, canon = emp_repo.resolve_canonical_skill(sname)
            k = canon.strip().casefold()
            if k and k not in by_key and s_uid not in seen_ids:
                by_key[k] = Skill(id=s_uid, name=canon, category="inferred")
                seen_ids.add(s_uid)

        return sorted(by_key.values(), key=lambda s: s.name)


# Tasks


class AdaptiveTaskRepository(AdaptiveRepository):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cache: list[dict[str, Any]] | None = None

    def _select_clause(self) -> tuple[str, str]:
        alias = "t"
        task_table = self._table("tasks")
        select_parts = [f"{alias}.{self._q(self._col('tasks', 'id') or 'id')} AS rid"]
        joins_list: list[str] = []

        status_expr = self._expr_or_null("tasks", "status", alias)
        status_lkp = self._resolve_lookup_join(
            task_table,
            self._col("tasks", "status"),
            value_col_candidates=_LOOKUP_LABEL_COLS,
            alias="lkp_st",
            src_alias=alias,
        )
        if status_lkp is not None:
            joins_list.append(status_lkp[0])
            status_expr = status_lkp[1]

        priority_expr = self._expr_or_null("tasks", "priority", alias)
        priority_lkp = self._resolve_lookup_join(
            task_table,
            self._col("tasks", "priority"),
            value_col_candidates=_LOOKUP_LABEL_COLS,
            alias="lkp_pr",
            src_alias=alias,
        )
        if priority_lkp is not None:
            joins_list.append(priority_lkp[0])
            priority_expr = priority_lkp[1]

        for field in (
            "task_code",
            "title",
            "description",
            "status",
            "priority",
            "complexity",
            "estimated_hours",
            "remaining_estimated_hours",
            "planned_start",
            "deadline",
            "project_id",
            "task_category",
            "acceptance_criteria",
            "assignee_id",
            "skills_text",
            "progress_percent",
            "started_at",
            "completed_at",
            "is_blocked",
            "quality_score",
        ):
            if field == "status":
                select_parts.append(f"{status_expr} AS status")
            elif field == "priority":
                select_parts.append(f"{priority_expr} AS priority")
            else:
                select_parts.append(f"{self._expr_or_null('tasks', field, alias)} AS {field}")

        projects = self._tm("projects")
        if self._has("projects") and self._col("tasks", "project_id"):
            project_id, project_name = projects.col("id"), projects.col("name")
            if project_id and project_name and projects.actual_table:
                joins_list.append(
                    f"LEFT JOIN {self._qt(projects.actual_table)} AS pr "
                    f"ON pr.{self._q(project_id)} = {alias}.{self._q(self._col('tasks', 'project_id') or '')}"
                )
                select_parts.append(f"pr.{self._q(project_name)} AS project_name")

        joins = (" " + " ".join(joins_list)) if joins_list else ""
        return (
            f"SELECT {', '.join(select_parts)} FROM {self._qt(task_table)} AS {alias}{joins}",
            alias,
        )

    def rows(self) -> list[dict[str, Any]]:
        if self._cache is not None:
            return self._cache
        if not self._has("tasks") or self._col("tasks", "id") is None:
            self._cache = []
            return self._cache

        base_sql, _ = self._select_clause()
        sql = f"{base_sql} LIMIT {MAX_ROWS}"
        rows = run(self._c, sql)
        for row in rows:
            row["_uid"] = self._ids.remember("tasks", row["rid"])
        self._cache = rows
        return rows

    def _required_skills(self, task_ids: list[UUID]) -> dict[UUID, list[RequiredSkill]]:
        result: dict[UUID, list[RequiredSkill]] = defaultdict(list)
        if not (task_ids and self._has("task_required_skills")):
            return {}
        trs = self._tm("task_required_skills")
        task_col = trs.col("task_id")
        if not task_col:
            return {}

        name_expr, skill_id_expr = "NULL", "NULL"
        join = ""
        trs_skill_fk = trs.col("skill_id")
        if trs_skill_fk and trs.actual_table:
            trs_lkp = self._resolve_lookup_join(
                trs.actual_table,
                trs_skill_fk,
                value_col_candidates=_LOOKUP_LABEL_COLS,
                alias="lkp_trs",
                src_alias="trs",
            )
            if trs_lkp is not None:
                join = f" {trs_lkp[0]}"
                name_expr = trs_lkp[1]
                skill_id_expr = f"trs.{self._q(trs_skill_fk)}"
            elif self._has("skills"):
                s = self._tm("skills")
                skill_id, skill_name = s.col("id"), s.col("name")
                if skill_id and skill_name and s.actual_table:
                    join = (
                        f" LEFT JOIN {self._qt(s.actual_table)} AS s "
                        f"ON s.{self._q(skill_id)} = trs.{self._q(trs_skill_fk)}"
                    )
                    name_expr = f"s.{self._q(skill_name)}"
                    skill_id_expr = f"s.{self._q(skill_id)}"

        level_col = trs.col("minimum_level")
        mandatory_col = trs.col("mandatory")
        weight_col = trs.col("weight")
        sql = (
            f"SELECT trs.{self._q(task_col)} AS task_rid, {skill_id_expr} AS skill_rid, "
            f"{name_expr} AS skill_name, "
            f"{_or_null(f'trs.{self._q(level_col)}' if level_col else None)} AS min_level, "
            f"{_or_null(f'trs.{self._q(mandatory_col)}' if mandatory_col else None)} AS mandatory, "
            f"{_or_null(f'trs.{self._q(weight_col)}' if weight_col else None)} AS weight "
            f"FROM {self._qt(trs.actual_table or '')} AS trs{join}"
        )
        wanted = set(task_ids)
        for row in run(self._c, sql):
            task_uid = self._ids.remember("tasks", row["task_rid"])
            name = as_text(row.get("skill_name"), 100)
            if task_uid not in wanted or not name:
                continue
            result[task_uid].append(
                RequiredSkill(
                    skill_id=self._ids.remember("skills", row.get("skill_rid")),
                    skill_name=name,
                    minimum_level=max(0, min(100, as_int(row.get("min_level"), 50) or 50)),
                    mandatory=as_bool(row.get("mandatory"), default=False) or False,
                    weight=as_float(row.get("weight")) or 1.0,
                    source=RequirementSource.TASK_RECORD,
                )
            )
        return dict(result)

    def _to_domain(self, row: dict[str, Any]) -> TaskRecord | None:
        uid = row.get("_uid")
        title = as_text(row.get("title"), 300)
        if uid is None or not title:
            return None
        status_val = task_status(row.get("status"))
        est_val = as_float(row.get("estimated_hours"))
        if est_val is not None:
            est_val = max(0.0, est_val)
        rem_val = as_float(row.get("remaining_estimated_hours"))
        if rem_val is not None:
            rem_val = max(0.0, rem_val)
        raw_pct = as_int(row.get("progress_percent"))
        if raw_pct is not None:
            pct = max(0, min(100, raw_pct))
        elif status_val == TaskStatus.DONE:
            pct = 100
        elif est_val and est_val > 0 and rem_val is not None:
            pct = max(0, min(99, round((1.0 - min(rem_val / est_val, 1.0)) * 100)))
        else:
            pct = 0
        return TaskRecord(
            id=uid,
            company_id=self._company_id(),
            task_code=as_text(row.get("task_code"), 80) or str(row.get("rid")),
            project_id=self._ids.remember("projects", row.get("project_id"))
            if row.get("project_id") is not None
            else None,
            project_name=as_text(row.get("project_name"), 200),
            title=title,
            description=as_text(row.get("description"), 20_000),
            complexity=task_complexity(row.get("complexity")),
            priority=task_priority(row.get("priority")),
            status=status_val,
            estimated_hours=est_val,
            remaining_estimated_hours=rem_val,
            planned_start=as_datetime(row.get("planned_start")),
            deadline=as_datetime(row.get("deadline")),
            task_category=task_category(row.get("task_category")),
            acceptance_criteria=as_text(row.get("acceptance_criteria"), 10_000),
            progress_percent=pct,
            started_at=as_datetime(row.get("started_at")),
            completed_at=as_datetime(row.get("completed_at")),
            is_blocked=bool(as_bool(row.get("is_blocked"), default=False)),
        )

    def get_task(self, company_id: UUID, task_id: UUID) -> TaskRecord | None:
        for row in self.rows():
            if row.get("_uid") == task_id:
                record = self._to_domain(row)
                if record is None:
                    return None
                skills = self._required_skills([task_id]).get(task_id, [])
                return record.model_copy(update={"required_skills": tuple(skills)})
        return None

    def get_task_by_code(self, company_id: UUID, task_code: str) -> TaskRecord | None:
        wanted = task_code.strip().lower()
        for row in self.rows():
            code = (as_text(row.get("task_code"), 80) or str(row.get("rid"))).lower()
            if code == wanted:
                record = self._to_domain(row)
                if record is None:
                    return None
                skills = self._required_skills([record.id]).get(record.id, [])
                return record.model_copy(update={"required_skills": tuple(skills)})
        return None

    def list_tasks(
        self,
        company_id: UUID,
        *,
        status: Any = None,
        project_id: UUID | None = None,
        sprint_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Page[TaskRecord]:
        if sprint_id is not None or not self._has("tasks") or self._col("tasks", "id") is None:
            return Page[TaskRecord](items=(), total=0, limit=limit, offset=offset)

        # Fast SQL-paginated path when no Python-only filters are requested and cache is cold.
        if status is None and project_id is None and self._cache is None:
            title_col = self._col("tasks", "title")
            if not title_col:
                return Page[TaskRecord](items=(), total=0, limit=limit, offset=offset)
            base_sql, alias = self._select_clause()
            table_q = self._qt(self._table("tasks"))
            title_q = f"{alias}.{self._q(title_col)}"
            order_col = self._col("tasks", "task_code") or self._col("tasks", "id") or "id"
            where_sql = f" WHERE {title_q} IS NOT NULL"
            try:
                total = int(
                    self._c.execute(
                        text(f"SELECT COUNT(*) FROM {table_q} AS {alias}{where_sql}")
                    ).scalar()
                    or 0
                )
                page_sql = (
                    f"{base_sql}{where_sql} ORDER BY {alias}.{self._q(order_col)} "
                    f"LIMIT :lim OFFSET :off"
                )
                page_rows = run(self._c, page_sql, {"lim": limit, "off": offset})
                items: list[TaskRecord] = []
                for row in page_rows:
                    row["_uid"] = self._ids.remember("tasks", row["rid"])
                    record = self._to_domain(row)
                    if record is not None:
                        items.append(record)
                return Page[TaskRecord](
                    items=tuple(items),
                    total=total,
                    limit=limit,
                    offset=offset,
                )
            except Exception:
                logger.debug("SQL-paginated list_tasks fell back to cached scan", exc_info=True)

        records: list[TaskRecord] = []
        for row in self.rows():
            record = self._to_domain(row)
            if record is None:
                continue
            if status is not None and record.status != status:
                continue
            if project_id is not None and record.project_id != project_id:
                continue
            records.append(record)
        records.sort(key=lambda r: r.task_code)
        return Page[TaskRecord](
            items=tuple(records[offset : offset + limit]),
            total=len(records),
            limit=limit,
            offset=offset,
        )

    def create_task(self, company_id: UUID, task: NewTask) -> TaskRecord:
        raise ReadOnlySourceError("The connected database is read-only: tasks cannot be created here")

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
        raise ReadOnlySourceError("The connected database is read-only: task progress cannot be updated here")

    def get_progress_history(
        self, company_id: UUID, task_ref: UUID | str, *, limit: int = 10
    ) -> tuple[TaskRecord, list[TaskProgressHistoryEntry]]:
        record: TaskRecord | None = None
        if isinstance(task_ref, UUID):
            record = self.get_task(company_id, task_ref)
        else:
            ref_text = task_ref.strip()
            try:
                record = self.get_task(company_id, UUID(ref_text))
            except ValueError:
                record = None
            if record is None:
                record = self.get_task_by_code(company_id, ref_text)
        if record is None:
            raise NotFoundError(f"Task {str(task_ref)!r} not found")
        return record, []

    def get_skill_catalog(self, company_id: UUID) -> list[Skill]:
        return AdaptiveSkillRepository(
            self._c,
            self._m,
            self._ids,
            dialect=self._dialect,
            company_code=self._company_code,
            default_timezone=self._tz,
            default_working_weekdays=self._weekdays,
            employee_repo=self._employees(),
            task_skill_cache=self._task_skill_cache,
        ).catalog()

    def get_sprint(self, company_id: UUID, sprint_id: UUID) -> Sprint | None:
        if not self._has("sprints"):
            return None
        s = self._tm("sprints")
        sprint_pk, name_col = s.col("id"), s.col("name")
        if not (sprint_pk and name_col):
            return None
        raw = self._ids.resolve("sprints", sprint_id)
        if raw is None:
            return None
        sql = (
            f"SELECT {self._q(name_col)} AS sprint_name, "
            f"{self._expr_or_null('sprints', 'start_date')} AS start_date, "
            f"{self._expr_or_null('sprints', 'end_date')} AS end_date, "
            f"{self._expr_or_null('sprints', 'project_id')} AS project_id, "
            f"{self._expr_or_null('sprints', 'status')} AS sprint_status "
            f"FROM {self._qt(s.actual_table or '')} WHERE {self._q(sprint_pk)} = :rid"
        )
        row = run_one(self._c, sql, {"rid": _bind(raw)})
        if row is None:
            return None
        start, end = as_date(row.get("start_date")), as_date(row.get("end_date"))
        if start is None or end is None:
            return None
        return Sprint(
            id=sprint_id,
            project_id=self._ids.remember("projects", row.get("project_id")) or UUID(int=0),
            name=as_text(row.get("sprint_name"), 200) or "Sprint",
            start_date=start,
            end_date=end,
            status=(as_text(row.get("sprint_status"), 40) or "ACTIVE").upper(),
        )

    def project_exists(self, company_id: UUID, project_id: UUID) -> bool:
        if not self._has("projects"):
            return False
        project_pk = self._col("projects", "id")
        if not project_pk:
            return False
        rows = run(
            self._c,
            f"SELECT {self._q(project_pk)} AS rid FROM {self._qt(self._table('projects'))}",
        )
        return any(self._ids.remember("projects", row["rid"]) == project_id for row in rows)

    # ------------------------------------------------------------------
    # Adaptive Writable Task Assignment / Unassignment / Listing
    # ------------------------------------------------------------------

    def _inspect_table_columns(
        self, table_ref: str
    ) -> tuple[dict[str, dict[str, Any]], set[str]]:
        schema, table_name = split_table_ref(table_ref)
        insp = inspect(self._c.engine)
        cols = insp.get_columns(table_name, schema=schema)
        pk_info = insp.get_pk_constraint(table_name, schema=schema) or {}
        pk_cols = {str(c).lower() for c in (pk_info.get("constrained_columns") or ())}
        return ({str(c["name"]).lower(): dict(c) for c in cols}, pk_cols)

    @staticmethod
    def _is_int_col(col_spec: dict[str, Any]) -> bool:
        t = str(col_spec.get("type", "")).lower()
        return any(k in t for k in ("int", "serial", "bigint", "smallint"))

    @classmethod
    def _coerce_col_value(cls, value: Any, col_spec: dict[str, Any] | None) -> Any:
        if value is None or col_spec is None:
            return value
        if cls._is_int_col(col_spec) and isinstance(value, str):
            stripped = value.strip()
            if stripped.lstrip("-").isdigit():
                return int(stripped)
        return value

    @staticmethod
    def _format_db_dt(dt: datetime, col_spec: dict[str, Any] | None) -> datetime:
        utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        if col_spec is not None:
            col_type = col_spec.get("type")
            has_tz = bool(getattr(col_type, "timezone", False))
            if not has_tz:
                return utc_dt.replace(tzinfo=None)
        return utc_dt

    @staticmethod
    def _check_required_insert_columns(
        table_ref: str,
        col_specs: dict[str, dict[str, Any]],
        pk_cols: set[str],
        insert_cols_lower: set[str],
    ) -> None:
        missing: list[str] = []
        for low, spec in col_specs.items():
            if low in insert_cols_lower:
                continue
            if spec.get("nullable", True):
                continue
            if spec.get("default") is not None or spec.get("identity"):
                continue
            if low in pk_cols and (
                spec.get("autoincrement") in (True, "auto")
                or AdaptiveTaskRepository._is_int_col(spec)
            ):
                continue
            missing.append(str(spec.get("name") or low))
        if missing:
            raise ReadOnlySourceError(
                f"Cannot write to '{table_ref}': unmapped NOT NULL column(s) without default: "
                f"{', '.join(sorted(missing))}"
            )

    def _resolve_assignee_raw_value(
        self,
        employee_id: UUID,
        *,
        target_table: str,
        target_col: str,
    ) -> Any:
        emp_repo = self._employees()
        emp_row = next((r for r in emp_repo.rows() if r.get("_uid") == employee_id), None)
        if emp_row is None:
            raise NotFoundError(f"Employee {employee_id} not found")
        if emp_repo.is_user_id_column(target_col, table_name=target_table):
            raw_user = emp_row.get("user_id")
            if raw_user is None:
                raw_user = next(
                    (u for u, e_uid in emp_repo._user_id_map.items() if e_uid == employee_id),
                    None,
                )
            if raw_user is None:
                raise ValueError(
                    "Selected employee has no linked user account for task assignment"
                )
            if isinstance(raw_user, str) and raw_user.isdigit():
                col_specs, _ = self._inspect_table_columns(target_table)
                spec = col_specs.get(target_col.lower())
                if spec is not None and self._is_int_col(spec):
                    return int(raw_user)
            return raw_user
        return emp_row.get("rid")

    def _detect_open_task_state(
        self,
        conn: Connection,
        tasks_table: str,
        status_col: str,
        col_spec: dict[str, Any] | None,
    ) -> Any:
        if col_spec is not None and self._is_int_col(col_spec):
            # Integer stage/status FK: prefer a non-terminal stage id resolved via lookup label.
            st_lkp = self._resolve_lookup_join(
                tasks_table,
                status_col,
                value_col_candidates=_LOOKUP_LABEL_COLS,
                alias="lkp_st",
                src_alias="t",
            )
            if st_lkp is not None:
                lkp_rows = run(
                    conn,
                    f"SELECT DISTINCT t.{self._q(status_col)} AS st, {st_lkp[1]} AS lbl "
                    f"FROM {self._qt(tasks_table)} AS t {st_lkp[0]} "
                    f"WHERE t.{self._q(status_col)} IS NOT NULL LIMIT 50",
                )
                in_prog_ids: list[Any] = []
                todo_ids: list[Any] = []
                for r in lkp_rows:
                    st_id = r.get("st")
                    if st_id is None:
                        continue
                    mapped = task_status(r.get("lbl"))
                    if mapped == TaskStatus.IN_PROGRESS:
                        in_prog_ids.append(st_id)
                    elif mapped == TaskStatus.TODO:
                        todo_ids.append(st_id)
                if in_prog_ids:
                    return in_prog_ids[0]
                if todo_ids:
                    return todo_ids[0]
            rows = run(
                conn,
                f"SELECT {self._q(status_col)} AS st FROM {self._qt(tasks_table)} "
                f"WHERE {self._q(status_col)} IS NOT NULL LIMIT 20",
            )
            return rows[0]["st"] if rows else None

        rows = run(
            conn,
            f"SELECT DISTINCT {self._q(status_col)} AS st FROM {self._qt(tasks_table)} "
            f"WHERE {self._q(status_col)} IS NOT NULL LIMIT 50",
        )
        in_prog_candidates: list[str] = []
        todo_candidates: list[str] = []
        for r in rows:
            val = r.get("st")
            if val is None:
                continue
            s_val = str(val).strip()
            if not s_val:
                continue
            mapped = task_status(s_val)
            if mapped == TaskStatus.IN_PROGRESS:
                in_prog_candidates.append(s_val)
            elif mapped == TaskStatus.TODO:
                todo_candidates.append(s_val)
        for preferred in ("01_in_progress", "IN_PROGRESS", "in_progress"):
            if preferred in in_prog_candidates:
                return preferred
        if in_prog_candidates:
            return in_prog_candidates[0]
        if todo_candidates:
            return todo_candidates[0]
        return "IN_PROGRESS"

    def _format_task_priority(
        self,
        conn: Connection,
        tasks_table: str,
        priority_col: str,
        priority: str,
        col_spec: dict[str, Any] | None,
    ) -> Any:
        if col_spec is not None and self._is_int_col(col_spec):
            return {"low": 0, "medium": 1, "high": 2, "urgent": 3}.get(priority.lower(), 1)
        rows = run(
            conn,
            f"SELECT DISTINCT {self._q(priority_col)} AS pr FROM {self._qt(tasks_table)} "
            f"WHERE {self._q(priority_col)} IS NOT NULL LIMIT 20",
        )
        existing = {str(r.get("pr")).strip() for r in rows if r.get("pr") is not None}
        if existing and all(v.isdigit() for v in existing):
            if existing <= {"0", "1"}:
                return "1" if priority.lower() in ("high", "urgent") else "0"
            return {"low": "0", "medium": "1", "high": "2", "urgent": "3"}.get(priority.lower(), "1")
        return priority.lower()

    def _resolve_raw_company_id(
        self, conn: Connection, company_id: UUID, emp_row: dict[str, Any] | None
    ) -> Any:
        raw = self._ids.resolve("companies", company_id)
        if raw is not None:
            return raw
        if emp_row is not None and emp_row.get("company_id") is not None:
            return emp_row.get("company_id")
        if self._has("companies") and self._col("companies", "id"):
            cid_col = self._col("companies", "id") or "id"
            row = run_one(
                conn,
                f"SELECT {self._q(cid_col)} AS cid FROM {self._qt(self._table('companies'))} LIMIT 1",
            )
            if row is not None:
                return row.get("cid")
        return None

    def _invalidate_caches(self) -> None:
        self._cache = None
        if self._task_skill_cache is not None:
            self._task_skill_cache.invalidate()
        if self._employee_repo is not None:
            self._employee_repo._skills_memo = None
            self._employee_repo._snapshot_memo = None

    def assign_task_adaptive(
        self,
        *,
        company_id: UUID,
        employee_id: UUID,
        title: str,
        description: str | None,
        estimated_hours: float,
        priority: str,
        complexity: str,
        task_id: UUID | None = None,
        task_code: str | None = None,
        previous_employee_id: UUID | None = None,
        planned_start: datetime | None = None,
        deadline: datetime | None = None,
        allocated_hours: float | None = None,
        as_of: datetime | None = None,
    ) -> dict[str, Any]:
        if not self._has("tasks"):
            raise ReadOnlySourceError("No mapped tasks table is available for adaptive task assignment.")
        tasks_table = self._table("tasks")
        pk_col = self._col("tasks", "id")
        title_col = self._col("tasks", "title")
        if not pk_col or not title_col:
            raise ReadOnlySourceError("Mapped tasks table is missing id or title column for writes.")

        ta_tm = self._tm("task_assignments")
        has_ta = bool(
            self._has("task_assignments")
            and ta_tm.actual_table
            and ta_tm.col("task_id")
            and ta_tm.col("employee_id")
        )
        direct_assignee_col = self._col("tasks", "assignee_id")
        if not has_ta and not direct_assignee_col:
            raise ReadOnlySourceError(
                "No task_assignments table or direct tasks.assignee_id column is mapped for writes."
            )

        target_tbl = (ta_tm.actual_table or "") if has_ta else tasks_table
        target_emp_col = (ta_tm.col("employee_id") or "") if has_ta else (direct_assignee_col or "")
        assignee_raw = self._resolve_assignee_raw_value(
            employee_id, target_table=target_tbl, target_col=target_emp_col
        )

        emp_repo = self._employees()
        emp_rows = emp_repo.rows()
        emp_row = next((r for r in emp_rows if r.get("_uid") == employee_id), None)
        emp_name_by_uid: dict[UUID, str] = {
            r["_uid"]: (as_text(r.get("full_name"), 200) or str(r["_uid"]))
            for r in emp_rows
            if r.get("_uid") is not None
        }

        task_col_specs, task_pk_cols = self._inspect_table_columns(tasks_table)
        ta_col_specs: dict[str, dict[str, Any]] = {}
        ta_pk_cols: set[str] = set()
        if has_ta and ta_tm.actual_table:
            ta_col_specs, ta_pk_cols = self._inspect_table_columns(ta_tm.actual_table)
            assignee_raw = self._coerce_col_value(assignee_raw, ta_col_specs.get(target_emp_col.lower()))
        elif direct_assignee_col:
            assignee_raw = self._coerce_col_value(
                assignee_raw, task_col_specs.get(direct_assignee_col.lower())
            )

        raw_now = as_of or datetime.now(UTC)
        now_utc = raw_now.replace(tzinfo=UTC) if raw_now.tzinfo is None else raw_now.astimezone(UTC)
        effective_start_utc = (
            (planned_start.replace(tzinfo=UTC) if planned_start.tzinfo is None else planned_start.astimezone(UTC))
            if planned_start is not None
            else now_utc
        )
        alloc_val = float(allocated_hours if allocated_hours is not None else estimated_hours)
        clean_task_code = (task_code or "").strip() or None

        existing_raw_task_id: Any = None
        existing_task_code: str | None = None
        existing_title: str | None = None
        if task_id is not None:
            existing_raw_task_id = self._ids.resolve("tasks", task_id)
            for r in self.rows():
                if r.get("_uid") == task_id:
                    if existing_raw_task_id is None:
                        existing_raw_task_id = r.get("rid")
                    existing_task_code = as_text(r.get("task_code"), 80)
                    existing_title = as_text(r.get("title"), 300)
                    break

        if existing_raw_task_id is None and clean_task_code is not None:
            for r in self.rows():
                row_code = as_text(r.get("task_code"), 80)
                fallback_code = f"TASK-{r.get('rid')}"
                if row_code == clean_task_code or (row_code is None and fallback_code == clean_task_code):
                    existing_raw_task_id = r.get("rid")
                    existing_task_code = row_code or fallback_code
                    existing_title = as_text(r.get("title"), 300)
                    break

        reassigned_from_employee_id: str | None = None
        reassigned_from_employee_name: str | None = None

        try:
            with self._c.engine.begin() as wconn:
                status_col = self._col("tasks", "status")
                open_state = (
                    self._detect_open_task_state(
                        wconn, tasks_table, status_col, task_col_specs.get(status_col.lower())
                    )
                    if status_col
                    else None
                )
                est_col = self._col("tasks", "estimated_hours")
                rem_col = self._col("tasks", "remaining_estimated_hours")
                planned_start_col = self._col("tasks", "planned_start")
                deadline_col = self._col("tasks", "deadline")
                desc_col = self._col("tasks", "description")
                prio_col = self._col("tasks", "priority")
                comp_col = self._col("tasks", "complexity")
                code_col = self._col("tasks", "task_code")
                updated_col = self._col("tasks", "updated_at") or (
                    task_col_specs["write_date"]["name"] if "write_date" in task_col_specs else None
                )
                created_col = (
                    task_col_specs["create_date"]["name"]
                    if "create_date" in task_col_specs
                    else (
                        task_col_specs["created_at"]["name"]
                        if "created_at" in task_col_specs
                        else None
                    )
                )

                # Direct SQL fallback lookup by task_code or TASK-<pk> (handles large tables beyond MAX_ROWS).
                if existing_raw_task_id is None and clean_task_code is not None:
                    if (
                        code_col
                        and code_col.lower() in task_col_specs
                        and not self._is_int_col(task_col_specs[code_col.lower()])
                    ):
                        found = run_one(
                            wconn,
                            f"SELECT {self._q(pk_col)} AS rid, {self._q(code_col)} AS code, "
                            f"{self._q(title_col)} AS ttl FROM {self._qt(tasks_table)} "
                            f"WHERE {self._q(code_col)} = :code LIMIT 1",
                            {"code": clean_task_code},
                        )
                        if found is not None:
                            existing_raw_task_id = found.get("rid")
                            existing_task_code = as_text(found.get("code"), 80) or clean_task_code
                            existing_title = as_text(found.get("ttl"), 300)
                    if existing_raw_task_id is None and clean_task_code.upper().startswith("TASK-"):
                        suffix = clean_task_code[5:].strip()
                        pk_spec = task_col_specs.get(pk_col.lower())
                        cand_pk: Any = None
                        if suffix and (
                            pk_spec is None
                            or not self._is_int_col(pk_spec)
                            or suffix.lstrip("-").isdigit()
                        ):
                            cand_pk = self._coerce_col_value(suffix, pk_spec)
                        if cand_pk is not None:
                            found = run_one(
                                wconn,
                                f"SELECT {self._q(pk_col)} AS rid, {self._q(title_col)} AS ttl "
                                f"FROM {self._qt(tasks_table)} WHERE {self._q(pk_col)} = :pk LIMIT 1",
                                {"pk": _bind(cand_pk)},
                            )
                            if found is not None:
                                existing_raw_task_id = found.get("rid")
                                existing_task_code = f"TASK-{existing_raw_task_id}"
                                existing_title = as_text(found.get("ttl"), 300)

                if existing_raw_task_id is not None:
                    existing_raw_task_id = self._coerce_col_value(
                        existing_raw_task_id, task_col_specs.get(pk_col.lower())
                    )
                    if not has_ta and direct_assignee_col and direct_assignee_col.lower() in task_col_specs:
                        cur_row = run_one(
                            wconn,
                            f"SELECT {self._q(direct_assignee_col)} AS emp_ref "
                            f"FROM {self._qt(tasks_table)} WHERE {self._q(pk_col)} = :pk_val LIMIT 1",
                            {"pk_val": _bind(existing_raw_task_id)},
                        )
                        if cur_row is not None and cur_row.get("emp_ref") is not None:
                            prev_uid = emp_repo.resolve_employee_ref(
                                cur_row["emp_ref"],
                                col_name=direct_assignee_col,
                                table_name=tasks_table,
                            )
                            if prev_uid is not None and prev_uid != employee_id:
                                reassigned_from_employee_id = str(prev_uid)
                                reassigned_from_employee_name = emp_name_by_uid.get(prev_uid)

                    upd_cols: dict[str, Any] = {}
                    if status_col and status_col.lower() in task_col_specs and open_state is not None:
                        upd_cols[status_col] = open_state
                    if "active" in task_col_specs:
                        upd_cols[task_col_specs["active"]["name"]] = True
                    if est_col and est_col.lower() in task_col_specs:
                        upd_cols[est_col] = alloc_val
                    if rem_col and rem_col.lower() in task_col_specs:
                        upd_cols[rem_col] = alloc_val
                    if planned_start_col and planned_start_col.lower() in task_col_specs and planned_start is not None:
                        upd_cols[planned_start_col] = self._format_db_dt(
                            effective_start_utc, task_col_specs.get(planned_start_col.lower())
                        )
                    if deadline_col and deadline_col.lower() in task_col_specs and deadline is not None:
                        upd_cols[deadline_col] = self._format_db_dt(
                            deadline, task_col_specs.get(deadline_col.lower())
                        )
                    if "date_assign" in task_col_specs:
                        upd_cols[task_col_specs["date_assign"]["name"]] = self._format_db_dt(
                            now_utc, task_col_specs["date_assign"]
                        )
                    if updated_col and updated_col.lower() in task_col_specs:
                        upd_cols[updated_col] = self._format_db_dt(
                            now_utc, task_col_specs.get(updated_col.lower())
                        )
                    if not has_ta and direct_assignee_col and direct_assignee_col.lower() in task_col_specs:
                        upd_cols[direct_assignee_col] = assignee_raw

                    if upd_cols:
                        set_clause = ", ".join(
                            f"{self._q(c)} = :u_{idx}" for idx, c in enumerate(upd_cols)
                        )
                        params: dict[str, Any] = {
                            f"u_{idx}": val for idx, val in enumerate(upd_cols.values())
                        }
                        params["pk_val"] = _bind(existing_raw_task_id)
                        wconn.execute(
                            text(
                                f"UPDATE {self._qt(tasks_table)} SET {set_clause} "
                                f"WHERE {self._q(pk_col)} = :pk_val"
                            ),
                            params,
                        )
                    raw_task_id = existing_raw_task_id
                    task_uuid = self._ids.remember("tasks", raw_task_id) or task_id
                    resolved_task_code = existing_task_code or clean_task_code or f"TASK-{raw_task_id}"
                    resolved_title = existing_title or title
                else:
                    ins_cols: dict[str, Any] = {title_col: title}
                    if desc_col and desc_col.lower() in task_col_specs and description is not None:
                        ins_cols[desc_col] = description
                    if status_col and status_col.lower() in task_col_specs and open_state is not None:
                        ins_cols[status_col] = open_state
                    if est_col and est_col.lower() in task_col_specs:
                        ins_cols[est_col] = alloc_val
                    if rem_col and rem_col.lower() in task_col_specs:
                        ins_cols[rem_col] = alloc_val
                    if planned_start_col and planned_start_col.lower() in task_col_specs:
                        ins_cols[planned_start_col] = self._format_db_dt(
                            effective_start_utc, task_col_specs.get(planned_start_col.lower())
                        )
                    if deadline_col and deadline_col.lower() in task_col_specs and deadline is not None:
                        ins_cols[deadline_col] = self._format_db_dt(
                            deadline, task_col_specs.get(deadline_col.lower())
                        )
                    if prio_col and prio_col.lower() in task_col_specs:
                        ins_cols[prio_col] = self._format_task_priority(
                            wconn, tasks_table, prio_col, priority, task_col_specs.get(prio_col.lower())
                        )
                    if (
                        comp_col
                        and comp_col.lower() in task_col_specs
                        and not self._is_int_col(task_col_specs.get(comp_col.lower(), {}))
                    ):
                        ins_cols[comp_col] = complexity.lower()
                    if (
                        code_col
                        and code_col.lower() in task_col_specs
                        and code_col.lower() != pk_col.lower()
                        and not self._is_int_col(task_col_specs.get(code_col.lower(), {}))
                    ):
                        ins_cols[code_col] = clean_task_code or f"SM-{now_utc.strftime('%Y%m%d%H%M%S')}"
                    company_col = self._col("tasks", "company_id") or (
                        task_col_specs["company_id"]["name"] if "company_id" in task_col_specs else None
                    )
                    if company_col and company_col.lower() in task_col_specs:
                        raw_cid = self._resolve_raw_company_id(wconn, company_id, emp_row)
                        if raw_cid is not None:
                            ins_cols[company_col] = self._coerce_col_value(
                                raw_cid, task_col_specs.get(company_col.lower())
                            )
                    if "active" in task_col_specs:
                        ins_cols[task_col_specs["active"]["name"]] = True
                    if created_col and created_col.lower() in task_col_specs and created_col not in ins_cols:
                        ins_cols[created_col] = self._format_db_dt(
                            now_utc, task_col_specs.get(created_col.lower())
                        )
                    if updated_col and updated_col.lower() in task_col_specs and updated_col not in ins_cols:
                        ins_cols[updated_col] = self._format_db_dt(
                            now_utc, task_col_specs.get(updated_col.lower())
                        )
                    if "date_assign" in task_col_specs and task_col_specs["date_assign"]["name"] not in ins_cols:
                        ins_cols[task_col_specs["date_assign"]["name"]] = self._format_db_dt(
                            now_utc, task_col_specs["date_assign"]
                        )
                    if not has_ta and direct_assignee_col and direct_assignee_col.lower() in task_col_specs:
                        ins_cols[direct_assignee_col] = assignee_raw

                    pk_spec = task_col_specs.get(pk_col.lower())
                    if (
                        pk_spec is not None
                        and not pk_spec.get("nullable", True)
                        and pk_spec.get("default") is None
                        and not pk_spec.get("identity")
                        and not self._is_int_col(pk_spec)
                        and pk_col not in ins_cols
                    ):
                        ins_cols[pk_col] = str(uuid4())

                    self._check_required_insert_columns(
                        tasks_table,
                        task_col_specs,
                        task_pk_cols,
                        {k.lower() for k in ins_cols},
                    )
                    col_list = ", ".join(self._q(c) for c in ins_cols)
                    val_list = ", ".join(f":v_{idx}" for idx in range(len(ins_cols)))
                    ins_params = {f"v_{idx}": val for idx, val in enumerate(ins_cols.values())}
                    ins_sql = (
                        f"INSERT INTO {self._qt(tasks_table)} ({col_list}) "
                        f"VALUES ({val_list}) RETURNING {self._q(pk_col)}"
                    )
                    res = wconn.execute(text(ins_sql), ins_params)
                    raw_task_id = res.scalar()
                    if raw_task_id is None:
                        raw_task_id = getattr(res, "lastrowid", None)
                    if raw_task_id is None:
                        raise ReadOnlySourceError(
                            f"Insert into '{tasks_table}' succeeded without returning a primary key."
                        )
                    task_uuid = self._ids.remember("tasks", raw_task_id)
                    if task_uuid is None:
                        task_uuid = uuid5(NAMESPACE_URL, f"foreign-db/tasks/{raw_task_id}")
                    resolved_task_code = (
                        str(ins_cols[code_col])
                        if (code_col and code_col in ins_cols)
                        else f"TASK-{raw_task_id}"
                    )
                    resolved_title = title

                if has_ta and ta_tm.actual_table:
                    ta_tbl = ta_tm.actual_table
                    ta_task_col = ta_tm.col("task_id") or ""
                    ta_emp_col = ta_tm.col("employee_id") or ""
                    ta_st_col = ta_tm.col("assignment_status")
                    coerced_tid = self._coerce_col_value(
                        raw_task_id, ta_col_specs.get(ta_task_col.lower())
                    )

                    # Detect & remove previous assignee(s) when reassigning an existing task.
                    if existing_raw_task_id is not None:
                        cur_links = run(
                            wconn,
                            f"SELECT {self._q(ta_emp_col)} AS emp_ref, "
                            f"{_or_null(self._q(ta_st_col) if (ta_st_col and ta_st_col.lower() in ta_col_specs) else None)} AS a_status "
                            f"FROM {self._qt(ta_tbl)} WHERE {self._q(ta_task_col)} = :tid",
                            {"tid": _bind(coerced_tid)},
                        )
                        active_other_links: list[tuple[Any, UUID | None]] = []
                        for lr in cur_links:
                            if lr.get("a_status") is not None and assignment_status(lr["a_status"]) in (
                                AssignmentStatus.COMPLETED,
                                AssignmentStatus.CANCELLED,
                            ):
                                continue
                            raw_ref = lr.get("emp_ref")
                            prev_uid = emp_repo.resolve_employee_ref(
                                raw_ref, col_name=ta_emp_col, table_name=ta_tbl
                            )
                            if prev_uid != employee_id and str(raw_ref) != str(assignee_raw):
                                active_other_links.append((raw_ref, prev_uid))

                        if previous_employee_id is not None and previous_employee_id != employee_id:
                            prev_raw = self._coerce_col_value(
                                self._resolve_assignee_raw_value(
                                    previous_employee_id, target_table=ta_tbl, target_col=ta_emp_col
                                ),
                                ta_col_specs.get(ta_emp_col.lower()),
                            )
                            del_res = wconn.execute(
                                text(
                                    f"DELETE FROM {self._qt(ta_tbl)} "
                                    f"WHERE {self._q(ta_task_col)} = :tid AND {self._q(ta_emp_col)} = :prev_eid"
                                ),
                                {"tid": _bind(coerced_tid), "prev_eid": _bind(prev_raw)},
                            )
                            if getattr(del_res, "rowcount", 0) or any(
                                uid == previous_employee_id for _, uid in active_other_links
                            ):
                                reassigned_from_employee_id = str(previous_employee_id)
                                reassigned_from_employee_name = emp_name_by_uid.get(previous_employee_id)
                        elif active_other_links:
                            first_prev_uid = next(
                                (uid for _, uid in active_other_links if uid is not None), None
                            )
                            if first_prev_uid is not None:
                                reassigned_from_employee_id = str(first_prev_uid)
                                reassigned_from_employee_name = emp_name_by_uid.get(first_prev_uid)
                            wconn.execute(
                                text(
                                    f"DELETE FROM {self._qt(ta_tbl)} "
                                    f"WHERE {self._q(ta_task_col)} = :tid AND {self._q(ta_emp_col)} <> :new_eid"
                                ),
                                {"tid": _bind(coerced_tid), "new_eid": _bind(assignee_raw)},
                            )

                    dup_row = wconn.execute(
                        text(
                            f"SELECT 1 FROM {self._qt(ta_tbl)} "
                            f"WHERE {self._q(ta_task_col)} = :tid AND {self._q(ta_emp_col)} = :eid LIMIT 1"
                        ),
                        {"tid": _bind(coerced_tid), "eid": _bind(assignee_raw)},
                    ).first()
                    if dup_row is None:
                        ta_ins: dict[str, Any] = {
                            ta_task_col: coerced_tid,
                            ta_emp_col: assignee_raw,
                        }
                        if (
                            ta_st_col
                            and ta_st_col.lower() in ta_col_specs
                            and not self._is_int_col(ta_col_specs.get(ta_st_col.lower(), {}))
                        ):
                            ta_ins[ta_st_col] = "ACTIVE"
                        ta_alloc_col = ta_tm.col("allocated_hours")
                        if ta_alloc_col and ta_alloc_col.lower() in ta_col_specs:
                            ta_ins[ta_alloc_col] = alloc_val
                        ta_rem_col = ta_tm.col("remaining_estimated_hours")
                        if ta_rem_col and ta_rem_col.lower() in ta_col_specs:
                            ta_ins[ta_rem_col] = alloc_val
                        ta_start_col = ta_tm.col("planned_start")
                        if ta_start_col and ta_start_col.lower() in ta_col_specs:
                            ta_ins[ta_start_col] = self._format_db_dt(
                                effective_start_utc, ta_col_specs.get(ta_start_col.lower())
                            )
                        ta_end_col = ta_tm.col("planned_end")
                        if ta_end_col and ta_end_col.lower() in ta_col_specs and deadline is not None:
                            ta_ins[ta_end_col] = self._format_db_dt(
                                deadline, ta_col_specs.get(ta_end_col.lower())
                            )
                        ta_assigned_col = ta_tm.col("assigned_at")
                        if ta_assigned_col and ta_assigned_col.lower() in ta_col_specs:
                            ta_ins[ta_assigned_col] = self._format_db_dt(
                                now_utc, ta_col_specs.get(ta_assigned_col.lower())
                            )
                        for ts_name in ("create_date", "write_date", "created_at", "updated_at"):
                            if ts_name in ta_col_specs:
                                actual_ts = ta_col_specs[ts_name]["name"]
                                if actual_ts not in ta_ins:
                                    ta_ins[actual_ts] = self._format_db_dt(now_utc, ta_col_specs[ts_name])

                        for pk_low in ta_pk_cols:
                            pk_spec = ta_col_specs.get(pk_low)
                            if (
                                pk_spec is not None
                                and not pk_spec.get("nullable", True)
                                and pk_spec.get("default") is None
                                and not pk_spec.get("identity")
                                and not self._is_int_col(pk_spec)
                                and pk_spec["name"] not in ta_ins
                            ):
                                ta_ins[pk_spec["name"]] = str(uuid4())

                        self._check_required_insert_columns(
                            ta_tbl,
                            ta_col_specs,
                            ta_pk_cols,
                            {k.lower() for k in ta_ins},
                        )
                        t_cols = ", ".join(self._q(c) for c in ta_ins)
                        t_vals = ", ".join(f":tv_{idx}" for idx in range(len(ta_ins)))
                        ta_params = {f"tv_{idx}": val for idx, val in enumerate(ta_ins.values())}
                        conflict_clause = " ON CONFLICT DO NOTHING" if self._dialect == "postgresql" else ""
                        wconn.execute(
                            text(
                                f"INSERT INTO {self._qt(ta_tbl)} ({t_cols}) VALUES ({t_vals}){conflict_clause}"
                            ),
                            ta_params,
                        )
                    else:
                        ta_upd: dict[str, Any] = {}
                        if (
                            ta_st_col
                            and ta_st_col.lower() in ta_col_specs
                            and not self._is_int_col(ta_col_specs.get(ta_st_col.lower(), {}))
                        ):
                            ta_upd[ta_st_col] = "ACTIVE"
                        ta_alloc_col = ta_tm.col("allocated_hours")
                        if ta_alloc_col and ta_alloc_col.lower() in ta_col_specs:
                            ta_upd[ta_alloc_col] = alloc_val
                        ta_rem_col = ta_tm.col("remaining_estimated_hours")
                        if ta_rem_col and ta_rem_col.lower() in ta_col_specs:
                            ta_upd[ta_rem_col] = alloc_val
                        ta_start_col = ta_tm.col("planned_start")
                        if ta_start_col and ta_start_col.lower() in ta_col_specs:
                            ta_upd[ta_start_col] = self._format_db_dt(
                                effective_start_utc, ta_col_specs.get(ta_start_col.lower())
                            )
                        ta_end_col = ta_tm.col("planned_end")
                        if ta_end_col and ta_end_col.lower() in ta_col_specs and deadline is not None:
                            ta_upd[ta_end_col] = self._format_db_dt(
                                deadline, ta_col_specs.get(ta_end_col.lower())
                            )
                        if ta_upd:
                            set_ta = ", ".join(
                                f"{self._q(c)} = :tu_{idx}" for idx, c in enumerate(ta_upd)
                            )
                            ta_upd_params: dict[str, Any] = {
                                f"tu_{idx}": val for idx, val in enumerate(ta_upd.values())
                            }
                            ta_upd_params["tid"] = _bind(coerced_tid)
                            ta_upd_params["eid"] = _bind(assignee_raw)
                            wconn.execute(
                                text(
                                    f"UPDATE {self._qt(ta_tbl)} SET {set_ta} "
                                    f"WHERE {self._q(ta_task_col)} = :tid AND {self._q(ta_emp_col)} = :eid"
                                ),
                                ta_upd_params,
                            )
        except (ReadOnlySourceError, ValueError, NotFoundError):
            raise
        except SQLAlchemyError as exc:
            raise ReadOnlySourceError(
                f"Connected database rejected adaptive task assignment write: {type(exc).__name__}"
            ) from exc

        self._invalidate_caches()
        return {
            "task_id": str(task_uuid),
            "task_code": resolved_task_code,
            "title": resolved_title,
            "status": "IN_PROGRESS",
            "employee_id": str(employee_id),
            "assigned_at": now_utc.isoformat(),
            "reassigned_from_employee_id": reassigned_from_employee_id,
            "reassigned_from_employee_name": reassigned_from_employee_name,
        }

    def unassign_task_adaptive(
        self,
        *,
        company_id: UUID,
        task_id: UUID,
        employee_id: UUID | None = None,
    ) -> dict[str, Any]:
        if not self._has("tasks"):
            raise ReadOnlySourceError("No mapped tasks table is available for adaptive unassignment.")
        tasks_table = self._table("tasks")
        pk_col = self._col("tasks", "id")
        if not pk_col:
            raise ReadOnlySourceError("Mapped tasks table is missing id column.")

        raw_task_id = self._ids.resolve("tasks", task_id)
        if raw_task_id is None:
            for r in self.rows():
                if r.get("_uid") == task_id:
                    raw_task_id = r.get("rid")
                    break
        if raw_task_id is None:
            raise NotFoundError(f"Task {task_id} not found")

        ta_tm = self._tm("task_assignments")
        has_ta = bool(
            self._has("task_assignments")
            and ta_tm.actual_table
            and ta_tm.col("task_id")
            and ta_tm.col("employee_id")
        )
        direct_assignee_col = self._col("tasks", "assignee_id")
        if not has_ta and not direct_assignee_col:
            raise ReadOnlySourceError(
                "No task_assignments table or direct tasks.assignee_id column is mapped for unassignment."
            )

        assignee_raw: Any = None
        if employee_id is not None:
            target_tbl = (ta_tm.actual_table or "") if has_ta else tasks_table
            target_emp_col = (ta_tm.col("employee_id") or "") if has_ta else (direct_assignee_col or "")
            assignee_raw = self._resolve_assignee_raw_value(
                employee_id, target_table=target_tbl, target_col=target_emp_col
            )

        try:
            with self._c.engine.begin() as wconn:
                if has_ta and ta_tm.actual_table:
                    ta_tbl = ta_tm.actual_table
                    ta_task_col = ta_tm.col("task_id") or ""
                    ta_emp_col = ta_tm.col("employee_id") or ""
                    params: dict[str, Any] = {"tid": _bind(raw_task_id)}
                    where = f"{self._q(ta_task_col)} = :tid"
                    if assignee_raw is not None:
                        where += f" AND {self._q(ta_emp_col)} = :eid"
                        params["eid"] = _bind(assignee_raw)
                    wconn.execute(text(f"DELETE FROM {self._qt(ta_tbl)} WHERE {where}"), params)
                elif direct_assignee_col:
                    params = {"tid": _bind(raw_task_id)}
                    where = f"{self._q(pk_col)} = :tid"
                    if assignee_raw is not None:
                        where += f" AND {self._q(direct_assignee_col)} = :eid"
                        params["eid"] = _bind(assignee_raw)
                    wconn.execute(
                        text(
                            f"UPDATE {self._qt(tasks_table)} SET {self._q(direct_assignee_col)} = NULL "
                            f"WHERE {where}"
                        ),
                        params,
                    )
        except (ReadOnlySourceError, ValueError, NotFoundError):
            raise
        except SQLAlchemyError as exc:
            raise ReadOnlySourceError(
                f"Connected database rejected adaptive task unassignment write: {type(exc).__name__}"
            ) from exc

        self._invalidate_caches()
        return {"status": "unassigned", "task_id": str(task_id)}

    def list_assigned_tasks_adaptive(self, company_id: UUID, limit: int = 100) -> list[dict[str, Any]]:
        if not self._has("tasks") or not self._col("tasks", "id"):
            return []
        emp_repo = self._employees()
        emp_by_uid: dict[UUID, Employee] = {e.id: e for e in emp_repo.filtered()}
        if not emp_by_uid:
            return []

        task_rows = self.rows()
        task_by_uid: dict[UUID, tuple[dict[str, Any], TaskRecord]] = {}
        for row in task_rows:
            rec = self._to_domain(row)
            if rec is None or rec.status in (TaskStatus.DONE, TaskStatus.CANCELLED):
                continue
            task_by_uid[rec.id] = (row, rec)
        if not task_by_uid:
            return []

        entries: list[tuple[datetime, int, dict[str, Any]]] = []
        epoch = datetime.min.replace(tzinfo=UTC)
        ta_tm = self._tm("task_assignments")
        has_ta = bool(
            self._has("task_assignments")
            and ta_tm.actual_table
            and ta_tm.col("task_id")
            and ta_tm.col("employee_id")
        )
        seen_pairs: set[tuple[UUID, UUID]] = set()

        def _build_entry(
            *,
            aid: str,
            task_rec: TaskRecord,
            emp: Employee,
            alloc_h: float | None,
            rem_h: float | None,
            prog_pct: int,
            assigned_dt: datetime | None,
            order_hint: int,
        ) -> None:
            est_h = task_rec.estimated_hours
            resolved_alloc = alloc_h if alloc_h is not None else est_h
            resolved_rem = rem_h if rem_h is not None else task_rec.remaining_estimated_hours
            comp_val = task_rec.complexity.value if task_rec.complexity else None
            if comp_val is None and est_h is not None and est_h > 0:
                if est_h <= 4.0:
                    comp_val = TaskComplexity.LOW.value
                elif est_h <= 12.0:
                    comp_val = TaskComplexity.MEDIUM.value
                elif est_h <= 24.0:
                    comp_val = TaskComplexity.HIGH.value
                else:
                    comp_val = TaskComplexity.CRITICAL.value
            sort_ts = assigned_dt.astimezone(UTC) if assigned_dt is not None else (
                task_rec.started_at.astimezone(UTC) if task_rec.started_at is not None else epoch
            )
            entries.append(
                (
                    sort_ts,
                    order_hint,
                    {
                        "assignment_id": aid,
                        "task_id": str(task_rec.id),
                        "task_code": task_rec.task_code,
                        "title": task_rec.title,
                        "description": task_rec.description,
                        "priority": (task_rec.priority.value if task_rec.priority else "medium"),
                        "complexity": comp_val or "medium",
                        "status": task_rec.status.value,
                        "task_status": task_rec.status.value,
                        "assignment_status": "ACTIVE",
                        "estimated_hours": est_h,
                        "allocated_hours": resolved_alloc,
                        "remaining_hours": resolved_rem,
                        "remaining_estimated_hours": resolved_rem,
                        "progress_percent": prog_pct,
                        "deadline": task_rec.deadline.isoformat() if task_rec.deadline else None,
                        "assigned_at": assigned_dt.isoformat() if assigned_dt else None,
                        "employee_id": str(emp.id),
                        "employee_code": emp.employee_code,
                        "employee_name": emp.full_name,
                        "job_title": emp.job_title,
                        "department_name": emp.department_name,
                        "team_name": emp.team_name,
                        "project_name": task_rec.project_name,
                        "is_blocked": task_rec.is_blocked,
                        "scheduled_slots": [],
                    },
                )
            )

        if has_ta and ta_tm.actual_table:
            ta_tbl = ta_tm.actual_table
            ta_task_c = ta_tm.col("task_id") or ""
            ta_emp_c = ta_tm.col("employee_id") or ""
            ta_cols = self._schema_columns_for_tables((ta_tbl,)).get(ta_tbl, {})
            ta_id_c = ta_tm.col("id") or ta_cols.get("id")
            ta_status_c = ta_tm.col("assignment_status")
            ta_alloc_c = ta_tm.col("allocated_hours")
            ta_rem_c = ta_tm.col("remaining_estimated_hours")
            ta_prog_c = ta_tm.col("progress_percent")
            ta_assigned_c = (
                ta_tm.col("assigned_at")
                or ta_cols.get("create_date")
                or ta_cols.get("write_date")
                or ta_cols.get("created_at")
            )
            if ta_id_c:
                order_sql = f" ORDER BY {self._q(ta_id_c)} DESC"
            elif ta_assigned_c:
                order_sql = f" ORDER BY {self._q(ta_assigned_c)} DESC"
            else:
                order_sql = f" ORDER BY {self._q(ta_task_c)} DESC"
            ta_sql = (
                f"SELECT {_or_null(self._q(ta_id_c) if ta_id_c else None)} AS aid, "
                f"{self._q(ta_task_c)} AS task_rid, {self._q(ta_emp_c)} AS emp_ref, "
                f"{_or_null(self._q(ta_status_c) if ta_status_c else None)} AS a_status, "
                f"{_or_null(self._q(ta_alloc_c) if ta_alloc_c else None)} AS alloc_h, "
                f"{_or_null(self._q(ta_rem_c) if ta_rem_c else None)} AS rem_h, "
                f"{_or_null(self._q(ta_prog_c) if ta_prog_c else None)} AS prog_pct, "
                f"{_or_null(self._q(ta_assigned_c) if ta_assigned_c else None)} AS assigned_at "
                f"FROM {self._qt(ta_tbl)}{order_sql} LIMIT {MAX_ROWS}"
            )
            for idx, r in enumerate(run(self._c, ta_sql)):
                if r.get("a_status") is not None and assignment_status(r["a_status"]) in (
                    AssignmentStatus.COMPLETED,
                    AssignmentStatus.CANCELLED,
                ):
                    continue
                t_uid = self._ids.remember("tasks", r.get("task_rid"))
                if t_uid is None or t_uid not in task_by_uid:
                    continue
                e_uid = emp_repo.resolve_employee_ref(
                    r.get("emp_ref"), col_name=ta_emp_c, table_name=ta_tbl
                )
                if e_uid is None or e_uid not in emp_by_uid:
                    continue
                if (t_uid, e_uid) in seen_pairs:
                    continue
                seen_pairs.add((t_uid, e_uid))
                _, task_rec = task_by_uid[t_uid]
                emp = emp_by_uid[e_uid]
                raw_aid = r.get("aid")
                aid_str = (
                    str(self._ids.remember("task_assignments", raw_aid))
                    if raw_aid is not None
                    else str(uuid5(NAMESPACE_URL, f"foreign-db/assignment/{t_uid}/{e_uid}"))
                )
                prog = as_int(r.get("prog_pct"))
                _build_entry(
                    aid=aid_str,
                    task_rec=task_rec,
                    emp=emp,
                    alloc_h=as_float(r.get("alloc_h")),
                    rem_h=as_float(r.get("rem_h")),
                    prog_pct=max(0, min(100, prog)) if prog is not None else task_rec.progress_percent,
                    assigned_dt=as_datetime(r.get("assigned_at")),
                    order_hint=int(raw_aid) if isinstance(raw_aid, int) else -idx,
                )
        elif self._col("tasks", "assignee_id"):
            assignee_c = self._col("tasks", "assignee_id") or ""
            tasks_tbl = self._table("tasks")
            for idx, (t_uid, (row, task_rec)) in enumerate(task_by_uid.items()):
                if row.get("assignee_id") is None:
                    continue
                e_uid = emp_repo.resolve_employee_ref(
                    row["assignee_id"], col_name=assignee_c, table_name=tasks_tbl
                )
                if e_uid is None or e_uid not in emp_by_uid:
                    continue
                emp = emp_by_uid[e_uid]
                aid_str = str(uuid5(NAMESPACE_URL, f"foreign-db/assignment/{t_uid}/{e_uid}"))
                rid = row.get("rid")
                _build_entry(
                    aid=aid_str,
                    task_rec=task_rec,
                    emp=emp,
                    alloc_h=task_rec.estimated_hours,
                    rem_h=task_rec.remaining_estimated_hours,
                    prog_pct=task_rec.progress_percent,
                    assigned_dt=task_rec.started_at,
                    order_hint=int(rid) if isinstance(rid, int) else -idx,
                )

        entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in entries[: max(1, limit)]]


def _bind(value: Any) -> Any:
    """Bind a value for a raw SQL comparison, stringified when the caller passed a domain UUID."""
    if isinstance(value, UUID):
        return str(value)
    return value


# Workforce


def _float_hour_to_minutes(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (time, datetime)):
        t = value.time() if isinstance(value, datetime) else value
        return t.hour * 60 + t.minute
    if isinstance(value, str) and ":" in value:
        parsed_t = as_time(value)
        if parsed_t is not None:
            return parsed_t.hour * 60 + parsed_t.minute
    f = as_float(value)
    if f is None or f < 0.0 or f > 24.0:
        return None
    return max(0, min(23 * 60 + 59, round(f * 60.0)))


def _value_to_time(value: Any) -> time | None:
    parsed = as_time(value)
    if parsed is not None:
        return parsed
    mins = _float_hour_to_minutes(value)
    if mins is None:
        return None
    return time(mins // 60, mins % 60)


_TS_LEAVE_LINK_COL_RE = re.compile(
    r"(?:^|_)(?:holiday|leave|pto|time_?off|absence)_?id$",
    re.IGNORECASE,
)

_LEAVE_DAYS_COL_CANDIDATES: tuple[str, ...] = (
    "number_of_days",
    "days",
    "duration_days",
    "total_days",
    "leave_days",
)

_CAL_ID_COL_CANDIDATES: tuple[str, ...] = (
    "calendar_id",
    "work_calendar_id",
    "schedule_id",
    "shift_group_id",
    "shift_plan_id",
    "template_id",
)

_CAL_WEEKDAY_COL_CANDIDATES: tuple[str, ...] = (
    "dayofweek",
    "day_of_week",
    "weekday",
    "week_day",
    "day",
)

_CAL_START_COL_CANDIDATES: tuple[str, ...] = (
    "hour_from",
    "start_time",
    "from_time",
    "shift_start",
    "start_hour",
    "start",
)

_CAL_END_COL_CANDIDATES: tuple[str, ...] = (
    "hour_to",
    "end_time",
    "to_time",
    "shift_end",
    "end_hour",
    "end",
)


class AdaptiveWorkforceRepository(AdaptiveRepository):
    def _discover_calendar_schedule_source(
        self, emp_repo: AdaptiveEmployeeRepository
    ) -> tuple[str, str, str, str, str, str, dict[str, str]] | None:
        """Discover (emp_cal_row_key, sched_table, cal_col, wd_col, start_col, end_col, sched_cols) generically."""
        emp_table = self._tm("employees").actual_table
        if not emp_table:
            return None
        cal_ref_keys = [low for low in emp_repo._aux_ref_cols if _CALENDAR_REF_COL_RE.search(low)]
        if not cal_ref_keys:
            return None

        emp_cal_key = cal_ref_keys[0]
        emp_cal_col = emp_repo._aux_ref_cols[emp_cal_key]
        emp_cal_target = self._fk_target_for_column(emp_table, emp_cal_col)

        # Candidate schedule-entries tables: mapped work_schedule (if calendar-linked) first, then FK/catalog matches.
        cand_tables: list[str] = []
        seen: set[str] = set()
        if self._has("work_schedule"):
            ws_tbl = self._tm("work_schedule").actual_table
            if ws_tbl and ws_tbl not in seen:
                seen.add(ws_tbl)
                cand_tables.append(ws_tbl)
        if emp_cal_target is not None:
            for src_tbl, _loc, _ref in self._incoming_fks(emp_cal_target[0]):
                if src_tbl != emp_table and src_tbl not in seen:
                    seen.add(src_tbl)
                    cand_tables.append(src_tbl)
        for t in self._catalog_tables():
            if t in seen or t == emp_table:
                continue
            low = split_table_ref(t)[1].lower()
            if any(k in low for k in ("calendar", "schedule", "shift", "working_hour", "working_day")):
                seen.add(t)
                cand_tables.append(t)

        if not cand_tables:
            return None
        cols_map = self._schema_columns_for_tables(tuple(cand_tables))
        for tbl in cand_tables:
            cols = cols_map.get(tbl, {})
            cal_col = next((cols[c] for c in _CAL_ID_COL_CANDIDATES if c in cols), None)
            if cal_col is None and emp_cal_target is not None:
                cal_col = next(
                    (loc for loc, ref_t, _ in self._outgoing_fks(tbl) if ref_t == emp_cal_target[0]),
                    None,
                )
            wd_col = next((cols[c] for c in _CAL_WEEKDAY_COL_CANDIDATES if c in cols), None)
            st_col = next((cols[c] for c in _CAL_START_COL_CANDIDATES if c in cols), None)
            en_col = next((cols[c] for c in _CAL_END_COL_CANDIDATES if c in cols), None)
            if cal_col and wd_col and st_col and en_col:
                return f"_aux_{emp_cal_key}", tbl, cal_col, wd_col, st_col, en_col, cols
        return None

    def _calendar_schedules(self, employee_ids: list[UUID]) -> dict[UUID, list[ScheduleDay]]:
        """Read calendar-template schedules (e.g. calendar_id -> weekday/hours intervals) generically."""
        emp_repo = self._employees()
        emp_rows = emp_repo.rows()
        if not emp_rows:
            return {}
        source = self._discover_calendar_schedule_source(emp_repo)
        if source is None:
            return {}
        emp_cal_row_key, sched_table, cal_col, wd_col, st_col, en_col, cal_cols = source

        wanted = set(employee_ids)
        emp_cal_id: dict[UUID, str] = {}
        for row in emp_rows:
            uid = row.get("_uid")
            cid = row.get(emp_cal_row_key)
            if uid in wanted and cid is not None:
                emp_cal_id[uid] = str(cid).strip()
        if not emp_cal_id:
            return {}

        day_period_col = next((cal_cols[c] for c in ("day_period", "period", "slot_type", "kind") if c in cal_cols), None)
        date_from_col = next((cal_cols[c] for c in ("date_from", "start_date", "valid_from") if c in cal_cols), None)
        date_to_col = next((cal_cols[c] for c in ("date_to", "end_date", "valid_to") if c in cal_cols), None)
        break_col = next((cal_cols[c] for c in ("break_minutes", "break_mins", "lunch_minutes") if c in cal_cols), None)
        sql = (
            f"SELECT {self._q(cal_col)} AS cid, "
            f"{self._q(wd_col)} AS dow, "
            f"{self._q(st_col)} AS h_from, "
            f"{self._q(en_col)} AS h_to, "
            f"{_or_null(self._q(day_period_col) if day_period_col else None)} AS day_period, "
            f"{_or_null(self._q(date_from_col) if date_from_col else None)} AS date_from, "
            f"{_or_null(self._q(date_to_col) if date_to_col else None)} AS date_to, "
            f"{_or_null(self._q(break_col) if break_col else None)} AS break_minutes "
            f"FROM {self._qt(sched_table)} LIMIT {MAX_ROWS}"
        )
        cal_rows = run(self._c, sql)
        if not cal_rows:
            return {}

        # Prefer non-temporary default calendar rows when present.
        has_unbounded = any(r.get("date_from") is None and r.get("date_to") is None for r in cal_rows)
        intervals_by_cal_day: dict[tuple[str, int], list[tuple[int, int, int]]] = defaultdict(list)
        for r in cal_rows:
            if has_unbounded and (r.get("date_from") is not None or r.get("date_to") is not None):
                continue
            period = (as_text(r.get("day_period"), 40) or "").lower()
            if period in ("lunch", "break"):
                continue
            cid_raw = r.get("cid")
            dow = _parse_weekday(r.get("dow"))
            start_m = _float_hour_to_minutes(r.get("h_from"))
            end_m = _float_hour_to_minutes(r.get("h_to"))
            if (
                cid_raw is None
                or dow is None
                or not 0 <= dow <= 6
                or start_m is None
                or end_m is None
                or end_m <= start_m
            ):
                continue
            explicit_break = max(0, min(240, as_int(r.get("break_minutes"), 0) or 0))
            intervals_by_cal_day[(str(cid_raw).strip(), dow)].append((start_m, end_m, explicit_break))

        days_by_cal: dict[str, list[ScheduleDay]] = defaultdict(list)
        for (cid_key, dow), raw_intervals in sorted(intervals_by_cal_day.items()):
            merged: list[list[int]] = []
            explicit_break_sum = 0
            for s_m, e_m, brk in sorted(raw_intervals):
                explicit_break_sum += brk
                if merged and s_m <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], e_m)
                else:
                    merged.append([s_m, e_m])
            min_start = merged[0][0]
            max_end = merged[-1][1]
            if max_end <= min_start:
                continue
            work_mins = sum(e_m - s_m for s_m, e_m in merged)
            gap_break_mins = (max_end - min_start) - work_mins
            break_mins = max(0, min(240, gap_break_mins if gap_break_mins > 0 else explicit_break_sum))
            days_by_cal[cid_key].append(
                ScheduleDay(
                    weekday=dow,
                    start_time=time(min_start // 60, min_start % 60),
                    end_time=time(max_end // 60, max_end % 60),
                    break_minutes=break_mins,
                )
            )

        out: dict[UUID, list[ScheduleDay]] = {}
        for uid, cid_key in emp_cal_id.items():
            sched = days_by_cal.get(cid_key)
            if sched:
                out[uid] = list(sched)
        return out

    def _schedule(self, employee_ids: list[UUID]) -> dict[UUID, list[ScheduleDay]]:
        result: dict[UUID, list[ScheduleDay]] = defaultdict(list)
        if self._has("work_schedule"):
            ws = self._tm("work_schedule")
            emp_col, weekday_col = ws.col("employee_id"), ws.col("weekday")
            cal_col = ws.col("calendar_id")
            if emp_col and weekday_col and ws.actual_table and (not cal_col or emp_col.lower() != cal_col.lower()):
                start_col, end_col, break_col = (
                    ws.col("start_time"),
                    ws.col("end_time"),
                    ws.col("break_minutes"),
                )
                sql = (
                    f"SELECT {self._q(emp_col)} AS emp, {self._q(weekday_col)} AS weekday, "
                    f"{_or_null(self._q(start_col) if start_col else None)} AS start_time, "
                    f"{_or_null(self._q(end_col) if end_col else None)} AS end_time, "
                    f"{_or_null(self._q(break_col) if break_col else None)} AS break_minutes "
                    f"FROM {self._qt(ws.actual_table)}"
                )
                wanted = set(employee_ids)
                emp_repo = self._employees()
                for row in run(self._c, sql):
                    uid = emp_repo.resolve_employee_ref(row["emp"], col_name=emp_col, table_name=ws.actual_table)
                    if uid not in wanted:
                        continue
                    day = _parse_weekday(row.get("weekday"))
                    if day is None or not 0 <= day <= 6:
                        continue
                    start = _value_to_time(row.get("start_time")) or time(9, 0)
                    end = _value_to_time(row.get("end_time")) or time(17, 0)
                    if end <= start:
                        continue
                    result[uid].append(
                        ScheduleDay(
                            weekday=day,
                            start_time=start,
                            end_time=end,
                            break_minutes=max(0, min(240, as_int(row.get("break_minutes"), 0) or 0)),
                        )
                    )
                if result:
                    return dict(result)

        cal_result = self._calendar_schedules(employee_ids)
        if cal_result:
            return cal_result

        if not self._assume_schedule:
            return {}
        # Documented assumption for sources without a schedule table: employee-level hours if present,
        # else a standard working week.
        by_uid = {row["_uid"]: row for row in self._employees().rows() if row.get("_uid")}
        num_days = max(1, len(self._weekdays))
        for uid in employee_ids:
            row = by_uid.get(uid, {})
            daily_col = as_float(row.get("daily_hours"))
            weekly_col = as_float(row.get("weekly_hours"))
            if daily_col is not None and daily_col > 0:
                per_day = max(1.0, min(16.0, daily_col))
            elif weekly_col is not None and weekly_col > 0:
                per_day = max(1.0, min(16.0, weekly_col / num_days))
            else:
                per_day = max(1.0, min(16.0, self._daily_hours))
            start_hour = 9
            total_minutes = round(per_day * 60)
            end_minutes = min(23 * 60, start_hour * 60 + total_minutes + 60)
            end_t = time(end_minutes // 60, end_minutes % 60)
            for weekday in self._weekdays:
                result[uid].append(
                    ScheduleDay(
                        weekday=weekday,
                        start_time=time(start_hour, 0),
                        end_time=end_t,
                        break_minutes=60,
                    )
                )
        return dict(result)

    def _attendance(self, employee_ids: list[UUID], since: datetime) -> dict[UUID, list[AttendanceRecord]]:
        result: dict[UUID, list[AttendanceRecord]] = defaultdict(list)
        if not self._has("attendance"):
            return {}
        at = self._tm("attendance")
        emp_col = at.col("employee_id")
        if not emp_col or not at.actual_table:
            return {}
        date_col, cin_col, cout_col = at.col("date"), at.col("check_in"), at.col("check_out")
        date_expr = _or_null(self._q(date_col) if date_col else (self._q(cin_col) if cin_col else None))
        base_sql = (
            f"SELECT {self._q(emp_col)} AS emp, {date_expr} AS work_date, "
            f"{_or_null(self._q(cin_col) if cin_col else None)} AS check_in, "
            f"{_or_null(self._q(cout_col) if cout_col else None)} AS check_out "
            f"FROM {self._qt(at.actual_table)}"
        )
        rows: list[dict[str, Any]]
        filter_col = self._q(date_col) if date_col else (self._q(cin_col) if cin_col else None)
        if filter_col and self._dialect == "postgresql":
            try:
                rows = run(
                    self._c,
                    f"{base_sql} WHERE {filter_col} >= :since LIMIT {MAX_ROWS}",
                    {"since": since.replace(tzinfo=None) if cin_col and not date_col else since.date()},
                )
            except Exception:
                rows = run(self._c, f"{base_sql} LIMIT {MAX_ROWS}")
        else:
            rows = run(self._c, f"{base_sql} LIMIT {MAX_ROWS}")
        wanted = set(employee_ids)
        emp_repo = self._employees()
        for row in rows:
            uid = emp_repo.resolve_employee_ref(row["emp"], col_name=emp_col, table_name=at.actual_table)
            if uid not in wanted:
                continue
            work_date = as_date(row.get("work_date"))
            if work_date is None or work_date < since.date():
                continue
            check_in = as_datetime(row.get("check_in"))
            try:
                result[uid].append(
                    AttendanceRecord(
                        work_date=work_date,
                        check_in=check_in,
                        check_out=as_datetime(row.get("check_out")),
                        status=attendance_status("PRESENT" if check_in is not None else "ABSENT"),
                    )
                )
            except Exception:  # malformed source row (e.g. check-out before check-in)
                logger.debug("Skipping malformed attendance row for employee %s", uid, exc_info=True)
                continue
        return dict(result)

    def _leaves(self, employee_ids: list[UUID], since: datetime) -> dict[UUID, list[LeaveRecord]]:
        result: dict[UUID, list[LeaveRecord]] = defaultdict(list)
        if not self._has("leaves"):
            return {}
        lv = self._tm("leaves")
        emp_col, start_col, end_col = (
            lv.col("employee_id"),
            lv.col("start_date"),
            lv.col("end_date"),
        )
        if not (emp_col and start_col and end_col and lv.actual_table):
            return {}
        status_col, type_col, id_col = lv.col("status"), lv.col("leave_type"), lv.col("id")
        type_expr = _or_null(f"lv.{self._q(type_col)}" if type_col else None)
        extra_join = ""
        lt_lkp = self._resolve_lookup_join(
            lv.actual_table,
            type_col,
            value_col_candidates=_LOOKUP_LABEL_COLS,
            alias="lkp_lt",
            src_alias="lv",
        )
        if lt_lkp is not None:
            extra_join = f" {lt_lkp[0]}"
            type_expr = lt_lkp[1]
        base_sql = (
            f"SELECT lv.{self._q(emp_col)} AS emp, "
            f"{_or_null(f'lv.{self._q(id_col)}' if id_col else None)} AS rid, "
            f"lv.{self._q(start_col)} AS start_date, lv.{self._q(end_col)} AS end_date, "
            f"{_or_null(f'lv.{self._q(status_col)}' if status_col else None)} AS leave_status, "
            f"{type_expr} AS leave_type "
            f"FROM {self._qt(lv.actual_table)} AS lv{extra_join}"
        )
        rows: list[dict[str, Any]]
        if self._dialect == "postgresql":
            try:
                rows = run(
                    self._c,
                    f"{base_sql} WHERE lv.{self._q(end_col)} >= :since LIMIT {MAX_ROWS}",
                    {"since": since.date()},
                )
            except Exception:
                rows = run(self._c, f"{base_sql} LIMIT {MAX_ROWS}")
        else:
            rows = run(self._c, f"{base_sql} LIMIT {MAX_ROWS}")
        wanted = set(employee_ids)
        emp_repo = self._employees()
        for row in rows:
            uid = emp_repo.resolve_employee_ref(row["emp"], col_name=emp_col, table_name=lv.actual_table)
            if uid not in wanted:
                continue
            start = as_datetime(row.get("start_date"))
            end = as_datetime(row.get("end_date")) or start
            if start is None or end is None or end < since:
                continue
            if end.date() == start.date():
                end = end.replace(hour=23, minute=59, second=59)
            status = leave_status(row.get("leave_status"))
            if status not in (LeaveStatus.APPROVED, LeaveStatus.REQUESTED):
                continue
            leave_uid = self._ids.remember("leaves", row.get("rid") or f"{uid}:{start.isoformat()}")
            if leave_uid is None:
                continue
            result[uid].append(
                LeaveRecord(
                    id=leave_uid,
                    leave_type=leave_type(row.get("leave_type")),
                    start_at=start,
                    end_at=end,
                    status=status,
                )
            )
        return dict(result)

    def _logged_hours(self) -> dict[tuple[UUID, UUID], float]:
        totals: dict[tuple[UUID, UUID], float] = defaultdict(float)
        if not self._has("timesheets"):
            return {}
        ts = self._tm("timesheets")
        task_col, emp_col, hours_col = (
            ts.col("task_id"),
            ts.col("employee_id"),
            ts.col("hours"),
        )
        if not (task_col and emp_col and hours_col and ts.actual_table):
            return {}
        sql = (
            f"SELECT {self._q(task_col)} AS task_rid, {self._q(emp_col)} AS emp, "
            f"{self._q(hours_col)} AS hours FROM {self._qt(ts.actual_table)} LIMIT {MAX_ROWS}"
        )
        emp_repo = self._employees()
        for row in run(self._c, sql):
            task_uid = self._ids.remember("tasks", row["task_rid"])
            emp_uid = emp_repo.resolve_employee_ref(row["emp"], col_name=emp_col, table_name=ts.actual_table)
            hours = as_float(row.get("hours"))
            if task_uid and emp_uid and hours:
                totals[(task_uid, emp_uid)] += hours
        return dict(totals)

    def _assignments(self, employee_ids: list[UUID]) -> dict[UUID, list[Assignment]]:
        result: dict[UUID, list[Assignment]] = defaultdict(list)
        wanted = set(employee_ids)
        emp_repo = self._employees()
        if self._has("task_assignments") and self._has("tasks"):
            ta, tasks = self._tm("task_assignments"), self._tm("tasks")
            emp_col, task_fk = ta.col("employee_id"), ta.col("task_id")
            task_pk, title_col = tasks.col("id"), tasks.col("title")
            if emp_col and task_fk and task_pk and title_col and ta.actual_table and tasks.actual_table:
                status_col = ta.col("assignment_status")
                hours_col = ta.col("allocated_hours")
                assigned_col = ta.col("assigned_at")
                ta_rem_col = ta.col("remaining_estimated_hours")
                ta_pstart_col = ta.col("planned_start")
                ta_pend_col = ta.col("planned_end")
                ta_pct_col = ta.col("progress_percent")
                ta_start_col = ta.col("started_at")
                task_code_col = tasks.col("task_code")

                extra_joins: list[str] = []
                t_status_expr = self._expr_or_null("tasks", "status", "t")
                st_lkp = self._resolve_lookup_join(
                    tasks.actual_table,
                    tasks.col("status"),
                    value_col_candidates=_LOOKUP_LABEL_COLS,
                    alias="lkp_st",
                    src_alias="t",
                )
                if st_lkp is not None:
                    extra_joins.append(st_lkp[0])
                    t_status_expr = st_lkp[1]

                t_priority_expr = self._expr_or_null("tasks", "priority", "t")
                pr_lkp = self._resolve_lookup_join(
                    tasks.actual_table,
                    tasks.col("priority"),
                    value_col_candidates=_LOOKUP_LABEL_COLS,
                    alias="lkp_pr",
                    src_alias="t",
                )
                if pr_lkp is not None:
                    extra_joins.append(pr_lkp[0])
                    t_priority_expr = pr_lkp[1]
                extra_join_sql = (" " + " ".join(extra_joins)) if extra_joins else ""

                where_sql = ""
                query_params: dict[str, Any] = {}
                if 0 < len(wanted) <= 200 and emp_repo.is_user_id_column(
                    emp_col, table_name=ta.actual_table
                ):
                    emp_rows_all = emp_repo.rows()
                    raw_user_vals: list[Any] = []
                    seen_u: set[str] = set()
                    for er in emp_rows_all:
                        if er.get("_uid") not in wanted:
                            continue
                        uval = er.get("user_id")
                        if uval is not None:
                            ukey = str(uval).strip()
                            if ukey and ukey not in seen_u:
                                seen_u.add(ukey)
                                raw_user_vals.append(uval)
                    use_int = all(isinstance(v, int) for v in raw_user_vals) if raw_user_vals else True
                    for u_key, e_uid in emp_repo._user_id_map.items():
                        if e_uid in wanted and u_key not in seen_u:
                            seen_u.add(u_key)
                            raw_user_vals.append(
                                int(u_key) if (use_int and u_key.lstrip("-").isdigit()) else u_key
                            )
                    if not raw_user_vals:
                        return {}
                    ph = ", ".join(f":u_{i}" for i in range(len(raw_user_vals)))
                    query_params = {f"u_{i}": _bind(v) for i, v in enumerate(raw_user_vals)}
                    where_sql = (
                        f" WHERE ta.{self._q(task_fk)} IN ("
                        f"SELECT {self._q(task_fk)} FROM {self._qt(ta.actual_table)} "
                        f"WHERE {self._q(emp_col)} IN ({ph}))"
                    )

                sql = (
                    f"SELECT ta.{self._q(emp_col)} AS emp, "
                    f"t.{self._q(task_pk)} AS task_rid, "
                    f"t.{self._q(title_col)} AS task_title, "
                    f"{_or_null(f't.{self._q(task_code_col)}' if task_code_col else None)} AS task_code, "
                    f"{_or_null(f'ta.{self._q(status_col)}' if status_col else None)} AS assignment_status, "
                    f"{_or_null(f'ta.{self._q(hours_col)}' if hours_col else None)} AS allocated_hours, "
                    f"{_or_null(f'ta.{self._q(ta_rem_col)}' if ta_rem_col else None)} AS ta_remaining_hours, "
                    f"{_or_null(f'ta.{self._q(ta_pstart_col)}' if ta_pstart_col else None)} AS ta_planned_start, "
                    f"{_or_null(f'ta.{self._q(ta_pend_col)}' if ta_pend_col else None)} AS ta_planned_end, "
                    f"{_or_null(f'ta.{self._q(ta_pct_col)}' if ta_pct_col else None)} AS ta_progress_percent, "
                    f"{_or_null(f'ta.{self._q(ta_start_col)}' if ta_start_col else None)} AS ta_started_at, "
                    f"{_or_null(f'ta.{self._q(assigned_col)}' if assigned_col else None)} AS assigned_at, "
                    f"{t_status_expr} AS task_status, "
                    f"{t_priority_expr} AS task_priority, "
                    f"{self._expr_or_null('tasks', 'estimated_hours', 't')} AS task_estimated_hours, "
                    f"{self._expr_or_null('tasks', 'remaining_estimated_hours', 't')} AS task_remaining_hours, "
                    f"{self._expr_or_null('tasks', 'planned_start', 't')} AS planned_start, "
                    f"{self._expr_or_null('tasks', 'deadline', 't')} AS deadline, "
                    f"{self._expr_or_null('tasks', 'progress_percent', 't')} AS task_progress_percent, "
                    f"{self._expr_or_null('tasks', 'started_at', 't')} AS task_started_at, "
                    f"{self._expr_or_null('tasks', 'is_blocked', 't')} AS is_blocked, "
                    f"{self._expr_or_null('tasks', 'project_id', 't')} AS project_id "
                    f"FROM {self._qt(ta.actual_table)} AS ta "
                    f"JOIN {self._qt(tasks.actual_table)} AS t "
                    f"ON t.{self._q(task_pk)} = ta.{self._q(task_fk)}{extra_join_sql}"
                    f"{where_sql} ORDER BY t.{self._q(task_pk)} DESC LIMIT {MAX_ROWS}"
                )
                rows = run(self._c, sql, query_params)

                def _resolve_row_status(r: dict[str, Any]) -> tuple[AssignmentStatus, TaskStatus | None]:
                    t_st = task_status(r.get("task_status")) if r.get("task_status") is not None else None
                    if status_col is not None and r.get("assignment_status") is not None:
                        return assignment_status(r.get("assignment_status")), t_st
                    if t_st == TaskStatus.DONE:
                        return AssignmentStatus.COMPLETED, t_st
                    if t_st == TaskStatus.CANCELLED:
                        return AssignmentStatus.CANCELLED, t_st
                    if t_st in (TaskStatus.IN_PROGRESS, TaskStatus.IN_REVIEW):
                        return AssignmentStatus.ACTIVE, t_st
                    return AssignmentStatus.PLANNED, t_st

                counts: dict[UUID, int] = defaultdict(int)
                for row in rows:
                    task_uid = self._ids.remember("tasks", row["task_rid"])
                    a_st, t_st = _resolve_row_status(row)
                    if (
                        task_uid is not None
                        and a_st.consumes_capacity
                        and t_st not in (TaskStatus.DONE, TaskStatus.CANCELLED)
                    ):
                        counts[task_uid] += 1

                is_m2m_without_hours = hours_col is None and ta_rem_col is None
                for row in rows:
                    emp_uid = emp_repo.resolve_employee_ref(
                        row["emp"], col_name=emp_col, table_name=ta.actual_table
                    )
                    if emp_uid not in wanted:
                        continue
                    task_uid = self._ids.remember("tasks", row["task_rid"])
                    if task_uid is None:
                        continue
                    status, t_st = _resolve_row_status(row)
                    if not status.consumes_capacity or t_st in (TaskStatus.DONE, TaskStatus.CANCELLED):
                        continue
                    assignment_uid = self._ids.remember("task_assignments", f"{row['task_rid']}|{row['emp']}")
                    if assignment_uid is None:
                        continue
                    raw_ta_pct = as_int(row.get("ta_progress_percent"))
                    raw_t_pct = as_int(row.get("task_progress_percent"))
                    t_deadline = as_datetime(row.get("deadline"))
                    alloc_h = as_float(row.get("allocated_hours"))
                    ta_rem_h = as_float(row.get("ta_remaining_hours"))
                    t_rem_h = as_float(row.get("task_remaining_hours"))
                    t_est_h = as_float(row.get("task_estimated_hours"))
                    assignee_cnt = max(1, counts.get(task_uid, 1))
                    if is_m2m_without_hours:
                        if ta_rem_h is None and t_rem_h is not None:
                            ta_rem_h = round(max(0.0, t_rem_h) / assignee_cnt, 2)
                        if alloc_h is None and t_est_h is not None:
                            alloc_h = round(max(0.0, t_est_h) / assignee_cnt, 2)
                    result[emp_uid].append(
                        Assignment(
                            id=assignment_uid,
                            task_id=task_uid,
                            task_code=as_text(row.get("task_code"), 80) or str(row["task_rid"]),
                            task_title=as_text(row.get("task_title"), 300) or "Task",
                            project_id=self._ids.remember("projects", row.get("project_id")),
                            assignment_status=status,
                            planned_start=as_datetime(row.get("ta_planned_start"))
                            or as_datetime(row.get("planned_start"))
                            or as_datetime(row.get("assigned_at")),
                            planned_end=as_datetime(row.get("ta_planned_end")) or t_deadline,
                            allocated_hours=max(0.0, alloc_h) if alloc_h is not None else None,
                            remaining_estimated_hours=max(0.0, ta_rem_h) if ta_rem_h is not None else None,
                            task_remaining_estimated_hours=max(0.0, t_rem_h) if t_rem_h is not None else None,
                            active_assignee_count=assignee_cnt,
                            task_status=t_st,
                            task_priority=task_priority(row.get("task_priority")),
                            task_estimated_hours=max(0.0, t_est_h) if t_est_h is not None else None,
                            deadline=t_deadline,
                            progress_percent=max(0, min(100, raw_ta_pct)) if raw_ta_pct is not None else None,
                            task_progress_percent=max(0, min(100, raw_t_pct))
                            if raw_t_pct is not None
                            else None,
                            is_blocked=bool(as_bool(row.get("is_blocked"), default=False)),
                            assigned_at=as_datetime(row.get("assigned_at")),
                            started_at=as_datetime(row.get("ta_started_at"))
                            or as_datetime(row.get("task_started_at")),
                        )
                    )
                if result:
                    return dict(result)

        # Fallback: Jira/Linear/flat task schemas put assignee_id directly on tasks.
        assignee_col = self._col("tasks", "assignee_id")
        tasks_table = self._tm("tasks").actual_table
        if self._has("tasks") and assignee_col and tasks_table:
            task_repo = AdaptiveTaskRepository(
                self._c,
                self._m,
                self._ids,
                dialect=self._dialect,
                company_code=self._company_code,
                employee_repo=emp_repo,
                task_skill_cache=self._task_skill_cache,
            )
            for row in task_repo.rows():
                raw_assignee = row.get("assignee_id")
                if raw_assignee is None:
                    continue
                emp_uid = emp_repo.resolve_employee_ref(
                    raw_assignee, col_name=assignee_col, table_name=tasks_table
                )
                task_uid = row.get("_uid")
                if emp_uid not in wanted or task_uid is None:
                    continue
                t_status = task_status(row.get("status"))
                if t_status in (TaskStatus.DONE, TaskStatus.CANCELLED):
                    continue
                a_status = (
                    AssignmentStatus.ACTIVE
                    if t_status in (TaskStatus.IN_PROGRESS, TaskStatus.IN_REVIEW)
                    else AssignmentStatus.PLANNED
                )
                est_hours = as_float(row.get("estimated_hours"))
                if est_hours is not None:
                    est_hours = max(0.0, est_hours)
                rem_hours = as_float(row.get("remaining_estimated_hours"))
                if rem_hours is not None:
                    rem_hours = max(0.0, rem_hours)
                hours = rem_hours if rem_hours is not None else est_hours
                raw_t_pct = as_int(row.get("progress_percent"))
                t_deadline = as_datetime(row.get("deadline"))
                assignment_uid = self._ids.remember("task_assignments", f"task:{row['rid']}|{raw_assignee}")
                if assignment_uid is None:
                    continue
                result[emp_uid].append(
                    Assignment(
                        id=assignment_uid,
                        task_id=task_uid,
                        task_code=as_text(row.get("task_code"), 80) or str(row["rid"]),
                        task_title=as_text(row.get("title"), 300) or "Task",
                        project_id=self._ids.remember("projects", row.get("project_id")),
                        assignment_status=a_status,
                        planned_start=as_datetime(row.get("planned_start")),
                        planned_end=t_deadline,
                        allocated_hours=est_hours if est_hours is not None else (hours if hours is not None else 8.0),
                        remaining_estimated_hours=rem_hours,
                        task_remaining_estimated_hours=rem_hours,
                        active_assignee_count=1,
                        task_status=t_status,
                        task_priority=task_priority(row.get("priority")),
                        task_estimated_hours=est_hours,
                        deadline=t_deadline,
                        progress_percent=max(0, min(100, raw_t_pct)) if raw_t_pct is not None else None,
                        task_progress_percent=max(0, min(100, raw_t_pct)) if raw_t_pct is not None else None,
                        is_blocked=bool(as_bool(row.get("is_blocked"), default=False)),
                        started_at=as_datetime(row.get("started_at")),
                    )
                )
        return dict(result)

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
        employees = self._employees()
        by_uid = {row["_uid"]: row for row in employees.rows() if row.get("_uid") in set(employee_ids)}
        schedules = self._schedule(employee_ids)
        attendance = self._attendance(employee_ids, attendance_since)
        leaves = self._leaves(employee_ids, attendance_since)
        assignments = self._assignments(employee_ids)
        logged = self._logged_hours()

        has_status_col = self._col("employees", "employment_status") is not None
        out: dict[UUID, EmployeeWorkforceData] = {}
        for eid in employee_ids:
            row = by_uid.get(eid)
            if row is None:
                continue
            employee_assignments = [
                assignment.model_copy(update={"logged_hours": logged.get((assignment.task_id, eid), 0.0)})
                for assignment in assignments.get(eid, ())
            ]
            emp_status = (
                employment_status(
                    row.get("employment_status"),
                    default_if_missing=EmploymentStatus.ACTIVE,
                )
                if has_status_col
                else EmploymentStatus.ACTIVE
            )
            out[eid] = EmployeeWorkforceData(
                employee_id=eid,
                timezone=as_text(row.get("timezone"), 60) or self._tz,
                employment_status=emp_status,
                schedule=tuple(schedules.get(eid, ())),
                attendance=tuple(attendance.get(eid, ())),
                leaves=tuple(leaves.get(eid, ())),
                assignments=tuple(employee_assignments),
            )
        return out

    def get_holidays(self, company_id: UUID, start: date, end: date) -> list[Holiday]:
        tbl: str | None = None
        date_col: str | None = None
        end_col: str | None = None
        name_col: str | None = None
        resource_col: str | None = None

        if self._has("holidays"):
            h = self._tm("holidays")
            tbl = h.actual_table
            date_col = h.col("holiday_date")
            end_col = h.col("end_date")
            name_col = h.col("name")
            resource_col = h.col("resource_id")

        # Fallback for Odoo schemas whose cached schema_mapping.json has holidays=null.
        if tbl is None:
            for cand in self._catalog_tables():
                _, base = split_table_ref(cand)
                if base.lower() == "resource_calendar_leaves":
                    tbl = cand
                    break

        if not tbl:
            return []

        tbl_cols = self._schema_columns_for_tables((tbl,)).get(tbl, {})
        if not date_col:
            date_col = tbl_cols.get("holiday_date") or tbl_cols.get("date_from") or tbl_cols.get("date")
        if not date_col:
            return []
        if not end_col:
            end_col = tbl_cols.get("date_to") or tbl_cols.get("end_date")
        if not name_col:
            name_col = tbl_cols.get("name") or tbl_cols.get("title") or tbl_cols.get("label")
        if not resource_col and "resource_id" in tbl_cols:
            resource_col = tbl_cols["resource_id"]

        where_parts: list[str] = []
        if resource_col:
            # In Odoo resource_calendar_leaves, public holidays have resource_id IS NULL.
            where_parts.append(f"{self._q(resource_col)} IS NULL")

        base_sql = (
            f"SELECT {self._q(date_col)} AS holiday_date, "
            f"{_or_null(self._q(end_col) if end_col else None)} AS end_date, "
            f"{_or_null(self._q(name_col) if name_col else None)} AS holiday_name "
            f"FROM {self._qt(tbl)}"
        )
        pg_where = list(where_parts)
        if self._dialect == "postgresql":
            if end_col:
                pg_where.append(f"{self._q(end_col)} >= :start AND {self._q(date_col)} <= :end_limit")
            else:
                pg_where.append(f"{self._q(date_col)} >= :start AND {self._q(date_col)} <= :end_limit")
            try:
                rows = run(
                    self._c,
                    f"{base_sql} WHERE {' AND '.join(pg_where)} LIMIT {MAX_ROWS}",
                    {"start": start, "end_limit": end + timedelta(days=1)},
                )
            except Exception:
                w_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
                rows = run(self._c, f"{base_sql}{w_sql} LIMIT {MAX_ROWS}")
        else:
            w_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
            rows = run(self._c, f"{base_sql}{w_sql} LIMIT {MAX_ROWS}")

        by_day: dict[date, Holiday] = {}
        for row in rows:
            d_start = as_date(row.get("holiday_date"))
            if d_start is None:
                continue
            d_end = as_date(row.get("end_date")) or d_start
            if d_end < d_start:
                d_end = d_start
            h_name = as_text(row.get("holiday_name"), 200) or "Holiday"
            cur = max(d_start, start)
            limit_day = min(d_end, end, d_start + timedelta(days=31))
            while cur <= limit_day:
                by_day.setdefault(cur, Holiday(holiday_date=cur, name=h_name))
                cur += timedelta(days=1)
        return sorted(by_day.values(), key=lambda x: x.holiday_date)

    def get_attendance_summary_stats(
        self,
        employee_ids: list[UUID],
        *,
        as_of: datetime,
        daily_hours_by_emp: dict[UUID, float] | None = None,
    ) -> dict[str, Any]:
        """Batch-aggregate real attendance days, logged hours (non-double-counted), and leave days.

        Uses the last 30 days when active attendance or work timesheet records exist in that window;
        otherwise falls back to recorded history so historical DB snapshots never display zeros.
        """
        if not employee_ids:
            as_of_iso = as_of.date().isoformat()
            return {
                "days_present": {},
                "hours_worked": {},
                "leave_days": {},
                "attendance_period": "Last 30 days",
                "is_historical": False,
                "as_of_date": as_of_iso,
                "present_today_count": 0,
                "checked_out_today_count": 0,
                "on_leave_today_count": 0,
                "absent_or_unrecorded_today_count": 0,
                "by_employee": {},
            }

        wanted = set(employee_ids)
        emp_repo = self._employees()
        daily_map = daily_hours_by_emp or {}
        recent_since = as_of - timedelta(days=30)
        recent_date = recent_since.date()

        at_has = self._has("attendance") and bool(self._col("attendance", "employee_id"))
        at_tbl = self._tm("attendance").actual_table if at_has else None
        ts_has = (
            self._has("timesheets")
            and bool(self._col("timesheets", "employee_id"))
            and bool(self._col("timesheets", "hours"))
        )
        ts_tbl = self._tm("timesheets").actual_table if ts_has else None
        lv_has = (
            self._has("leaves")
            and bool(self._col("leaves", "employee_id"))
            and bool(self._col("leaves", "start_date"))
            and bool(self._col("leaves", "end_date"))
        )
        lv_tbl = self._tm("leaves").actual_table if lv_has else None

        meta_tables = tuple(t for t in (at_tbl, ts_tbl, lv_tbl) if t)
        meta_cols = self._schema_columns_for_tables(meta_tables) if meta_tables else {}

        at_cols = meta_cols.get(at_tbl or "", {})
        at_emp_col = self._col("attendance", "employee_id") if at_has else None
        at_date_col = self._col("attendance", "date") if at_has else None
        at_cin_col = self._col("attendance", "check_in") if at_has else None
        at_cout_col = self._col("attendance", "check_out") if at_has else None
        at_wh_col = (
            (self._col("attendance", "worked_hours") or at_cols.get("worked_hours"))
            if at_has
            else None
        )

        def _query_attendance(since_d: date | None) -> list[dict[str, Any]]:
            if not (at_has and at_tbl and at_emp_col):
                return []
            date_expr = _or_null(
                self._q(at_date_col) if at_date_col else (self._q(at_cin_col) if at_cin_col else None)
            )
            base_sql = (
                f"SELECT {self._q(at_emp_col)} AS emp, {date_expr} AS work_date, "
                f"{_or_null(self._q(at_cin_col) if at_cin_col else None)} AS check_in, "
                f"{_or_null(self._q(at_cout_col) if at_cout_col else None)} AS check_out, "
                f"{_or_null(self._q(at_wh_col) if at_wh_col else None)} AS worked_hours "
                f"FROM {self._qt(at_tbl)}"
            )
            filter_col = self._q(at_date_col) if at_date_col else (self._q(at_cin_col) if at_cin_col else None)
            if since_d is not None and filter_col and self._dialect == "postgresql":
                raw_rows = run(
                    self._c,
                    f"{base_sql} WHERE {filter_col} >= :since_d LIMIT {MAX_ROWS}",
                    {"since_d": since_d},
                )
            else:
                raw_rows = run(self._c, f"{base_sql} LIMIT {MAX_ROWS}")
            parsed: list[dict[str, Any]] = []
            for r in raw_rows:
                uid = emp_repo.resolve_employee_ref(r.get("emp"), col_name=at_emp_col, table_name=at_tbl)
                if uid not in wanted:
                    continue
                wd = as_date(r.get("work_date")) or as_date(r.get("check_in"))
                if wd is None:
                    continue
                if since_d is not None and wd < since_d:
                    continue
                r["_uid"] = uid
                r["_work_date"] = wd
                parsed.append(r)
            return parsed

        ts_cols = meta_cols.get(ts_tbl or "", {})
        ts_emp_col = self._col("timesheets", "employee_id") if ts_has else None
        ts_hours_col = self._col("timesheets", "hours") if ts_has else None
        ts_date_col = self._col("timesheets", "work_date") if ts_has else None
        ts_excl_clauses: list[str] = []
        if ts_has and ts_tbl:
            leave_ref_targets = {
                t for t in (self._tm("leaves").actual_table, self._tm("holidays").actual_table) if t
            }
            excl_cols: list[str] = []
            seen_excl: set[str] = set()
            for loc, ref_t, _ in self._outgoing_fks(ts_tbl):
                if ref_t in leave_ref_targets and loc.lower() not in seen_excl:
                    seen_excl.add(loc.lower())
                    excl_cols.append(loc)
            for low, actual_lc in ts_cols.items():
                if low not in seen_excl and _TS_LEAVE_LINK_COL_RE.search(low):
                    seen_excl.add(low)
                    excl_cols.append(actual_lc)
            for actual_lc in excl_cols:
                ts_excl_clauses.append(f"{self._q(actual_lc)} IS NULL")

        def _query_timesheets(since_d: date | None) -> list[dict[str, Any]]:
            if not (ts_has and ts_tbl and ts_emp_col and ts_hours_col):
                return []
            where_parts = list(ts_excl_clauses)
            params: dict[str, Any] = {}
            if since_d is not None and ts_date_col and self._dialect == "postgresql":
                where_parts.append(f"{self._q(ts_date_col)} >= :since_d")
                params["since_d"] = since_d
            where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
            sql = (
                f"SELECT {self._q(ts_emp_col)} AS emp, {self._q(ts_hours_col)} AS hrs, "
                f"{_or_null(self._q(ts_date_col) if ts_date_col else None)} AS work_date "
                f"FROM {self._qt(ts_tbl)}{where_sql} LIMIT {MAX_ROWS}"
            )
            parsed: list[dict[str, Any]] = []
            for r in run(self._c, sql, params):
                uid = emp_repo.resolve_employee_ref(r.get("emp"), col_name=ts_emp_col, table_name=ts_tbl)
                if uid not in wanted:
                    continue
                hrs = as_float(r.get("hrs"))
                if hrs is None or hrs <= 0.0:
                    continue
                wd = as_date(r.get("work_date"))
                if since_d is not None and wd is not None and wd < since_d:
                    continue
                r["_uid"] = uid
                r["_hrs"] = hrs
                r["_work_date"] = wd
                parsed.append(r)
            return parsed

        # 1. Try current rolling 30-day window first; fall back to recorded history if empty.
        att_rows = _query_attendance(recent_date)
        ts_rows = _query_timesheets(recent_date)
        is_historical = False
        period_label = "Last 30 days"
        if not att_rows and not ts_rows:
            hist_att = _query_attendance(None)
            hist_ts = _query_timesheets(None)
            if hist_att or hist_ts:
                is_historical = True
                att_rows = hist_att
                ts_rows = hist_ts
                seen_dates = [
                    d
                    for d in (
                        *(r["_work_date"] for r in att_rows),
                        *(r["_work_date"] for r in ts_rows if r.get("_work_date") is not None),
                    )
                    if d is not None
                ]
                if seen_dates:
                    d_min, d_max = min(seen_dates), max(seen_dates)
                    if d_min.strftime("%Y-%m") == d_max.strftime("%Y-%m"):
                        period_label = f"Recorded ({d_min.strftime('%Y-%m')})"
                    else:
                        period_label = f"Recorded ({d_min.strftime('%Y-%m')} to {d_max.strftime('%Y-%m')})"
                else:
                    period_label = "All recorded"

        # 2. Aggregate attendance distinct days and session-capped worked hours.
        att_dates: dict[UUID, set[date]] = defaultdict(set)
        att_day_hours: dict[UUID, dict[date, float]] = defaultdict(lambda: defaultdict(float))
        has_hour_signal_cols = bool(at_wh_col or at_cout_col)
        for r in att_rows:
            uid = r["_uid"]
            wd = r["_work_date"]
            att_dates[uid].add(wd)
            daily_h = daily_map.get(uid, self._daily_hours)
            max_day_h = max(12.0, daily_h * 1.5)
            session_h = as_float(r.get("worked_hours"))
            if session_h is None:
                cin = as_datetime(r.get("check_in"))
                cout = as_datetime(r.get("check_out"))
                if cin is not None and cout is not None and cout > cin:
                    session_h = (cout - cin).total_seconds() / 3600.0
            if session_h is not None and session_h > 0.0:
                capped = min(session_h, max_day_h)
                att_day_hours[uid][wd] = min(max_day_h, att_day_hours[uid][wd] + capped)
            elif not has_hour_signal_cols and not ts_rows:
                att_day_hours[uid][wd] = daily_h

        # 3. Aggregate work timesheets by (employee, date) and undated totals.
        ts_day_hours: dict[UUID, dict[date, float]] = defaultdict(lambda: defaultdict(float))
        ts_undated_hours: dict[UUID, float] = defaultdict(float)
        for r in ts_rows:
            uid = r["_uid"]
            hrs = r["_hrs"]
            wd = r.get("_work_date")
            if wd is not None:
                ts_day_hours[uid][wd] += hrs
            else:
                ts_undated_hours[uid] += hrs

        # 4. Fallback to tasks.effective_hours ONLY when no timesheet work rows exist (avoids double-counting).
        task_fallback_hours: dict[UUID, float] = defaultdict(float)
        eff_col = self._col("tasks", "effective_hours") if self._has("tasks") else None
        if not ts_rows and eff_col and self._col("tasks", "id"):
            task_tbl = self._table("tasks")
            task_pk = self._col("tasks", "id") or "id"
            ta_tm = self._tm("task_assignments")
            if self._has("task_assignments") and ta_tm.col("task_id") and ta_tm.col("employee_id") and ta_tm.actual_table:
                ta_task_c = ta_tm.col("task_id") or ""
                ta_emp_c = ta_tm.col("employee_id") or ""
                eff_rows = run(
                    self._c,
                    f"SELECT ta.{self._q(ta_emp_c)} AS emp, t.{self._q(task_pk)} AS trid, "
                    f"t.{self._q(eff_col)} AS eff_h "
                    f"FROM {self._qt(ta_tm.actual_table)} AS ta "
                    f"JOIN {self._qt(task_tbl)} AS t ON t.{self._q(task_pk)} = ta.{self._q(ta_task_c)} "
                    f"WHERE t.{self._q(eff_col)} > 0 LIMIT {MAX_ROWS}",
                )
                task_emps: dict[str, tuple[float, list[UUID]]] = {}
                for er in eff_rows:
                    t_key = str(er.get("trid"))
                    eff_h = as_float(er.get("eff_h"))
                    uid = emp_repo.resolve_employee_ref(er.get("emp"), col_name=ta_emp_c, table_name=ta_tm.actual_table)
                    if eff_h and eff_h > 0.0 and uid is not None:
                        _, emp_list = task_emps.setdefault(t_key, (eff_h, []))
                        if uid not in emp_list:
                            emp_list.append(uid)
                for eff_h, emp_list in task_emps.values():
                    share = eff_h / max(1, len(emp_list))
                    for uid in emp_list:
                        if uid in wanted:
                            task_fallback_hours[uid] += share
            elif self._col("tasks", "assignee_id"):
                assignee_c = self._col("tasks", "assignee_id") or ""
                for er in run(
                    self._c,
                    f"SELECT {self._q(assignee_c)} AS emp, {self._q(eff_col)} AS eff_h "
                    f"FROM {self._qt(task_tbl)} WHERE {self._q(eff_col)} > 0 AND {self._q(assignee_c)} IS NOT NULL "
                    f"LIMIT {MAX_ROWS}",
                ):
                    eff_h = as_float(er.get("eff_h"))
                    uid = emp_repo.resolve_employee_ref(er.get("emp"), col_name=assignee_c, table_name=task_tbl)
                    if eff_h and eff_h > 0.0 and uid in wanted:
                        task_fallback_hours[uid] += eff_h
            if task_fallback_hours and not is_historical and not att_rows:
                is_historical = True
                period_label = "Task logged hours"

        # 5. Combine per-employee days present and non-double-counted hours worked.
        days_present: dict[UUID, int] = {}
        hours_worked: dict[UUID, float] = {}
        for uid in employee_ids:
            days_present[uid] = len(att_dates.get(uid, ()))
            a_days = att_day_hours.get(uid, {})
            t_days = ts_day_hours.get(uid, {})
            all_days = set(a_days) | set(t_days)
            dated_h = sum(max(a_days.get(d, 0.0), t_days.get(d, 0.0)) for d in all_days)
            combined_h = dated_h + ts_undated_hours.get(uid, 0.0)
            if combined_h <= 0.0:
                combined_h = task_fallback_hours.get(uid, 0.0)
            hours_worked[uid] = round(combined_h, 1)

        # 6. Aggregate leave days in the matching window (last 30d or recorded history).
        leave_days_float: dict[UUID, float] = defaultdict(float)
        if lv_has and lv_tbl:
            lv_emp_col = self._col("leaves", "employee_id") or ""
            lv_start_col = self._col("leaves", "start_date") or ""
            lv_end_col = self._col("leaves", "end_date") or ""
            lv_status_col = self._col("leaves", "status")
            lv_hours_col = self._col("leaves", "hours")
            lv_cols = meta_cols.get(lv_tbl, {})
            lv_days_col = self._col("leaves", "days") or next(
                (lv_cols[c] for c in _LEAVE_DAYS_COL_CANDIDATES if c in lv_cols),
                None,
            )
            base_lv_sql = (
                f"SELECT {self._q(lv_emp_col)} AS emp, "
                f"{self._q(lv_start_col)} AS start_date, {self._q(lv_end_col)} AS end_date, "
                f"{_or_null(self._q(lv_status_col) if lv_status_col else None)} AS leave_status, "
                f"{_or_null(self._q(lv_hours_col) if lv_hours_col else None)} AS leave_hours, "
                f"{_or_null(self._q(lv_days_col) if lv_days_col else None)} AS leave_days "
                f"FROM {self._qt(lv_tbl)}"
            )
            if not is_historical and self._dialect == "postgresql":
                lv_rows = run(
                    self._c,
                    f"{base_lv_sql} WHERE {self._q(lv_end_col)} >= :since_d LIMIT {MAX_ROWS}",
                    {"since_d": recent_date},
                )
            else:
                lv_rows = run(self._c, f"{base_lv_sql} LIMIT {MAX_ROWS}")
            for lr in lv_rows:
                uid = emp_repo.resolve_employee_ref(lr.get("emp"), col_name=lv_emp_col, table_name=lv_tbl)
                if uid not in wanted:
                    continue
                st_dt = as_datetime(lr.get("start_date"))
                en_dt = as_datetime(lr.get("end_date")) or st_dt
                if st_dt is None or en_dt is None:
                    continue
                if not is_historical and en_dt.date() < recent_date:
                    continue
                status = leave_status(lr.get("leave_status"))
                if status not in (LeaveStatus.APPROVED, LeaveStatus.REQUESTED):
                    continue
                raw_days = as_float(lr.get("leave_days"))
                raw_hours = as_float(lr.get("leave_hours"))
                daily_h = max(1.0, daily_map.get(uid, self._daily_hours))
                if raw_days is not None:
                    days_val = max(0.0, raw_days)
                elif raw_hours is not None:
                    days_val = max(0.0, raw_hours / daily_h)
                else:
                    days_val = float(max(1, (en_dt.date() - st_dt.date()).days + 1))
                leave_days_float[uid] += days_val

        leave_days = {uid: round(leave_days_float.get(uid, 0.0)) for uid in employee_ids}

        # 7. Enrich per-employee today presence, check-in/check-out, worked hours, and last attendance date.
        as_of_utc = as_of.astimezone(UTC) if as_of.tzinfo is not None else as_of.replace(tzinfo=UTC)
        as_of_date_str = as_of_utc.date().isoformat()

        emp_tz_map: dict[UUID, str] = {}
        for erow in emp_repo.rows():
            euid = erow.get("_uid")
            if euid in wanted:
                emp_tz_map[euid] = as_text(erow.get("timezone"), 60) or self._tz

        schedules_map = self._schedule(employee_ids)
        holiday_dates = {
            h.holiday_date
            for h in self.get_holidays(
                self._company_id(),
                as_of_utc.date() - timedelta(days=1),
                as_of_utc.date() + timedelta(days=1),
            )
        }

        # Approved leaves covering today
        on_leave_today: set[UUID] = set()
        if lv_has and lv_tbl:
            for uid, emp_leaves in self._leaves(employee_ids, as_of_utc - timedelta(days=1)).items():
                if uid not in wanted:
                    continue
                for lv in emp_leaves:
                    if lv.status == LeaveStatus.APPROVED and lv.start_at <= as_of_utc < lv.end_at:
                        on_leave_today.add(uid)
                        break

        # Last attendance date across full history (single lightweight GROUP BY when attendance table exists)
        last_att_by_emp: dict[UUID, date] = {}
        for uid, dates_set in att_dates.items():
            if dates_set:
                last_att_by_emp[uid] = max(dates_set)
        if at_has and at_tbl and at_emp_col:
            date_expr = (
                self._q(at_date_col) if at_date_col else (self._q(at_cin_col) if at_cin_col else None)
            )
            if date_expr:
                try:
                    for mr in run(
                        self._c,
                        f"SELECT {self._q(at_emp_col)} AS emp, MAX({date_expr}) AS max_dt "
                        f"FROM {self._qt(at_tbl)} GROUP BY {self._q(at_emp_col)} LIMIT {MAX_ROWS}",
                    ):
                        uid = emp_repo.resolve_employee_ref(
                            mr.get("emp"), col_name=at_emp_col, table_name=at_tbl
                        )
                        if uid in wanted:
                            md = as_date(mr.get("max_dt"))
                            if md is not None and (uid not in last_att_by_emp or md > last_att_by_emp[uid]):
                                last_att_by_emp[uid] = md
                except Exception:
                    logger.debug("MAX attendance date lookup skipped", exc_info=True)

        # Group today-window attendance rows (also check optional status column on attendance table)
        att_rows_by_emp: dict[UUID, list[dict[str, Any]]] = defaultdict(list)
        for r in att_rows:
            att_rows_by_emp[r["_uid"]].append(r)

        att_status_col = at_cols.get("status") or at_cols.get("attendance_status")
        today_status_by_emp: dict[UUID, AttendanceStatus] = {}
        if at_has and at_tbl and at_emp_col and att_status_col:
            date_expr = _or_null(
                self._q(at_date_col) if at_date_col else (self._q(at_cin_col) if at_cin_col else None)
            )
            try:
                for sr in run(
                    self._c,
                    f"SELECT {self._q(at_emp_col)} AS emp, {date_expr} AS work_date, "
                    f"{self._q(att_status_col)} AS att_status "
                    f"FROM {self._qt(at_tbl)} LIMIT {MAX_ROWS}",
                ):
                    uid = emp_repo.resolve_employee_ref(
                        sr.get("emp"), col_name=at_emp_col, table_name=at_tbl
                    )
                    if uid not in wanted:
                        continue
                    wd = as_date(sr.get("work_date"))
                    if wd is None:
                        continue
                    tz_name = emp_tz_map.get(uid, self._tz)
                    try:
                        local_d = as_of_utc.astimezone(ZoneInfo(tz_name)).date()
                    except ZoneInfoNotFoundError:
                        local_d = as_of_utc.date()
                    if wd == local_d and sr.get("att_status") is not None:
                        today_status_by_emp[uid] = attendance_status(sr.get("att_status"))
            except Exception:
                logger.debug("Attendance status column lookup skipped", exc_info=True)

        epoch = datetime.min.replace(tzinfo=UTC)
        by_employee: dict[UUID, dict[str, Any]] = {}
        present_today_count = 0
        checked_out_today_count = 0
        on_leave_today_count = 0
        absent_or_unrecorded_today_count = 0

        for uid in employee_ids:
            tz_name = emp_tz_map.get(uid, self._tz)
            try:
                emp_tz = ZoneInfo(tz_name)
            except ZoneInfoNotFoundError:
                emp_tz = ZoneInfo("UTC")
            local_today = as_of_utc.astimezone(emp_tz).date()

            today_rows = [r for r in att_rows_by_emp.get(uid, ()) if r.get("_work_date") == local_today]
            today_cin: datetime | None = None
            today_cout: datetime | None = None
            today_worked: float | None = None
            explicit_att_status = today_status_by_emp.get(uid)

            if today_rows:
                parsed_sessions: list[tuple[bool, datetime, datetime, datetime | None, datetime | None, float | None]] = []
                total_wh = 0.0
                has_wh = False
                for tr in today_rows:
                    cin = as_datetime(tr.get("check_in"))
                    cout = as_datetime(tr.get("check_out"))
                    wh = as_float(tr.get("worked_hours"))
                    if wh is None and cin is not None and cout is not None and cout > cin:
                        wh = (cout - cin).total_seconds() / 3600.0
                    if wh is not None and wh >= 0.0:
                        total_wh += wh
                        has_wh = True
                    is_open = cin is not None and cout is None
                    parsed_sessions.append((is_open, cin or epoch, cout or epoch, cin, cout, wh))
                parsed_sessions.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                _, _, _, today_cin, today_cout, _ = parsed_sessions[0]
                if has_wh:
                    today_worked = round(total_wh, 2)
                elif today_cin is not None and today_cout is None and as_of_utc > today_cin:
                    today_worked = round(max(0.0, (as_of_utc - today_cin).total_seconds() / 3600.0), 2)

            if uid in on_leave_today or explicit_att_status == AttendanceStatus.ON_LEAVE:
                presence_val = PresenceStatus.ON_LEAVE.value
            elif explicit_att_status == AttendanceStatus.ABSENT:
                presence_val = PresenceStatus.ABSENT.value
            elif today_rows:
                if today_cin is not None and today_cout is None:
                    presence_val = PresenceStatus.PRESENT.value
                elif today_cout is not None:
                    presence_val = PresenceStatus.CHECKED_OUT.value
                else:
                    presence_val = PresenceStatus.PRESENT.value
            else:
                sched_days = schedules_map.get(uid, ())
                scheduled_today = any(d.weekday == local_today.weekday() for d in sched_days)
                if not scheduled_today or local_today in holiday_dates:
                    presence_val = PresenceStatus.NOT_SCHEDULED.value
                else:
                    presence_val = PresenceStatus.NO_RECORD.value

            is_present_today = presence_val == PresenceStatus.PRESENT.value
            if presence_val == PresenceStatus.PRESENT.value:
                present_today_count += 1
            elif presence_val == PresenceStatus.CHECKED_OUT.value:
                checked_out_today_count += 1
            elif presence_val == PresenceStatus.ON_LEAVE.value:
                on_leave_today_count += 1
            elif presence_val in (PresenceStatus.ABSENT.value, PresenceStatus.NO_RECORD.value):
                absent_or_unrecorded_today_count += 1

            last_dt = last_att_by_emp.get(uid)
            by_employee[uid] = {
                "present_today": is_present_today,
                "presence_status": presence_val,
                "today_date": local_today.isoformat(),
                "today_check_in": today_cin.isoformat() if today_cin is not None else None,
                "today_check_out": today_cout.isoformat() if today_cout is not None else None,
                "today_worked_hours": today_worked,
                "last_attendance_date": last_dt.isoformat() if last_dt is not None else None,
            }

        return {
            "days_present": days_present,
            "hours_worked": hours_worked,
            "leave_days": leave_days,
            "attendance_period": period_label,
            "is_historical": is_historical,
            "as_of_date": as_of_date_str,
            "present_today_count": present_today_count,
            "checked_out_today_count": checked_out_today_count,
            "on_leave_today_count": on_leave_today_count,
            "absent_or_unrecorded_today_count": absent_or_unrecorded_today_count,
            "by_employee": by_employee,
        }

    def list_teams(self, company_id: UUID) -> list[TeamRecord]:
        employees = self._employees().filtered()
        grouped: dict[tuple[UUID, str], tuple[UUID | None, str | None, list[UUID]]] = {}
        for emp in employees:
            t_name = emp.team_name or emp.department_name or "General"
            t_id = emp.team_id or emp.department_id or uuid5(
                NAMESPACE_URL, f"foreign-db/teams/by-name/{t_name.strip().lower()}"
            )
            key = (t_id, t_name)
            if key not in grouped:
                grouped[key] = (emp.department_id, emp.department_name, [])
            grouped[key][2].append(emp.id)
        out = [
            TeamRecord(
                team_id=t_id,
                team_name=t_name,
                department_id=d_id,
                department_name=d_name,
                member_ids=tuple(member_ids),
            )
            for (t_id, t_name), (d_id, d_name, member_ids) in grouped.items()
        ]
        out.sort(key=lambda r: r.team_name.lower())
        return out


# Performance


class AdaptivePerformanceRepository(AdaptiveRepository):
    def _has_usable_outcomes_table(self) -> bool:
        if not (self._has("task_outcomes") and self._has("tasks")):
            return False
        outcomes, tasks = self._tm("task_outcomes"), self._tm("tasks")
        return bool(outcomes.col("employee_id") and outcomes.col("task_id") and tasks.col("id"))

    def _has_any_task_employee_link(self) -> bool:
        if not (self._has("tasks") and self._col("tasks", "id")):
            return False
        if self._col("tasks", "assignee_id"):
            return True
        if self._has("task_assignments"):
            ta = self._tm("task_assignments")
            if ta.col("task_id") and ta.col("employee_id"):
                return True
        if self._has("timesheets"):
            ts = self._tm("timesheets")
            if ts.col("task_id") and ts.col("employee_id"):
                return True
        return False

    def _infer_skills_for_tasks(
        self,
        company_id: UUID,
        task_repo: AdaptiveTaskRepository,
        target_rows: dict[UUID, dict[str, Any]],
    ) -> dict[UUID, tuple[tuple[UUID, ...], tuple[str, ...]]]:
        """Compute required/inferred skills ONLY for the matched subset of outcome tasks."""
        task_ids = list(target_rows)
        if not task_ids:
            return {}

        catalog = task_repo.get_skill_catalog(company_id)
        cat_by_lower = {s.name.lower(): s for s in catalog}
        for s in catalog:
            for alias in s.aliases:
                cat_by_lower.setdefault(alias.lower(), s)

        req_map = task_repo._required_skills(task_ids)
        from app.analyzer import hinted_skill_names, text_mentions

        # Avoid O(N*M) fuzzy SequenceMatcher across huge historical sets; keep exact behavior for normal sets.
        use_fuzzy = len(task_ids) <= 150
        compiled_terms: list[tuple[Any, list[re.Pattern[str]]]] = []
        if not use_fuzzy:
            for s in catalog:
                pats = [
                    re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
                    for term in (s.name, *s.aliases)
                    if term
                ]
                compiled_terms.append((s, pats))

        skills_info: dict[UUID, tuple[tuple[UUID, ...], tuple[str, ...]]] = {}
        for t_uid, row in target_rows.items():
            explicit = req_map.get(t_uid, [])
            if explicit:
                s_ids = tuple(s.skill_id for s in explicit if s.skill_id is not None)
                s_names = tuple(s.skill_name for s in explicit if s.skill_name)
                skills_info[t_uid] = (s_ids, s_names)
                continue

            inferred_ids: list[UUID] = []
            inferred_names: list[str] = []
            seen_names: set[str] = set()

            tasks_st_col = self._m.tasks.col("skills_text")
            tasks_desc_col = self._m.tasks.col("description")
            use_task_st = bool(
                tasks_st_col
                and (not tasks_desc_col or tasks_st_col.casefold() != tasks_desc_col.casefold())
            )
            raw_st = row.get("skills_text") if use_task_st else None
            if raw_st is not None:
                for sname in _split_skill_text(raw_st):
                    matched_s = cat_by_lower.get(sname.lower())
                    canon = matched_s.name if matched_s is not None else sname
                    if canon.lower() not in seen_names:
                        seen_names.add(canon.lower())
                        inferred_names.append(canon)
                        if matched_s is not None:
                            inferred_ids.append(matched_s.id)

            corpus = "\n".join(
                p for p in (as_text(row.get("title"), 300), as_text(row.get("description"), 2000)) if p
            )
            if corpus and not inferred_names:
                if use_fuzzy:
                    for s in catalog:
                        if s.name.lower() not in seen_names and any(
                            text_mentions(term, corpus) for term in (s.name, *s.aliases)
                        ):
                            seen_names.add(s.name.lower())
                            inferred_names.append(s.name)
                            inferred_ids.append(s.id)
                else:
                    for s, pats in compiled_terms:
                        if s.name.lower() not in seen_names and any(p.search(corpus) for p in pats):
                            seen_names.add(s.name.lower())
                            inferred_names.append(s.name)
                            inferred_ids.append(s.id)
                for h_name in sorted(hinted_skill_names(corpus)):
                    matched_s = cat_by_lower.get(h_name.lower())
                    if matched_s is not None:
                        if matched_s.name.lower() not in seen_names:
                            seen_names.add(matched_s.name.lower())
                            inferred_names.append(matched_s.name)
                            inferred_ids.append(matched_s.id)
                    elif h_name.lower() not in seen_names:
                        seen_names.add(h_name.lower())
                        inferred_names.append(h_name)

            skills_info[t_uid] = (tuple(inferred_ids), tuple(inferred_names))
        return skills_info

    def _get_outcomes_with_task_rows(
        self, company_id: UUID, employee_ids: list[UUID]
    ) -> tuple[dict[UUID, list[TaskOutcomeRecord]], dict[UUID, dict[str, Any]]]:
        if not employee_ids:
            return {}, {}
        has_outcomes_table = self._has_usable_outcomes_table()
        has_task_link = self._has_any_task_employee_link()
        if not has_outcomes_table and not has_task_link:
            return {}, {}

        wanted = set(employee_ids)
        emp_repo = self._employees()
        result: dict[UUID, list[TaskOutcomeRecord]] = defaultdict(list)

        if has_outcomes_table:
            task_repo = AdaptiveTaskRepository(
                self._c,
                self._m,
                self._ids,
                dialect=self._dialect,
                company_code=self._company_code,
                default_timezone=self._tz,
                default_working_weekdays=self._weekdays,
                employee_repo=emp_repo,
                task_skill_cache=self._task_skill_cache,
            )
            outcomes, tasks = self._tm("task_outcomes"), self._tm("tasks")
            emp_col, task_fk = outcomes.col("employee_id"), outcomes.col("task_id")
            task_pk = tasks.col("id")
            assert emp_col and task_fk and task_pk
            quality_col = outcomes.col("quality_score")
            accepted_col = outcomes.col("accepted")
            rework_col = outcomes.col("rework_count")
            on_time_col = outcomes.col("on_time")
            reviewed_col = outcomes.col("reviewed_at")
            task_code_col = tasks.col("task_code")
            sql = (
                f"SELECT o.{self._q(emp_col)} AS emp, "
                f"t.{self._q(task_pk)} AS task_rid, "
                f"{_or_null(f't.{self._q(task_code_col)}' if task_code_col else None)} AS task_code, "
                f"{self._expr_or_null('tasks', 'title', 't')} AS title, "
                f"{self._expr_or_null('tasks', 'description', 't')} AS description, "
                f"{self._expr_or_null('tasks', 'skills_text', 't')} AS skills_text, "
                f"{self._expr_or_null('tasks', 'estimated_hours', 't')} AS estimated_hours, "
                f"{self._expr_or_null('tasks', 'completed_at', 't')} AS completed_at, "
                f"{self._expr_or_null('tasks', 'project_id', 't')} AS project_id, "
                f"{self._expr_or_null('tasks', 'task_category', 't')} AS task_category, "
                f"{self._expr_or_null('tasks', 'complexity', 't')} AS complexity, "
                f"{_or_null(f'o.{self._q(quality_col)}' if quality_col else None)} AS quality, "
                f"{_or_null(f'o.{self._q(accepted_col)}' if accepted_col else None)} AS accepted, "
                f"{_or_null(f'o.{self._q(rework_col)}' if rework_col else None)} AS rework, "
                f"{_or_null(f'o.{self._q(on_time_col)}' if on_time_col else None)} AS on_time, "
                f"{_or_null(f'o.{self._q(reviewed_col)}' if reviewed_col else None)} AS reviewed_at "
                f"FROM {self._qt(outcomes.actual_table or '')} AS o "
                f"JOIN {self._qt(tasks.actual_table or '')} AS t "
                f"ON t.{self._q(task_pk)} = o.{self._q(task_fk)} LIMIT {MAX_ROWS}"
            )
            matched_rows: list[tuple[UUID, UUID, dict[str, Any]]] = []
            matched_task_rows: dict[UUID, dict[str, Any]] = {}
            for row in run(self._c, sql):
                emp_uid = emp_repo.resolve_employee_ref(
                    row["emp"], col_name=emp_col, table_name=outcomes.actual_table
                )
                task_uid = self._ids.remember("tasks", row["task_rid"])
                if emp_uid not in wanted or task_uid is None:
                    continue
                matched_rows.append((emp_uid, task_uid, row))
                matched_task_rows[task_uid] = row

            if matched_rows:
                skills_info = self._infer_skills_for_tasks(company_id, task_repo, matched_task_rows)
                for emp_uid, task_uid, row in matched_rows:
                    quality = as_float(row.get("quality"))
                    s_ids, s_names = skills_info.get(task_uid, ((), ()))
                    rev_dt = as_datetime(row.get("reviewed_at"))
                    comp_dt = as_datetime(row.get("completed_at")) or rev_dt
                    result[emp_uid].append(
                        TaskOutcomeRecord(
                            task_id=task_uid,
                            task_code=as_text(row.get("task_code"), 80) or str(row["task_rid"]),
                            title=as_text(row.get("title"), 300) or "",
                            description=as_text(row.get("description"), 20_000),
                            project_id=self._ids.remember("projects", row.get("project_id")),
                            project_name=as_text(row.get("project_name"), 200),
                            task_category=task_category(row.get("task_category")),
                            complexity=task_complexity(row.get("complexity")),
                            required_skill_ids=s_ids,
                            required_skill_names=s_names,
                            quality_score=max(0.0, min(100.0, quality)) if quality is not None else None,
                            accepted=as_bool(row.get("accepted")),
                            rework_count=max(0, as_int(row.get("rework"), 0) or 0),
                            on_time=as_bool(row.get("on_time")),
                            reviewed_at=rev_dt,
                            completed_at=comp_dt,
                        )
                    )
                return dict(result), matched_task_rows

        # Fallback: derive completed task outcomes from watermark-cached employee-task links
        # (task_assignments / project_task_user_rel, tasks.assignee_id, and timesheets).
        if has_task_link:
            snapshot = self._skill_snapshot()
            matched_task_rows = {}
            resolved_skill_cache: dict[str, tuple[UUID, str]] = {}

            def _resolve_s(name: str) -> tuple[UUID, str]:
                cached = resolved_skill_cache.get(name)
                if cached is None:
                    cached = emp_repo.resolve_canonical_skill(name)
                    resolved_skill_cache[name] = cached
                return cached

            for emp_uid in employee_ids:
                done_items = snapshot.employee_done_tasks.get(emp_uid)
                if not done_items:
                    continue
                for dt in done_items:
                    s_pairs = [_resolve_s(n) for n in dt.skill_names]
                    s_ids = tuple(p[0] for p in s_pairs)
                    s_names = tuple(p[1] for p in s_pairs)
                    matched_task_rows.setdefault(dt.task_id, {"estimated_hours": dt.estimated_hours})
                    result[emp_uid].append(
                        TaskOutcomeRecord(
                            task_id=dt.task_id,
                            task_code=dt.task_code,
                            title=dt.title,
                            description=dt.description,
                            project_id=dt.project_id,
                            project_name=dt.project_name,
                            task_category=dt.task_category,
                            complexity=dt.complexity,
                            required_skill_ids=s_ids,
                            required_skill_names=s_names,
                            quality_score=dt.quality_score,
                            accepted=True,
                            rework_count=0,
                            on_time=dt.on_time,
                            reviewed_at=dt.completed_at,
                            completed_at=dt.completed_at,
                        )
                    )
            return dict(result), matched_task_rows
        return {}, {}

    def get_outcomes(self, company_id: UUID, employee_ids: list[UUID]) -> dict[UUID, list[TaskOutcomeRecord]]:
        outcomes_map, _ = self._get_outcomes_with_task_rows(company_id, employee_ids)
        return outcomes_map

    def completed_tasks_by_employee(
        self, company_id: UUID, employee_ids: list[UUID]
    ) -> dict[UUID, list[CompletedTaskRecord]]:
        outcomes_map, task_by_uid = self._get_outcomes_with_task_rows(company_id, employee_ids)
        if not outcomes_map:
            return {}
        out: dict[UUID, list[CompletedTaskRecord]] = defaultdict(list)
        epoch = datetime.min.replace(tzinfo=UTC)
        for emp_uid, outcomes in outcomes_map.items():
            items: list[CompletedTaskRecord] = []
            for o in outcomes:
                t_row = task_by_uid.get(o.task_id, {})
                est = as_float(t_row.get("estimated_hours"))
                items.append(
                    CompletedTaskRecord(
                        task_id=o.task_id,
                        task_code=o.task_code,
                        title=o.title or o.task_code,
                        description=o.description,
                        project_id=o.project_id,
                        project_name=o.project_name,
                        task_category=o.task_category,
                        complexity=o.complexity,
                        estimated_hours=max(0.0, est) if est is not None else None,
                        required_skill_ids=o.required_skill_ids,
                        required_skills=o.required_skill_names,
                        completed_at=o.completed_at or o.reviewed_at,
                        quality_score=o.quality_score,
                        accepted=o.accepted if o.accepted is not None else True,
                        rework_count=o.rework_count,
                        on_time=o.on_time,
                    )
                )
            items.sort(
                key=lambda item: (
                    (item.completed_at.astimezone(UTC) if item.completed_at is not None else epoch),
                    item.task_code,
                ),
                reverse=True,
            )
            out[emp_uid] = items
        return dict(out)

    def get_project_history(self, company_id: UUID, employee_ids: list[UUID]) -> dict[UUID, dict[UUID, int]]:
        if not (employee_ids and self._has("tasks")):
            return {}
        snapshot = self._skill_snapshot()
        return {
            eid: dict(proj_counts)
            for eid in employee_ids
            if (proj_counts := snapshot.project_history.get(eid))
        }

    def record_outcome(self, company_id: UUID, outcome: NewTaskOutcome) -> UUID:
        raise ReadOnlySourceError("The connected database is read-only: outcomes cannot be recorded here")

    def evaluation_summary(self, company_id: UUID) -> EvaluationSummary:
        # Computed from the application's own stored runs; a foreign source has nothing to summarize.
        return EvaluationSummary(
            recommendations_by_status={},
            average_primary_coverage=None,
            outcomes_recorded=0,
            outcomes_for_recommended_primary=0,
            average_quality_recommended_primary=None,
            average_quality_other_assignees=None,
        )

    def get_evaluations(
        self, company_id: UUID, employee_id: UUID, *, limit: int = 12
    ) -> list[PerformanceEvaluation]:
        return []

    def get_metric_snapshots(
        self, company_id: UUID, employee_id: UUID, *, limit: int = 60
    ) -> list[PerformanceMetricSnapshot]:
        return []


# Recommendations and audit: the application's own output, never written to a foreign source


class InMemoryRecommendationRepository:
    """Fallback store when no internal database is configured (process lifetime only)."""

    def __init__(self) -> None:
        self._runs: dict[UUID, StoredRecommendation] = {}
        self._traces: dict[UUID, list[ExecutionTraceEntry]] = {}
        self._tools: dict[UUID, list[ToolExecutionRecord]] = {}
        self._errors: dict[UUID, list[RunErrorRecord]] = {}
        self._lock = threading.RLock()

    def save_run(self, run: RecommendationRunRecord, request_payload: dict[str, Any]) -> None:
        with self._lock:
            self._runs[run.id] = StoredRecommendation(
                id=run.id,
                company_id=run.company_id,
                status=run.status,
                task_id=run.task_id,
                generated_at=run.as_of,
                result_snapshot=run.result_snapshot,
                request_payload=request_payload,
                request_id=run.request_id,
                requested_by=run.requested_by,
                thread_id=run.thread_id,
                idempotency_key=run.idempotency_key,
                agent_mode=run.agent_mode,
                llm_provider=run.llm_provider,
                llm_model=run.llm_model,
                llm_calls=run.llm_calls,
                llm_prompt_tokens=run.llm_prompt_tokens,
                llm_completion_tokens=run.llm_completion_tokens,
                tool_calls_count=run.tool_calls_count,
                error_category=run.error_category,
                resumable=run.resumable,
                retry_of_id=run.retry_of_id,
            )
            self._traces[run.id] = list(run.trace)
            self._tools[run.id] = list(run.tool_executions)
            self._errors[run.id] = list(run.errors)

    def get_run(self, company_id: UUID, recommendation_id: UUID) -> StoredRecommendation | None:
        with self._lock:
            run = self._runs.get(recommendation_id)
            return run if run and run.company_id == company_id else None

    def find_by_idempotency_key(self, company_id: UUID, key: str) -> StoredRecommendation | None:
        with self._lock:
            return next(
                (r for r in self._runs.values() if r.company_id == company_id and r.idempotency_key == key),
                None,
            )

    def list_node_logs(self, company_id: UUID, recommendation_id: UUID) -> list[ExecutionTraceEntry]:
        with self._lock:
            if self.get_run(company_id, recommendation_id) is None:
                return []
            return list(self._traces.get(recommendation_id, []))

    def list_tool_executions(self, company_id: UUID, recommendation_id: UUID) -> list[ToolExecutionRecord]:
        with self._lock:
            if self.get_run(company_id, recommendation_id) is None:
                return []
            return list(self._tools.get(recommendation_id, []))

    def list_run_errors(self, company_id: UUID, recommendation_id: UUID) -> list[RunErrorRecord]:
        with self._lock:
            if self.get_run(company_id, recommendation_id) is None:
                return []
            return list(self._errors.get(recommendation_id, []))

    def list_run_ids_before(self, cutoff: datetime) -> list[UUID]:
        return []

    def save_task_analysis(
        self, company_id: UUID, task_id: UUID | None, analysis: dict[str, Any], analyzer_version: str
    ) -> UUID:
        return uuid5(NAMESPACE_URL, f"analysis/{company_id}/{task_id}/{analyzer_version}")


class InMemoryAuditRepository:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    def record(
        self,
        company_id: UUID | None,
        actor: str,
        action: str,
        entity_type: str,
        entity_id: str | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self.records.append(
                {
                    "company_id": company_id,
                    "actor": actor,
                    "action": action,
                    "entity_type": entity_type,
                    "entity_id": entity_id,
                    "metadata": metadata or {},
                }
            )

# ===========================================================================
# Adaptive Unit of Work
# ===========================================================================

class AdaptiveUnitOfWork:
    def __init__(
        self,
        engine: Engine,
        mapping: SchemaMapping,
        registry: IdRegistry,
        *,
        read_only: bool = True,
        statement_timeout_ms: int | None = None,
        default_timezone: str = "UTC",
        assume_default_schedule: bool = True,
        default_daily_hours: float = 8.0,
        internal_factory: UnitOfWorkFactory | None = None,
        company_code: str = "default",
        fallback_recommendations: InMemoryRecommendationRepository | None = None,
        fallback_audit: InMemoryAuditRepository | None = None,
        task_skill_cache: AdaptiveTaskSkillCache | None = None,
        schema_meta_cache: AdaptiveSchemaMetadataCache | None = None,
    ) -> None:
        self._engine = engine
        self._mapping = mapping
        self._registry = registry
        self._read_only = read_only
        self._timeout_ms = statement_timeout_ms
        self._tz = default_timezone
        self._assume_schedule = assume_default_schedule
        self._daily_hours = default_daily_hours
        self._internal_factory = internal_factory
        self._company_code = company_code
        self._fallback_recommendations = fallback_recommendations
        self._fallback_audit = fallback_audit
        self._task_skill_cache = task_skill_cache or AdaptiveTaskSkillCache()
        self._schema_meta_cache = schema_meta_cache or AdaptiveSchemaMetadataCache()
        self._conn: Connection | None = None
        self._internal: Any = None

    # Declared for the Protocol; assigned in __enter__.
    companies: CompanyRepository
    employees: EmployeeRepository
    tasks: TaskRepository
    workforce: WorkforceRepository
    performance: PerformanceRepository
    recommendations: RecommendationRepository
    audit: AuditRepository

    @property
    def connection(self) -> Connection | None:
        return self._conn

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def mapping(self) -> SchemaMapping:
        return self._mapping

    @property
    def is_read_only(self) -> bool:
        return True

    def describe_data_source(self) -> dict[str, Any]:
        return _build_adaptive_data_source_summary(
            self._engine,
            self._mapping,
            assume_default_schedule=self._assume_schedule,
            default_daily_hours=self._daily_hours,
            default_timezone=self._tz,
        )

    def __enter__(self) -> Self:
        conn = self._engine.connect()
        self._conn = conn
        try:
            self._apply_guards()
        except Exception:
            conn.close()
            self._conn = None
            raise
        kwargs: dict[str, Any] = {
            "dialect": dialect_of(self._engine),
            "company_code": self._company_code,
            "default_timezone": self._tz,
            "assume_default_schedule": self._assume_schedule,
            "default_daily_hours": self._daily_hours,
            "task_skill_cache": self._task_skill_cache,
            "schema_meta_cache": self._schema_meta_cache,
        }
        emp_repo = AdaptiveEmployeeRepository(conn, self._mapping, self._registry, **kwargs)
        self.companies = AdaptiveCompanyRepository(
            conn, self._mapping, self._registry, employee_repo=emp_repo, **kwargs
        )
        self.employees = emp_repo
        self.tasks = AdaptiveTaskRepository(
            conn, self._mapping, self._registry, employee_repo=emp_repo, **kwargs
        )
        self.workforce = AdaptiveWorkforceRepository(
            conn, self._mapping, self._registry, employee_repo=emp_repo, **kwargs
        )
        self.performance = AdaptivePerformanceRepository(
            conn, self._mapping, self._registry, employee_repo=emp_repo, **kwargs
        )

        # Always use in-memory recommendations and audit stores in adaptive mode:
        # synthetic UUIDv5 company/employee/task IDs do not exist in native FK-constrained
        # recommendation_runs / recommendation_candidates / audit_events tables.
        self.recommendations = self._fallback_recommendations or InMemoryRecommendationRepository()
        self.audit = self._fallback_audit or InMemoryAuditRepository()
        return self

    def _apply_guards(self) -> None:
        assert self._conn is not None
        dialect = dialect_of(self._engine)
        if self._read_only and dialect == "postgresql":
            # Enforced by the server: any write in this transaction fails.
            self._conn.execute(text("SET TRANSACTION READ ONLY"))
        if self._timeout_ms:
            ms = int(self._timeout_ms)
            if dialect == "postgresql":
                self._conn.execute(text(f"SET LOCAL statement_timeout = {ms}"))
            elif dialect == "sqlite":
                self._conn.execute(text(f"PRAGMA busy_timeout = {ms}"))

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._internal is not None:
            try:
                self._internal.__exit__(exc_type, exc, tb)
            except Exception:
                pass
        if self._conn is not None:
            try:
                self._conn.rollback()  # a read-only transaction has nothing to commit
            except Exception:
                pass
            finally:
                self._conn.close()
                self._conn = None

    def commit(self) -> None:
        if self._internal is not None:
            self._internal.commit()

    def rollback(self) -> None:
        if self._internal is not None:
            self._internal.rollback()

    def ping(self) -> None:
        assert self._conn is not None
        self._conn.execute(text("SELECT 1"))


class AdaptiveUnitOfWorkFactory:
    """Callable matching ``app.domain.interfaces.UnitOfWorkFactory``."""

    def __init__(
        self,
        engine: Engine,
        mapping: SchemaMapping,
        *,
        default_timezone: str = "UTC",
        assume_default_schedule: bool = True,
        default_daily_hours: float = 8.0,
        internal_factory: UnitOfWorkFactory | None = None,
        company_code: str = "default",
    ) -> None:
        if not mapping.is_usable():
            from app.discovery import MappingError

            raise MappingError(
                "The discovered schema has no employees table; review schema_mapping.json "
                "or connect a database that stores employees"
            )
        self.engine = engine
        self.mapping = mapping
        self.registry = IdRegistry()
        self._tz = default_timezone
        self._assume_schedule = assume_default_schedule
        self._daily_hours = default_daily_hours
        self._internal_factory = internal_factory
        self._company_code = company_code
        self._fallback_recommendations = InMemoryRecommendationRepository()
        self._fallback_audit = InMemoryAuditRepository()
        self.task_skill_cache = AdaptiveTaskSkillCache()
        self.schema_meta_cache = AdaptiveSchemaMetadataCache()

    def describe_data_source(self) -> dict[str, Any]:
        return _build_adaptive_data_source_summary(
            self.engine,
            self.mapping,
            assume_default_schedule=self._assume_schedule,
            default_daily_hours=self._daily_hours,
            default_timezone=self._tz,
        )

    def __call__(
        self, *, read_only: bool = False, statement_timeout_ms: int | None = None
    ) -> UnitOfWork:
        return AdaptiveUnitOfWork(
            self.engine,
            self.mapping,
            self.registry,
            read_only=read_only or True,  # the foreign source is always opened read-only
            statement_timeout_ms=statement_timeout_ms,
            default_timezone=self._tz,
            assume_default_schedule=self._assume_schedule,
            default_daily_hours=self._daily_hours,
            internal_factory=self._internal_factory,
            company_code=self._company_code,
            fallback_recommendations=self._fallback_recommendations,
            fallback_audit=self._fallback_audit,
            task_skill_cache=self.task_skill_cache,
            schema_meta_cache=self.schema_meta_cache,
        )

# ===========================================================================
# Data Source Resolver
# ===========================================================================

# Columns the application's ORM needs on its core tables. Present together they mean "our schema".
_NATIVE_MARKERS: dict[str, tuple[str, ...]] = {
    "employees": ("employee_code", "company_id", "employment_status"),
    "tasks": ("task_code", "company_id", "title"),
    "companies": ("code", "timezone"),
    "skills": ("name", "category"),
}

# A saved mapping is reused only while the tables it names still exist.
_MAPPING_FRESHNESS_TABLES = 3


def _build_adaptive_data_source_summary(
    engine: Engine,
    mapping: SchemaMapping,
    *,
    assume_default_schedule: bool = True,
    default_daily_hours: float = 8.0,
    default_timezone: str = DEFAULT_TIMEZONE,
) -> dict[str, Any]:
    summary = mapping.coverage_summary()
    dialect = summary.get("dialect") or dialect_of(engine)
    summary["dialect"] = dialect
    notes = list(summary.get("fallback_notes", []))
    if assume_default_schedule and mapping.work_schedule.actual_table is None:
        sched_note = (
            f"Default schedule fallback active ({default_daily_hours:g}h/day, timezone={default_timezone})."
        )
        if sched_note not in notes:
            notes.append(sched_note)
    summary["fallback_notes"] = notes
    return {
        "adapter_kind": "adaptive",
        "dialect": dialect,
        "read_only": True,
        **summary,
    }


@dataclass
class ResolvedDataSource:
    kind: str  # "native" | "adaptive"
    factory: UnitOfWorkFactory
    mapping: SchemaMapping | None = None
    reason: str = ""

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "reason": self.reason}
        if self.mapping is not None:
            concepts = self.mapping.available_concepts()
            out["discovered_concepts"] = concepts
            out["mapping_file"] = str(_mapping_path())
            out["concept_tables"] = {
                concept: {
                    "table": tm.actual_table,
                    "confidence": tm.confidence,
                    "mapped_columns": sum(1 for cm in tm.columns.values() if cm.actual_column is not None),
                }
                for concept in concepts
                if (tm := getattr(self.mapping, concept)) is not None
            }
            if isinstance(self.factory, AdaptiveUnitOfWorkFactory):
                ds = self.factory.describe_data_source()
            else:
                ds = self.mapping.coverage_summary()
            out["dialect"] = ds.get("dialect", "")
            out["schemas_scanned"] = list(ds.get("schemas_scanned", []))
            out["missing_concepts"] = list(ds.get("missing_concepts", []))
            out["unmapped_tables_count"] = len(ds.get("unmapped_tables", []))
            out["fallback_notes"] = list(ds.get("fallback_notes", []))
        return out


def _mapping_path(settings: Settings | None = None) -> Path:
    if settings is not None:
        return Path(settings.schema_mapping_path)
    return Path("schema_mapping.json")


def looks_like_native_schema(engine: Engine) -> bool:
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        for table, required in _NATIVE_MARKERS.items():
            if table not in tables:
                return False
            columns = {c["name"].lower() for c in inspector.get_columns(table)}
            if not set(required) <= columns:
                return False
        return True
    except Exception as exc:
        logger.warning("native-schema probe failed: %s", exc)
        return False


def _live_table_names(engine: Engine, mapped_tables: list[str] | None = None) -> set[str]:
    """Return existing table/view refs matching SchemaDiscovery naming (incl. schema.table)."""
    if dialect_of(engine) == "postgresql":
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"""
                    SELECT
                        CASE WHEN n.nspname = current_schema() THEN c.relname
                             ELSE n.nspname || '.' || c.relname END AS table_name
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname NOT IN ({_EXCLUDED_PG_SCHEMAS_SQL})
                      AND n.nspname NOT LIKE 'pg_temp_%'
                      AND n.nspname NOT LIKE 'pg_toast_temp_%'
                      AND has_schema_privilege(n.oid, 'USAGE')
                      AND c.relkind IN ('r', 'p', 'v', 'm')
                      AND has_table_privilege(c.oid, 'SELECT')
                    """
                )
            ).scalars()
            return {str(r) for r in rows}

    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    try:
        tables |= set(inspector.get_view_names())
    except Exception:
        pass
    if mapped_tables:
        extra_schemas = {sch for t in mapped_tables if (sch := split_table_ref(t)[0]) is not None}
        for sch in extra_schemas:
            try:
                for t in inspector.get_table_names(schema=sch):
                    tables.add(f"{sch}.{t}")
                for v in inspector.get_view_names(schema=sch):
                    tables.add(f"{sch}.{v}")
            except Exception:
                logger.debug("Skipping inaccessible schema %s during mapping check", sch, exc_info=True)
                continue
    return tables


def _saved_mapping_is_usable(
    mapping: SchemaMapping | None, engine: Engine, *, db_url_masked: str = ""
) -> bool:
    if mapping is None or not mapping.is_usable():
        return False
    if not mapping.manually_reviewed and mapping.discovery_version != DISCOVERY_VERSION:
        return False
    if (
        db_url_masked
        and mapping.source_db_url_masked
        and mapping.source_db_url_masked != db_url_masked
    ):
        return False
    present = [
        t
        for concept in mapping.available_concepts()
        if (t := getattr(mapping, concept).actual_table) is not None
    ]
    try:
        tables = _live_table_names(engine, present)
    except Exception:
        return False
    if mapping.employees.actual_table not in tables:
        return False
    required_count = min(len(present), _MAPPING_FRESHNESS_TABLES)
    return sum(1 for t in present if t in tables) >= max(1, required_count)


def resolve(
    engine: Engine,
    settings: Settings,
    *,
    db_url_masked: str = "",
    internal_factory: UnitOfWorkFactory | None = None,
    force: str | None = None,
    llm: LLMProvider | None = None,
) -> ResolvedDataSource:
    """Build the factory for ``engine`` according to ``settings.database_adapter``."""
    adapter = force or settings.database_adapter

    if adapter in ("native", "auto") and looks_like_native_schema(engine):
        logger.info("data source resolved as native (application schema)")
        return ResolvedDataSource(
            kind="native",
            factory=SqlAlchemyUnitOfWorkFactory(create_session_factory(engine)),
            reason="the database has the application's own schema",
        )
    if adapter == "native":
        logger.warning("database_adapter=native but the schema does not match; falling back to adaptive")

    loaded = load_mapping(_mapping_path(settings))
    if _saved_mapping_is_usable(loaded, engine, db_url_masked=db_url_masked) and loaded is not None:
        mapping = loaded
    else:
        try:
            mapping = SchemaDiscovery(engine, llm=llm).discover(db_url_masked=db_url_masked)
        except Exception as exc:
            raise MappingError(
                "Schema discovery failed for the connected database",
                details={"error": type(exc).__name__},
            ) from exc
        if mapping.is_usable():
            try:
                save_mapping(mapping, _mapping_path(settings))
            except OSError as exc:  # read-only filesystem: keep the in-memory mapping
                logger.warning("could not save schema mapping: %s", exc)
    if not mapping.is_usable():
        raise MappingError(
            "No employees table could be identified in the connected database. "
            f"Edit {_mapping_path(settings)} to map the right tables and retry."
        )

    factory = AdaptiveUnitOfWorkFactory(
        engine,
        mapping,
        default_timezone=settings.adaptive_default_timezone,
        assume_default_schedule=settings.adaptive_assume_default_schedule,
        default_daily_hours=settings.adaptive_default_daily_hours,
        internal_factory=internal_factory,
    )
    logger.info(
        "data source resolved as adaptive: %s",
        ", ".join(mapping.available_concepts()),
    )
    return ResolvedDataSource(
        kind="adaptive",
        factory=factory,
        mapping=mapping,
        reason="schema discovered from the connected database",
    )
