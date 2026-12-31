"""Safe SQL helpers and dynamic database schema discovery & mapping."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, Engine

from app.core import SprintMatchError
from app.llm import ChatMessage, LLMError, LLMProvider

logger = logging.getLogger(__name__)


# ===========================================================================
# Safe SQL Identifier & Dialect Helpers
# ===========================================================================

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]{0,127}$")


class MappingError(SprintMatchError):
    """The schema mapping cannot address the requested data (missing table, unusable column)."""

    code = "SCHEMA_MAPPING_ERROR"
    http_status = 422


class ReadOnlySourceError(SprintMatchError):
    """A write was attempted against the connected external database, which is read-only."""

    code = "READ_ONLY_SOURCE"
    http_status = 403


def quote(identifier: str, dialect: str | None = None) -> str:
    if not _IDENTIFIER.match(identifier):
        raise MappingError(f"Unsafe SQL identifier: {identifier[:60]!r}")
    if (dialect or "").lower().startswith(("mysql", "mariadb")):
        return f"`{identifier}`"
    return f'"{identifier}"'


def split_table_ref(table_ref: str) -> tuple[str | None, str]:
    """Split an optional 'schema.table' reference into (schema, table)."""
    if "." in table_ref:
        schema, table = table_ref.split(".", 1)
        return schema, table
    return None, table_ref


def quote_table(table_ref: str, dialect: str | None = None) -> str:
    """Validate and dialect-quote a 1-segment ('table') or 2-segment ('schema.table') reference."""
    if not isinstance(table_ref, str) or not table_ref:
        raise MappingError(f"Unsafe SQL table reference: {str(table_ref)[:60]!r}")
    parts = table_ref.split(".")
    if len(parts) not in (1, 2):
        raise MappingError(f"Unsafe SQL table reference: {table_ref[:60]!r}")
    return ".".join(quote(part, dialect=dialect) for part in parts)


def run(conn: Connection, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return [dict(r._mapping) for r in conn.execute(text(sql), params or {})]


def run_one(conn: Connection, sql: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    rows = run(conn, sql, params)
    return rows[0] if rows else None


def dialect_of(engine: Engine) -> str:
    return engine.dialect.name


_EXCLUDED_PG_SCHEMAS: frozenset[str] = frozenset(
    {
        "pg_catalog",
        "information_schema",
        "pg_toast",
        "agent_checkpoints",
        "auth",
        "storage",
        "realtime",
        "vault",
        "extensions",
        "graphql",
        "graphql_public",
        "pgbouncer",
        "supabase_migrations",
        "supabase_functions",
        "pgsodium",
        "pgsodium_masks",
        "net",
        "cron",
        "tiger",
        "tiger_data",
        "topology",
        "neon_auth",
    }
)
_PG_EXCLUDED_SCHEMAS: tuple[str, ...] = tuple(sorted(_EXCLUDED_PG_SCHEMAS))
_EXCLUDED_PG_SCHEMAS_SQL: str = ", ".join(f"'{s}'" for s in _PG_EXCLUDED_SCHEMAS)


def is_excluded_pg_schema(table_or_schema: str | None) -> bool:
    """Return True when a schema name or 'schema.table' ref belongs to an excluded PG internal schema."""
    if not table_or_schema:
        return False
    schema = table_or_schema.split(".", 1)[0] if "." in table_or_schema else table_or_schema
    low = schema.lower()
    return (
        low in _EXCLUDED_PG_SCHEMAS
        or low.startswith("pg_temp_")
        or low.startswith("pg_toast_temp_")
    )


def bulk_pg_metadata(
    conn: Connection,
    tables: set[str] | None = None,
    *,
    include_all_schemas: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, list[str]]]:
    """Fetch columns, foreign keys, and primary keys for PostgreSQL tables in 3 bulk queries.

    By default (``include_all_schemas=False``), scans base/partitioned tables in ``current_schema()``
    with unqualified table names. When ``include_all_schemas=True``, scans all accessible non-system
    user schemas and views/materialized views, keeping ``current_schema()`` names unqualified and
    qualifying other schemas as ``schema.table``.
    """
    if include_all_schemas:
        schema_filter = (
            f"n.nspname NOT IN ({_EXCLUDED_PG_SCHEMAS_SQL}) "
            "AND n.nspname NOT LIKE 'pg_temp_%' "
            "AND n.nspname NOT LIKE 'pg_toast_temp_%' "
            "AND has_schema_privilege(n.oid, 'USAGE')"
        )
        ref_schema_filter = (
            f"n_ref.nspname NOT IN ({_EXCLUDED_PG_SCHEMAS_SQL}) "
            "AND n_ref.nspname NOT LIKE 'pg_temp_%' "
            "AND n_ref.nspname NOT LIKE 'pg_toast_temp_%' "
            "AND has_schema_privilege(n_ref.oid, 'USAGE')"
        )
        relkind_filter = "c.relkind IN ('r', 'p', 'v', 'm')"
        tname_expr = (
            "CASE WHEN n.nspname = current_schema() THEN c.relname "
            "ELSE n.nspname || '.' || c.relname END"
        )
        src_tname_expr = (
            "CASE WHEN n.nspname = current_schema() THEN src.relname "
            "ELSE n.nspname || '.' || src.relname END"
        )
        ref_tname_expr = (
            "CASE WHEN n_ref.nspname = current_schema() THEN ref.relname "
            "ELSE n_ref.nspname || '.' || ref.relname END"
        )
    else:
        schema_filter = "n.nspname = current_schema() AND has_schema_privilege(n.oid, 'USAGE')"
        ref_schema_filter = (
            f"n_ref.nspname NOT IN ({_EXCLUDED_PG_SCHEMAS_SQL}) "
            "AND has_schema_privilege(n_ref.oid, 'USAGE')"
        )
        relkind_filter = "c.relkind IN ('r', 'p')"
        tname_expr = "c.relname"
        src_tname_expr = "src.relname"
        ref_tname_expr = "ref.relname"

    col_info: dict[str, list[dict[str, Any]]] = {}
    col_rows = conn.execute(
        text(
            f"""
            SELECT
                {tname_expr} AS table_name,
                a.attname AS column_name,
                format_type(a.atttypid, a.atttypmod) AS column_type,
                NOT a.attnotnull AS nullable
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE {schema_filter}
              AND {relkind_filter}
              AND has_table_privilege(c.oid, 'SELECT')
              AND a.attnum > 0
              AND NOT a.attisdropped
            ORDER BY n.nspname, c.relname, a.attnum
            """
        )
    ).mappings()
    for row in col_rows:
        t = str(row["table_name"])
        if tables is not None and t not in tables:
            continue
        col_info.setdefault(t, []).append(
            {
                "name": str(row["column_name"]),
                "type": str(row["column_type"]),
                "nullable": bool(row["nullable"]),
            }
        )

    fk_grouped: dict[tuple[str, str, str], tuple[list[str], list[str]]] = {}
    fk_rows = conn.execute(
        text(
            f"""
            SELECT
                {src_tname_expr} AS table_name,
                con.conname AS constraint_name,
                {ref_tname_expr} AS referred_table,
                a_src.attname AS local_col,
                a_ref.attname AS remote_col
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
              AND {schema_filter}
              AND {ref_schema_filter}
              AND has_table_privilege(src.oid, 'SELECT')
              AND has_table_privilege(ref.oid, 'SELECT')
            ORDER BY n.nspname, src.relname, con.conname, k.ord
            """
        )
    ).mappings()
    for row in fk_rows:
        t = str(row["table_name"])
        if tables is not None and t not in tables:
            continue
        key = (t, str(row["constraint_name"]), str(row["referred_table"]))
        local_cols, remote_cols = fk_grouped.setdefault(key, ([], []))
        local_cols.append(str(row["local_col"]))
        remote_cols.append(str(row["remote_col"]))

    fk_info: dict[str, list[dict[str, Any]]] = {}
    for (t, cname, ref_table), (local_cols, remote_cols) in fk_grouped.items():
        fk_info.setdefault(t, []).append(
            {
                "name": cname,
                "constrained_columns": local_cols,
                "referred_table": ref_table,
                "referred_columns": remote_cols,
            }
        )

    pk_info: dict[str, list[str]] = {}
    pk_rows = conn.execute(
        text(
            f"""
            SELECT
                {tname_expr} AS table_name,
                a.attname AS column_name
            FROM pg_constraint con
            JOIN pg_class c ON c.oid = con.conrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            CROSS JOIN LATERAL unnest(con.conkey) WITH ORDINALITY AS k(attnum, ord)
            JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.attnum
            WHERE con.contype = 'p'
              AND {schema_filter}
              AND has_table_privilege(c.oid, 'SELECT')
            ORDER BY n.nspname, c.relname, k.ord
            """
        )
    ).mappings()
    for row in pk_rows:
        t = str(row["table_name"])
        if tables is not None and t not in tables:
            continue
        pk_info.setdefault(t, []).append(str(row["column_name"]))

    return col_info, fk_info, pk_info


def bulk_pg_table_counts(conn: Connection) -> tuple[dict[str, int], dict[str, int]]:
    """Return (estimated_row_counts, exact_column_counts) for all tables in current_schema()."""
    row_counts: dict[str, int] = {}
    for row in conn.execute(
        text(
            """
            SELECT
                c.relname AS table_name,
                GREATEST(
                    COALESCE(s.n_live_tup, 0)::bigint,
                    CASE WHEN c.reltuples >= 0 THEN c.reltuples::bigint ELSE 0 END
                ) AS est_rows
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN pg_stat_user_tables s
                ON s.schemaname = n.nspname AND s.relname = c.relname
            WHERE n.nspname = current_schema()
              AND c.relkind IN ('r', 'p')
            """
        )
    ).mappings():
        row_counts[str(row["table_name"])] = max(0, int(row["est_rows"] or 0))

    col_counts: dict[str, int] = {}
    for row in conn.execute(
        text(
            """
            SELECT
                c.relname AS table_name,
                COUNT(a.attnum)::int AS col_count
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_attribute a ON a.attrelid = c.oid
            WHERE n.nspname = current_schema()
              AND c.relkind IN ('r', 'p')
              AND a.attnum > 0
              AND NOT a.attisdropped
            GROUP BY c.relname
            """
        )
    ).mappings():
        col_counts[str(row["table_name"])] = int(row["col_count"] or 0)

    return row_counts, col_counts


def bulk_pg_foreign_key_graph(conn: Connection, allowed_tables: set[str]) -> dict[str, list[str]]:
    """Return {table: [referred_table, ...]} in a single pg_constraint query."""
    graph: dict[str, list[str]] = {t: [] for t in allowed_tables}
    rows = conn.execute(
        text(
            """
            SELECT DISTINCT
                src.relname AS table_name,
                ref.relname AS referred_table
            FROM pg_constraint con
            JOIN pg_class src ON src.oid = con.conrelid
            JOIN pg_namespace n ON n.oid = src.relnamespace
            JOIN pg_class ref ON ref.oid = con.confrelid
            WHERE con.contype = 'f'
              AND n.nspname = current_schema()
            """
        )
    ).mappings()
    for row in rows:
        src = str(row["table_name"])
        ref = str(row["referred_table"])
        if src in allowed_tables and ref in allowed_tables:
            graph[src].append(ref)
    return graph

# ===========================================================================
# Schema Mapping Models & Persistence
# ===========================================================================

# Every domain concept the discovery may map. Order is the discovery order (parents first).
CONCEPTS: tuple[str, ...] = (
    "companies",
    "employees",
    "skills",
    "departments",
    "teams",
    "projects",
    "tasks",
    "leaves",
    "attendance",
    "employee_skills",
    "task_assignments",
    "task_required_skills",
    "project_members",
    "work_schedule",
    "holidays",
    "sprints",
    "task_outcomes",
    "timesheets",
)

# Data classes


@dataclass
class ColumnMap:
    """Maps one domain field to a real column name (or None if absent in this DB)."""

    domain_field: str
    actual_column: str | None
    confidence: float = 1.0  # 0-1
    notes: str = ""


@dataclass
class TableMapping:
    """Maps one domain concept (e.g. 'employees') to a real table and its columns."""

    domain_concept: str
    actual_table: str | None
    confidence: float = 1.0
    columns: dict[str, ColumnMap] = field(default_factory=dict)
    notes: str = ""

    # Convenience: return the mapped column name or the fallback
    def col(self, domain_field: str, fallback: str | None = None) -> str | None:
        cm = self.columns.get(domain_field)
        return cm.actual_column if cm else fallback


@dataclass
class SchemaMapping:
    """Complete mapping for all domain concepts the agent needs."""

    # Core domain tables
    employees: TableMapping = field(default_factory=lambda: TableMapping("employees", None))
    skills: TableMapping = field(default_factory=lambda: TableMapping("skills", None))
    employee_skills: TableMapping = field(default_factory=lambda: TableMapping("employee_skills", None))
    departments: TableMapping = field(default_factory=lambda: TableMapping("departments", None))
    teams: TableMapping = field(default_factory=lambda: TableMapping("teams", None))
    tasks: TableMapping = field(default_factory=lambda: TableMapping("tasks", None))
    task_assignments: TableMapping = field(default_factory=lambda: TableMapping("task_assignments", None))
    projects: TableMapping = field(default_factory=lambda: TableMapping("projects", None))
    companies: TableMapping = field(default_factory=lambda: TableMapping("companies", None))
    leaves: TableMapping = field(default_factory=lambda: TableMapping("leaves", None))
    attendance: TableMapping = field(default_factory=lambda: TableMapping("attendance", None))

    # Optional concepts: when absent the agent degrades gracefully (documented per repository method).
    work_schedule: TableMapping = field(default_factory=lambda: TableMapping("work_schedule", None))
    holidays: TableMapping = field(default_factory=lambda: TableMapping("holidays", None))
    project_members: TableMapping = field(default_factory=lambda: TableMapping("project_members", None))
    task_required_skills: TableMapping = field(
        default_factory=lambda: TableMapping("task_required_skills", None)
    )
    sprints: TableMapping = field(default_factory=lambda: TableMapping("sprints", None))
    task_outcomes: TableMapping = field(default_factory=lambda: TableMapping("task_outcomes", None))
    timesheets: TableMapping = field(default_factory=lambda: TableMapping("timesheets", None))

    # Discovery metadata
    source_db_url_masked: str = ""
    discovered_at: str = ""
    discovery_version: str = "1.0"
    manually_reviewed: bool = False
    notes: str = ""
    dialect: str = ""
    schemas_scanned: list[str] = field(default_factory=list)
    unmapped_tables: list[str] = field(default_factory=list)
    aux_lookups: dict[str, dict[str, Any]] = field(default_factory=dict)

    def available_concepts(self) -> list[str]:
        """Domain concepts for which a real table was found."""
        return [concept for concept in CONCEPTS if getattr(self, concept).actual_table is not None]

    def is_usable(self) -> bool:
        """Minimum: employees table must exist."""
        return self.employees.actual_table is not None

    def coverage_summary(self) -> dict[str, Any]:
        """Structured schema mapping coverage summary for API/tool/agent inspection."""
        mapped: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        for concept in CONCEPTS:
            tm: TableMapping = getattr(self, concept)
            if tm.actual_table is not None:
                mapped[concept] = {
                    "table": tm.actual_table,
                    "confidence": tm.confidence,
                    "columns": {
                        df: cm.actual_column
                        for df, cm in tm.columns.items()
                        if cm.actual_column is not None
                    },
                    "notes": tm.notes,
                }
            else:
                missing.append(concept)

        fallback_notes: list[str] = []
        if self.skills.actual_table is None and self.employee_skills.actual_table is None:
            if self.employees.col("skills_text") is not None:
                fallback_notes.append("Employee skills sourced from inline skills_text column and task history.")
            else:
                fallback_notes.append(
                    "No explicit skills tables mapped; skills synthesized from job titles and task history."
                )
        if self.task_assignments.actual_table is None:
            if self.tasks.col("assignee_id") is not None:
                fallback_notes.append("Task assignments sourced directly from tasks.assignee_id column.")
            else:
                fallback_notes.append("No task assignment table or tasks.assignee_id column mapped.")
        if self.work_schedule.actual_table is None:
            fallback_notes.append(
                "No direct work_schedule table mapped; calendar lookup or default schedule fallback applies."
            )
        if self.task_outcomes.actual_table is None and self.tasks.actual_table is not None:
            fallback_notes.append("No task_outcomes table mapped; completed task history derived from tasks.")

        return {
            "discovery_version": self.discovery_version,
            "dialect": self.dialect,
            "schemas_scanned": list(self.schemas_scanned),
            "mapped_concepts": mapped,
            "missing_concepts": missing,
            "fallback_notes": fallback_notes,
            "unmapped_tables": list(self.unmapped_tables),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SchemaMapping:
        m = cls()
        for concept in CONCEPTS:
            if concept in data and isinstance(data[concept], dict):
                raw = data[concept]
                cols = {
                    k: ColumnMap(**v) if isinstance(v, dict) else v for k, v in raw.get("columns", {}).items()
                }
                raw_copy = {**raw, "columns": cols}
                setattr(m, concept, TableMapping(**raw_copy))
        for meta_key in (
            "source_db_url_masked",
            "discovered_at",
            "discovery_version",
            "manually_reviewed",
            "notes",
            "dialect",
        ):
            if meta_key in data:
                setattr(m, meta_key, data[meta_key])
        if isinstance(data.get("schemas_scanned"), list):
            m.schemas_scanned = [str(s) for s in data["schemas_scanned"]]
        if isinstance(data.get("unmapped_tables"), list):
            m.unmapped_tables = [str(t) for t in data["unmapped_tables"]]
        if isinstance(data.get("aux_lookups"), dict):
            m.aux_lookups = {
                str(k): dict(v) for k, v in data["aux_lookups"].items() if isinstance(v, dict)
            }
        return m


# Persistence

_DEFAULT_MAPPING_FILE = Path("schema_mapping.json")
_VERCEL_MAPPING_FILE = Path("/tmp/schema_mapping.json")  # noqa: S108


def save_mapping(mapping: SchemaMapping, path: Path | str | None = None) -> Path:
    p = Path(path) if path else _DEFAULT_MAPPING_FILE
    payload = json.dumps(mapping.to_dict(), indent=2, ensure_ascii=False)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(payload, encoding="utf-8")
        logger.info("schema mapping saved to %s", p)
        return p
    except OSError as exc:
        fallback = _VERCEL_MAPPING_FILE
        fallback.parent.mkdir(parents=True, exist_ok=True)
        fallback.write_text(payload, encoding="utf-8")
        logger.warning(
            "schema mapping path %s is not writable (%s); saved to %s",
            p,
            type(exc).__name__,
            fallback,
        )
        return fallback


def load_mapping(path: Path | str | None = None) -> SchemaMapping | None:
    candidates: list[Path] = []
    if os.environ.get("VERCEL"):
        candidates.append(_VERCEL_MAPPING_FILE)
    candidates.append(Path(path) if path else _DEFAULT_MAPPING_FILE)
    for p in candidates:
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            m = SchemaMapping.from_dict(data)
            logger.info("schema mapping loaded from %s", p)
            return m
        except Exception as exc:
            logger.warning("could not load schema mapping from %s: %s", p, exc)
    return None

# ===========================================================================
# Schema Discovery Engine
# ===========================================================================

DISCOVERY_VERSION = "3.1"


def _singularize_token(token: str) -> str:
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 2 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _col_matches_parent_table(col: str, parent_table: str) -> bool:
    col_stem = re.sub(r"_?id$", "", col.lower()).strip("_")
    if not col_stem:
        return False
    _, base = split_table_ref(parent_table)
    base_low = base.lower()
    stripped_low = _strip_prefix(parent_table).lower()
    allowed = {
        base_low,
        _singularize_token(base_low),
        stripped_low,
        _singularize_token(stripped_low),
    }
    last_tok = base_low.rsplit("_", 1)[-1]
    allowed.add(last_tok)
    allowed.add(_singularize_token(last_tok))
    return col_stem in allowed or _singularize_token(col_stem) in allowed

_NOISE_TABLE_RE = re.compile(
    r"(?:_wizard(?:_rel)?$|_summary_|^base_module_|^report_|_transient$|_report$|^gamification_|_merge_|_import$)",
    re.IGNORECASE,
)

_LOCALE_KEY_RE = re.compile(r"^[a-z]{2}(?:_[A-Za-z0-9]{2,4})?$")

_EXACT_CONCEPT_NAME_RE: dict[str, re.Pattern[str]] = {
    "employees": re.compile(
        r"^(?:employee|employees|staff|worker|workers|people|person|personnel|"
        r"associate|associates|contractor|contractors|colleague|colleagues|"
        r"specialist|specialists|profile|profiles|workforce|headcount|crew)$"
    ),
    "skills": re.compile(
        r"^(?:skill|skills|competenc(?:e|y|es|ies)|technolog(?:y|ies)|"
        r"tech_?tags?|specialt(?:y|ies)|expertise)$"
    ),
    "departments": re.compile(
        r"^(?:department|departments|dept|depts|division|divisions|org_?units?|business_?units?|units?)$"
    ),
    "teams": re.compile(r"^(?:team|teams|squad|squads|pod|pods|tribe|tribes|chapter|chapters)$"),
    "projects": re.compile(r"^(?:project|projects)$"),
    "tasks": re.compile(r"^(?:task|tasks|ticket|tickets|issue|issues|work_?item|work_?items|stor(?:y|ies))$"),
    "companies": re.compile(r"^(?:compan(?:y|ies)|organization|organizations|tenant|tenants)$"),
    "leaves": re.compile(
        r"^(?:leave|leaves|absence|absences|time_?off|time_?off_?requests?|"
        r"vacation|vacations|pto|pto_?requests?|out_?of_?office|ooo|paid_?time_?off)$"
    ),
    "attendance": re.compile(r"^(?:attendance|attendances|presence|presences|punch|punches|check_?ins?)$"),
    "sprints": re.compile(r"^(?:sprint|sprints|iteration|iterations)$"),
    "holidays": re.compile(r"^(?:holiday|holidays|public_?holiday|public_?holidays)$"),
    "timesheets": re.compile(
        r"^(?:timesheet|timesheets|worklog|worklogs|work_?logs?|time_?logs?|"
        r"time_?tracking|logged_?time|effort_?logs?|time_?cards?|analytic_?lines?)$"
    ),
    "work_schedule": re.compile(
        r"^(?:work_?schedules?|schedule_?days?|working_?hours?|shifts?|shift_?schedules?|"
        r"working_?days?|work_?calendars?|availability_?rules?)$"
    ),
}

_DATE_FIELDS: frozenset[str] = frozenset(
    {
        "hire_date",
        "start_date",
        "end_date",
        "planned_start",
        "planned_end",
        "deadline",
        "started_at",
        "completed_at",
        "updated_at",
        "assigned_at",
        "reviewed_at",
        "holiday_date",
        "work_date",
        "date",
        "check_in",
        "check_out",
    }
)
_NUMERIC_FIELDS: frozenset[str] = frozenset(
    {
        "hours",
        "days",
        "worked_hours",
        "effective_hours",
        "estimated_hours",
        "remaining_estimated_hours",
        "allocated_hours",
        "experience_years",
        "weekly_hours",
        "daily_hours",
        "rating",
        "quality_score",
        "progress_percent",
        "break_minutes",
        "rework_count",
        "weight",
        "declared_level",
        "effective_level",
        "minimum_level",
    }
)
_TEXT_FIELDS: frozenset[str] = frozenset(
    {"full_name", "first_name", "last_name", "name", "title", "email", "job_title", "description", "bio"}
)


@cache
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_TECH_SAMPLE_RE = re.compile(
    r"\b(?:python|fastapi|django|react|next\.?js|typescript|javascript|flutter|dart|"
    r"postgres(?:ql)?|sql|docker|kubernetes|k8s|aws|terraform|redis|kafka|odoo|java|"
    r"spring|qa|playwright|cypress|linux|langchain|ml|ai)\b",
    re.IGNORECASE,
)

# For each domain concept: table-name patterns (regex) and the columns that indicate it.
_CONCEPT_SIGNATURES: dict[str, dict[str, Any]] = {
    "employees": {
        "name_patterns": [
            r"(^|_)employee(s)?($|_)",
            r"(^|_)staff($|_)",
            r"(^|_)worker(s)?($|_)",
            r"(^|_)hr_?employee(s)?($|_)",
            r"(^|_)hr_?staff($|_)",
            r"(^|_)developer(s)?($|_)",
            r"(^|_)engineer(s)?($|_)",
            r"(^|_)member(s)?($|_)",
            r"(^|_)team_?member(s)?($|_)",
            r"(^|_)people($|_)",
            r"(^|_)person(s|nel)?($|_)",
            r"(^|_)consultant(s)?($|_)",
            r"(^|_)talent(s)?($|_)",
            r"(^|_)resource(s)?($|_)",
            r"(^|_)roster($|_)",
            r"(^|_)associate(s)?($|_)",
            r"(^|_)contractor(s)?($|_)",
            r"(^|_)colleague(s)?($|_)",
            r"(^|_)specialist(s)?($|_)",
            r"(^|_)profile(s)?($|_)",
            r"(^|_)workforce($|_)",
            r"(^|_)headcount($|_)",
            r"(^|_)crew($|_)",
            r"(^|_)user_?account(s)?($|_)",
            r"(^|_)res_users$",
            r"(^|_)user(s)?($|_)",
        ],
        "strong": {
            "employee_code": [
                r"emp(l)?(oyee)?_?code",
                r"emp_?no",
                r"staff_?(code|id|no)",
                r"worker_?code",
                r"^code$",
                r"emp_?id",
                r"matricule",
                r"^badge$",
                r"username",
                r"handle",
                r"^login$",
            ],
            "full_name": [
                r"full_?name",
                r"^name$",
                r"display_?name",
                r"employee_?name",
                r"staff_?name",
                r"member_?name",
                r"dev_?name",
                r"user_?name",
                r"person_?name",
                r"first_?name",
            ],
            "email": [r"email", r"e_?mail", r"mail", r"work_?email"],
        },
        "weak": {
            "first_name": [r"^first_?name$", r"^given_?name$", r"^fname$", r"first_?name"],
            "last_name": [r"^last_?name$", r"^family_?name$", r"^surname$", r"^lname$", r"last_?name"],
            "job_title": [
                r"job_?title",
                r"role_?title",
                r"role_?name",
                r"designation",
                r"headline",
                r"occupation",
                r"position",
                r"title",
                r"role",
                r"function",
                r"specialt(y|ies)",
            ],
            "job_id": [
                r"^job_?id$",
                r"designation_?id",
                r"job_?position_?id",
                r"job_?title_?id",
                r"position_?id",
                r"^title_?id$",
                r"grade_?id",
                r"occupation_?id",
                r"^role_?id$",
            ],
            "hire_date": [r"hire_?date", r"joining_?date", r"start_?date", r"admission", r"joined_?at"],
            "employment_status": [
                r"employment_?status",
                r"active_?flag",
                r"is_?active",
                r"active",
                r"^status$",
                r"state",
            ],
            "department_id": [r"department_?id", r"dept_?id", r"org_?unit_?id", r"unit_?id"],
            "department_name": [
                r"^department$",
                r"dept_?name",
                r"department_?name",
                r"^dept$",
                r"^division$",
                r"org_?unit",
            ],
            "team_id": [r"team_?id", r"squad_?id", r"pod_?id"],
            "team_name": [r"^team$", r"team_?name", r"^squad$", r"group_?name", r"^pod$"],
            "company_id": [r"company_?id", r"tenant_?id", r"org_?id"],
            "experience_years": [r"experience", r"years_?exp", r"yrs_?exp", r"seniority"],
            "timezone": [r"timezone", r"time_?zone", r"tz"],
            "bio": [r"^bio$", r"summary", r"about", r"specialt(y|ies)", r"profile_?text", r"notes"],
            "weekly_hours": [r"weekly_?hours", r"capacity_?hours", r"available_?hours", r"max_?hours", r"hours_?per_?week"],
            "daily_hours": [r"daily_?hours", r"hours_?per_?day"],
            "rating": [r"^rating$", r"performance_?score", r"quality_?score"],
            "user_id": [
                r"^user_?id$",
                r"account_?user_?id",
                r"auth_?user_?id",
                r"login_?user_?id",
                r"^account_?id$",
            ],
        },
        "expected_fks": {"department_id": "departments", "team_id": "teams"},
    },
    "skills": {
        "name_patterns": [
            r"(^|_)skill(s)?($|_)",
            r"(^|_)competenc(?:e|y|es|ies)($|_)",
            r"(^|_)capabilit(y|ies)($|_)",
            r"(^|_)technolog(y|ies)($|_)",
            r"(^|_)tech_?tag(s)?($|_)",
            r"(^|_)specialt(y|ies)($|_)",
            r"(^|_)expertise($|_)",
            r"(^|_)tag(s)?($|_)",
            r"(^|_)label(s)?($|_)",
        ],
        "strong": {
            "name": [r"^name$", r"skill_?name", r"competenc(?:e|y)_?name", r"label", r"title"],
        },
        "weak": {
            "category": [r"categor(y|ies)", r"type", r"domain", r"group"],
            "aliases": [r"alias(es)?", r"synonyms"],
        },
    },
    "employee_skills": {
        "name_patterns": [
            r"(^|_)employee_?skill(s)?($|_)",
            r"(^|_)emp(l)?(oyee)?_?skill(s)?($|_)",
            r"(^|_)dev_?skill(s)?($|_)",
            r"(^|_)staff_?skill(s)?($|_)",
            r"(^|_)member_?skill(s)?($|_)",
            r"(^|_)person_?skill(s)?($|_)",
            r"(^|_)talent_?skill(s)?($|_)",
            r"(^|_)worker_?skill(s)?($|_)",
            r"(^|_)engineer_?skill(s)?($|_)",
            r"(^|_)skill_?link(s)?($|_)",
            r"(^|_)hr_?employee_?skill(s)?($|_)",
            r"(^|_)user_?skill(s)?($|_)",
            r"(^|_)competenc(?:e|y)_?link(s)?($|_)",
            r"(^|_)(?:employee|emp|staff|worker)_?competenc(?:e|y|es|ies)($|_)",
        ],
        "strong": {},
        "weak": {
            "declared_level": [
                r"declared_?level",
                r"skill_?level_?id",
                r"level_?id",
                r"proficiency_?id",
                r"level",
                r"proficiency",
                r"rating",
                r"score",
                r"mastery",
                r"grade",
            ],
            "verification_status": [r"verif(ication|y)?_?status", r"verified", r"status"],
            "effective_level": [r"effective_?level"],
        },
        "expected_fks": {"employee_id": "employees", "skill_id": "skills"},
    },
    "departments": {
        "name_patterns": [
            r"(^|_)department(s)?($|_)",
            r"(^|_)dept(s)?($|_)",
            r"(^|_)hr_?department(s)?($|_)",
            r"(^|_)division(s)?($|_)",
            r"(^|_)org_?unit(s)?($|_)",
            r"(^|_)business_?unit(s)?($|_)",
            r"(^|_)unit(s)?($|_)",
        ],
        "strong": {
            "name": [r"^name$", r"department_?name", r"dept_?name", r"unit_?name", r"label", r"title"],
        },
        "weak": {
            "company_id": [r"company_?id", r"tenant_?id"],
        },
    },
    "teams": {
        "name_patterns": [
            r"(^|_)team(s)?($|_)",
            r"(^|_)squad(s)?($|_)",
            r"(^|_)group(s)?($|_)",
            r"(^|_)pod(s)?($|_)",
            r"(^|_)tribe(s)?($|_)",
            r"(^|_)chapter(s)?($|_)",
        ],
        "strong": {
            "name": [r"^name$", r"team_?name", r"squad_?name", r"group_?name", r"label", r"title"],
        },
        "weak": {
            "department_id": [r"department_?id", r"dept_?id", r"unit_?id"],
            "company_id": [r"company_?id", r"tenant_?id"],
        },
    },
    "tasks": {
        "name_patterns": [
            r"(^|_)task(s)?($|_)",
            r"(^|_)ticket(s)?($|_)",
            r"(^|_)issue(s)?($|_)",
            r"(^|_)project_?task(s)?($|_)",
            r"(^|_)work_?item(s)?($|_)",
            r"(^|_)stor(y|ies)($|_)",
            r"(^|_)bug(s)?($|_)",
            r"(^|_)card(s)?($|_)",
            r"(^|_)deliverable(s)?($|_)",
            r"(^|_)job(s)?($|_)",
            r"(^|_)backlog_?item(s)?($|_)",
            r"(^|_)todo(s)?($|_)",
        ],
        "strong": {
            "title": [r"title", r"subject", r"^name$", r"task_?name", r"summary"],
            "description": [r"description", r"detail(s)?", r"body", r"content"],
        },
        "weak": {
            "task_code": [
                r"task_?code",
                r"issue_?key",
                r"issue_?code",
                r"ticket_?code",
                r"ticket_?no",
                r"story_?key",
                r"^code$",
                r"ticket_?id",
                r"^key$",
                r"reference",
            ],
            "status": [r"^status$", r"^state$", r"workflow_?state", r"status", r"state", r"stage", r"status_?id", r"stage_?id", r"state_?id"],
            "priority": [r"^priority$", r"priority", r"urgency", r"severity", r"^sev$", r"priority_?id"],
            "complexity": [r"complexity", r"difficulty", r"size", r"story_?points", r"tshirt"],
            "estimated_hours": [
                r"estimated_?hours",
                r"allocated_?hours",
                r"est_?hrs?",
                r"estimate",
                r"planned_?hours",
                r"budget_?hours",
                r"eta",
                r"effort",
                r"^hours$",
            ],
            "project_id": [r"project_?id", r"project"],
            "company_id": [r"company_?id", r"tenant_?id"],
            "task_category": [r"categor(y|ies)", r"type", r"task_?type", r"issue_?type"],
        },
        "expected_fks": {"project_id": "projects"},
    },
    "task_assignments": {
        "name_patterns": [
            r"(^|_)assignment(s)?($|_)",
            r"(^|_)task_?assignment(s)?($|_)",
            r"(^|_)task_?employee(s)?(_?rel)?($|_)",
            r"(^|_)task_?user(s)?(_?rel)?($|_)",
            r"(^|_)task_?member(s)?(_?rel)?($|_)",
            r"(^|_)task_?worker(s)?($|_)",
            r"(^|_)task_?dev(eloper)?(s)?($|_)",
            r"(^|_)allocation(s)?($|_)",
            r"(^|_)(?:task|issue|ticket|story|work_?item)_?assignee(s)?(_?rel)?($|_)",
            r"(^|_)assignee(s)?($|_)",
        ],
        "strong": {},
        "weak": {
            "task_id": [
                r"^task_?id$",
                r"ticket_?id",
                r"issue_?id",
                r"work_?item_?id",
                r"story_?id",
                r"card_?id",
                r"^item_?id$",
                r"task_?code",
                r"issue_?key",
                r"ticket_?code",
            ],
            "employee_id": [
                r"^employee_?id$",
                r"emp_?id",
                r"assignee_?id",
                r"staff_?id",
                r"^user_?id$",
                r"worker_?id",
                r"developer_?id",
                r"^dev_?id$",
                r"member_?id",
                r"person_?id",
                r"^account_?id$",
                r"user_?account_?id",
                r"assignee_?email",
                r"employee_?email",
                r"emp_?code",
                r"assignee_?code",
                r"assignee_?name",
                r"assigned_?to",
            ],
            "assignment_status": [r"status", r"state", r"assignment_?status"],
            "allocated_hours": [r"allocated_?hours", r"hours", r"planned_?hours", r"effort"],
            "remaining_estimated_hours": [
                r"remaining_?estimated_?hours",
                r"remaining_?hours",
                r"remaining_?estimate",
                r"time_?remaining",
                r"hours_?left",
            ],
            "planned_start": [r"planned_?start", r"planned_?date_?begin", r"start_?date", r"date_?start", r"scheduled_?start", r"start_?at"],
            "planned_end": [r"planned_?end", r"end_?date", r"due_?date", r"scheduled_?end", r"end_?at"],
            "progress_percent": [
                r"progress_?percent",
                r"percent_?complete",
                r"completion_?pct",
                r"done_?ratio",
                r"^progress$",
                r"pct_?done",
            ],
            "started_at": [r"started_?at", r"actual_?start", r"work_?started"],
            "assigned_at": [r"assigned_?at", r"assigned_?date", r"created_?at", r"date"],
        },
        "expected_fks": {"task_id": "tasks", "employee_id": "employees"},
    },
    "projects": {
        "name_patterns": [r"(^|_)project(s)?($|_)", r"(^|_)epic(s)?($|_)"],
        "strong": {
            "name": [r"^name$", r"project_?name", r"title", r"label"],
        },
        "weak": {
            "code": [r"^code$", r"key", r"project_?code", r"reference"],
            "description": [r"description", r"detail(s)"],
            "company_id": [r"company_?id", r"tenant_?id"],
        },
    },
    "companies": {
        "name_patterns": [
            r"(^|_)compan(y|ies)($|_)",
            r"(^|_)organization(s)?($|_)",
            r"(^|_)org(s)?$",
            r"(^|_)tenant(s)?($|_)",
            r"(^|_)res_?partner(s)?($|_)",
        ],
        "strong": {
            "name": [r"^name$", r"company_?name", r"partner_?name", r"legal_?name"],
        },
        "weak": {
            "code": [r"^code$", r"key", r"reference"],
            "timezone": [r"timezone", r"time_?zone", r"tz"],
        },
    },
    "leaves": {
        "name_patterns": [
            r"(^|_)leave(s)?($|_)",
            r"(^|_)absence(s)?($|_)",
            r"(^|_)time_?off($|_)",
            r"(^|_)time_?off_?request(s)?($|_)",
            r"(^|_)paid_?time_?off($|_)",
            r"(^|_)pto($|_)",
            r"(^|_)pto_?request(s)?($|_)",
            r"(^|_)out_?of_?office($|_)",
            r"(^|_)ooo($|_)",
            r"(^|_)hr_?leave(s)?($|_)",
            r"(^|_)holiday(s)?_?request($|_)",
            r"(^|_)vacation(s)?($|_)",
        ],
        "strong": {},
        "weak": {
            "employee_id": [
                r"employee_?id",
                r"emp_?id",
                r"user_?id",
                r"staff_?id",
                r"worker_?id",
                r"member_?id",
                r"person_?id",
                r"^account_?id$",
                r"user_?account_?id",
                r"dev_?id",
                r"employee_?email",
                r"emp_?code",
            ],
            "start_date": [r"^date_?from$", r"start_?date", r"from_?date", r"date_?from", r"begin", r"start_?at"],
            "end_date": [r"^date_?to$", r"end_?date", r"to_?date", r"date_?to", r"until", r"end_?at"],
            "status": [r"status", r"state", r"approval"],
            "leave_type": [
                r"leave_?type_?id",
                r"leave_?type",
                r"holiday_?status_?id",
                r"pto_?type",
                r"absence_?type",
                r"type",
                r"category",
                r"kind",
            ],
            "hours": [r"number_?of_?hours", r"hours", r"duration_?hours", r"duration"],
            "days": [r"number_?of_?days", r"duration_?days", r"total_?days", r"leave_?days", r"^days$"],
        },
        "expected_fks": {"employee_id": "employees"},
    },
    "attendance": {
        "name_patterns": [
            r"(^|_)attendance(s)?($|_)",
            r"(^|_)check_?in(s)?($|_)",
            r"(^|_)punch(es)?($|_)",
            r"(^|_)clock_?in(s)?($|_)",
            r"(^|_)time_?clock(s)?($|_)",
            r"(^|_)hr_?attendance(s)?($|_)",
            r"(^|_)presenc(e|es)($|_)",
        ],
        "strong": {},
        "weak": {
            "employee_id": [
                r"employee_?id",
                r"emp_?id",
                r"user_?id",
                r"staff_?id",
                r"worker_?id",
                r"member_?id",
                r"person_?id",
                r"^account_?id$",
                r"user_?account_?id",
                r"dev_?id",
                r"employee_?email",
                r"emp_?code",
            ],
            "check_in": [r"check_?in", r"punch_?in", r"clock_?in", r"punched_?in", r"in_?time", r"arrival", r"^start$"],
            "check_out": [r"check_?out", r"punch_?out", r"clock_?out", r"punched_?out", r"out_?time", r"departure", r"^end$"],
            "worked_hours": [r"worked_?hours", r"work_?hours", r"^hours$", r"duration", r"total_?hours"],
            "date": [r"^date$", r"day", r"attendance_?date", r"work_?date", r"punch_?date"],
        },
        "expected_fks": {"employee_id": "employees"},
    },
    "task_required_skills": {
        "name_patterns": [
            r"(^|_)task_?skill(s)?($|_)",
            r"(^|_)task_?requirement(s)?($|_)",
            r"(^|_)task_?required_?skill(s)?($|_)",
            r"(^|_)required_?skill(s)?($|_)",
            r"(^|_)(?:task|issue|ticket|story)_?(?:tag|label)(s)?(_?rel)?($|_)",
            r"(^|_)(?:tag|label)(s)?_?(?:project_)?(?:task|issue|ticket|story)(s)?(_?rel)?($|_)",
        ],
        "strong": {},
        "weak": {
            "minimum_level": [r"minimum_?level", r"min_?level", r"required_?level", r"level"],
            "mandatory": [r"mandatory", r"is_?required", r"required"],
            "weight": [r"weight", r"importance"],
        },
        "expected_fks": {"task_id": "tasks", "skill_id": "skills"},
    },
    "project_members": {
        "name_patterns": [
            r"(^|_)project_?member(s)?($|_)",
            r"(^|_)project_?employee(s)?($|_)",
            r"(^|_)project_?assignment(s)?($|_)",
            r"(^|_)member(s)?_?project($|_)",
        ],
        "strong": {},
        "weak": {
            "role": [r"^role$", r"position", r"function"],
        },
        "expected_fks": {"project_id": "projects", "employee_id": "employees"},
    },
    "work_schedule": {
        "name_patterns": [
            r"(^|_)schedule(s)?_?day(s)?($|_)",
            r"(^|_)work_?schedule(s)?($|_)",
            r"(^|_)working_?hour(s)?($|_)",
            r"(^|_)working_?day(s)?($|_)",
            r"(^|_)shift_?schedule(s)?($|_)",
            r"(^|_)shift(s)?($|_)",
            r"(^|_)work_?calendar(s)?($|_)",
            r"(^|_)calendar_?attendance($|_)",
            r"(^|_)availability_?rule(s)?($|_)",
            r"(^|_)calendar(s)?($|_)",
        ],
        "strong": {},
        "weak": {
            "employee_id": [
                r"employee_?id",
                r"emp_?id",
                r"user_?id",
                r"staff_?id",
                r"worker_?id",
                r"member_?id",
                r"person_?id",
                r"^account_?id$",
                r"user_?account_?id",
                r"dev_?id",
                r"emp_?code",
                r"employee_?email",
            ],
            "calendar_id": [r"calendar_?id", r"schedule_?id", r"shift_?group_?id", r"shift_?plan_?id"],
            "weekday": [r"weekday", r"day_?of_?week", r"dayofweek", r"week_?day", r"^day$"],
            "start_time": [r"start_?time", r"hour_?from", r"shift_?start", r"from_?time", r"^start$"],
            "end_time": [r"end_?time", r"hour_?to", r"shift_?end", r"to_?time", r"^end$"],
            "break_minutes": [r"break", r"lunch", r"pause"],
        },
        "expected_fks": {"employee_id": "employees"},
    },
    "holidays": {
        "name_patterns": [
            r"(^|_)holiday(s)?($|_)",
            r"(^|_)public_?holiday(s)?($|_)",
            r"(^|_)day_?off($|_)",
            r"(^|_)resource_?calendar_?leave(s)?($|_)",
            r"(^|_)calendar_?leave(s)?($|_)",
        ],
        "strong": {},
        "weak": {
            "holiday_date": [r"holiday_?date", r"^date$", r"^date_?from$", r"date_?from", r"start_?date", r"(^|_)day($|_)"],
            "end_date": [r"^date_?to$", r"date_?to", r"end_?date"],
            "name": [r"^name$", r"title", r"label"],
            "company_id": [r"company_?id", r"tenant_?id"],
            "resource_id": [r"^resource_?id$"],
        },
    },
    "sprints": {
        "name_patterns": [r"(^|_)sprint(s)?($|_)", r"(^|_)iteration(s)?($|_)", r"(^|_)cycle(s)?($|_)"],
        "strong": {
            "name": [r"^name$", r"sprint_?name", r"title"],
        },
        "weak": {
            "start_date": [r"start_?date", r"date_?start", r"from_?date"],
            "end_date": [r"end_?date", r"date_?end", r"to_?date"],
            "project_id": [r"project_?id", r"project"],
            "status": [r"status", r"state"],
        },
        "expected_fks": {"project_id": "projects"},
    },
    "task_outcomes": {
        "name_patterns": [
            r"(^|_)task_?outcome(s)?($|_)",
            r"(^|_)outcome(s)?($|_)",
            r"(^|_)review(s)?($|_)",
            r"(^|_)feedback($|_)",
            r"(^|_)task_?review(s)?($|_)",
        ],
        "strong": {},
        "weak": {
            "quality_score": [r"quality", r"score", r"rating"],
            "accepted": [r"accepted", r"approved", r"is_?accepted"],
            "rework_count": [r"rework", r"reopen"],
            "on_time": [r"on_?time", r"delayed", r"late"],
            "reviewed_at": [r"reviewed_?at", r"reviewed_?date", r"^date$", r"created_?at"],
            "employee_id": [r"employee_?id", r"assignee_?id", r"user_?id", r"staff_?id", r"worker_?id", r"dev_?id"],
        },
        "expected_fks": {"task_id": "tasks", "employee_id": "employees"},
    },
    "timesheets": {
        "name_patterns": [
            r"(^|_)timesheet(s)?($|_)",
            r"(^|_)time_?entr(y|ies)($|_)",
            r"(^|_)time_?log(s)?($|_)",
            r"(^|_)time_?tracking($|_)",
            r"(^|_)logged_?time($|_)",
            r"(^|_)work_?log(s)?($|_)",
            r"(^|_)worklog(s)?($|_)",
            r"(^|_)effort_?log(s)?($|_)",
            r"(^|_)time_?card(s)?($|_)",
            r"(^|_)hour_?log(s)?($|_)",
            r"(^|_)account_?analytic_?line(s)?($|_)",
        ],
        "strong": {},
        "weak": {
            "task_id": [r"task_?id", r"issue_?id", r"ticket_?id", r"work_?item_?id", r"story_?id", r"task"],
            "employee_id": [
                r"employee_?id",
                r"user_?id",
                r"author_?id",
                r"emp_?id",
                r"staff_?id",
                r"worker_?id",
                r"member_?id",
                r"person_?id",
                r"^account_?id$",
                r"user_?account_?id",
                r"dev_?id",
                r"employee_?email",
                r"user_?email",
                r"emp_?code",
            ],
            "hours": [
                r"^hours$",
                r"unit_?amount",
                r"hours_?spent",
                r"hours_?logged",
                r"logged_?hours",
                r"spent_?hours",
                r"effort_?hours",
                r"worked_?hours",
                r"time_?spent",
                r"time_?logged",
                r"duration",
            ],
            "work_date": [r"work_?date", r"log_?date", r"entry_?date", r"logged_?at", r"started_?at", r"^date$", r"(^|_)day($|_)"],
        },
        "expected_fks": {"task_id": "tasks", "employee_id": "employees"},
    },
}

_DISCOVERY_ORDER = [
    "employees",
    "companies",
    "skills",
    "departments",
    "teams",
    "projects",
    "tasks",
    "sprints",
    "leaves",
    "attendance",
    "employee_skills",
    "task_assignments",
    "task_required_skills",
    "project_members",
    "work_schedule",
    "holidays",
    "task_outcomes",
    "timesheets",
]

_DOMAIN_FIELDS: dict[str, list[str]] = {
    "employees": [
        "id",
        "employee_code",
        "full_name",
        "first_name",
        "last_name",
        "email",
        "job_title",
        "job_id",
        "hire_date",
        "employment_status",
        "department_id",
        "department_name",
        "team_id",
        "team_name",
        "company_id",
        "experience_years",
        "timezone",
        "skills_text",
        "bio",
        "weekly_hours",
        "daily_hours",
        "rating",
        "user_id",
    ],
    "skills": ["id", "name", "category", "aliases"],
    "employee_skills": [
        "employee_id",
        "skill_id",
        "declared_level",
        "verification_status",
        "effective_level",
    ],
    "departments": ["id", "name", "company_id", "manager_id"],
    "teams": ["id", "name", "department_id", "company_id"],
    "tasks": [
        "id",
        "task_code",
        "title",
        "description",
        "status",
        "priority",
        "complexity",
        "estimated_hours",
        "effective_hours",
        "remaining_estimated_hours",
        "planned_start",
        "deadline",
        "acceptance_criteria",
        "project_id",
        "company_id",
        "task_category",
        "assignee_id",
        "skills_text",
        "progress_percent",
        "started_at",
        "completed_at",
        "updated_at",
        "is_blocked",
        "quality_score",
    ],
    "task_assignments": [
        "task_id",
        "employee_id",
        "assignment_status",
        "allocated_hours",
        "remaining_estimated_hours",
        "planned_start",
        "planned_end",
        "progress_percent",
        "started_at",
        "assigned_at",
    ],
    "task_required_skills": ["task_id", "skill_id", "minimum_level", "mandatory", "weight"],
    "project_members": ["project_id", "employee_id", "role"],
    "projects": ["id", "code", "name", "description", "company_id", "manager_id"],
    "companies": ["id", "code", "name", "timezone"],
    "leaves": ["id", "employee_id", "start_date", "end_date", "status", "leave_type", "hours", "days"],
    "attendance": ["employee_id", "check_in", "check_out", "worked_hours", "date"],
    "work_schedule": ["employee_id", "calendar_id", "weekday", "start_time", "end_time", "break_minutes"],
    "holidays": ["holiday_date", "end_date", "name", "company_id", "resource_id"],
    "sprints": ["id", "name", "start_date", "end_date", "project_id", "status"],
    "task_outcomes": [
        "task_id",
        "employee_id",
        "quality_score",
        "accepted",
        "rework_count",
        "on_time",
        "reviewed_at",
    ],
    "timesheets": ["task_id", "employee_id", "hours", "work_date"],
}

_EXTRA_FIELDS: dict[str, dict[str, list[str]]] = {
    "employees": {
        "skills_text": [
            r"skills?($|_)",
            r"tech_?stack",
            r"stack($|_)",
            r"competenc",
            r"technolog",
            r"expertise",
            r"capabilit",
            r"skill_?tags?",
            r"skill_?list",
            r"^tags$",
            r"^labels$",
        ],
        "id": [
            r"^id$",
            r"^uuid$",
            r"^pk$",
            r"employee_?id",
            r"emp_?no",
            r"staff_?id",
            r"member_?id",
            r"worker_?id",
            r"dev_?id",
            r"user_?id",
        ],
    },
    "tasks": {
        "id": [
            r"^id$",
            r"^uuid$",
            r"^pk$",
            r"task_?id",
            r"^issue_?id$",
            r"item_?id",
            r"ticket_?id",
            r"story_?id",
            r"card_?id",
            r"work_?item_?id",
        ],
        "planned_start": [
            r"planned_?start",
            r"planned_?date_?begin",
            r"start_?date",
            r"date_?start",
            r"scheduled_?start",
            r"start_?at",
            r"start_?ts",
        ],
        "deadline": [r"deadline", r"due_?date", r"due_?at", r"due_?ts", r"deadline_?ts", r"end_?date", r"target_?date"],
        "effective_hours": [r"effective_?hours", r"total_?hours_?spent", r"hours_?spent", r"actual_?hours", r"logged_?hours"],
        "remaining_estimated_hours": [r"remaining_?hours", r"remaining_?estimate", r"time_?remaining"],
        "acceptance_criteria": [r"acceptance_?criteria", r"definition_?of_?done", r"^dod$"],
        "assignee_id": [
            r"assignee_?id",
            r"assigned_?to(_?id)?",
            r"employee_?id",
            r"owner_?id",
            r"developer_?id",
            r"^dev_?id$",
            r"worker_?id",
            r"staff_?id",
            r"member_?id",
            r"person_?id",
            r"^user_?id$",
            r"^account_?id$",
            r"user_?account_?id",
            r"assignee_?ref",
            r"assignee_?email",
            r"owner_?email",
            r"employee_?email",
            r"assignee_?code",
            r"emp_?code",
            r"assignee_?name",
            r"developer_?name",
            r"^assignee$",
            r"^owner$",
        ],
        "skills_text": [r"required_?skills?", r"skills?($|_)", r"tech_?stack", r"skill_?tags?", r"tech_?tags?", r"^tags$", r"^labels$"],
        "progress_percent": [
            r"progress_?percent",
            r"percent_?complete",
            r"completion_?pct",
            r"done_?ratio",
            r"^progress$",
            r"pct_?done",
        ],
        "started_at": [r"started_?at", r"started_?ts", r"actual_?start", r"work_?started", r"^date_?assign$"],
        "completed_at": [r"completed_?at", r"completed_?ts", r"closed_?at", r"closed_?ts", r"resolved_?at", r"finished_?at", r"done_?at", r"^date_?end$"],
        "updated_at": [
            r"updated_?at",
            r"updated_?ts",
            r"write_?date",
            r"modified_?at",
            r"modified_?ts",
            r"last_?modified",
            r"date_?last_?stage_?update",
            r"created_?at",
            r"created_?ts",
            r"create_?date",
        ],
        "is_blocked": [r"is_?blocked", r"^blocked$", r"has_?blocker", r"impediment"],
        "quality_score": [r"quality_?score", r"review_?score", r"rating"],
    },
    "skills": {"id": [r"^id$", r"^uuid$", r"^pk$", r"skill_?id", r"competenc(?:e|y)_?id", r"tag_?id", r"label_?id"]},
    "employee_skills": {
        "employee_id": [
            r"^employee_?id$",
            r"emp_?id",
            r"staff_?id",
            r"member_?id",
            r"worker_?id",
            r"dev(eloper)?_?id",
            r"person_?id",
            r"^user_?id$",
            r"^account_?id$",
            r"user_?account_?id",
            r"emp_?code",
            r"employee_?email",
        ],
        "skill_id": [r"^skill_?id$", r"competenc(?:e|y)_?id", r"tech(nology)?_?id", r"tag_?id", r"label_?id"],
    },
    "task_assignments": {
        "task_id": [
            r"^task_?id$",
            r"ticket_?id",
            r"issue_?id",
            r"work_?item_?id",
            r"story_?id",
            r"card_?id",
            r"^item_?id$",
            r"task_?code",
            r"issue_?key",
            r"ticket_?code",
        ],
        "employee_id": [
            r"^employee_?id$",
            r"emp_?id",
            r"assignee_?id",
            r"staff_?id",
            r"^user_?id$",
            r"worker_?id",
            r"developer_?id",
            r"^dev_?id$",
            r"member_?id",
            r"person_?id",
            r"^account_?id$",
            r"user_?account_?id",
            r"assignee_?email",
            r"employee_?email",
            r"emp_?code",
            r"assignee_?code",
            r"assignee_?name",
            r"assigned_?to",
        ],
    },
    "task_required_skills": {
        "task_id": [r"^task_?id$", r"(^|_)task_?id$", r"ticket_?id", r"issue_?id", r"story_?id", r"work_?item_?id", r"card_?id"],
        "skill_id": [r"^skill_?id$", r"competenc(?:e|y)_?id", r"label(s)?_?id$", r"tag(s)?_?id$", r"label_?id", r"tag_?id"],
    },
    "project_members": {
        "project_id": [r"^project_?id$"],
        "employee_id": [
            r"^employee_?id$",
            r"emp_?id",
            r"staff_?id",
            r"member_?id",
            r"worker_?id",
            r"dev_?id",
            r"^user_?id$",
            r"^account_?id$",
            r"user_?account_?id",
        ],
    },
    "task_outcomes": {
        "task_id": [r"^task_?id$", r"ticket_?id", r"issue_?id", r"story_?id", r"work_?item_?id"],
    },
    "leaves": {"id": [r"^id$", r"^uuid$", r"^pk$", r"leave_?id", r"pto_?id"]},
    "projects": {
        "id": [r"^id$", r"^uuid$", r"^pk$", r"project_?id"],
        "manager_id": [r"^manager_?id$", r"^user_?id$", r"owner_?id", r"lead_?id"],
    },
    "departments": {
        "id": [r"^id$", r"^uuid$", r"^pk$", r"department_?id", r"dept_?id", r"unit_?id"],
        "manager_id": [r"^manager_?id$", r"head_?id", r"lead_?id"],
    },
    "teams": {"id": [r"^id$", r"^uuid$", r"^pk$", r"team_?id", r"squad_?id", r"group_?id"]},
    "companies": {"id": [r"^id$", r"^uuid$", r"^pk$", r"company_?id"]},
    "sprints": {"id": [r"^id$", r"^uuid$", r"^pk$", r"sprint_?id"]},
}

_TASK_LINK_PATTERNS: tuple[str, ...] = (
    r"^task_?id$",
    r"ticket_?id",
    r"issue_?id",
    r"work_?item_?id",
    r"story_?id",
    r"card_?id",
    r"^item_?id$",
    r"task_?code",
    r"issue_?key",
    r"ticket_?code",
)

_EMP_LINK_PATTERNS: tuple[str, ...] = (
    r"^employee_?id$",
    r"emp_?id",
    r"assignee_?id",
    r"staff_?id",
    r"^user_?id$",
    r"worker_?id",
    r"developer_?id",
    r"^dev_?id$",
    r"member_?id",
    r"person_?id",
    r"^account_?id$",
    r"user_?account_?id",
    r"assignee_?email",
    r"employee_?email",
    r"emp_?code",
    r"assignee_?code",
    r"assignee_?name",
    r"assigned_?to",
)

_JOB_LOOKUP_NAME_RE = re.compile(
    r"^(?:job|jobs|job_?title|job_?titles|job_?position|job_?positions|"
    r"designation|designations|grade|grades|occupation|occupations|role|roles|position|positions)$",
    re.IGNORECASE,
)

_TASK_DISTINGUISHING_COL_RE = re.compile(
    r"(?:status|state|stage|priority|urgency|severity|estimated_?hours|allocated_?hours|"
    r"due_?date|deadline|assignee|assigned_?to|project_?id|story_?points|task_?code|completed_?at|sprint_?id)",
    re.IGNORECASE,
)

_ACL_GROUP_RE = re.compile(
    r"(?:^|_)(?:res_groups|auth_group|permission|security|acl|role_group|mail_group)",
    re.IGNORECASE,
)

_JUNCTION_CONCEPTS: frozenset[str] = frozenset(
    {"task_assignments", "employee_skills", "task_required_skills", "project_members"}
)

_KEY_SECONDARY_CONCEPTS: tuple[str, ...] = (
    "timesheets",
    "attendance",
    "leaves",
    "work_schedule",
    "departments",
    "teams",
    "projects",
)

_PRIMARY_ENTITY_CONCEPTS: tuple[str, ...] = (
    "companies",
    "skills",
    "departments",
    "teams",
    "projects",
    "sprints",
)

_USER_BRIDGE_NAME_RE = re.compile(
    r"^(?:users?|user_?accounts?|auth_?users?|app_?users?|login_?users?|accounts)$",
    re.IGNORECASE,
)

_COMMON_TABLE_PREFIXES: tuple[str, ...] = (
    "tbl_",
    "t_",
    "dim_",
    "fact_",
    "app_",
    "core_",
    "org_",
    "pm_",
    "erp_",
    "hrm_",
    "hcm_",
    "workforce_",
    "crm_",
    "jira_",
    "usr_",
    "emp_",
    "wp_",
    "hr_",
    "project_",
    "res_",
    "account_",
    "mail_",
    "ir_",
)


class LLMSchemaTableSuggestion(BaseModel):
    model_config = ConfigDict(extra="ignore")
    concept: str = Field(min_length=1, max_length=60)
    table: str = Field(min_length=1, max_length=120)
    columns: dict[str, str] = Field(default_factory=dict)


class LLMSchemaRefinementOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    mappings: list[LLMSchemaTableSuggestion] = Field(default_factory=list, max_length=18)


def _matches_any(name: str, patterns: list[str]) -> bool:
    low = name.lower()
    return any(_compiled(p).search(low) for p in patterns)


def _strip_prefix(table: str) -> str:
    """Remove optional 'schema.' and common ORM/ERP/warehouse prefixes for concept name matching."""
    _, base = split_table_ref(table)
    cur = base
    for _ in range(2):
        low = cur.lower()
        stripped = False
        for prefix in _COMMON_TABLE_PREFIXES:
            if low.startswith(prefix) and len(cur) > len(prefix):
                cur = cur[len(prefix) :]
                stripped = True
                break
        if not stripped:
            break
    return cur


def _is_epoch_timestamp(val: int | float) -> bool:
    return (100_000_000 <= val <= 4_102_444_800) or (100_000_000_000 <= val <= 4_102_444_800_000)


def _inspect_nested_sample(val: Any, tags: set[str], *, depth: int = 0) -> None:
    """Inspect elements inside list/dict column samples for tech keywords and emails."""
    if depth > 2 or val is None:
        return
    if isinstance(val, list):
        tags.add("list_text")
        for elem in val[:25]:
            if isinstance(elem, str):
                s = elem.strip()
                if s and _TECH_SAMPLE_RE.search(s):
                    tags.add("tech_hits")
            elif isinstance(elem, dict):
                _inspect_nested_sample(elem, tags, depth=depth + 1)
    elif isinstance(val, dict):
        is_locale = bool(val) and all(
            isinstance(k, str) and _LOCALE_KEY_RE.match(k) and isinstance(v, str) for k, v in val.items()
        )
        if not is_locale:
            tags.add("list_text")
        for k, v in list(val.items())[:25]:
            if isinstance(k, str) and _TECH_SAMPLE_RE.search(k):
                tags.add("tech_hits")
            if isinstance(v, str):
                s = v.strip()
                if s and _TECH_SAMPLE_RE.search(s):
                    tags.add("tech_hits")
            elif isinstance(v, (list, dict)):
                _inspect_nested_sample(v, tags, depth=depth + 1)


class SchemaDiscovery:
    """Inspects a connected database and produces a SchemaMapping."""

    def __init__(self, engine: Engine, *, llm: LLMProvider | None = None) -> None:
        self.engine = engine
        self.inspector = inspect(engine)
        self.llm = llm
        self._dialect = dialect_of(engine)
        self._view_tables: set[str] = set()
        self._schemas_scanned: list[str] = []

    def discover(self, *, db_url_masked: str = "") -> SchemaMapping:
        tables = self._relevant_tables()
        if not tables:
            logger.warning("schema discovery: no tables found")
            return SchemaMapping(
                source_db_url_masked=db_url_masked,
                discovered_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                discovery_version=DISCOVERY_VERSION,
                dialect=self._dialect,
                schemas_scanned=list(self._schemas_scanned),
            )

        col_info, fk_info, pk_info = self._load_schema_metadata(tables)
        column_names: dict[str, set[str]] = {
            t: {c["name"].lower() for c in col_info.get(t, ())} for t in tables
        }
        sample_profiles = self._sample_column_profiles(tables)

        resolved: dict[str, str | None] = {}
        claimed: set[str] = set()
        mapping = SchemaMapping(
            source_db_url_masked=db_url_masked,
            discovered_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            discovery_version=DISCOVERY_VERSION,
            dialect=self._dialect,
            schemas_scanned=list(self._schemas_scanned),
        )

        for concept in _DISCOVERY_ORDER:
            sig = _CONCEPT_SIGNATURES[concept]
            table, confidence = self._best_table(
                concept,
                sig,
                tables,
                column_names,
                fk_info,
                resolved,
                claimed,
                sample_profiles,
            )
            if table is None:
                logger.info("schema discovery: concept '%s' not found", concept)
                continue
            claimed.add(table)
            resolved[concept] = table
            cols = self._map_columns(
                concept,
                col_info.get(table, []),
                fk_info.get(table, []),
                resolved,
                table,
                sample_profiles.get(table, {}),
                pk_info=pk_info,
            )
            tm = TableMapping(
                domain_concept=concept,
                actual_table=table,
                confidence=round(confidence, 3),
                columns=cols,
            )
            setattr(mapping, concept, tm)
            logger.info("schema discovery: %s -> %s (confidence %.2f)", concept, table, confidence)

        if self.llm is not None and self._needs_llm_refinement(mapping, tables, claimed):
            self._refine_with_llm(
                mapping, tables, col_info, fk_info, sample_profiles, claimed, pk_info=pk_info
            )

        mapping.unmapped_tables = [t for t in tables if t not in claimed and not _NOISE_TABLE_RE.search(t)]

        if not mapping.is_usable():
            logger.warning("schema discovery: no employees table found; mapping not usable")
        return mapping

    def _load_schema_metadata(
        self, tables: list[str]
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, list[str]]]:
        """Bulk-load columns, FKs, and PKs via pg_catalog on PostgreSQL; inspector fallback elsewhere."""
        table_set = set(tables)
        if self._dialect == "postgresql":
            try:
                with self.engine.connect() as conn:
                    col_info, fk_info, pk_info = bulk_pg_metadata(
                        conn, table_set, include_all_schemas=True
                    )
                for t in tables:
                    col_info.setdefault(t, [])
                    fk_info.setdefault(t, [])
                    pk_info.setdefault(t, [])
                return col_info, fk_info, pk_info
            except Exception:
                logger.debug(
                    "bulk PostgreSQL metadata failed; falling back to SQLAlchemy inspector", exc_info=True
                )

        col_info = {}
        fk_info = {}
        pk_info = {}
        default_schema = getattr(self.inspector, "default_schema_name", None)
        for t in tables:
            schema, name = split_table_ref(t)
            try:
                col_info[t] = [dict(c) for c in self.inspector.get_columns(name, schema=schema)]
            except Exception:
                col_info[t] = []
            try:
                raw_fks = [dict(fk) for fk in self.inspector.get_foreign_keys(name, schema=schema)]
                for fk in raw_fks:
                    ref_sch = fk.get("referred_schema")
                    ref_tbl = fk.get("referred_table")
                    if ref_sch and ref_tbl and ref_sch != default_schema:
                        qualified = f"{ref_sch}.{ref_tbl}"
                        if qualified in table_set:
                            fk["referred_table"] = qualified
                fk_info[t] = raw_fks
            except Exception:
                fk_info[t] = []
            try:
                pk = self.inspector.get_pk_constraint(name, schema=schema)
                pk_info[t] = list(pk.get("constrained_columns") or [])
            except Exception:
                pk_info[t] = []
        return col_info, fk_info, pk_info

    def discover_and_save(self, path: str | None = None, *, db_url_masked: str = "") -> SchemaMapping:
        m = self.discover(db_url_masked=db_url_masked)
        save_mapping(m, path)
        return m

    def _relevant_tables(self) -> list[str]:
        self._view_tables = set()
        self._schemas_scanned = []
        if self._dialect == "postgresql":
            try:
                with self.engine.connect() as conn:
                    rows = conn.execute(
                        text(
                            f"""
                            SELECT
                                n.nspname AS schema_name,
                                CASE WHEN n.nspname = current_schema() THEN c.relname
                                     ELSE n.nspname || '.' || c.relname END AS table_name,
                                c.relkind AS relkind
                            FROM pg_class c
                            JOIN pg_namespace n ON n.oid = c.relnamespace
                            WHERE n.nspname NOT IN ({_EXCLUDED_PG_SCHEMAS_SQL})
                              AND n.nspname NOT LIKE 'pg_temp_%'
                              AND n.nspname NOT LIKE 'pg_toast_temp_%'
                              AND has_schema_privilege(n.oid, 'USAGE')
                              AND c.relkind IN ('r', 'p', 'v', 'm')
                              AND has_table_privilege(c.oid, 'SELECT')
                            ORDER BY (n.nspname <> current_schema()), n.nspname, c.relname
                            """
                        )
                    ).mappings().all()
                tables: list[str] = []
                schemas: set[str] = set()
                for row in rows:
                    tname = str(row["table_name"])
                    schemas.add(str(row["schema_name"]))
                    if str(row["relkind"]) in ("v", "m"):
                        self._view_tables.add(tname)
                    tables.append(tname)
                self._schemas_scanned = sorted(schemas)
            except Exception:
                tables = self.inspector.get_table_names()
                default_schema = getattr(self.inspector, "default_schema_name", None)
                self._schemas_scanned = [default_schema] if default_schema else []
        else:
            tables = list(self.inspector.get_table_names())
            try:
                views = list(self.inspector.get_view_names())
            except Exception:
                views = []
            seen = set(tables)
            for v in views:
                self._view_tables.add(v)
                if v not in seen:
                    tables.append(v)
                    seen.add(v)
            default_schema = getattr(self.inspector, "default_schema_name", None)
            self._schemas_scanned = [default_schema] if default_schema else (["main"] if self._dialect == "sqlite" else [])

        filtered: list[str] = []
        for t in tables:
            sch, base = split_table_ref(t)
            if is_excluded_pg_schema(sch):
                continue
            if base.startswith(("alembic_", "pg_", "sqlite_", "information_schema")) or base == "spatial_ref_sys":
                continue
            filtered.append(t)
        return filtered

    @staticmethod
    def _prioritize_candidate_tables(tables: list[str], limit: int) -> list[str]:
        """Prioritize tables whose names match known domain concepts instead of alphabetical order."""
        if len(tables) <= limit:
            return list(tables)
        all_patterns = [p for sig in _CONCEPT_SIGNATURES.values() for p in sig.get("name_patterns", [])]
        matched: list[str] = []
        rest: list[str] = []
        for t in tables:
            if _NOISE_TABLE_RE.search(t):
                continue
            stripped = _strip_prefix(t)
            if _matches_any(stripped, all_patterns) or _matches_any(t, all_patterns):
                matched.append(t)
            else:
                rest.append(t)
        return (matched + rest)[:limit]

    @staticmethod
    def _prioritize_for_llm(tables: list[str], claimed: set[str], limit: int = 20) -> list[str]:
        """Prioritize unclaimed non-noise tables first, then key claimed tables for FK context."""
        unclaimed = [t for t in tables if t not in claimed and not _NOISE_TABLE_RE.search(t)]
        claimed_list = [t for t in tables if t in claimed]
        if len(unclaimed) + len(claimed_list) <= limit:
            return unclaimed + claimed_list
        max_unclaimed = max(limit - min(len(claimed_list), 6), 12)
        picked_unclaimed = unclaimed[:max_unclaimed]
        remaining = max(0, limit - len(picked_unclaimed))
        return picked_unclaimed + claimed_list[:remaining]

    @staticmethod
    def _compact_sql_type(raw_type: str) -> str:
        low = raw_type.strip().lower()
        if low.startswith("character varying"):
            return "varchar"
        if low.startswith("timestamp"):
            return "timestamp"
        if low == "double precision":
            return "float"
        return low[:24]

    def _sample_column_profiles(self, tables: list[str]) -> dict[str, dict[str, set[str]]]:
        """Privacy-safe structural profiling of up to 5 rows per candidate table (tags only, no PII kept)."""
        profiles: dict[str, dict[str, set[str]]] = {}
        sample_tables = self._prioritize_candidate_tables(tables, 30)
        try:
            with self.engine.connect() as conn:
                for table in sample_tables:
                    tags_by_col: dict[str, set[str]] = {}
                    try:
                        quoted_tbl = quote_table(table, dialect=self._dialect)
                        rows = conn.execute(text(f"SELECT * FROM {quoted_tbl} LIMIT 5")).mappings().all()
                    except Exception:
                        with contextlib.suppress(Exception):
                            conn.rollback()
                        profiles[table] = tags_by_col
                        continue
                    for row in rows:
                        for col_name, val in row.items():
                            if val is None:
                                continue
                            tags = tags_by_col.setdefault(col_name.lower(), set())
                            if isinstance(val, (list, dict)):
                                _inspect_nested_sample(val, tags)
                                continue
                            if isinstance(val, (datetime, date)):
                                tags.add("date")
                                continue
                            if isinstance(val, bool):
                                tags.add("bool_status")
                                continue
                            if isinstance(val, (int, float)):
                                tags.add("numeric")
                                if _is_epoch_timestamp(val):
                                    tags.add("epoch_ts")
                                    tags.add("date")
                                continue
                            s = str(val).strip()
                            if not s:
                                continue
                            if _EMAIL_RE.match(s):
                                tags.add("email")
                            is_bracketed_list = (s.startswith("[") and s.endswith("]")) or (
                                s.startswith("{") and s.endswith("}")
                            )
                            if is_bracketed_list:
                                tags.add("list_text")
                            elif ("," in s or ";" in s or "|" in s) and (
                                _TECH_SAMPLE_RE.search(s) or s.count(",") >= 1
                            ):
                                # Do not tag prose sentences (periods or long/multi-word comma clauses) as list_text.
                                segs = [p.strip() for p in re.split(r"[,;|]+", s) if p.strip()]
                                avg_chars = (
                                    sum(len(p) for p in segs) / len(segs) if segs else 0.0
                                )
                                avg_words = (
                                    sum(len(p.split()) for p in segs) / len(segs) if segs else 0.0
                                )
                                is_prose = (
                                    ". " in s
                                    or s.endswith((".", "!", "?"))
                                    or avg_chars > 35.0
                                    or avg_words > 4.0
                                )
                                if not is_prose:
                                    tags.add("list_text")
                            if _TECH_SAMPLE_RE.search(s):
                                tags.add("tech_hits")
                            if _compiled(r"^\d{4}-\d{2}-\d{2}").match(s):
                                tags.add("date")
                            elif s.isdigit() and len(s) in (10, 13):
                                try:
                                    if _is_epoch_timestamp(int(s)):
                                        tags.add("epoch_ts")
                                        tags.add("date")
                                except ValueError:
                                    pass
                    profiles[table] = tags_by_col
        except Exception:
            logger.debug("sample column profiling skipped", exc_info=True)
        return profiles

    def _best_table(
        self,
        concept: str,
        sig: dict[str, Any],
        tables: list[str],
        column_names: dict[str, set[str]],
        fk_info: dict[str, list[dict[str, Any]]],
        resolved: dict[str, str | None],
        claimed: set[str],
        sample_profiles: dict[str, dict[str, set[str]]],
    ) -> tuple[str | None, float]:
        emp_table = resolved.get("employees")
        emp_fks = fk_info.get(emp_table, []) if emp_table else []
        emp_cols = column_names.get(emp_table, set()) if emp_table else set()
        scores: list[tuple[str, float]] = []
        for table in tables:
            if table in claimed:
                continue
            score = self._score_table(
                concept,
                sig,
                table,
                column_names[table],
                fk_info[table],
                resolved,
                sample_profiles.get(table, {}),
                emp_fks=emp_fks,
                emp_cols=emp_cols,
            )
            if score > 0.0:
                scores.append((table, score))
        if not scores:
            return None, 0.0
        # Sort by score descending, preferring base tables over views on exact ties.
        scores.sort(key=lambda x: (x[1], x[0] not in self._view_tables), reverse=True)
        best_table, best_score = scores[0]
        threshold = 0.35
        if best_score < threshold:
            return None, 0.0
        if len(scores) > 1 and best_score - scores[1][1] < 0.05:
            exact_re = _EXACT_CONCEPT_NAME_RE.get(concept)
            if exact_re is not None:
                for t, _ in scores[:3]:
                    if t not in self._view_tables and exact_re.match(_strip_prefix(t).lower()):
                        return t, min(best_score, 1.0)
                for t, _ in scores[:3]:
                    if exact_re.match(_strip_prefix(t).lower()):
                        return t, min(best_score, 1.0)
            for t, _ in scores[:2]:
                if t not in self._view_tables and _matches_any(_strip_prefix(t), sig.get("name_patterns", [])):
                    return t, min(best_score, 1.0)
            for t, _ in scores[:2]:
                if _matches_any(_strip_prefix(t), sig.get("name_patterns", [])):
                    return t, min(best_score, 1.0)
        return best_table, min(best_score, 1.0)

    def _score_table(
        self,
        concept: str,
        sig: dict[str, Any],
        table: str,
        cols: set[str],
        fks: list[dict[str, Any]],
        resolved: dict[str, str | None],
        col_profiles: dict[str, set[str]],
        *,
        emp_fks: list[dict[str, Any]] | None = None,
        emp_cols: set[str] | None = None,
    ) -> float:
        _, base_name = split_table_ref(table)
        t_low = base_name.lower()
        if _NOISE_TABLE_RE.search(t_low):
            return 0.0
        stripped = _strip_prefix(table)
        stripped_low = stripped.lower()
        if t_low.endswith("_rel") and concept in (
            "employees",
            "tasks",
            "projects",
            "skills",
            "departments",
            "teams",
            "companies",
            "sprints",
        ):
            return 0.0
        if concept == "projects" and _EXACT_CONCEPT_NAME_RE["tasks"].match(stripped_low):
            return 0.0
        if concept == "teams" and _ACL_GROUP_RE.search(t_low):
            return 0.0
        if (
            concept == "skills"
            and (
                _matches_any(t_low, _CONCEPT_SIGNATURES["employee_skills"]["name_patterns"])
                or _matches_any(t_low, _CONCEPT_SIGNATURES["task_required_skills"]["name_patterns"])
            )
        ):
            # Guard junction tables like emp_skills / issue_labels from being claimed as skills catalog.
            return 0.0
        if concept == "tasks" and _JOB_LOOKUP_NAME_RE.match(stripped_low):
            # Guard job-title lookup tables (e.g. jobs(id, name) / hr_job / tbl_designations)
            # referenced by employees from being falsely claimed as tasks.
            emp_refs_this = any(fk.get("referred_table") == table for fk in (emp_fks or ()))
            has_task_col = any(_TASK_DISTINGUISHING_COL_RE.search(c) for c in cols)
            emp_has_job_fk_col = any(
                _compiled(p).search(c)
                for c in (emp_cols or set())
                for p in _CONCEPT_SIGNATURES["employees"]["weak"]["job_id"]
            )
            if emp_refs_this or (not has_task_col and (emp_has_job_fk_col or len(cols) <= 4)):
                return 0.0
        if concept == "attendance":
            # Calendar schedule tables (dayofweek + hour_from/start_time without check_in) belong to work_schedule.
            has_sched_cols = any(
                _compiled(p).search(c) for c in cols for p in (r"day_?of_?week", r"dayofweek", r"weekday")
            ) and any(
                _compiled(p).search(c) for c in cols for p in (r"hour_?from", r"start_?time", r"shift_?start")
            )
            has_checkin_col = any(
                _compiled(p).search(c) for c in cols for p in (r"check_?in", r"punch_?in", r"clock_?in")
            )
            if has_sched_cols and not has_checkin_col:
                return 0.0
        if concept == "work_schedule":
            # Schedule tables must define weekday or start/end time (avoid parent calendar headers with only name/tz).
            has_wd = any(
                _compiled(p).search(c) for c in cols for p in sig["weak"]["weekday"]
            )
            has_start = any(_compiled(p).search(c) for c in cols for p in sig["weak"]["start_time"])
            has_end = any(_compiled(p).search(c) for c in cols for p in sig["weak"]["end_time"])
            if not (has_wd or (has_start and has_end)):
                return 0.0
        if concept in ("task_assignments", "task_required_skills", "task_outcomes") and (
            "leave" in t_low or "holiday" in t_low
        ):
            return 0.0
        if concept == "task_assignments":
            referred_tables = {f.get("referred_table") for f in fks}
            has_task_link = bool(resolved.get("tasks") and resolved["tasks"] in referred_tables) or any(
                _compiled(p).search(c) for c in cols for p in _TASK_LINK_PATTERNS
            )
            has_emp_link = bool(resolved.get("employees") and resolved["employees"] in referred_tables) or any(
                _compiled(p).search(c) for c in cols for p in _EMP_LINK_PATTERNS
            )
            if not (has_task_link and has_emp_link):
                return 0.0
            # Do not steal timesheet/worklog or outcome tables that also have (task_id, employee_id).
            if (
                not _matches_any(stripped, sig.get("name_patterns", []))
                and not _matches_any(t_low, sig.get("name_patterns", []))
                and any(
                    _compiled(p).search(c)
                    for c in cols
                    for p in (r"unit_?amount", r"logged_?hours", r"time_?spent", r"work_?date", r"quality_?score", r"rework")
                )
            ):
                return 0.0

        name_score = 0.0
        exact_re = _EXACT_CONCEPT_NAME_RE.get(concept)
        if exact_re is not None and exact_re.match(stripped_low):
            name_score = 0.48
        elif _matches_any(stripped, sig.get("name_patterns", [])):
            name_score = 0.4
        elif _matches_any(t_low, sig.get("name_patterns", [])):
            name_score = 0.3

        strong = sig.get("strong", {})
        if name_score == 0.0 and not strong:
            for other_concept, other_sig in _CONCEPT_SIGNATURES.items():
                if other_concept != concept and other_concept not in resolved and (
                    _matches_any(stripped_low, other_sig.get("name_patterns", []))
                    or _matches_any(t_low, other_sig.get("name_patterns", []))
                ):
                    return 0.0
        weak = sig.get("weak", {})
        strong_hits = 0
        strong_total = max(len(strong), 1)
        for _, patterns in strong.items():
            if any(any(_compiled(p).search(c) for c in cols) for p in patterns):
                strong_hits += 1
        weak_hits = 0
        weak_total = max(len(weak), 1)
        for _, patterns in weak.items():
            if any(any(_compiled(p).search(c) for c in cols) for p in patterns):
                weak_hits += 1

        col_score = 0.5 * (strong_hits / strong_total) + 0.15 * (weak_hits / weak_total)
        # Prevent generic `name`-only concepts from claiming unrelated tables just
        # because that single strong pattern (`name`) matched without table-name or weak clues.
        if (
            name_score == 0.0
            and weak_hits == 0
            and len(strong) <= 1
            and not sig.get("expected_fks")
        ):
            col_score *= 0.5

        # Structural sample-value signal boost (never dominates over real schemas)
        shape_boost = 0.0
        all_tags = {tag for tags in col_profiles.values() for tag in tags}
        if concept == "employees":
            if "email" in all_tags:
                shape_boost += 0.1
            if "tech_hits" in all_tags and "list_text" in all_tags:
                shape_boost += 0.08
        elif concept == "skills" and "tech_hits" in all_tags and "email" not in all_tags:
            shape_boost += 0.08

        if strong and strong_hits == 0 and weak_hits == 0 and shape_boost == 0.0:
            return 0.0

        fk_score = 0.0
        expected_fks = sig.get("expected_fks", {})
        if expected_fks:
            referred = {f.get("referred_table") for f in fks if f.get("referred_table")}
            matched = 0
            resolved_parents = 0
            tag_skill_bridge = False
            for _field, parent_concept in expected_fks.items():
                parent_table = resolved.get(parent_concept)
                if parent_table:
                    resolved_parents += 1
                    if parent_table in referred or (
                        parent_concept == "employees"
                        and any(_USER_BRIDGE_NAME_RE.match(_strip_prefix(str(r)).lower()) for r in referred)
                    ):
                        matched += 1
                    elif (
                        concept == "task_required_skills"
                        and parent_concept == "skills"
                        and any(
                            re.search(r"(^|_)(?:tag|label)(s)?($|_)", _strip_prefix(str(r)).lower())
                            for r in referred
                        )
                    ):
                        matched += 1
                        tag_skill_bridge = True
            # Reject task_required_skills tables whose task FK points to an unrelated table (e.g. helpdesk_ticket).
            if (
                concept == "task_required_skills"
                and referred
                and resolved.get("tasks")
                and resolved["tasks"] not in referred
            ):
                return 0.0
            # When a junction table declares explicit SQL FKs and parent concepts are already resolved,
            # reject unrelated junction tables whose FKs point elsewhere (e.g. helpdesk_ticket != project_task).
            if concept in _JUNCTION_CONCEPTS and referred and resolved_parents > 0:
                if matched == 0:
                    return 0.0
                if resolved_parents >= 2 and matched < 2 and concept != "task_assignments":
                    return 0.0
            fk_score = 0.35 * (matched / len(expected_fks))
            if tag_skill_bridge:
                fk_score = max(0.0, fk_score - 0.04)
            extra_fks = _EXTRA_FIELDS.get(concept, {})
            if not strong and name_score == 0.0:
                col_score = 0.0
                if len(expected_fks) == 1 and weak_hits < 3:
                    return 0.0
                fk_score = 0.6 * (matched / len(expected_fks))
            # FK-less M2M junction tables (e.g. dev_work_map(story_id, dev_id),
            # project_tags_project_task_rel(project_task_id, project_tags_id)):
            # apply whenever no explicit SQL FKs matched, regardless of name_score.
            if not strong and concept in _JUNCTION_CONCEPTS and matched == 0 and len(expected_fks) >= 2:
                resolved_tasks = resolved.get("tasks")
                all_parents_hinted = True
                for field_name in expected_fks:
                    field_patterns = weak.get(field_name, []) + extra_fks.get(field_name, [])
                    matched_cols = [
                        c for c in cols if any(_compiled(p).search(c) for p in field_patterns)
                    ]
                    if not matched_cols:
                        all_parents_hinted = False
                        break
                    if (
                        concept == "task_required_skills"
                        and field_name == "task_id"
                        and resolved_tasks
                        and not any(_col_matches_parent_table(c, resolved_tasks) for c in matched_cols)
                    ):
                        return 0.0
                if all_parents_hinted and len(cols) <= 8:
                    fk_score = 0.50 if len(cols) <= 5 else 0.42
            # Junction/link tables with two expected parents must have at least one FK or column hint.
            if not strong and len(expected_fks) >= 2 and matched == 0:
                has_fk_col_hint = any(
                    any(_compiled(p).search(c) for c in cols)
                    for field_name in expected_fks
                    for p in (weak.get(field_name, []) + extra_fks.get(field_name, []))
                )
                if not has_fk_col_hint:
                    return 0.0

        total = name_score + col_score + fk_score + shape_boost
        if not strong and weak_hits == 0 and fk_score == 0.0:
            return 0.0
        # Optional concepts with only generic `name` strong column must not claim unrelated tables
        # without any table-name match, FK match, or structural sample signal.
        if (
            concept in ("companies", "sprints", "holidays", "departments", "teams", "projects", "skills")
            and name_score == 0.0
            and fk_score == 0.0
            and shape_boost == 0.0
        ):
            total = min(total, 0.30)
        # Prefer base tables over views/materialized views on ties.
        if table in self._view_tables:
            total = max(0.0, total - 0.03)
        return min(total, 1.0)

    def _map_columns(
        self,
        concept: str,
        col_info: list[dict[str, Any]],
        fks: list[dict[str, Any]],
        resolved: dict[str, str | None],
        table: str,
        col_profiles: dict[str, set[str]] | None = None,
        *,
        pk_info: dict[str, list[str]] | None = None,
    ) -> dict[str, ColumnMap]:
        """Map each domain field of the concept to the best actual column."""
        result: dict[str, ColumnMap] = {}
        cols_lower: dict[str, str] = {c["name"].lower(): c["name"] for c in col_info}
        col_types_lower: dict[str, str] = {c["name"].lower(): str(c.get("type", "")).lower() for c in col_info}
        profiles = col_profiles or {}

        fk_map: dict[str, str] = {}
        for fk in fks:
            for local, _ in zip(fk.get("constrained_columns", []), fk.get("referred_columns", [])):
                fk_map[local.lower()] = fk.get("referred_table", "")

        sig = _CONCEPT_SIGNATURES.get(concept, {})
        strong = sig.get("strong", {})
        weak = sig.get("weak", {})
        extra = _EXTRA_FIELDS.get(concept, {})
        primary_key = self._primary_key(table, pk_info=pk_info)
        expected_fks = dict(sig.get("expected_fks", {}))
        if concept == "tasks":
            expected_fks.setdefault("assignee_id", "employees")

        for domain_field in _DOMAIN_FIELDS.get(concept, []):
            candidates: list[tuple[str, float]] = []
            if domain_field == "id" and primary_key:
                candidates.append((primary_key, 1.0))
            patterns: list[str] = (
                strong.get(domain_field, []) + weak.get(domain_field, []) + extra.get(domain_field, [])
            )
            matched_by_pattern: set[str] = set()
            expected_parent_concept = expected_fks.get(domain_field)
            resolved_parent_table = resolved.get(expected_parent_concept) if expected_parent_concept else None
            for p_idx, pattern in enumerate(patterns):
                compiled = _compiled(pattern)
                order_bias = max(0.0, 0.03 - p_idx * 0.004)
                for low, actual in cols_lower.items():
                    if domain_field in _TEXT_FIELDS and (low.endswith("_id") or low in fk_map):
                        continue
                    if (
                        expected_parent_concept
                        and resolved_parent_table
                        and low in fk_map
                        and fk_map[low] != resolved_parent_table
                        and not (
                            expected_parent_concept == "employees"
                            and _USER_BRIDGE_NAME_RE.match(_strip_prefix(fk_map[low]).lower())
                        )
                        and not (
                            concept == "task_required_skills"
                            and expected_parent_concept == "skills"
                            and re.search(
                                r"(^|_)(?:tag|label)(s)?($|_)",
                                _strip_prefix(fk_map[low]).lower(),
                            )
                        )
                    ):
                        continue
                    if not compiled.search(low):
                        continue
                    matched_by_pattern.add(low)
                    is_exact = compiled.fullmatch(low) is not None
                    base = 1.0 if is_exact else (0.94 - min(0.14, max(0, len(low) - 10) * 0.007))
                    score = base + order_bias + self._type_affinity(
                        domain_field, low, col_types_lower.get(low, ""), profiles.get(low, set())
                    )
                    candidates.append((actual, min(1.0, max(0.1, score))))
            if domain_field in expected_fks:
                parent_concept = expected_fks[domain_field]
                parent = resolved.get(parent_concept)
                parent_patterns = _CONCEPT_SIGNATURES.get(parent_concept, {}).get("name_patterns", [])
                for low, actual in cols_lower.items():
                    if low not in fk_map:
                        continue
                    ref_tbl = fk_map[low]
                    ref_stripped = _strip_prefix(ref_tbl)
                    if parent and ref_tbl == parent:
                        # Prefer FK column that also matched a field pattern over generic FKs (e.g. created_by_id).
                        candidates.append((actual, 1.04 if low in matched_by_pattern else 0.92))
                    elif parent and parent_concept == "employees" and _USER_BRIDGE_NAME_RE.match(
                        ref_stripped.lower()
                    ):
                        # Bridge FK (e.g. issues.assignee_id -> users.id when employees is a separate table).
                        candidates.append((actual, 0.98 if low in matched_by_pattern else 0.88))
                    elif not parent and ref_tbl and (
                        _matches_any(ref_stripped, parent_patterns)
                        or _matches_any(split_table_ref(ref_tbl)[1], parent_patterns)
                    ):
                        candidates.append((actual, 0.96 if low in matched_by_pattern else 0.85))

            if not candidates:
                prose_mapped_cols = {
                    cm.actual_column.lower()
                    for field_name, cm in result.items()
                    if field_name in {"description", "title", "bio", "notes"} and cm.actual_column
                }
                for low, actual in cols_lower.items():
                    tags = profiles.get(low, set())
                    if domain_field == "email" and "email" in tags:
                        candidates.append((actual, 0.78))
                    elif (
                        domain_field == "skills_text"
                        and "list_text" in tags
                        and "tech_hits" in tags
                        and low not in prose_mapped_cols
                        and not _compiled(r"(?:desc|body|summary|note|comment|detail)").search(low)
                    ):
                        candidates.append((actual, 0.75))

            if candidates:
                candidates.sort(key=lambda x: x[1], reverse=True)
                best_col, best_score = candidates[0]
                result[domain_field] = ColumnMap(
                    domain_field=domain_field,
                    actual_column=best_col,
                    confidence=round(min(1.0, best_score), 3),
                )
            else:
                result[domain_field] = ColumnMap(
                    domain_field=domain_field, actual_column=None, confidence=0.0, notes="not found"
                )
        return result

    @staticmethod
    def _type_affinity(
        domain_field: str,
        col_low: str,
        col_type: str,
        tags: set[str] | None = None,
    ) -> float:
        """Small column-type affinity adjustment to avoid mapping text labels to dates/numbers."""
        if not col_type:
            return 0.0
        col_tags = tags or set()
        if domain_field in _DATE_FIELDS:
            if "date" in col_type or "time" in col_type or "epoch_ts" in col_tags:
                return 0.06
            if col_low.endswith(("_period", "_type", "_mode", "_display", "_status")):
                return -0.30
            if any(k in col_type for k in ("bool", "int", "json")):
                return -0.25
        elif domain_field in _NUMERIC_FIELDS:
            if any(k in col_type for k in ("int", "num", "float", "double", "real", "dec")):
                return 0.05
            if any(k in col_type for k in ("char", "text", "json", "bool")) and any(
                k in col_low for k in ("display", "text", "note", "label", "name")
            ):
                return -0.30
        elif domain_field in _TEXT_FIELDS:
            if any(k in col_type for k in ("bool", "date", "time")):
                return -0.20
        return 0.0

    def _primary_key(self, table: str, *, pk_info: dict[str, list[str]] | None = None) -> str | None:
        if pk_info is not None and table in pk_info:
            columns = pk_info[table]
            return columns[0] if len(columns) == 1 else None
        try:
            schema, name = split_table_ref(table)
            pk = self.inspector.get_pk_constraint(name, schema=schema)
        except Exception:
            return None
        columns = pk.get("constrained_columns") or []
        return columns[0] if len(columns) == 1 else None

    def _needs_llm_refinement(
        self, mapping: SchemaMapping, tables: list[str], claimed: set[str]
    ) -> bool:
        if not mapping.is_usable():
            return True
        if mapping.employees.confidence < 0.75:
            return True
        if mapping.employees.col("full_name") is None and not (
            mapping.employees.col("first_name") and mapping.employees.col("last_name")
        ):
            return True
        if mapping.tasks.actual_table is not None and (
            mapping.tasks.confidence < 0.75 or mapping.tasks.col("title") is None
        ):
            return True
        # Check low-confidence (< 0.65) on primary entity concepts (secondary/junction tables naturally score 0.45-0.63).
        if any(
            getattr(mapping, concept).actual_table is not None
            and getattr(mapping, concept).confidence < 0.65
            for concept in _PRIMARY_ENTITY_CONCEPTS
        ):
            return True

        unclaimed_non_noise = [t for t in tables if t not in claimed and not _NOISE_TABLE_RE.search(t)]
        if not unclaimed_non_noise:
            return False

        if mapping.tasks.actual_table is None:
            return True
        if mapping.skills.actual_table is None and mapping.employees.col("skills_text") is None:
            return True
        if (
            mapping.task_assignments.actual_table is None
            and mapping.tasks.actual_table is not None
            and mapping.tasks.col("assignee_id") is None
        ):
            return True
        if mapping.employee_skills.actual_table is None and mapping.skills.actual_table is not None:
            return True
        # Skip LLM on rich already well-mapped ERPs (8+ concepts incl. core + workforce/org tables).
        if len(mapping.available_concepts()) >= 8:
            return False
        return any(getattr(mapping, c).actual_table is None for c in _KEY_SECONDARY_CONCEPTS)

    def _refine_with_llm(
        self,
        mapping: SchemaMapping,
        tables: list[str],
        col_info: dict[str, list[dict[str, Any]]],
        fk_info: dict[str, list[dict[str, Any]]],
        sample_profiles: dict[str, dict[str, set[str]]],
        claimed: set[str],
        *,
        pk_info: dict[str, list[str]] | None = None,
    ) -> None:
        assert self.llm is not None
        candidate_tables = self._prioritize_for_llm(tables, claimed, 20)
        schema_summary = []
        for t in candidate_tables:
            cols: list[dict[str, Any]] = []
            for c in col_info.get(t, [])[:18]:
                entry: dict[str, Any] = {
                    "name": c["name"],
                    "type": self._compact_sql_type(str(c.get("type", ""))),
                }
                tags = sorted(sample_profiles.get(t, {}).get(c["name"].lower(), set()))
                if tags:
                    entry["tags"] = tags
                cols.append(entry)
            fks = [
                {
                    "cols": fk.get("constrained_columns", []),
                    "ref": fk.get("referred_table"),
                    "ref_cols": fk.get("referred_columns", []),
                }
                for fk in fk_info.get(t, [])
            ]
            pks = (pk_info or {}).get(t) or []
            if not pks:
                pk_single = self._primary_key(t, pk_info=pk_info)
                if pk_single:
                    pks = [pk_single]
            tbl_entry: dict[str, Any] = {"table": t, "columns": cols}
            if pks:
                tbl_entry["pk"] = pks
            if fks:
                tbl_entry["fks"] = fks
            schema_summary.append(tbl_entry)

        already_mapped = {
            c: {
                "table": tm.actual_table,
                "confidence": tm.confidence,
                "columns": {
                    df: cm.actual_column for df, cm in tm.columns.items() if cm.actual_column is not None
                },
            }
            for c in CONCEPTS
            if (tm := getattr(mapping, c)).actual_table is not None
        }
        unmapped_concepts = [c for c in CONCEPTS if getattr(mapping, c).actual_table is None]
        target_domain_fields = {
            c: _DOMAIN_FIELDS[c]
            for c in CONCEPTS
            if c in unmapped_concepts
            or getattr(mapping, c).confidence < 0.85
            or (c == "employees" and mapping.employees.col("full_name") is None)
            or (c == "tasks" and mapping.tasks.col("title") is None)
        }

        system = (
            "You are a database schema alignment assistant. Map tables and columns from an arbitrary SQL database "
            f"to these SprintMatch domain concepts: {', '.join(CONCEPTS)}.\n"
            "Rules:\n"
            "- Only use exact table and column names present in the provided schema.\n"
            "- Never invent tables or columns.\n"
            "- Focus on unmapped concepts and missing columns; omit absent or unrelated tables."
        )
        user_msg = json.dumps(
            {
                "already_mapped": already_mapped,
                "unmapped_concepts": unmapped_concepts,
                "schema": schema_summary,
                "domain_fields": target_domain_fields,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        try:
            out = self.llm.generate_structured(
                [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user_msg)],
                LLMSchemaRefinementOutput,
                schema_name="schema_refinement",
            ).value
        except LLMError as exc:
            logger.warning("LLM schema refinement skipped: %s", exc)
            return

        valid_tables = set(tables)
        for item in out.mappings:
            if item.concept not in CONCEPTS or item.table not in valid_tables:
                continue
            current_tm: TableMapping = getattr(mapping, item.concept)
            if current_tm.actual_table is not None and current_tm.confidence >= 0.85:
                # Only fill unmapped columns inside the same table when heuristic already has high confidence.
                if item.table == current_tm.actual_table:
                    self._merge_valid_columns(current_tm, item.columns, col_info[item.table])
                continue
            if current_tm.actual_table is None and item.table in claimed:
                continue
            valid_cols = {c["name"] for c in col_info.get(item.table, [])}
            mapped_cols = dict(current_tm.columns) if current_tm.actual_table == item.table else {}
            if not mapped_cols:
                for df in _DOMAIN_FIELDS.get(item.concept, []):
                    mapped_cols[df] = ColumnMap(domain_field=df, actual_column=None, confidence=0.0, notes="not found")
            valid_added = self._merge_valid_columns_dict(mapped_cols, item.columns, valid_cols, item.concept)
            if current_tm.actual_table is None:
                # Strictly reject proposals with 0 valid mapped columns (or only an id col / missing junction link).
                if not valid_added:
                    continue
                if valid_added == {"id"} and len(_DOMAIN_FIELDS.get(item.concept, [])) > 1:
                    continue
                if item.concept in _JUNCTION_CONCEPTS:
                    expected_link_fields = set(_CONCEPT_SIGNATURES[item.concept].get("expected_fks", {}).keys())
                    if not (valid_added & expected_link_fields):
                        continue
                pk = self._primary_key(item.table, pk_info=pk_info)
                if "id" in mapped_cols and mapped_cols["id"].actual_column is None and pk:
                    mapped_cols["id"] = ColumnMap(domain_field="id", actual_column=pk, confidence=0.9)
                claimed.add(item.table)
                setattr(
                    mapping,
                    item.concept,
                    TableMapping(
                        domain_concept=item.concept,
                        actual_table=item.table,
                        confidence=0.72,
                        columns=mapped_cols,
                        notes="llm_refined",
                    ),
                )
            elif current_tm.actual_table == item.table:
                current_tm.columns = mapped_cols

    def _merge_valid_columns(
        self, tm: TableMapping, suggested: dict[str, str], table_cols: list[dict[str, Any]]
    ) -> set[str]:
        valid_cols = {c["name"] for c in table_cols}
        return self._merge_valid_columns_dict(tm.columns, suggested, valid_cols, tm.domain_concept)

    @staticmethod
    def _merge_valid_columns_dict(
        target: dict[str, ColumnMap],
        suggested: dict[str, str],
        valid_cols: set[str],
        concept: str,
    ) -> set[str]:
        allowed_fields = set(_DOMAIN_FIELDS.get(concept, []))
        valid_lower = {c.lower(): c for c in valid_cols}
        added: set[str] = set()
        for domain_field, raw_col in suggested.items():
            if domain_field not in allowed_fields or not isinstance(raw_col, str):
                continue
            actual_col = valid_lower.get(raw_col.strip().lower())
            if actual_col is None:
                continue
            existing = target.get(domain_field)
            if existing is None or existing.actual_column is None:
                target[domain_field] = ColumnMap(
                    domain_field=domain_field,
                    actual_column=actual_col,
                    confidence=0.72,
                    notes="llm_refined",
                )
                added.add(domain_field)
        return added
