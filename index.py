"""Vercel Functions serverless entrypoint for SprintMatch AI."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path


def _bootstrap_vercel_standby_db() -> None:
    """When running on Vercel without a remote DATABASE_URL/POSTGRES_URL,
    create an empty standby SQLite schema in /tmp (zero demo data) so the UI
    boots cleanly and the user can connect any external database via Connect DB.
    """
    if not os.environ.get("VERCEL"):
        return
    os.environ.setdefault("CHECKPOINTER", "memory")
    # Lean serverless defaults to keep Vercel recommendations fast and avoid provider TPM stalls.
    os.environ.setdefault("AGENT_TOOL_MODE", "native")
    os.environ.setdefault("LLM_MAX_RETRY_WAIT_SECONDS", "4.0")
    os.environ.setdefault("AGENT_MAX_TOOL_CALLS", "6")
    os.environ.setdefault("AGENT_MAX_TOOL_RESULT_CHARS", "4000")
    os.environ.setdefault("AGENT_MAX_PROFILE_EXPANSIONS", "4")
    configured = (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()
    if configured and "localhost" not in configured and "127.0.0.1" not in configured:
        return

    db_path = Path(tempfile.gettempdir()) / "sprintmatch_standby.db"
    if not db_path.exists():
        conn = sqlite3.connect(str(db_path))
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS companies (
                    id INTEGER PRIMARY KEY, code TEXT NOT NULL, name TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS departments (
                    id INTEGER PRIMARY KEY, company_id INTEGER, name TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS employees (
                    id INTEGER PRIMARY KEY, company_id INTEGER, employee_code TEXT,
                    full_name TEXT NOT NULL, email TEXT, job_title TEXT,
                    department_id INTEGER, timezone TEXT, active INTEGER DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS skills (
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT
                );
                CREATE TABLE IF NOT EXISTS employee_skills (
                    id INTEGER PRIMARY KEY, employee_id INTEGER, skill_id INTEGER, level INTEGER
                );
                CREATE TABLE IF NOT EXISTS projects (
                    id INTEGER PRIMARY KEY, company_id INTEGER, name TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY, company_id INTEGER, project_id INTEGER,
                    task_code TEXT, title TEXT NOT NULL, description TEXT,
                    status TEXT, priority TEXT, complexity TEXT,
                    estimated_hours REAL, remaining_hours REAL, deadline TEXT
                );
                CREATE TABLE IF NOT EXISTS task_assignments (
                    id INTEGER PRIMARY KEY, task_id INTEGER, employee_id INTEGER,
                    allocated_hours REAL, assigned_at TEXT
                );
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY, employee_id INTEGER, work_date TEXT,
                    check_in TEXT, check_out TEXT, status TEXT
                );
                CREATE TABLE IF NOT EXISTS leaves (
                    id INTEGER PRIMARY KEY, employee_id INTEGER, start_date TEXT,
                    end_date TEXT, leave_type TEXT, status TEXT
                );
                INSERT OR IGNORE INTO companies (id, code, name)
                VALUES (1, 'NDS', 'Connect Database');
                """
            )
            conn.commit()
        finally:
            conn.close()
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"


_bootstrap_vercel_standby_db()

from app.main import create_app  # noqa: E402

app = create_app()
