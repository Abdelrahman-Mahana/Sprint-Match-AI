"""Standalone Diwan-style (Odoo ERP) PostgreSQL schema & rich demo data seeder for Neon.

Creates a clean Odoo-shaped PostgreSQL schema (22 tables) and populates deterministic,
organized demo data covering every SprintMatch AI capability:
- SchemaDiscovery v3.1 (all 16 Odoo-applicable domain concepts)
- Recommendations & Capacity / Slot Scheduling (65% free / 20% moderate / 15% saturated)
- Task Assign / Reassign / Unassign (synced SERIAL sequences)
- Rule 7 full-window (409) & partial-window approved leaves + pending leave warnings
- Today's Check-in / Check-out / On Leave / Absent presence mix + 14-day attendance log
- Employee 360° Past Tasks, Quality, Reliability, Complexity Fit & Similar Past Tasks
- Git & Delivery Hub dashboard with realistic seeded engineers & task codes

Zero extra pip dependencies: uses `psycopg` (already installed) with PostgreSQL COPY
for fast remote seeding (<10 seconds against Neon over the internet).

Usage:
    python scripts/seed_neon_diwan.py --database-url "$NEON_DATABASE_URL" --reset
    python scripts/seed_neon_diwan.py --reference-date 2026-12-31 --reset
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import psycopg

DEFAULT_SEED = 20261231

# ---------------------------------------------------------------------------
# URL Normalization & Safe Masking
# ---------------------------------------------------------------------------


def normalize_database_url(raw_url: str) -> str:
    """Normalize SQLAlchemy/Heroku URL schemes to libpq-compatible postgresql://."""
    url = raw_url.strip()
    if not url:
        raise ValueError("Database URL is empty.")
    if url.startswith("postgresql+psycopg://"):
        return "postgresql://" + url[len("postgresql+psycopg://") :]
    if url.startswith("postgresql+psycopg2://"):
        return "postgresql://" + url[len("postgresql+psycopg2://") :]
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://") :]
    return url


def mask_database_url(raw_url: str) -> str:
    """Return a log-safe representation of a database URL with password stripped."""
    try:
        parts = urlsplit(normalize_database_url(raw_url))
    except Exception:
        return "<redacted-db-url>"
    host = parts.hostname or "localhost"
    port = f":{parts.port}" if parts.port else ""
    user = f"{parts.username}:***@" if parts.username else ""
    netloc = f"{user}{host}{port}"
    return urlunsplit((parts.scheme or "postgresql", netloc, parts.path, "", ""))


def resolve_database_url(cli_url: str | None = None) -> str:
    """Resolve database URL from CLI flag or NEON_DATABASE_URL / DATABASE_URL env vars."""
    raw = cli_url or os.environ.get("NEON_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not raw or not raw.strip():
        raise RuntimeError(
            "No database URL provided. Pass --database-url or set NEON_DATABASE_URL / DATABASE_URL."
        )
    return normalize_database_url(raw)


# ---------------------------------------------------------------------------
# Diwan-Style (Odoo ERP) PostgreSQL Schema DDL
# ---------------------------------------------------------------------------

SCHEMA_TABLES_DROP_ORDER: tuple[str, ...] = (
    "account_analytic_line",
    "hr_attendance",
    "hr_leave",
    "hr_leave_type",
    "project_favorite_user_rel",
    "project_tags_project_task_rel",
    "project_task_user_rel",
    "project_task",
    "project_tags",
    "project_project",
    "hr_employee_skill",
    "hr_skill",
    "hr_skill_level",
    "hr_skill_type",
    "hr_employee",
    "crm_team",
    "hr_department",
    "resource_calendar_leaves",
    "resource_calendar_attendance",
    "resource_calendar",
    "res_users",
    "res_company",
)

SERIAL_ID_TABLES: tuple[str, ...] = (
    "res_company",
    "res_users",
    "resource_calendar",
    "resource_calendar_attendance",
    "resource_calendar_leaves",
    "hr_department",
    "crm_team",
    "hr_employee",
    "hr_skill_type",
    "hr_skill_level",
    "hr_skill",
    "hr_employee_skill",
    "project_project",
    "project_tags",
    "project_task",
    "project_task_user_rel",
    "hr_leave_type",
    "hr_leave",
    "hr_attendance",
    "account_analytic_line",
)

CREATE_SCHEMA_SQL: str = """
CREATE TABLE IF NOT EXISTS res_company (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS res_users (
    id SERIAL PRIMARY KEY,
    login TEXT NOT NULL UNIQUE,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    company_id INTEGER NOT NULL REFERENCES res_company(id)
);

CREATE TABLE IF NOT EXISTS resource_calendar (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    tz TEXT NOT NULL DEFAULT 'Africa/Cairo',
    hours_per_day DOUBLE PRECISION NOT NULL DEFAULT 8.0,
    company_id INTEGER NOT NULL REFERENCES res_company(id),
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS resource_calendar_attendance (
    id SERIAL PRIMARY KEY,
    calendar_id INTEGER NOT NULL REFERENCES resource_calendar(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    dayofweek TEXT NOT NULL,
    hour_from DOUBLE PRECISION NOT NULL,
    hour_to DOUBLE PRECISION NOT NULL,
    day_period TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resource_calendar_leaves (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    calendar_id INTEGER REFERENCES resource_calendar(id) ON DELETE SET NULL,
    company_id INTEGER NOT NULL REFERENCES res_company(id),
    resource_id INTEGER,
    date_from TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    date_to TIMESTAMP WITHOUT TIME ZONE NOT NULL
);

CREATE TABLE IF NOT EXISTS hr_department (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    company_id INTEGER NOT NULL REFERENCES res_company(id),
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS crm_team (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    company_id INTEGER NOT NULL REFERENCES res_company(id),
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS hr_employee (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    work_email TEXT NOT NULL UNIQUE,
    job_title TEXT NOT NULL,
    department_id INTEGER NOT NULL REFERENCES hr_department(id),
    company_id INTEGER NOT NULL REFERENCES res_company(id),
    user_id INTEGER NOT NULL UNIQUE REFERENCES res_users(id),
    resource_calendar_id INTEGER NOT NULL REFERENCES resource_calendar(id),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    create_date TIMESTAMP WITHOUT TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS hr_skill_type (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS hr_skill_level (
    id SERIAL PRIMARY KEY,
    skill_type_id INTEGER NOT NULL REFERENCES hr_skill_type(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    level_progress INTEGER NOT NULL,
    default_level BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS hr_skill (
    id SERIAL PRIMARY KEY,
    skill_type_id INTEGER NOT NULL REFERENCES hr_skill_type(id) ON DELETE CASCADE,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hr_employee_skill (
    id SERIAL PRIMARY KEY,
    employee_id INTEGER NOT NULL REFERENCES hr_employee(id) ON DELETE CASCADE,
    skill_id INTEGER NOT NULL REFERENCES hr_skill(id) ON DELETE CASCADE,
    skill_level_id INTEGER NOT NULL REFERENCES hr_skill_level(id),
    skill_type_id INTEGER NOT NULL REFERENCES hr_skill_type(id),
    UNIQUE (employee_id, skill_id)
);

CREATE TABLE IF NOT EXISTS project_project (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    company_id INTEGER NOT NULL REFERENCES res_company(id),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    date_start DATE,
    date DATE
);

CREATE TABLE IF NOT EXISTS project_tags (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS project_task (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    task_code TEXT UNIQUE,
    project_id INTEGER REFERENCES project_project(id),
    company_id INTEGER DEFAULT 1 REFERENCES res_company(id),
    state TEXT NOT NULL DEFAULT '01_in_progress',
    priority TEXT NOT NULL DEFAULT '1',
    allocated_hours DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    effective_hours DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    remaining_hours DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    planned_date_begin TIMESTAMP WITHOUT TIME ZONE,
    date_deadline TIMESTAMP WITHOUT TIME ZONE,
    date_end TIMESTAMP WITHOUT TIME ZONE,
    date_assign TIMESTAMP WITHOUT TIME ZONE,
    date_last_stage_update TIMESTAMP WITHOUT TIME ZONE,
    rating_last_value DOUBLE PRECISION,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    create_date TIMESTAMP WITHOUT TIME ZONE NOT NULL DEFAULT NOW(),
    write_date TIMESTAMP WITHOUT TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS project_task_user_rel (
    id SERIAL PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES project_task(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES res_users(id) ON DELETE CASCADE,
    create_date TIMESTAMP WITHOUT TIME ZONE NOT NULL DEFAULT NOW(),
    write_date TIMESTAMP WITHOUT TIME ZONE NOT NULL DEFAULT NOW(),
    UNIQUE (task_id, user_id)
);

CREATE TABLE IF NOT EXISTS project_tags_project_task_rel (
    project_task_id INTEGER NOT NULL REFERENCES project_task(id) ON DELETE CASCADE,
    project_tags_id INTEGER NOT NULL REFERENCES project_tags(id) ON DELETE CASCADE,
    UNIQUE (project_task_id, project_tags_id)
);

CREATE TABLE IF NOT EXISTS project_favorite_user_rel (
    project_id INTEGER NOT NULL REFERENCES project_project(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES res_users(id) ON DELETE CASCADE,
    UNIQUE (project_id, user_id)
);

CREATE TABLE IF NOT EXISTS hr_leave_type (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    company_id INTEGER NOT NULL REFERENCES res_company(id),
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS hr_leave (
    id SERIAL PRIMARY KEY,
    employee_id INTEGER NOT NULL REFERENCES hr_employee(id) ON DELETE CASCADE,
    holiday_status_id INTEGER NOT NULL REFERENCES hr_leave_type(id),
    name TEXT NOT NULL,
    state TEXT NOT NULL,
    date_from TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    date_to TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    number_of_days DOUBLE PRECISION NOT NULL,
    request_date_from DATE NOT NULL,
    request_date_to DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS hr_attendance (
    id SERIAL PRIMARY KEY,
    employee_id INTEGER NOT NULL REFERENCES hr_employee(id) ON DELETE CASCADE,
    check_in TIMESTAMP WITHOUT TIME ZONE NOT NULL,
    check_out TIMESTAMP WITHOUT TIME ZONE,
    worked_hours DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS account_analytic_line (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    date DATE NOT NULL,
    unit_amount DOUBLE PRECISION NOT NULL,
    employee_id INTEGER NOT NULL REFERENCES hr_employee(id) ON DELETE CASCADE,
    project_id INTEGER NOT NULL,
    task_id INTEGER REFERENCES project_task(id) ON DELETE SET NULL,
    company_id INTEGER NOT NULL REFERENCES res_company(id)
);

CREATE INDEX IF NOT EXISTS idx_hr_employee_dept ON hr_employee(department_id);
CREATE INDEX IF NOT EXISTS idx_hr_employee_skill_emp ON hr_employee_skill(employee_id);
CREATE INDEX IF NOT EXISTS idx_project_task_state ON project_task(state);
CREATE INDEX IF NOT EXISTS idx_project_task_project ON project_task(project_id);
CREATE INDEX IF NOT EXISTS idx_hr_leave_emp_state ON hr_leave(employee_id, state);
CREATE INDEX IF NOT EXISTS idx_hr_attendance_emp_in ON hr_attendance(employee_id, check_in);
CREATE INDEX IF NOT EXISTS idx_analytic_line_emp_date ON account_analytic_line(employee_id, date);
"""

# ---------------------------------------------------------------------------
# Catalogs & Employee Roster (42 Active Engineers across 6 Departments)
# ---------------------------------------------------------------------------

DEPARTMENTS: tuple[tuple[int, str], ...] = (
    (1, "Backend Engineering"),
    (2, "Odoo ERP Implementation"),
    (3, "Frontend & Mobile"),
    (4, "DevOps & Cloud"),
    (5, "QA & Security"),
    (6, "Data & AI"),
)

TEAMS: tuple[tuple[int, str], ...] = (
    (1, "Core Platform & APIs"),
    (2, "Odoo ERP Delivery"),
    (3, "Web & Mobile Experience"),
    (4, "Cloud & Site Reliability"),
    (5, "Quality & AppSec"),
    (6, "Applied AI & Analytics"),
)

SKILL_CATALOG: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Backend & APIs", ("Python", "FastAPI", "REST API", "Microservices")),
    ("Odoo ERP", ("Odoo", "Odoo OWL", "ERP Implementation", "CRM & Sales Workflows")),
    ("Frontend & Mobile", ("TypeScript", "React", "Next.js", "Flutter")),
    ("DevOps & Cloud", ("Docker", "Kubernetes", "CI/CD", "AWS Cloud")),
    ("Databases & Data", ("PostgreSQL", "SQL Optimization", "Data Analysis", "Machine Learning")),
    ("QA & Security", ("API Security", "QA Testing", "Test Automation", "Penetration Testing")),
)

SKILL_LEVELS: tuple[tuple[str, int, bool], ...] = (
    ("Beginner", 25, False),
    ("Elementary", 50, False),
    ("Intermediate", 70, True),
    ("Advanced", 85, False),
    ("Expert", 95, False),
)

PROJECTS: tuple[tuple[int, str, int, int], ...] = (
    # (id, name, start_days_ago, end_days_ahead)
    (1, "Diwan ERP v18 Upgrade", 180, 90),
    (2, "Customer Self-Service Portal", 150, 75),
    (3, "Billing & Payments Microservices", 140, 60),
    (4, "Mobile Field Force App", 120, 80),
    (5, "Cloud Infrastructure & Kubernetes", 200, 120),
    (6, "Security Hardening & SOC2", 110, 45),
    (7, "AI Demand Forecasting & Analytics", 95, 90),
    (8, "Automated QA & Regression Suite", 130, 60),
)

PROJECT_TAGS: tuple[str, ...] = (
    "Python",
    "Odoo",
    "PostgreSQL",
    "REST API",
    "FastAPI",
    "Docker",
    "API Security",
    "React",
    "TypeScript",
    "Flutter",
    "Kubernetes",
    "CI/CD",
    "SQL Optimization",
    "Data Analysis",
    "QA Testing",
    "Test Automation",
)

LEAVE_TYPES: tuple[tuple[int, str], ...] = (
    (1, "Annual Leave"),
    (2, "Sick Leave"),
    (3, "Personal Time Off"),
)


@dataclass(frozen=True)
class EmployeeSpec:
    emp_id: int
    name: str
    email: str
    job_title: str
    dept_id: int
    years_tenure: int
    skills: tuple[tuple[str, int], ...]  # (skill_name, level_progress)
    projects: tuple[int, ...]
    rating_base: float


# 42 active employees: 7 per department, realistic Egyptian & international names,
# varied seniority & strong cross-team skill overlap.
EMPLOYEE_ROSTER: tuple[EmployeeSpec, ...] = (
    # --- Dept 1: Backend Engineering (1..7) ---
    EmployeeSpec(
        1, "Ahmed Farouk", "ahmed.farouk@diwan-tech.com", "Principal Backend Architect", 1, 6,
        (("Python", 95), ("FastAPI", 95), ("PostgreSQL", 95), ("REST API", 95), ("Docker", 85), ("API Security", 85)),
        (3, 1), 4.85,
    ),
    EmployeeSpec(
        2, "Nourhan El-Sayed", "nourhan.elsayed@diwan-tech.com", "Senior Backend Engineer", 1, 5,
        (("Python", 95), ("REST API", 95), ("PostgreSQL", 85), ("Microservices", 85), ("Docker", 85)),
        (3, 6), 4.70,
    ),
    EmployeeSpec(
        3, "Karim Mansour", "karim.mansour@diwan-tech.com", "Senior Python Developer", 1, 4,
        (("Python", 95), ("FastAPI", 85), ("PostgreSQL", 85), ("SQL Optimization", 85), ("API Security", 70)),
        (3, 2), 4.55,
    ),
    EmployeeSpec(
        4, "Salma Abdelrahman", "salma.abdelrahman@diwan-tech.com", "Backend Engineer", 1, 3,
        (("Python", 85), ("REST API", 85), ("PostgreSQL", 70), ("Docker", 70), ("Odoo", 70)),
        (3, 1), 4.40,
    ),
    EmployeeSpec(
        5, "Daniel Lindqvist", "daniel.lindqvist@diwan-tech.com", "Staff API Engineer", 1, 5,
        (("Python", 95), ("Microservices", 95), ("REST API", 95), ("API Security", 85), ("Kubernetes", 70)),
        (3, 5), 4.75,
    ),
    EmployeeSpec(
        6, "Youssef El-Gamal", "youssef.elgamal@diwan-tech.com", "Backend Developer", 1, 2,
        (("Python", 70), ("FastAPI", 85), ("PostgreSQL", 70), ("REST API", 70), ("QA Testing", 50)),
        (3, 2), 4.20,
    ),
    EmployeeSpec(
        7, "Heba Mostafa", "heba.mostafa@diwan-tech.com", "Senior Integration Engineer", 1, 4,
        (("Python", 85), ("REST API", 95), ("Odoo", 85), ("PostgreSQL", 85), ("Docker", 70)),
        (1, 3), 4.60,
    ),
    # --- Dept 2: Odoo ERP Implementation (8..14) ---
    EmployeeSpec(
        8, "Yasser El-Kholy", "yasser.elkholy@diwan-tech.com", "Lead Odoo ERP Architect", 2, 6,
        (("Odoo", 95), ("Python", 95), ("PostgreSQL", 85), ("ERP Implementation", 95), ("REST API", 85), ("API Security", 70)),
        (1, 3), 4.85,
    ),
    EmployeeSpec(
        9, "Mohamed Hossam", "mohamed.hossam@diwan-tech.com", "Senior Odoo Developer", 2, 5,
        (("Odoo", 95), ("Python", 95), ("PostgreSQL", 85), ("Odoo OWL", 85), ("Docker", 70)),
        (1, 2), 4.70,
    ),
    EmployeeSpec(
        10, "Esraa Alaa", "esraa.alaa@diwan-tech.com", "Odoo ERP Specialist", 2, 4,
        (("Odoo", 85), ("ERP Implementation", 95), ("CRM & Sales Workflows", 95), ("Python", 70), ("PostgreSQL", 70)),
        (1,), 4.50,
    ),
    EmployeeSpec(
        11, "Tarek Nabil", "tarek.nabil@diwan-tech.com", "Senior Odoo Technical Consultant", 2, 4,
        (("Odoo", 95), ("Python", 85), ("REST API", 85), ("SQL Optimization", 85), ("Docker", 70)),
        (1, 3), 4.60,
    ),
    EmployeeSpec(
        12, "Merna Hesham", "merna.hesham@diwan-tech.com", "Odoo Developer", 2, 3,
        (("Odoo", 85), ("Python", 85), ("Odoo OWL", 85), ("PostgreSQL", 70), ("TypeScript", 70)),
        (1, 2), 4.40,
    ),
    EmployeeSpec(
        13, "Omar Bayoumi", "omar.bayoumi@diwan-tech.com", "ERP Functional Consultant", 2, 3,
        (("ERP Implementation", 95), ("CRM & Sales Workflows", 95), ("Odoo", 85), ("Data Analysis", 70)),
        (1, 7), 4.35,
    ),
    EmployeeSpec(
        14, "Clara Fernandez", "clara.fernandez@diwan-tech.com", "Senior ERP Solutions Engineer", 2, 5,
        (("Odoo", 95), ("Python", 85), ("ERP Implementation", 95), ("REST API", 85), ("API Security", 70)),
        (1, 6), 4.65,
    ),
    # --- Dept 3: Frontend & Mobile (15..21) ---
    EmployeeSpec(
        15, "Toka Hossam", "toka.hossam@diwan-tech.com", "Lead Frontend Engineer", 3, 5,
        (("TypeScript", 95), ("React", 95), ("Next.js", 95), ("REST API", 85), ("Odoo OWL", 85)),
        (2, 1), 4.75,
    ),
    EmployeeSpec(
        16, "Ziad Tamer", "ziad.tamer@diwan-tech.com", "Senior Mobile Engineer", 3, 4,
        (("Flutter", 95), ("TypeScript", 85), ("REST API", 85), ("API Security", 70), ("CI/CD", 70)),
        (4, 2), 4.60,
    ),
    EmployeeSpec(
        17, "Manar Adel", "manar.adel@diwan-tech.com", "Senior React Developer", 3, 4,
        (("React", 95), ("TypeScript", 95), ("Next.js", 85), ("REST API", 70), ("Test Automation", 70)),
        (2, 8), 4.55,
    ),
    EmployeeSpec(
        18, "Mostafa Magdy", "mostafa.magdy@diwan-tech.com", "Flutter Mobile Developer", 3, 3,
        (("Flutter", 85), ("REST API", 85), ("TypeScript", 70), ("QA Testing", 70)),
        (4,), 4.35,
    ),
    EmployeeSpec(
        19, "Hannah Weber", "hannah.weber@diwan-tech.com", "Senior UI Platform Engineer", 3, 4,
        (("TypeScript", 95), ("React", 95), ("Odoo OWL", 85), ("Next.js", 85), ("Docker", 50)),
        (2, 1), 4.65,
    ),
    EmployeeSpec(
        20, "Seif El-Din Sherif", "seif.sherif@diwan-tech.com", "Frontend Engineer", 3, 2,
        (("React", 85), ("TypeScript", 85), ("Next.js", 70), ("REST API", 70)),
        (2, 4), 4.25,
    ),
    EmployeeSpec(
        21, "Farah Waleed", "farah.waleed@diwan-tech.com", "Mobile & Web Developer", 3, 2,
        (("Flutter", 85), ("React", 70), ("TypeScript", 70), ("REST API", 70)),
        (4, 2), 4.30,
    ),
    # --- Dept 4: DevOps & Cloud (22..28) ---
    EmployeeSpec(
        22, "Ahmed Shatla", "ahmed.shatla@diwan-tech.com", "Principal SRE & Cloud Architect", 4, 6,
        (("Docker", 95), ("Kubernetes", 95), ("AWS Cloud", 95), ("CI/CD", 95), ("API Security", 85), ("Python", 85)),
        (5, 6), 4.85,
    ),
    EmployeeSpec(
        23, "Rami Khoury", "rami.khoury@diwan-tech.com", "Senior DevOps Engineer", 4, 5,
        (("Docker", 95), ("Kubernetes", 85), ("CI/CD", 95), ("AWS Cloud", 85), ("PostgreSQL", 70)),
        (5, 3), 4.65,
    ),
    EmployeeSpec(
        24, "Dina Samy", "dina.samy@diwan-tech.com", "Cloud Platform Engineer", 4, 4,
        (("AWS Cloud", 95), ("Docker", 85), ("Kubernetes", 85), ("CI/CD", 85), ("Python", 70)),
        (5, 1), 4.50,
    ),
    EmployeeSpec(
        25, "Lucas Meyer", "lucas.meyer@diwan-tech.com", "Senior Site Reliability Engineer", 4, 5,
        (("Kubernetes", 95), ("Docker", 95), ("CI/CD", 85), ("PostgreSQL", 85), ("SQL Optimization", 70)),
        (5, 3), 4.70,
    ),
    EmployeeSpec(
        26, "Khaled Ashraf", "khaled.ashraf@diwan-tech.com", "DevOps Engineer", 4, 3,
        (("Docker", 85), ("CI/CD", 85), ("AWS Cloud", 70), ("Python", 70), ("Odoo", 70)),
        (5, 1), 4.35,
    ),
    EmployeeSpec(
        27, "Mariam Reda", "mariam.reda@diwan-tech.com", "Infrastructure Engineer", 4, 3,
        (("Docker", 85), ("Kubernetes", 70), ("AWS Cloud", 85), ("API Security", 70)),
        (5, 6), 4.40,
    ),
    EmployeeSpec(
        28, "Amr Lotfy", "amr.lotfy@diwan-tech.com", "Release Automation Engineer", 4, 2,
        (("CI/CD", 85), ("Docker", 85), ("Test Automation", 70), ("Python", 70)),
        (5, 8), 4.25,
    ),
    # --- Dept 5: QA & Security (29..35) ---
    EmployeeSpec(
        29, "Aya Ali", "aya.ali@diwan-tech.com", "Lead Application Security Engineer", 5, 5,
        (("API Security", 95), ("Penetration Testing", 95), ("Python", 85), ("Docker", 85), ("REST API", 85)),
        (6, 3), 4.80,
    ),
    EmployeeSpec(
        30, "Hossam El-Masry", "hossam.elmasry@diwan-tech.com", "Senior QA Automation Lead", 5, 5,
        (("Test Automation", 95), ("QA Testing", 95), ("Python", 85), ("CI/CD", 85), ("REST API", 85)),
        (8, 2), 4.70,
    ),
    EmployeeSpec(
        31, "Nadine Fouad", "nadine.fouad@diwan-tech.com", "Senior Security Engineer", 5, 4,
        (("API Security", 95), ("Penetration Testing", 85), ("AWS Cloud", 85), ("Kubernetes", 70), ("Python", 70)),
        (6, 5), 4.65,
    ),
    EmployeeSpec(
        32, "Sherif Ezzat", "sherif.ezzat@diwan-tech.com", "QA Automation Engineer", 5, 3,
        (("Test Automation", 85), ("QA Testing", 95), ("TypeScript", 70), ("REST API", 70)),
        (8, 4), 4.45,
    ),
    EmployeeSpec(
        33, "Priya Nair", "priya.nair@diwan-tech.com", "Senior Quality Engineer", 5, 4,
        (("QA Testing", 95), ("Test Automation", 95), ("PostgreSQL", 70), ("SQL Optimization", 70), ("Odoo", 70)),
        (8, 1), 4.60,
    ),
    EmployeeSpec(
        34, "Bassel Gamil", "bassel.gamil@diwan-tech.com", "Security Analyst", 5, 2,
        (("API Security", 85), ("Penetration Testing", 85), ("QA Testing", 70), ("Docker", 70)),
        (6, 8), 4.30,
    ),
    EmployeeSpec(
        35, "Rana Mahmoud", "rana.mahmoud@diwan-tech.com", "QA Engineer", 5, 2,
        (("QA Testing", 85), ("Test Automation", 70), ("REST API", 70), ("Flutter", 50)),
        (8, 4), 4.25,
    ),
    # --- Dept 6: Data & AI (36..42) ---
    EmployeeSpec(
        36, "Dr. Layla Hassan", "layla.hassan@diwan-tech.com", "Principal AI & ML Scientist", 6, 6,
        (("Machine Learning", 95), ("Python", 95), ("Data Analysis", 95), ("PostgreSQL", 85), ("FastAPI", 85)),
        (7, 3), 4.85,
    ),
    EmployeeSpec(
        37, "Omar Hossam", "omar.hossam@diwan-tech.com", "Senior Data Engineer", 6, 5,
        (("PostgreSQL", 95), ("SQL Optimization", 95), ("Python", 95), ("Data Analysis", 85), ("Docker", 85)),
        (7, 1), 4.70,
    ),
    EmployeeSpec(
        38, "Yasmine Tarek", "yasmine.tarek@diwan-tech.com", "Senior ML Engineer", 6, 4,
        (("Machine Learning", 95), ("Python", 95), ("FastAPI", 85), ("Docker", 85), ("Data Analysis", 85)),
        (7, 5), 4.65,
    ),
    EmployeeSpec(
        39, "Mateo Silva", "mateo.silva@diwan-tech.com", "Senior Analytics Engineer", 6, 4,
        (("Data Analysis", 95), ("SQL Optimization", 95), ("PostgreSQL", 95), ("Python", 85)),
        (7, 1), 4.55,
    ),
    EmployeeSpec(
        40, "Mahmoud Zaki", "mahmoud.zaki@diwan-tech.com", "Data Analyst", 6, 3,
        (("Data Analysis", 85), ("PostgreSQL", 85), ("SQL Optimization", 85), ("Python", 70)),
        (7,), 4.35,
    ),
    EmployeeSpec(
        41, "Hager Khaled", "hager.khaled@diwan-tech.com", "Applied AI Engineer", 6, 3,
        (("Machine Learning", 85), ("Python", 85), ("REST API", 85), ("FastAPI", 70)),
        (7, 2), 4.45,
    ),
    EmployeeSpec(
        42, "Nader Soliman", "nader.soliman@diwan-tech.com", "Database Performance Engineer", 6, 4,
        (("PostgreSQL", 95), ("SQL Optimization", 95), ("Odoo", 70), ("Docker", 70), ("Python", 70)),
        (7, 1), 4.50,
    ),
)

# Realistic task templates grouped by department so every task has authentic domain titles,
# rich technical descriptions, and matching project_tags.
TASK_TEMPLATES: dict[int, tuple[tuple[str, str, int, tuple[str, ...]], ...]] = {
    1: (
        (
            "Implement idempotent Stripe webhook processor",
            "Build idempotency-key deduplication, signature validation, and dead-letter retry queue for billing webhooks.",
            3, ("Python", "FastAPI", "PostgreSQL", "API Security"),
        ),
        (
            "Optimize multi-tenant invoice ledger query",
            "Refactor slow PostgreSQL CTE and add composite partial indexes to cut p99 latency under 120ms.",
            3, ("PostgreSQL", "SQL Optimization", "Python"),
        ),
        (
            "Add OAuth2 token introspection middleware",
            "Enforce scoped bearer token verification and rate-limit headers across public REST endpoints.",
            6, ("Python", "REST API", "API Security"),
        ),
        (
            "Build async PDF invoice export worker",
            "Move synchronous invoice generation to containerized background workers with S3 signed download URLs.",
            3, ("Python", "Docker", "REST API"),
        ),
        (
            "Design v2 webhook event replay API",
            "Expose paginated admin endpoints to inspect failed deliveries and trigger safe replay batches.",
            3, ("FastAPI", "REST API", "PostgreSQL"),
        ),
        (
            "Harden gRPC-to-REST gateway timeouts",
            "Configure circuit breakers, structured error envelopes, and distributed trace propagation.",
            3, ("Python", "Docker", "REST API"),
        ),
    ),
    2: (
        (
            "Migrate Odoo 17 accounting modules to v18",
            "Port custom journal entry hooks, reconcile widgets, and tax calculation overrides to Odoo v18 APIs.",
            1, ("Odoo", "Python", "PostgreSQL"),
        ),
        (
            "Build Odoo CRM lead scoring automation",
            "Implement server actions and scheduled cron jobs syncing CRM pipeline probability with SLA tiers.",
            1, ("Odoo", "Python", "REST API"),
        ),
        (
            "Optimize Odoo stock valuation report SQL",
            "Replace ORM N+1 loops with batched SQL queries for warehouse valuation across 120k stock moves.",
            1, ("Odoo", "PostgreSQL", "SQL Optimization"),
        ),
        (
            "Create custom Odoo OWL timesheet grid",
            "Develop interactive OWL component for weekly project timesheet approval and inline validation.",
            1, ("Odoo", "TypeScript", "REST API"),
        ),
        (
            "Integrate Odoo HR payroll with bank transfer API",
            "Add encrypted SEPA/local bank batch export with reconciliation callbacks and audit trail.",
            1, ("Odoo", "Python", "API Security"),
        ),
        (
            "Containerize Odoo multi-worker staging stack",
            "Package Odoo v18 workers, pgBouncer, and Redis session store with deterministic health checks.",
            1, ("Odoo", "Docker", "PostgreSQL"),
        ),
    ),
    3: (
        (
            "Build customer invoice timeline in Next.js",
            "Implement responsive payment history view with optimistic status updates and downloadable receipts.",
            2, ("React", "TypeScript", "REST API"),
        ),
        (
            "Implement offline sync queue in Flutter app",
            "Add SQLite local cache and conflict-resolution sync for field technicians working without signal.",
            4, ("Flutter", "REST API", "TypeScript"),
        ),
        (
            "Refactor role-based navigation shell",
            "Consolidate React route guards, keyboard shortcuts, and accessible focus traps across portal views.",
            2, ("React", "TypeScript"),
        ),
        (
            "Add biometric login to Mobile Field Force",
            "Wire FaceID/fingerprint secure enclave token refresh with fallback PIN lock screen.",
            4, ("Flutter", "API Security", "REST API"),
        ),
        (
            "Optimize portal bundle splitting and LCP",
            "Lazy-load chart modules, memoize heavy table renderers, and trim unused CSS below 180KB gzip.",
            2, ("React", "TypeScript", "Test Automation"),
        ),
        (
            "Build interactive SLA breach notification drawer",
            "Stream live ticket escalation alerts over SSE with snooze and quick-assign actions.",
            2, ("React", "TypeScript", "REST API"),
        ),
    ),
    4: (
        (
            "Roll out zero-downtime Kubernetes blue-green deploys",
            "Configure Argo Rollouts, readiness probes, and automated rollback on 5xx error budget burn.",
            5, ("Kubernetes", "Docker", "CI/CD"),
        ),
        (
            "Automate PostgreSQL point-in-time recovery drills",
            "Schedule weekly WAL restore verification into ephemeral staging clusters with Slack alerting.",
            5, ("PostgreSQL", "Docker", "CI/CD"),
        ),
        (
            "Harden container base images and SBOM signing",
            "Switch services to distroless images and enforce Cosign verification in GitHub Actions pipelines.",
            5, ("Docker", "CI/CD", "API Security"),
        ),
        (
            "Implement horizontal pod autoscaling on queue depth",
            "Wire KEDA scaled objects to worker queue metrics to handle end-of-month billing spikes.",
            5, ("Kubernetes", "Docker", "Python"),
        ),
        (
            "Build multi-region Terraform VPC peering module",
            "Standardize private subnets, NAT egress rules, and secrets rotation across staging and production.",
            5, ("Kubernetes", "CI/CD", "API Security"),
        ),
        (
            "Optimize CI test matrix parallel sharding",
            "Split pytest and Playwright suites across 6 runners with dependency caching to cut CI time by 55%.",
            5, ("CI/CD", "Docker", "Test Automation"),
        ),
    ),
    5: (
        (
            "Conduct OWASP API Top-10 audit on billing gateway",
            "Verify BOLA/BFLA authorization boundaries, rate limiting, and JWT audience checks on all routes.",
            6, ("API Security", "REST API", "Python"),
        ),
        (
            "Expand Playwright E2E suite for ERP checkout flow",
            "Add deterministic fixture seeding and visual regression checks for multi-currency orders.",
            8, ("Test Automation", "QA Testing", "TypeScript"),
        ),
        (
            "Automate regression test harness for Odoo upgrades",
            "Validate XML-RPC and JSON-RPC contract compatibility across 45 critical ERP workflows.",
            8, ("QA Testing", "Test Automation", "Odoo"),
        ),
        (
            "Implement automated SAST/DAST gate in CI",
            "Integrate Semgrep custom security rules and ZAP baseline scans into pull-request checks.",
            6, ("API Security", "CI/CD", "Docker"),
        ),
        (
            "Build load test scenario for 2,000 concurrent users",
            "Simulate peak morning check-in and dashboard traffic using Locust and capture DB lock profiles.",
            8, ("QA Testing", "Python", "PostgreSQL"),
        ),
        (
            "Verify SOC2 audit log tamper-evidence controls",
            "Test immutable append-only audit trail retention and role-change alerting end-to-end.",
            6, ("API Security", "QA Testing", "PostgreSQL"),
        ),
    ),
    6: (
        (
            "Train weekly inventory demand forecasting model",
            "Evaluate gradient-boosted time-series features against seasonal ERP sales history with backtesting.",
            7, ("Python", "Data Analysis", "PostgreSQL"),
        ),
        (
            "Build FastAPI inference service for SLA risk scoring",
            "Serve calibrated delivery-delay predictions with sub-40ms p95 latency and Prometheus metrics.",
            7, ("Python", "FastAPI", "Docker"),
        ),
        (
            "Optimize analytical warehouse materialized views",
            "Partition monthly revenue and utilization rollups with incremental refresh jobs in PostgreSQL.",
            7, ("PostgreSQL", "SQL Optimization", "Data Analysis"),
        ),
        (
            "Design executive workforce utilization KPI pipeline",
            "Aggregate timesheet, attendance, and sprint velocity feeds into clean daily cohort tables.",
            7, ("Data Analysis", "PostgreSQL", "Python"),
        ),
        (
            "Add data drift monitoring for forecasting features",
            "Compute PSI and missing-rate alerts on incoming ERP order streams before nightly model scoring.",
            7, ("Python", "Data Analysis", "Docker"),
        ),
        (
            "Tune PostgreSQL autovacuum and index bloat on analytics",
            "Audit high-churn tables, tune fillfactor, and eliminate unused indexes saving 38% storage.",
            7, ("PostgreSQL", "SQL Optimization"),
        ),
    ),
}

# ---------------------------------------------------------------------------
# Pure Deterministic Data Generator
# ---------------------------------------------------------------------------


@dataclass
class DemoDataset:
    reference_date: date
    res_company: list[tuple[Any, ...]]
    res_users: list[tuple[Any, ...]]
    resource_calendar: list[tuple[Any, ...]]
    resource_calendar_attendance: list[tuple[Any, ...]]
    resource_calendar_leaves: list[tuple[Any, ...]]
    hr_department: list[tuple[Any, ...]]
    crm_team: list[tuple[Any, ...]]
    hr_employee: list[tuple[Any, ...]]
    hr_skill_type: list[tuple[Any, ...]]
    hr_skill_level: list[tuple[Any, ...]]
    hr_skill: list[tuple[Any, ...]]
    hr_employee_skill: list[tuple[Any, ...]]
    project_project: list[tuple[Any, ...]]
    project_tags: list[tuple[Any, ...]]
    project_task: list[tuple[Any, ...]]
    project_task_user_rel: list[tuple[Any, ...]]
    project_tags_project_task_rel: list[tuple[Any, ...]]
    project_favorite_user_rel: list[tuple[Any, ...]]
    hr_leave_type: list[tuple[Any, ...]]
    hr_leave: list[tuple[Any, ...]]
    hr_attendance: list[tuple[Any, ...]]
    account_analytic_line: list[tuple[Any, ...]]

    def row_counts(self) -> dict[str, int]:
        return {
            "res_company": len(self.res_company),
            "res_users": len(self.res_users),
            "resource_calendar": len(self.resource_calendar),
            "resource_calendar_attendance": len(self.resource_calendar_attendance),
            "resource_calendar_leaves": len(self.resource_calendar_leaves),
            "hr_department": len(self.hr_department),
            "crm_team": len(self.crm_team),
            "hr_employee": len(self.hr_employee),
            "hr_skill_type": len(self.hr_skill_type),
            "hr_skill_level": len(self.hr_skill_level),
            "hr_skill": len(self.hr_skill),
            "hr_employee_skill": len(self.hr_employee_skill),
            "project_project": len(self.project_project),
            "project_tags": len(self.project_tags),
            "project_task": len(self.project_task),
            "project_task_user_rel": len(self.project_task_user_rel),
            "project_tags_project_task_rel": len(self.project_tags_project_task_rel),
            "project_favorite_user_rel": len(self.project_favorite_user_rel),
            "hr_leave_type": len(self.hr_leave_type),
            "hr_leave": len(self.hr_leave),
            "hr_attendance": len(self.hr_attendance),
            "account_analytic_line": len(self.account_analytic_line),
        }


def last_n_working_days(ref_date: date, count: int) -> list[date]:
    """Return `count` Mon-Fri working days ending on or before `ref_date`, oldest first."""
    days: list[date] = []
    cur = ref_date
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur -= timedelta(days=1)
    days.reverse()
    return days


def _next_working_day(start: date, offset_days: int) -> date:
    """Return a Mon-Fri date at least `offset_days` after `start`."""
    cur = start + timedelta(days=offset_days)
    while cur.weekday() >= 5:
        cur += timedelta(days=1)
    return cur


def _count_working_days(start: date, end: date) -> float:
    if end < start:
        return 0.0
    cur = start
    days = 0
    while cur <= end:
        if cur.weekday() < 5:
            days += 1
        cur += timedelta(days=1)
    return float(max(1, days))


def generate_demo_dataset(reference_date: date, seed: int = DEFAULT_SEED) -> DemoDataset:
    """Deterministically generate all 22 Odoo-shaped tables anchored to `reference_date`."""
    rng = random.Random(seed)
    ref_dt = datetime.combine(reference_date, dt_time(10, 0, 0))

    # 1. Company & Calendar
    res_company = [(1, "Diwan Tech Solutions", True)]
    resource_calendar = [(1, "Standard 40 hours/week (Cairo)", "Africa/Cairo", 8.0, 1, True)]

    day_names = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
    resource_calendar_attendance: list[tuple[Any, ...]] = []
    att_cal_id = 1
    for dow_idx, day_name in enumerate(day_names):
        for label, h_from, h_to, period in (
            ("Morning", 8.0, 12.0, "morning"),
            ("Lunch", 12.0, 13.0, "lunch"),
            ("Afternoon", 13.0, 17.0, "afternoon"),
        ):
            resource_calendar_attendance.append(
                (att_cal_id, 1, f"{day_name} {label}", str(dow_idx), h_from, h_to, period)
            )
            att_cal_id += 1

    # 2. Public Holidays (resource_id IS NULL)
    if reference_date.month == 12:
        ny_day = date(reference_date.year + 1, 1, 1)
        coptic_xmas = date(reference_date.year + 1, 1, 7)
    else:
        ny_day = _next_working_day(reference_date, 2)
        coptic_xmas = _next_working_day(reference_date, 8)
    resource_calendar_leaves = [
        (
            1,
            "New Year's Day",
            1,
            1,
            None,
            datetime.combine(ny_day, dt_time(0, 0, 0)),
            datetime.combine(ny_day, dt_time(23, 59, 59)),
        ),
        (
            2,
            "Coptic Christmas",
            1,
            1,
            None,
            datetime.combine(coptic_xmas, dt_time(0, 0, 0)),
            datetime.combine(coptic_xmas, dt_time(23, 59, 59)),
        ),
    ]

    # 3. Departments & Teams
    hr_department = [(d_id, name, 1, True) for d_id, name in DEPARTMENTS]
    crm_team = [(t_id, name, 1, True) for t_id, name in TEAMS]

    # 4. Users & Employees (42 active)
    res_users: list[tuple[Any, ...]] = []
    hr_employee: list[tuple[Any, ...]] = []
    for emp in EMPLOYEE_ROSTER:
        res_users.append((emp.emp_id, emp.email, True, 1))
        hire_dt = datetime.combine(
            reference_date - timedelta(days=emp.years_tenure * 365 + (emp.emp_id * 11) % 90),
            dt_time(8, 0, 0),
        )
        hr_employee.append(
            (
                emp.emp_id,
                emp.name,
                emp.email,
                emp.job_title,
                emp.dept_id,
                1,
                emp.emp_id,
                1,
                True,
                hire_dt,
            )
        )

    # 5. Skill Types (6), Skill Levels (30), Skills (24), Employee Skills (~210)
    hr_skill_type: list[tuple[Any, ...]] = []
    hr_skill_level: list[tuple[Any, ...]] = []
    hr_skill: list[tuple[Any, ...]] = []
    skill_lookup: dict[str, tuple[int, int]] = {}  # skill_name -> (skill_id, skill_type_id)
    level_lookup: dict[tuple[int, int], int] = {}  # (skill_type_id, progress) -> skill_level_id

    level_id_seq = 1
    skill_id_seq = 1
    for st_idx, (st_name, skill_names) in enumerate(SKILL_CATALOG, start=1):
        hr_skill_type.append((st_idx, st_name, True))
        for lvl_name, prog, is_default in SKILL_LEVELS:
            hr_skill_level.append((level_id_seq, st_idx, lvl_name, prog, is_default))
            level_lookup[(st_idx, prog)] = level_id_seq
            level_id_seq += 1
        for sk_name in skill_names:
            hr_skill.append((skill_id_seq, st_idx, sk_name))
            skill_lookup[sk_name] = (skill_id_seq, st_idx)
            skill_id_seq += 1

    hr_employee_skill: list[tuple[Any, ...]] = []
    emp_skill_seq = 1
    for emp in EMPLOYEE_ROSTER:
        for sk_name, prog in emp.skills:
            sk_id, st_id = skill_lookup[sk_name]
            lvl_id = level_lookup[(st_id, prog)]
            hr_employee_skill.append((emp_skill_seq, emp.emp_id, sk_id, lvl_id, st_id))
            emp_skill_seq += 1

    # 6. Projects (8), Tags (16), Project Members
    project_project: list[tuple[Any, ...]] = []
    for p_id, p_name, days_ago, days_ahead in PROJECTS:
        project_project.append(
            (
                p_id,
                p_name,
                1,
                True,
                reference_date - timedelta(days=days_ago),
                reference_date + timedelta(days=days_ahead),
            )
        )

    project_tags: list[tuple[Any, ...]] = []
    tag_lookup: dict[str, int] = {}
    for t_idx, tag_name in enumerate(PROJECT_TAGS, start=1):
        project_tags.append((t_idx, tag_name))
        tag_lookup[tag_name] = t_idx

    project_favorite_user_rel: list[tuple[Any, ...]] = []
    for emp in EMPLOYEE_ROSTER:
        for p_id in emp.projects:
            project_favorite_user_rel.append((p_id, emp.emp_id))

    # 7. Tasks (160 = 48 active + 112 done), Task Assignments, Task Tags
    # Active workload buckets across 42 employees (sums to 48 active tasks):
    # - 12 employees with 0 active tasks (very free: 40h free)
    # - 15 employees with 1 light active task (4-8h rem -> 32-36h free)  => ~64% comfortable free
    # -  9 employees with 2 medium active tasks (7-10h rem each)         => ~21% moderately busy
    # -  6 employees with 2-3 heavy active tasks (10-16h rem each)       => ~14% near-saturated
    light_emps = (1, 4, 7, 8, 12, 15, 18, 20, 22, 26, 29, 32, 36, 39, 41)  # 15 -> 15 tasks
    moderate_emps = (2, 5, 9, 14, 16, 23, 30, 33, 37)                      #  9 -> 18 tasks
    heavy_3_emps = (6, 11, 25)                                              #  3 ->  9 tasks
    heavy_2_emps = (19, 31, 38)                                             #  3 ->  6 tasks
    # Total active tasks = 15 + 18 + 9 + 6 = 48!

    active_plan: list[tuple[int, float, float]] = []  # (emp_id, alloc_h, rem_h)
    for eid in light_emps:
        alloc = float(rng.choice((6, 8, 10, 12)))
        rem = float(rng.choice((4, 6, 8)))
        active_plan.append((eid, max(alloc, rem + 2.0), rem))
    for eid in moderate_emps:
        for _ in range(2):
            alloc = float(rng.choice((12, 14, 16, 18)))
            rem = float(rng.choice((7, 8, 9, 10)))
            active_plan.append((eid, alloc, rem))
    for eid in heavy_3_emps:
        for _ in range(3):
            alloc = float(rng.choice((14, 16, 18, 20)))
            rem = float(rng.choice((10, 11, 12)))
            active_plan.append((eid, alloc, rem))
    for eid in heavy_2_emps:
        for _ in range(2):
            alloc = float(rng.choice((20, 22, 24)))
            rem = float(rng.choice((14, 15, 16)))
            active_plan.append((eid, alloc, rem))

    emp_by_id = {e.emp_id: e for e in EMPLOYEE_ROSTER}
    project_task: list[tuple[Any, ...]] = []
    project_task_user_rel: list[tuple[Any, ...]] = []
    project_tags_project_task_rel: list[tuple[Any, ...]] = []

    task_id = 1
    rel_id = 1
    dept_template_cursor: dict[int, int] = {d: 0 for d in range(1, 7)}
    emp_active_tasks: dict[int, list[tuple[int, int]]] = {}  # emp_id -> [(task_id, project_id)]

    # 7a. 48 active 01_in_progress tasks
    for idx, (eid, alloc_h, rem_h) in enumerate(active_plan):
        emp = emp_by_id[eid]
        templates = TASK_TEMPLATES[emp.dept_id]
        cur_t = dept_template_cursor[emp.dept_id]
        t_title, t_desc, proj_id, t_tags = templates[cur_t % len(templates)]
        dept_template_cursor[emp.dept_id] = cur_t + 1
        sprint_cycle = (cur_t // len(templates)) + 1
        full_title = t_title if sprint_cycle == 1 else f"{t_title} (Phase {sprint_cycle})"

        eff_h = round(max(1.0, alloc_h - rem_h), 1)
        begin_offset = rng.randint(-3, 1)
        deadline_offset = rng.randint(2, 12)
        planned_begin = datetime.combine(reference_date + timedelta(days=begin_offset), dt_time(7, 0, 0))
        deadline_dt = datetime.combine(reference_date + timedelta(days=deadline_offset), dt_time(15, 0, 0))
        created_dt = planned_begin - timedelta(days=rng.randint(1, 4))
        priority = rng.choices(("1", "2", "3"), weights=(50, 35, 15), k=1)[0]
        task_code = f"DIW-{101 + idx}"

        project_task.append(
            (
                task_id,
                full_title,
                t_desc,
                task_code,
                proj_id,
                1,
                "01_in_progress",
                priority,
                alloc_h,
                eff_h,
                rem_h,
                planned_begin,
                deadline_dt,
                None,  # date_end
                created_dt + timedelta(hours=2),  # date_assign
                ref_dt - timedelta(hours=rng.randint(2, 36)),  # date_last_stage_update
                None,  # rating_last_value
                True,
                created_dt,
                ref_dt - timedelta(hours=rng.randint(1, 24)),
            )
        )
        project_task_user_rel.append((rel_id, task_id, eid, created_dt, created_dt))
        rel_id += 1
        for tag_name in t_tags:
            if tag_name in tag_lookup:
                project_tags_project_task_rel.append((task_id, tag_lookup[tag_name]))
        emp_active_tasks.setdefault(eid, []).append((task_id, proj_id))
        task_id += 1

    # 7b. 112 completed 1_done tasks (~82% on-time = 92 tasks, ~18% late = 20 tasks)
    # 28 employees get 3 completed tasks (84) + 14 employees get 2 completed tasks (28) = 112!
    done_schedule: list[int] = []
    for emp in EMPLOYEE_ROSTER:
        count_for_emp = 3 if emp.emp_id <= 28 else 2
        done_schedule.extend([emp.emp_id] * count_for_emp)

    late_indices = set(rng.sample(range(len(done_schedule)), 20))  # exact 20/112 = 17.9% late
    emp_done_tasks: dict[int, list[tuple[int, int]]] = {}

    for idx, eid in enumerate(done_schedule):
        emp = emp_by_id[eid]
        templates = TASK_TEMPLATES[emp.dept_id]
        cur_t = dept_template_cursor[emp.dept_id]
        t_title, t_desc, proj_id, t_tags = templates[cur_t % len(templates)]
        dept_template_cursor[emp.dept_id] = cur_t + 1
        release_num = (cur_t // len(templates)) + 1
        full_title = f"{t_title} — Release {release_num}"

        alloc_h = float(rng.choice((6, 8, 10, 12, 16, 20, 24)))
        is_late = idx in late_indices
        eff_factor = rng.uniform(1.08, 1.28) if is_late else rng.uniform(0.85, 1.05)
        eff_h = round(alloc_h * eff_factor, 1)

        days_ago_deadline = rng.randint(6, 85)
        deadline_dt = datetime.combine(reference_date - timedelta(days=days_ago_deadline), dt_time(15, 0, 0))
        planned_begin = deadline_dt - timedelta(days=rng.randint(3, 8))
        if is_late:
            end_dt = deadline_dt + timedelta(days=rng.randint(1, 3), hours=rng.randint(1, 4))
            rating = round(max(3.7, min(4.3, emp.rating_base - rng.uniform(0.35, 0.75))), 2)
        else:
            end_dt = deadline_dt - timedelta(hours=rng.randint(2, 36))
            rating = round(max(3.8, min(5.0, emp.rating_base + rng.uniform(-0.25, 0.30))), 2)
        created_dt = planned_begin - timedelta(days=rng.randint(1, 3))
        priority = rng.choices(("1", "2", "3"), weights=(55, 30, 15), k=1)[0]
        task_code = f"DIW-{201 + idx}"

        project_task.append(
            (
                task_id,
                full_title,
                t_desc,
                task_code,
                proj_id,
                1,
                "1_done",
                priority,
                alloc_h,
                eff_h,
                0.0,
                planned_begin,
                deadline_dt,
                end_dt,
                created_dt + timedelta(hours=2),
                end_dt,
                rating,
                True,
                created_dt,
                end_dt,
            )
        )
        project_task_user_rel.append((rel_id, task_id, eid, created_dt, end_dt))
        rel_id += 1
        for tag_name in t_tags:
            if tag_name in tag_lookup:
                project_tags_project_task_rel.append((task_id, tag_lookup[tag_name]))
        emp_done_tasks.setdefault(eid, []).append((task_id, proj_id))
        task_id += 1

    # 8. Leave Types (3) & Leaves (8)
    hr_leave_type = [(lt_id, lt_name, 1, True) for lt_id, lt_name in LEAVE_TYPES]

    # 2 full-window approved ('validate'), 2 partial-window approved ('validate'), 4 pending ('confirm')
    # Start active approved leaves 1 day before reference_date (UTC-safe across Cairo UTC+2 midnight)
    # so `start_at <= now < end_at` holds at any hour of reference_date in both UTC and Africa/Cairo.
    active_leave_start = reference_date - timedelta(days=1)
    leave_specs: tuple[tuple[int, int, str, str, date, date], ...] = (
        # Full-window approved leaves (Rule 7 -> 409 rejection over next 7 days)
        (3, 1, "Annual Winter Vacation", "validate", active_leave_start, reference_date + timedelta(days=7)),
        (10, 1, "Family Holiday Leave", "validate", active_leave_start, reference_date + timedelta(days=7)),
        # Partial-window approved leaves (Rule 7 -> allowed for tasks extending past tomorrow)
        (17, 2, "Medical Recovery (2 Days)", "validate", active_leave_start, reference_date + timedelta(days=1)),
        (24, 3, "Short Personal Leave", "validate", active_leave_start, reference_date + timedelta(days=1)),
        # Pending leaves next week (triggers pending-leave warning)
        (5, 1, "Planned Annual Leave", "confirm", reference_date + timedelta(days=4), reference_date + timedelta(days=6)),
        (12, 3, "Personal Errands", "confirm", reference_date + timedelta(days=5), reference_date + timedelta(days=7)),
        (19, 1, "Extended Weekend Request", "confirm", reference_date + timedelta(days=4), reference_date + timedelta(days=5)),
        (26, 2, "Scheduled Dental Follow-up", "confirm", reference_date + timedelta(days=6), reference_date + timedelta(days=7)),
    )

    hr_leave: list[tuple[Any, ...]] = []
    approved_leave_ranges: dict[int, tuple[date, date]] = {}
    for l_idx, (eid, lt_id, l_name, l_state, d_from, d_to) in enumerate(leave_specs, start=1):
        hr_leave.append(
            (
                l_idx,
                eid,
                lt_id,
                l_name,
                l_state,
                datetime.combine(d_from, dt_time(6, 0, 0)),
                datetime.combine(d_to, dt_time(15, 0, 0)),
                _count_working_days(d_from, d_to),
                d_from,
                d_to,
            )
        )
        if l_state == "validate":
            approved_leave_ranges[eid] = (d_from, d_to)

    # 9. 14 Working Days of Attendance (hr_attendance)
    working_days = last_n_working_days(reference_date, 14)
    today_on_leave = {3, 10, 17, 24}          # 4 ON_LEAVE
    today_absent = {38, 39, 40, 41, 42}       # 5 NO_RECORD
    today_checked_out = {32, 33, 34, 35, 36, 37}  # 6 CHECKED_OUT
    # Remaining 27 employees -> PRESENT (checked in, check_out IS NULL)

    hr_attendance: list[tuple[Any, ...]] = []
    att_id = 1
    for day_idx, work_day in enumerate(working_days):
        is_today = day_idx == len(working_days) - 1
        for emp in EMPLOYEE_ROSTER:
            eid = emp.emp_id
            leave_rng = approved_leave_ranges.get(eid)
            if leave_rng and leave_rng[0] <= work_day <= leave_rng[1]:
                continue
            if is_today:
                if eid in today_on_leave or eid in today_absent:
                    continue
                if eid in today_checked_out:
                    in_min = rng.randint(0, 40)
                    ci = datetime.combine(work_day, dt_time(5, 30, 0)) + timedelta(minutes=in_min)
                    worked = round(rng.uniform(6.5, 7.5), 2)
                    co = ci + timedelta(minutes=round(worked * 60))
                    hr_attendance.append((att_id, eid, ci, co, worked))
                    att_id += 1
                else:
                    # Checked In Now: 08:00-09:20 Cairo = 06:00-07:20 UTC
                    in_min = rng.randint(0, 80)
                    ci = datetime.combine(work_day, dt_time(6, 0, 0)) + timedelta(minutes=in_min)
                    hr_attendance.append((att_id, eid, ci, None, None))
                    att_id += 1
            else:
                # Historical working day: ~92% attendance rate
                if rng.random() < 0.08:
                    continue
                in_min = rng.randint(0, 75)
                ci = datetime.combine(work_day, dt_time(6, 0, 0)) + timedelta(minutes=in_min)
                worked = round(rng.uniform(7.5, 9.0), 2)
                co = ci + timedelta(minutes=round(worked * 60))
                hr_attendance.append((att_id, eid, ci, co, worked))
                att_id += 1

    # 10. Timesheets (account_analytic_line): 320+ rows across the 14 working days
    account_analytic_line: list[tuple[Any, ...]] = []
    ts_id = 1
    for work_day in working_days:
        for emp in EMPLOYEE_ROSTER:
            eid = emp.emp_id
            leave_rng = approved_leave_ranges.get(eid)
            if leave_rng and leave_rng[0] <= work_day <= leave_rng[1]:
                continue
            # ~75% of active employee-days have a logged timesheet line -> ~415 rows
            if rng.random() > 0.76:
                continue
            candidate_tasks = emp_active_tasks.get(eid) or emp_done_tasks.get(eid) or []
            if not candidate_tasks:
                continue
            t_id, p_id = rng.choice(candidate_tasks)
            hrs = round(rng.choice((2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0)), 1)
            account_analytic_line.append(
                (
                    ts_id,
                    f"Sprint delivery work on task #{t_id}",
                    work_day,
                    hrs,
                    eid,
                    p_id,
                    t_id,
                    1,
                )
            )
            ts_id += 1

    return DemoDataset(
        reference_date=reference_date,
        res_company=res_company,
        res_users=res_users,
        resource_calendar=resource_calendar,
        resource_calendar_attendance=resource_calendar_attendance,
        resource_calendar_leaves=resource_calendar_leaves,
        hr_department=hr_department,
        crm_team=crm_team,
        hr_employee=hr_employee,
        hr_skill_type=hr_skill_type,
        hr_skill_level=hr_skill_level,
        hr_skill=hr_skill,
        hr_employee_skill=hr_employee_skill,
        project_project=project_project,
        project_tags=project_tags,
        project_task=project_task,
        project_task_user_rel=project_task_user_rel,
        project_tags_project_task_rel=project_tags_project_task_rel,
        project_favorite_user_rel=project_favorite_user_rel,
        hr_leave_type=hr_leave_type,
        hr_leave=hr_leave,
        hr_attendance=hr_attendance,
        account_analytic_line=account_analytic_line,
    )


# ---------------------------------------------------------------------------
# Fast PostgreSQL Batch Loader (COPY FROM STDIN)
# ---------------------------------------------------------------------------

TABLE_COLUMNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("res_company", ("id", "name", "active")),
    ("res_users", ("id", "login", "active", "company_id")),
    ("resource_calendar", ("id", "name", "tz", "hours_per_day", "company_id", "active")),
    (
        "resource_calendar_attendance",
        ("id", "calendar_id", "name", "dayofweek", "hour_from", "hour_to", "day_period"),
    ),
    (
        "resource_calendar_leaves",
        ("id", "name", "calendar_id", "company_id", "resource_id", "date_from", "date_to"),
    ),
    ("hr_department", ("id", "name", "company_id", "active")),
    ("crm_team", ("id", "name", "company_id", "active")),
    (
        "hr_employee",
        (
            "id",
            "name",
            "work_email",
            "job_title",
            "department_id",
            "company_id",
            "user_id",
            "resource_calendar_id",
            "active",
            "create_date",
        ),
    ),
    ("hr_skill_type", ("id", "name", "active")),
    ("hr_skill_level", ("id", "skill_type_id", "name", "level_progress", "default_level")),
    ("hr_skill", ("id", "skill_type_id", "name")),
    ("hr_employee_skill", ("id", "employee_id", "skill_id", "skill_level_id", "skill_type_id")),
    ("project_project", ("id", "name", "company_id", "active", "date_start", "date")),
    ("project_tags", ("id", "name")),
    (
        "project_task",
        (
            "id",
            "name",
            "description",
            "task_code",
            "project_id",
            "company_id",
            "state",
            "priority",
            "allocated_hours",
            "effective_hours",
            "remaining_hours",
            "planned_date_begin",
            "date_deadline",
            "date_end",
            "date_assign",
            "date_last_stage_update",
            "rating_last_value",
            "active",
            "create_date",
            "write_date",
        ),
    ),
    ("project_task_user_rel", ("id", "task_id", "user_id", "create_date", "write_date")),
    ("project_tags_project_task_rel", ("project_task_id", "project_tags_id")),
    ("project_favorite_user_rel", ("project_id", "user_id")),
    ("hr_leave_type", ("id", "name", "company_id", "active")),
    (
        "hr_leave",
        (
            "id",
            "employee_id",
            "holiday_status_id",
            "name",
            "state",
            "date_from",
            "date_to",
            "number_of_days",
            "request_date_from",
            "request_date_to",
        ),
    ),
    ("hr_attendance", ("id", "employee_id", "check_in", "check_out", "worked_hours")),
    (
        "account_analytic_line",
        ("id", "name", "date", "unit_amount", "employee_id", "project_id", "task_id", "company_id"),
    ),
)


def seed_database(
    database_url: str,
    reference_date: date,
    *,
    reset: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, int]:
    """Create Diwan-style Odoo tables and bulk-load deterministic demo data via COPY."""
    norm_url = normalize_database_url(database_url)
    dataset = generate_demo_dataset(reference_date, seed=seed)

    with psycopg.connect(norm_url) as conn:
        with conn.cursor() as cur:
            if reset:
                drop_stmt = "DROP TABLE IF EXISTS " + ", ".join(SCHEMA_TABLES_DROP_ORDER) + " CASCADE;"
                cur.execute(drop_stmt)

            cur.execute(CREATE_SCHEMA_SQL)

            if not reset:
                # Guard against double-seeding when --reset is not passed.
                cur.execute("SELECT COUNT(*) FROM hr_employee;")
                existing = cur.fetchone()
                if existing and existing[0] > 0:
                    raise RuntimeError(
                        f"Target database already contains {existing[0]} hr_employee rows. "
                        "Re-run with --reset to drop and recreate all demo tables cleanly."
                    )

            # Bulk COPY each table in parent-first dependency order (1 round-trip per table).
            for table_name, columns in TABLE_COLUMNS:
                rows: list[tuple[Any, ...]] = getattr(dataset, table_name)
                if not rows:
                    continue
                col_list = ", ".join(columns)
                with cur.copy(f"COPY {table_name} ({col_list}) FROM STDIN") as copy:
                    for row in rows:
                        copy.write_row(row)

            # Sync SERIAL sequences so subsequent SprintMatch AI writes (assign/reassign) get fresh IDs.
            sync_sql = "\n".join(
                f"SELECT setval(pg_get_serial_sequence('{tbl}', 'id'), "
                f"COALESCE((SELECT MAX(id) FROM {tbl}), 1), true);"
                for tbl in SERIAL_ID_TABLES
            )
            cur.execute(sync_sql)
        conn.commit()

        # Refresh planner statistics so pg_class.reltuples / pg_stat_user_tables are accurate.
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("ANALYZE;")

    return dataset.row_counts()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed a Neon/PostgreSQL database with Diwan-style Odoo ERP schema & demo data."
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="PostgreSQL connection URL (defaults to NEON_DATABASE_URL or DATABASE_URL env var).",
    )
    parser.add_argument(
        "--reference-date",
        default=None,
        help="Anchor date YYYY-MM-DD for attendance, leaves, and task deadlines (default: today).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate all Diwan-style demo tables before seeding.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ref_date = date.fromisoformat(args.reference_date) if args.reference_date else date.today()
    db_url = resolve_database_url(args.database_url)
    masked = mask_database_url(db_url)

    t0 = time.perf_counter()
    print(f"Seeding Diwan-style Odoo schema into {masked} (reference_date={ref_date}, reset={args.reset})...")
    counts = seed_database(db_url, ref_date, reset=args.reset)
    elapsed = time.perf_counter() - t0

    total_rows = sum(counts.values())
    print(f"Seeded {len(counts)} tables ({total_rows} total rows) in {elapsed:.2f}s:")
    for table_name, count in counts.items():
        print(f"  - {table_name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
