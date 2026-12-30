"""Non-destructive, additive, idempotent demo data seeder for live Odoo (`diwan`) database.

Populates current demo evidence anchored to a reference date (default: 2026-12-30) across:
- hr_employee (backfill NULL job_title and department_id on active employees)
- hr_skill_type, hr_skill_level, hr_skill, hr_employee_skill
- resource_calendar_leaves (company public holidays with resource_id IS NULL)
- hr_leave (approved and pending leaves overlapping reference_date..+9d)
- hr_attendance (last 14 working days Mon-Fri with realistic today presence mix)
- project_task (quantify open 01_in_progress tasks + rate/date recent 1_done tasks)
- account_analytic_line (recent Dec 2026 timesheets aligned with attendance & tasks)

Usage:
    python scripts/seed_diwan_demo.py [--reference-date 2026-12-30]
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.engine.url import make_url

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE_DATE = date(2026, 12, 30)
SEED = 20261230

# Skill catalog aligned with diwan's Odoo/ERP, Backend, Frontend, Mobile, Data, DevOps, QA, and PMO projects.
SKILL_TYPES: dict[str, tuple[str, ...]] = {
    "Backend & ERP": (
        "Python",
        "Odoo",
        "REST API",
        "CRM & Sales Workflows",
        "ERP Implementation",
    ),
    "Frontend & Mobile": (
        "JavaScript",
        "React",
        "Flutter",
        "Odoo OWL",
    ),
    "Database & Data": (
        "PostgreSQL",
        "Data Analysis",
        "SQL Optimization",
    ),
    "DevOps & Security": (
        "Docker",
        "API Security",
        "DevOps",
        "CI/CD",
    ),
    "QA & Delivery": (
        "QA Testing",
        "Test Automation",
        "Project Management",
        "Agile Delivery",
    ),
}

SKILL_LEVELS: tuple[tuple[str, int, bool], ...] = (
    ("Beginner", 25, False),
    ("Elementary", 50, False),
    ("Intermediate", 70, True),
    ("Advanced", 85, False),
    ("Expert", 95, False),
)


@dataclass(frozen=True)
class RoleProfile:
    job_title: str
    default_dept_id: int
    skills: tuple[tuple[str, int], ...]  # (skill_name, level_progress)
    rating_base: float  # base 5-star rating center for done-task backfill


# Archetypes with genuine cross-team skill overlap (e.g. Python + PostgreSQL + REST API + Docker + API Security).
ARCHETYPES: dict[str, RoleProfile] = {
    "odoo_senior": RoleProfile(
        job_title="Senior Odoo Developer",
        default_dept_id=4,
        skills=(
            ("Odoo", 95),
            ("Python", 95),
            ("PostgreSQL", 85),
            ("REST API", 85),
            ("Docker", 70),
            ("API Security", 70),
        ),
        rating_base=4.65,
    ),
    "odoo_dev": RoleProfile(
        job_title="Odoo Developer",
        default_dept_id=11,
        skills=(
            ("Odoo", 85),
            ("Python", 85),
            ("PostgreSQL", 70),
            ("ERP Implementation", 85),
            ("Odoo OWL", 70),
        ),
        rating_base=4.35,
    ),
    "backend_senior": RoleProfile(
        job_title="Senior Backend Engineer",
        default_dept_id=4,
        skills=(
            ("Python", 95),
            ("PostgreSQL", 85),
            ("REST API", 95),
            ("Docker", 85),
            ("API Security", 85),
            ("SQL Optimization", 85),
        ),
        rating_base=4.60,
    ),
    "backend": RoleProfile(
        job_title="Backend Engineer",
        default_dept_id=4,
        skills=(
            ("Python", 85),
            ("PostgreSQL", 70),
            ("REST API", 85),
            ("Docker", 70),
            ("Odoo", 70),
        ),
        rating_base=4.25,
    ),
    "frontend": RoleProfile(
        job_title="Frontend Engineer",
        default_dept_id=4,
        skills=(
            ("JavaScript", 85),
            ("React", 85),
            ("Odoo OWL", 85),
            ("REST API", 70),
        ),
        rating_base=4.30,
    ),
    "mobile": RoleProfile(
        job_title="Mobile Developer",
        default_dept_id=4,
        skills=(
            ("Flutter", 85),
            ("JavaScript", 70),
            ("REST API", 85),
            ("QA Testing", 70),
        ),
        rating_base=4.30,
    ),
    "devops": RoleProfile(
        job_title="DevOps Engineer",
        default_dept_id=10,
        skills=(
            ("Docker", 95),
            ("DevOps", 95),
            ("CI/CD", 85),
            ("API Security", 85),
            ("Python", 70),
            ("PostgreSQL", 70),
        ),
        rating_base=4.50,
    ),
    "security": RoleProfile(
        job_title="AI & Security Engineer",
        default_dept_id=12,
        skills=(
            ("API Security", 95),
            ("Python", 85),
            ("Docker", 85),
            ("DevOps", 70),
            ("Data Analysis", 85),
        ),
        rating_base=4.60,
    ),
    "qa": RoleProfile(
        job_title="QA Engineer",
        default_dept_id=8,
        skills=(
            ("QA Testing", 95),
            ("Test Automation", 85),
            ("REST API", 70),
            ("SQL Optimization", 70),
        ),
        rating_base=4.40,
    ),
    "data": RoleProfile(
        job_title="Data Analyst",
        default_dept_id=9,
        skills=(
            ("Data Analysis", 95),
            ("Python", 85),
            ("PostgreSQL", 85),
            ("SQL Optimization", 85),
        ),
        rating_base=4.40,
    ),
    "erp_consultant": RoleProfile(
        job_title="ERP Functional Consultant",
        default_dept_id=11,
        skills=(
            ("ERP Implementation", 95),
            ("Odoo", 85),
            ("CRM & Sales Workflows", 95),
            ("Data Analysis", 70),
            ("Project Management", 70),
        ),
        rating_base=4.35,
    ),
    "pmo": RoleProfile(
        job_title="Project Manager",
        default_dept_id=5,
        skills=(
            ("Project Management", 95),
            ("Agile Delivery", 85),
            ("CRM & Sales Workflows", 85),
            ("ERP Implementation", 70),
        ),
        rating_base=4.45,
    ),
    "admin": RoleProfile(
        job_title="System Administrator",
        default_dept_id=1,
        skills=(
            ("Odoo", 85),
            ("DevOps", 85),
            ("PostgreSQL", 70),
            ("Docker", 70),
        ),
        rating_base=4.40,
    ),
}

# Explicit archetype mapping for notable active employees in diwan.
EMPLOYEE_ARCHETYPE_OVERRIDES: dict[int, str] = {
    1: "admin",
    2: "odoo_senior",
    7: "odoo_senior",
    8: "backend_senior",
    12: "odoo_senior",
    29: "odoo_dev",
    46: "pmo",
    48: "backend",
    49: "backend_senior",
    50: "odoo_senior",  # Ahmed Farouk
    52: "backend",
    53: "devops",
    57: "pmo",
    58: "odoo_senior",  # Eng.Yasser
    63: "frontend",
    67: "backend_senior",
    72: "qa",
    73: "pmo",
    74: "frontend",
    75: "odoo_senior",
    82: "security",
}

FALLBACK_ARCHETYPE_CYCLE: tuple[str, ...] = (
    "backend",
    "odoo_dev",
    "frontend",
    "qa",
    "data",
    "mobile",
    "devops",
    "erp_consultant",
    "backend_senior",
    "pmo",
)

# Priority active developers guaranteed to be Checked In today (unless overridden by leave).
PRIORITY_CHECKED_IN_IDS: tuple[int, ...] = (
    50,  # Ahmed Farouk
    58,  # Eng.Yasser
    12,  # Mohamed Hossam
    49,  # Ahmed Bayoumi
    52,  # Ahmed Samir
    7,   # merna hesham
    8,   # heba ahmed
    29,  # Esraa Alaa
    67,  # Omar Hossam
    75,  # Youssef Wahbi
    82,  # Aya ali
    53,  # Ahmed Shatla
    2,   # Khaled
    74,  # Toka Hossam
    63,  # Manar
    46,  # Esraa Mostafa
)


def resolve_database_url(cli_url: str | None = None) -> str:
    if cli_url:
        return cli_url
    env_url = os.environ.get("DATABASE_URL")
    if env_url:
        return env_url
    dotenv_map = dotenv_values(ROOT / ".env")
    url = dotenv_map.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL not found in environment or .env")
    return str(url)


def mask_url_for_log(raw_url: str) -> str:
    u = make_url(raw_url)
    return f"{u.host}:{u.port}/{u.database}"


def last_n_working_days(ref_date: date, count: int) -> list[date]:
    """Return `count` Mon-Fri working dates ending on or before `ref_date`, oldest first."""
    days: list[date] = []
    cur = ref_date
    while len(days) < count:
        if cur.weekday() in (0, 1, 2, 3, 4):
            days.append(cur)
        cur -= timedelta(days=1)
    days.reverse()
    return days


TITLE_TO_ARCHETYPE: dict[str, RoleProfile] = {
    p.job_title.casefold(): p for p in ARCHETYPES.values()
}


def _pick_archetype(
    emp_id: int, name: str, dept_id: int | None, existing_title: str | None, idx: int
) -> RoleProfile:
    if emp_id in EMPLOYEE_ARCHETYPE_OVERRIDES:
        return ARCHETYPES[EMPLOYEE_ARCHETYPE_OVERRIDES[emp_id]]
    if existing_title:
        matched = TITLE_TO_ARCHETYPE.get(existing_title.strip().casefold())
        if matched is not None:
            return matched
    low_name = (name or "").lower()
    low_title = (existing_title or "").lower()
    if "pmo" in low_name or dept_id == 5:
        return ARCHETYPES["pmo"]
    if "security" in low_title or dept_id == 12:
        return ARCHETYPES["security"]
    if dept_id == 8:
        return ARCHETYPES["qa"]
    if dept_id == 9:
        return ARCHETYPES["data"]
    if dept_id == 10:
        return ARCHETYPES["devops"]
    if dept_id == 11:
        return ARCHETYPES["erp_consultant"]
    if dept_id == 4:
        return ARCHETYPES[("backend", "odoo_dev", "frontend", "mobile")[idx % 4]]
    return ARCHETYPES[FALLBACK_ARCHETYPE_CYCLE[idx % len(FALLBACK_ARCHETYPE_CYCLE)]]


def _backfill_employees(conn: Connection, active_emps: list[dict[str, Any]]) -> dict[str, int]:
    valid_depts = {
        int(r[0]) for r in conn.execute(text("SELECT id FROM hr_department")).fetchall()
    }
    fallback_dept = 4 if 4 in valid_depts else (min(valid_depts) if valid_depts else None)

    titles_updated = 0
    depts_updated = 0
    for idx, emp in enumerate(active_emps):
        profile = _pick_archetype(
            emp["id"], emp["name"], emp["department_id"], emp["job_title"], idx
        )
        emp["profile"] = profile
        if not emp["job_title"] or not str(emp["job_title"]).strip():
            res = conn.execute(
                text(
                    "UPDATE hr_employee SET job_title = :title "
                    "WHERE id = :eid AND (job_title IS NULL OR btrim(job_title) = '')"
                ),
                {"title": profile.job_title, "eid": emp["id"]},
            )
            if res.rowcount:
                titles_updated += res.rowcount
                emp["job_title"] = profile.job_title
        if emp["department_id"] is None and fallback_dept is not None:
            target_dept = profile.default_dept_id if profile.default_dept_id in valid_depts else fallback_dept
            res = conn.execute(
                text(
                    "UPDATE hr_employee SET department_id = :dept "
                    "WHERE id = :eid AND department_id IS NULL"
                ),
                {"dept": target_dept, "eid": emp["id"]},
            )
            if res.rowcount:
                depts_updated += res.rowcount
                emp["department_id"] = target_dept

    return {"job_titles_filled": titles_updated, "departments_filled": depts_updated}


def _seed_skills(conn: Connection, active_emps: list[dict[str, Any]]) -> dict[str, int]:
    now_ts = datetime(2026, 12, 30, 8, 0, 0)
    type_ids: dict[str, int] = {}
    types_inserted = 0
    for type_name in SKILL_TYPES:
        row = conn.execute(
            text("SELECT id FROM hr_skill_type WHERE name = :name ORDER BY id LIMIT 1"),
            {"name": type_name},
        ).fetchone()
        if row:
            type_ids[type_name] = int(row[0])
        else:
            new_id = conn.execute(
                text(
                    "INSERT INTO hr_skill_type (name, create_uid, write_uid, create_date, write_date) "
                    "VALUES (:name, 2, 2, :ts, :ts) RETURNING id"
                ),
                {"name": type_name, "ts": now_ts},
            ).scalar_one()
            type_ids[type_name] = int(new_id)
            types_inserted += 1

    # Proficiency levels per skill type: (type_id, level_progress) -> level_id
    level_ids: dict[tuple[int, int], int] = {}
    levels_inserted = 0
    for _type_name, tid in type_ids.items():
        for lvl_name, progress, is_default in SKILL_LEVELS:
            row = conn.execute(
                text(
                    "SELECT id FROM hr_skill_level "
                    "WHERE skill_type_id = :tid AND (name = :name OR level_progress = :prog) "
                    "ORDER BY id LIMIT 1"
                ),
                {"tid": tid, "name": lvl_name, "prog": progress},
            ).fetchone()
            if row:
                level_ids[(tid, progress)] = int(row[0])
            else:
                new_id = conn.execute(
                    text(
                        "INSERT INTO hr_skill_level "
                        "(skill_type_id, name, level_progress, default_level, create_uid, write_uid, create_date, write_date) "
                        "VALUES (:tid, :name, :prog, :is_def, 2, 2, :ts, :ts) RETURNING id"
                    ),
                    {
                        "tid": tid,
                        "name": lvl_name,
                        "prog": progress,
                        "is_def": is_default,
                        "ts": now_ts,
                    },
                ).scalar_one()
                level_ids[(tid, progress)] = int(new_id)
                levels_inserted += 1

    # Skills catalog: skill_name -> (skill_id, skill_type_id)
    skill_map: dict[str, tuple[int, int]] = {}
    skills_inserted = 0
    seq = 10
    for type_name, skill_names in SKILL_TYPES.items():
        tid = type_ids[type_name]
        for sname in skill_names:
            row = conn.execute(
                text(
                    "SELECT id, skill_type_id FROM hr_skill "
                    "WHERE skill_type_id = :tid AND name = :name ORDER BY id LIMIT 1"
                ),
                {"tid": tid, "name": sname},
            ).fetchone()
            if row:
                skill_map[sname] = (int(row[0]), int(row[1]))
            else:
                new_id = conn.execute(
                    text(
                        "INSERT INTO hr_skill "
                        "(skill_type_id, name, sequence, create_uid, write_uid, create_date, write_date) "
                        "VALUES (:tid, :name, :seq, 2, 2, :ts, :ts) RETURNING id"
                    ),
                    {"tid": tid, "name": sname, "seq": seq, "ts": now_ts},
                ).scalar_one()
                skill_map[sname] = (int(new_id), tid)
                skills_inserted += 1
            seq += 1

    # Assign 3-6 skills per active employee based on role profile + small deterministic variation
    valid_progresses = [25, 50, 70, 85, 95]
    emp_skills_inserted = 0
    for emp in active_emps:
        profile: RoleProfile = emp["profile"]
        rng = random.Random(f"{SEED}:skills:{emp['id']}")
        for skill_name, base_progress in profile.skills:
            if skill_name not in skill_map:
                continue
            sid, tid = skill_map[skill_name]
            # Slight realistic variation per employee (except top priority devs keep full profile)
            if emp["id"] in (50, 58, 12, 49, 82):
                chosen_prog = base_progress
            else:
                base_idx = valid_progresses.index(base_progress)
                shift = rng.choice([-1, 0, 0, 0])
                chosen_prog = valid_progresses[max(1, min(len(valid_progresses) - 1, base_idx + shift))]
            lvl_id = level_ids[(tid, chosen_prog)]
            res = conn.execute(
                text(
                    "INSERT INTO hr_employee_skill "
                    "(employee_id, skill_id, skill_level_id, skill_type_id, create_uid, write_uid, create_date, write_date) "
                    "VALUES (:eid, :sid, :lid, :tid, 2, 2, :ts, :ts) "
                    "ON CONFLICT (employee_id, skill_id) DO NOTHING"
                ),
                {"eid": emp["id"], "sid": sid, "lid": lvl_id, "tid": tid, "ts": now_ts},
            )
            if res.rowcount:
                emp_skills_inserted += res.rowcount

    return {
        "skill_types_inserted": types_inserted,
        "skill_levels_inserted": levels_inserted,
        "skills_inserted": skills_inserted,
        "employee_skills_inserted": emp_skills_inserted,
    }


def _seed_public_holidays(conn: Connection, ref_date: date) -> int:
    now_ts = datetime.combine(ref_date, time(8, 0))
    if ref_date == date(2026, 12, 30):
        holidays = [
            ("New Year's Day", date(2027, 1, 1)),
            ("Coptic Christmas", date(2027, 1, 7)),
        ]
    else:
        holidays = [
            ("New Year's Day", ref_date + timedelta(days=2)),
            ("Coptic Christmas", ref_date + timedelta(days=8)),
        ]

    inserted = 0
    for name, hday in holidays:
        exists = conn.execute(
            text(
                "SELECT 1 FROM resource_calendar_leaves "
                "WHERE resource_id IS NULL AND name = :name AND date_from::date = :day LIMIT 1"
            ),
            {"name": name, "day": hday},
        ).fetchone()
        if exists:
            continue
        conn.execute(
            text(
                "INSERT INTO resource_calendar_leaves "
                "(name, calendar_id, company_id, resource_id, time_type, date_from, date_to, "
                " create_uid, write_uid, create_date, write_date) "
                "VALUES (:name, 1, 1, NULL, 'leave', :d_from, :d_to, 2, 2, :ts, :ts)"
            ),
            {
                "name": name,
                "d_from": datetime.combine(hday, time(0, 0, 0)),
                "d_to": datetime.combine(hday, time(23, 59, 59)),
                "ts": now_ts,
            },
        )
        inserted += 1
    return inserted


def _seed_leaves(
    conn: Connection, active_emps: list[dict[str, Any]], ref_date: date
) -> tuple[int, set[int]]:
    """Insert 6 realistic leaves overlapping ref_date..ref_date+9d; return (inserted, approved_today_emp_ids)."""
    emp_by_id = {e["id"]: e for e in active_emps}
    valid_leave_types = {
        int(r[0]) for r in conn.execute(text("SELECT id FROM hr_leave_type")).fetchall()
    }

    def _lt(preferred: int) -> int:
        return preferred if preferred in valid_leave_types else min(valid_leave_types)

    # Pick deterministic active employees excluding key checked-in devs and admin.
    protected = {1, 50, 58, 12, 49, 7, 8, 29, 67, 75, 82}
    non_protected = [e["id"] for e in active_emps if e["id"] not in protected]

    def _pick_id(preferred: int, fallback_idx: int) -> int:
        if preferred in emp_by_id:
            return preferred
        return non_protected[fallback_idx % len(non_protected)]

    # 4 approved ('validate') leaves covering today (ref_date) + 2 pending ('confirm') leaves overlapping Jan 4-8.
    leave_specs: list[tuple[int, int, str, date, date, str]] = [
        (
            _pick_id(14, 0),
            _lt(1),
            "validate",
            ref_date - timedelta(days=1),
            ref_date + timedelta(days=5),
            "Annual year-end leave",
        ),
        (
            _pick_id(26, 1),
            _lt(2),
            "validate",
            ref_date,
            ref_date + timedelta(days=1),
            "Medical rest leave",
        ),
        (
            _pick_id(60, 2),
            _lt(1),
            "validate",
            ref_date - timedelta(days=2),
            ref_date + timedelta(days=2),
            "Family travel leave",
        ),
        (
            _pick_id(72, 3),
            _lt(3),
            "validate",
            ref_date,
            ref_date + timedelta(days=3),
            "Compensatory time off",
        ),
        (
            _pick_id(52, 4),
            _lt(1),
            "confirm",
            ref_date + timedelta(days=5),
            ref_date + timedelta(days=7),
            "Pending January leave request",
        ),
        (
            _pick_id(63, 5),
            _lt(1),
            "confirm",
            ref_date + timedelta(days=6),
            ref_date + timedelta(days=9),
            "Pending annual leave request",
        ),
    ]

    now_ts = datetime.combine(ref_date, time(8, 0))
    inserted = 0
    approved_today: set[int] = set()
    for emp_id, status_id, state, d_start, d_end, reason in leave_specs:
        emp = emp_by_id[emp_id]
        if state == "validate" and d_start <= ref_date <= d_end:
            approved_today.add(emp_id)
        exists = conn.execute(
            text(
                "SELECT 1 FROM hr_leave "
                "WHERE employee_id = :eid AND date_from::date = :ds AND date_to::date = :de AND state = :st "
                "LIMIT 1"
            ),
            {"eid": emp_id, "ds": d_start, "de": d_end, "st": state},
        ).fetchone()
        if exists:
            continue
        days_count = float((d_end - d_start).days + 1)
        hours_count = days_count * 8.0
        conn.execute(
            text(
                "INSERT INTO hr_leave "
                "(employee_id, user_id, department_id, holiday_status_id, holiday_type, state, "
                " company_id, employee_company_id, resource_calendar_id, active, "
                " date_from, date_to, request_date_from, request_date_to, "
                " number_of_days, number_of_hours, duration_display, private_name, "
                " create_uid, write_uid, create_date, write_date) "
                "VALUES "
                "(:eid, :uid, :dept, :hsid, 'employee', :state, "
                " 1, 1, 1, true, "
                " :dt_from, :dt_to, :req_from, :req_to, "
                " :ndays, :nhours, :dur, :pname, "
                " 2, 2, :ts, :ts)"
            ),
            {
                "eid": emp_id,
                "uid": emp["user_id"],
                "dept": emp["department_id"],
                "hsid": status_id,
                "state": state,
                "dt_from": datetime.combine(d_start, time(6, 0, 0)),
                "dt_to": datetime.combine(d_end, time(15, 0, 0)),
                "req_from": d_start,
                "req_to": d_end,
                "ndays": days_count,
                "nhours": hours_count,
                "dur": f"{int(days_count)} days",
                "pname": reason,
                "ts": now_ts,
            },
        )
        inserted += 1

    # Also include any pre-existing approved leaves covering ref_date.
    rows = conn.execute(
        text(
            "SELECT DISTINCT employee_id FROM hr_leave "
            "WHERE state = 'validate' AND employee_id IS NOT NULL "
            "  AND date_from::date <= :d AND date_to::date >= :d"
        ),
        {"d": ref_date},
    ).fetchall()
    for r in rows:
        approved_today.add(int(r[0]))

    return inserted, approved_today


def _seed_attendance(
    conn: Connection,
    active_emps: list[dict[str, Any]],
    ref_date: date,
    approved_today: set[int],
) -> dict[str, int]:
    work_days = last_n_working_days(ref_date, 14)
    first_day = work_days[0]

    # Load existing attendance (employee_id, date) pairs in the window for idempotency.
    existing_pairs = {
        (int(r[0]), r[1])
        for r in conn.execute(
            text(
                "SELECT employee_id, check_in::date FROM hr_attendance "
                "WHERE check_in::date >= :first_day AND check_in::date <= :last_day"
            ),
            {"first_day": first_day, "last_day": ref_date},
        ).fetchall()
    }

    # Load all approved leave intervals overlapping the 14-day window.
    leave_rows = conn.execute(
        text(
            "SELECT employee_id, date_from::date, date_to::date FROM hr_leave "
            "WHERE state = 'validate' AND employee_id IS NOT NULL "
            "  AND date_to::date >= :first_day AND date_from::date <= :last_day"
        ),
        {"first_day": first_day, "last_day": ref_date},
    ).fetchall()
    approved_leave_days: set[tuple[int, date]] = set()
    for emp_id, ds, de in leave_rows:
        cur = max(ds, first_day)
        end = min(de, ref_date)
        while cur <= end:
            approved_leave_days.add((int(emp_id), cur))
            cur += timedelta(days=1)

    # Partition active employees deterministically for TODAY (ref_date):
    # ~65% Checked In (40-41), ~15% Checked Out (9-10), ~8% On Leave (4), ~12% Absent/Not Checked In (7-8).
    all_ids = [e["id"] for e in active_emps]
    eligible = [eid for eid in all_ids if eid not in approved_today]
    n_total = len(all_ids)
    target_checked_in = round(n_total * 0.65)
    target_checked_out = round(n_total * 0.15)

    priority_set = [eid for eid in PRIORITY_CHECKED_IN_IDS if eid in eligible]
    remaining = [eid for eid in eligible if eid not in set(priority_set)]
    rng_part = random.Random(f"{SEED}:today_partition")
    rng_part.shuffle(remaining)

    need_more_in = max(0, target_checked_in - len(priority_set))
    checked_in_today = set(priority_set + remaining[:need_more_in])
    checked_out_today = set(remaining[need_more_in : need_more_in + target_checked_out])
    absent_today = set(remaining[need_more_in + target_checked_out :])

    now_ts = datetime.combine(ref_date, time(8, 0))
    inserted_past = 0
    inserted_today_in = 0
    inserted_today_out = 0

    for emp in active_emps:
        eid = emp["id"]
        for day in work_days:
            if (eid, day) in existing_pairs or (eid, day) in approved_leave_days:
                continue
            rng = random.Random(f"{SEED}:att:{eid}:{day.isoformat()}")
            if day == ref_date:
                if eid in approved_today or eid in absent_today:
                    continue
                if eid in checked_in_today:
                    # 08:00-09:30 Cairo = 06:00-07:30 UTC, check_out = NULL
                    in_mins = rng.randint(0, 90)
                    cin = datetime.combine(day, time(6, 0)) + timedelta(minutes=in_mins)
                    conn.execute(
                        text(
                            "INSERT INTO hr_attendance "
                            "(employee_id, check_in, check_out, worked_hours, in_mode, out_mode, "
                            " create_uid, write_uid, create_date, write_date) "
                            "VALUES (:eid, :cin, NULL, 0.0, 'systray', NULL, 2, 2, :ts, :ts)"
                        ),
                        {"eid": eid, "cin": cin, "ts": now_ts},
                    )
                    inserted_today_in += 1
                    existing_pairs.add((eid, day))
                elif eid in checked_out_today:
                    # 07:30-08:00 Cairo (05:30-06:00 UTC) -> 11:30-12:00 Cairo (09:30-10:00 UTC)
                    cin = datetime.combine(day, time(5, 30)) + timedelta(minutes=rng.randint(0, 30))
                    cout = datetime.combine(day, time(9, 30)) + timedelta(minutes=rng.randint(0, 30))
                    worked = round((cout - cin).total_seconds() / 3600.0, 2)
                    conn.execute(
                        text(
                            "INSERT INTO hr_attendance "
                            "(employee_id, check_in, check_out, worked_hours, in_mode, out_mode, "
                            " create_uid, write_uid, create_date, write_date) "
                            "VALUES (:eid, :cin, :cout, :wh, 'systray', 'systray', 2, 2, :ts, :ts)"
                        ),
                        {"eid": eid, "cin": cin, "cout": cout, "wh": worked, "ts": now_ts},
                    )
                    inserted_today_out += 1
                    existing_pairs.add((eid, day))
            else:
                # Past working day: ~6% realistic occasional absence
                if rng.random() < 0.06:
                    continue
                cin = datetime.combine(day, time(6, 0)) + timedelta(minutes=rng.randint(0, 85))
                cout = datetime.combine(day, time(14, 15)) + timedelta(minutes=rng.randint(0, 90))
                worked = round((cout - cin).total_seconds() / 3600.0, 2)
                conn.execute(
                    text(
                        "INSERT INTO hr_attendance "
                        "(employee_id, check_in, check_out, worked_hours, in_mode, out_mode, "
                        " create_uid, write_uid, create_date, write_date) "
                        "VALUES (:eid, :cin, :cout, :wh, 'systray', 'systray', 2, 2, :ts, :ts)"
                    ),
                    {"eid": eid, "cin": cin, "cout": cout, "wh": worked, "ts": now_ts},
                )
                inserted_past += 1
                existing_pairs.add((eid, day))

    return {
        "attendance_inserted_past": inserted_past,
        "attendance_inserted_today_checked_in": inserted_today_in,
        "attendance_inserted_today_checked_out": inserted_today_out,
        "today_target_checked_in": len(checked_in_today),
        "today_target_checked_out": len(checked_out_today),
        "today_target_on_leave": len(approved_today),
        "today_target_absent": len(absent_today),
    }


def _round_robin_pick(by_emp: dict[int, list[dict[str, Any]]], limit: int) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    seen_task_ids: set[int] = set()
    # Prioritize key devs first, then all remaining employees in deterministic ID order.
    ordered_eids = [eid for eid in PRIORITY_CHECKED_IN_IDS if eid in by_emp]
    ordered_eids.extend(sorted(eid for eid in by_emp if eid not in set(ordered_eids)))
    queues = {eid: list(by_emp[eid]) for eid in ordered_eids}
    while len(picked) < limit:
        progressed = False
        for eid in ordered_eids:
            q = queues[eid]
            while q and q[0]["task_id"] in seen_task_ids:
                q.pop(0)
            if q:
                item = q.pop(0)
                seen_task_ids.add(item["task_id"])
                picked.append(item)
                progressed = True
                if len(picked) >= limit:
                    break
        if not progressed:
            break
    return picked


def _backfill_tasks_and_timesheets(
    conn: Connection,
    active_emps: list[dict[str, Any]],
    ref_date: date,
) -> dict[str, int]:
    emp_by_id = {e["id"]: e for e in active_emps}

    # 1. Backfill up to 60 open 01_in_progress tasks across active employees.
    existing_quantified_open = int(
        conn.execute(
            text(
                """
                SELECT count(DISTINCT pt.id)
                FROM project_task pt
                JOIN project_task_user_rel r ON r.task_id = pt.id
                JOIN hr_employee e ON e.user_id = r.user_id AND e.active = true
                WHERE pt.active = true
                  AND pt.state = '01_in_progress'
                  AND COALESCE(pt.allocated_hours, 0) > 0
                  AND pt.planned_date_begin IS NOT NULL
                  AND pt.date_deadline IS NOT NULL
                  AND pt.date_deadline::date >= :ref_date
                """
            ),
            {"ref_date": ref_date},
        ).scalar_one()
    )
    open_needed = max(0, 60 - existing_quantified_open)
    open_updated = 0
    if open_needed > 0:
        open_rows = conn.execute(
            text(
                """
                SELECT pt.id AS task_id, e.id AS emp_id, pt.project_id
                FROM project_task pt
                JOIN project_task_user_rel r ON r.task_id = pt.id
                JOIN hr_employee e ON e.user_id = r.user_id AND e.active = true
                WHERE pt.active = true
                  AND pt.state = '01_in_progress'
                  AND (
                      COALESCE(pt.allocated_hours, 0) = 0
                      OR pt.planned_date_begin IS NULL
                      OR pt.date_deadline IS NULL
                  )
                ORDER BY pt.id DESC
                """
            )
        ).fetchall()
        by_emp_open: dict[int, list[dict[str, Any]]] = {}
        for row in open_rows:
            by_emp_open.setdefault(int(row[1]), []).append(
                {"task_id": int(row[0]), "emp_id": int(row[1]), "project_id": row[2]}
            )
        selected_open = _round_robin_pick(by_emp_open, open_needed)
        for item in selected_open:
            tid = item["task_id"]
            rng = random.Random(f"{SEED}:open_task:{tid}")
            allocated = float(rng.choice([6, 8, 10, 12, 16, 20, 24]))
            rem_max = min(16.0, allocated - 2.0)
            rem_min = min(2.0, rem_max)
            remaining = float(rng.randint(int(rem_min), max(int(rem_min), int(rem_max))))
            effective = round(allocated - remaining, 2)
            progress = round((effective / allocated) * 100.0, 1) if allocated > 0 else 0.0
            start_day = ref_date - timedelta(days=rng.randint(0, 2))
            deadline_day = ref_date + timedelta(days=rng.randint(3, 13))
            planned_begin = datetime.combine(start_day, time(7, 0, 0))
            date_deadline = datetime.combine(deadline_day, time(15, 0, 0))
            conn.execute(
                text(
                    """
                    UPDATE project_task
                    SET allocated_hours = :alloc,
                        effective_hours = :eff,
                        remaining_hours = :rem,
                        progress = :prog,
                        planned_date_begin = :pbegin,
                        date_deadline = :ddl
                    WHERE id = :tid
                    """
                ),
                {
                    "alloc": allocated,
                    "eff": effective,
                    "rem": remaining,
                    "prog": progress,
                    "pbegin": planned_begin,
                    "ddl": date_deadline,
                    "tid": tid,
                },
            )
            open_updated += 1

    # 2. Backfill up to 120 done 1_done tasks across active employees with date_end, date_deadline, rating_last_value.
    existing_rated_done = int(
        conn.execute(
            text(
                """
                SELECT count(DISTINCT pt.id)
                FROM project_task pt
                JOIN project_task_user_rel r ON r.task_id = pt.id
                JOIN hr_employee e ON e.user_id = r.user_id AND e.active = true
                WHERE pt.state = '1_done'
                  AND pt.date_end IS NOT NULL
                  AND pt.date_deadline IS NOT NULL
                  AND COALESCE(pt.rating_last_value, 0) > 0
                """
            )
        ).scalar_one()
    )
    done_needed = max(0, 120 - existing_rated_done)
    done_updated = 0
    if done_needed > 0:
        done_rows = conn.execute(
            text(
                """
                SELECT pt.id AS task_id, e.id AS emp_id, pt.planned_date_begin, pt.allocated_hours
                FROM project_task pt
                JOIN project_task_user_rel r ON r.task_id = pt.id
                JOIN hr_employee e ON e.user_id = r.user_id AND e.active = true
                WHERE pt.state = '1_done'
                  AND (
                      pt.date_end IS NULL
                      OR pt.date_deadline IS NULL
                      OR COALESCE(pt.rating_last_value, 0) = 0
                  )
                ORDER BY pt.id DESC
                """
            )
        ).fetchall()
        by_emp_done: dict[int, list[dict[str, Any]]] = {}
        for row in done_rows:
            by_emp_done.setdefault(int(row[1]), []).append(
                {
                    "task_id": int(row[0]),
                    "emp_id": int(row[1]),
                    "planned_date_begin": row[2],
                    "allocated_hours": row[3],
                }
            )
        selected_done = _round_robin_pick(by_emp_done, done_needed)
        for item in selected_done:
            tid = item["task_id"]
            eid = item["emp_id"]
            profile: RoleProfile = emp_by_id[eid]["profile"]
            rng = random.Random(f"{SEED}:done_task:{tid}")
            end_day = ref_date - timedelta(days=rng.randint(3, 75))
            date_end = datetime.combine(end_day, time(15, 0, 0))
            on_time = rng.random() < 0.82
            ddl_day = end_day + timedelta(days=rng.randint(1, 3)) if on_time else end_day - timedelta(days=rng.randint(1, 3))
            date_deadline = datetime.combine(ddl_day, time(15, 0, 0))
            # Respect CHECK constraint: planned_date_begin <= date_deadline
            pbegin = item["planned_date_begin"]
            if pbegin is not None and pbegin > date_deadline:
                date_deadline = pbegin + timedelta(days=2)
                date_end = date_deadline + timedelta(days=1) if not on_time else min(date_end, date_deadline)
            rating = round(max(3.8, min(4.9, profile.rating_base + rng.uniform(-0.35, 0.25))), 2)
            alloc = item["allocated_hours"]
            new_alloc = float(alloc) if (alloc is not None and float(alloc) > 0) else float(rng.choice([6, 8, 12, 16, 20]))
            conn.execute(
                text(
                    """
                    UPDATE project_task
                    SET date_end = :dend,
                        date_deadline = :ddl,
                        rating_last_value = :rating,
                        allocated_hours = :alloc
                    WHERE id = :tid
                    """
                ),
                {
                    "dend": date_end,
                    "ddl": date_deadline,
                    "rating": rating,
                    "alloc": new_alloc,
                    "tid": tid,
                },
            )
            done_updated += 1

    # 3. Insert recent Dec 2026 account_analytic_line timesheets aligned with attendance & assigned tasks.
    work_days = last_n_working_days(ref_date, 14)
    first_day = work_days[0]

    # Map project_id -> analytic_account_id
    proj_accounts = {
        int(r[0]): (int(r[1]) if r[1] is not None else 1)
        for r in conn.execute(text("SELECT id, analytic_account_id FROM project_project")).fetchall()
    }
    valid_accounts = {
        int(r[0]) for r in conn.execute(text("SELECT id FROM account_analytic_account")).fetchall()
    }
    fallback_account = 1 if 1 in valid_accounts else min(valid_accounts)

    # Map active employee -> list of (task_id, project_id) prioritizing quantified open tasks
    task_rows = conn.execute(
        text(
            """
            SELECT e.id AS emp_id, pt.id AS task_id, pt.project_id,
                   CASE WHEN pt.state = '01_in_progress' AND COALESCE(pt.allocated_hours, 0) > 0 THEN 0
                        WHEN pt.state = '01_in_progress' THEN 1
                        ELSE 2 END AS prio
            FROM project_task pt
            JOIN project_task_user_rel r ON r.task_id = pt.id
            JOIN hr_employee e ON e.user_id = r.user_id AND e.active = true
            WHERE pt.project_id IS NOT NULL
            ORDER BY prio ASC, pt.id DESC
            """
        )
    ).fetchall()
    emp_tasks: dict[int, list[tuple[int, int]]] = {}
    for emp_id, task_id, proj_id, _ in task_rows:
        bucket = emp_tasks.setdefault(int(emp_id), [])
        if len(bucket) < 6:
            bucket.append((int(task_id), int(proj_id)))

    # Attendance dates per employee in the 14-day window (so timesheets match actual worked days)
    att_rows = conn.execute(
        text(
            """
            SELECT employee_id, check_in::date, check_out, worked_hours
            FROM hr_attendance
            WHERE check_in::date >= :first_day AND check_in::date <= :last_day
            """
        ),
        {"first_day": first_day, "last_day": ref_date},
    ).fetchall()
    att_by_emp_day: dict[tuple[int, date], tuple[Any, float]] = {
        (int(r[0]), r[1]): (r[2], float(r[3] or 0.0)) for r in att_rows
    }

    existing_ts = {
        (int(r[0]), r[1], int(r[2]))
        for r in conn.execute(
            text(
                """
                SELECT employee_id, date, task_id
                FROM account_analytic_line
                WHERE employee_id IS NOT NULL
                  AND task_id IS NOT NULL
                  AND date >= :first_day
                  AND date <= :last_day
                """
            ),
            {"first_day": first_day, "last_day": ref_date},
        ).fetchall()
    }

    now_ts = datetime.combine(ref_date, time(9, 0))
    ts_inserted = 0
    for emp in active_emps:
        eid = emp["id"]
        tasks_for_emp = emp_tasks.get(eid)
        if not tasks_for_emp:
            continue
        for d_idx, day in enumerate(work_days):
            att_info = att_by_emp_day.get((eid, day))
            if att_info is None:
                continue
            rng = random.Random(f"{SEED}:ts:{eid}:{day.isoformat()}")
            # Log timesheets on ~65% of attended days (and always on the most recent 2 attended days)
            if day < ref_date - timedelta(days=2) and rng.random() > 0.65:
                continue
            tid, pid = tasks_for_emp[d_idx % len(tasks_for_emp)]
            if (eid, day, tid) in existing_ts:
                continue
            cout, worked_h = att_info
            if day == ref_date and cout is None:
                hours = float(rng.choice([1.5, 2.0, 2.5, 3.0]))
            elif worked_h > 0:
                max_h = min(7.5, max(2.0, round(worked_h - 0.5, 1)))
                hours = round(rng.uniform(2.0, max_h) * 2.0) / 2.0
            else:
                hours = float(rng.choice([3.0, 4.0, 5.5, 6.0]))

            acct_id = proj_accounts.get(pid, fallback_account)
            if acct_id not in valid_accounts:
                acct_id = fallback_account

            conn.execute(
                text(
                    """
                    INSERT INTO account_analytic_line
                    (account_id, company_id, currency_id, product_uom_id, category,
                     project_id, task_id, employee_id, user_id, department_id,
                     date, unit_amount, amount, name,
                     create_uid, write_uid, create_date, write_date)
                    VALUES
                    (:acct, 1, 1, 4, 'other',
                     :pid, :tid, :eid, :uid, :dept,
                     :dt, :hours, 0.00, :desc,
                     2, 2, :ts, :ts)
                    """
                ),
                {
                    "acct": acct_id,
                    "pid": pid,
                    "tid": tid,
                    "eid": eid,
                    "uid": emp["user_id"],
                    "dept": emp["department_id"],
                    "dt": day,
                    "hours": hours,
                    "desc": "Sprint task implementation & verification",
                    "ts": now_ts,
                },
            )
            existing_ts.add((eid, day, tid))
            ts_inserted += 1

    return {
        "open_tasks_backfilled": open_updated,
        "done_tasks_backfilled": done_updated,
        "timesheets_inserted": ts_inserted,
    }


def collect_verification_counts(conn: Connection, ref_date: date) -> dict[str, int]:
    work_days = last_n_working_days(ref_date, 14)
    first_day = work_days[0]
    queries = {
        "active_employees": "SELECT count(*) FROM hr_employee WHERE active = true",
        "active_with_job_title": "SELECT count(*) FROM hr_employee WHERE active = true AND job_title IS NOT NULL AND btrim(job_title) <> ''",
        "active_with_department": "SELECT count(*) FROM hr_employee WHERE active = true AND department_id IS NOT NULL",
        "hr_skill_type_total": "SELECT count(*) FROM hr_skill_type",
        "hr_skill_level_total": "SELECT count(*) FROM hr_skill_level",
        "hr_skill_total": "SELECT count(*) FROM hr_skill",
        "hr_employee_skill_total": "SELECT count(*) FROM hr_employee_skill",
        "active_emps_with_skills": "SELECT count(DISTINCT es.employee_id) FROM hr_employee_skill es JOIN hr_employee e ON e.id = es.employee_id WHERE e.active = true",
        "public_holidays_total": "SELECT count(*) FROM resource_calendar_leaves WHERE resource_id IS NULL",
        "leaves_overlapping_window": (
            "SELECT count(*) FROM hr_leave WHERE date_to::date >= :ref_date AND date_from::date <= :win_end"
        ),
        "leaves_approved_today": (
            "SELECT count(DISTINCT employee_id) FROM hr_leave "
            "WHERE state = 'validate' AND date_from::date <= :ref_date AND date_to::date >= :ref_date"
        ),
        "leaves_pending_window": (
            "SELECT count(*) FROM hr_leave "
            "WHERE state = 'confirm' AND date_to::date >= :ref_date AND date_from::date <= :win_end"
        ),
        "attendance_total": "SELECT count(*) FROM hr_attendance",
        "attendance_last_14wd": (
            "SELECT count(*) FROM hr_attendance WHERE check_in::date >= :first_day AND check_in::date <= :ref_date"
        ),
        "attendance_today_checked_in": (
            "SELECT count(*) FROM hr_attendance WHERE check_in::date = :ref_date AND check_out IS NULL"
        ),
        "attendance_today_checked_out": (
            "SELECT count(*) FROM hr_attendance WHERE check_in::date = :ref_date AND check_out IS NOT NULL"
        ),
        "open_tasks_quantified": (
            "SELECT count(*) FROM project_task "
            "WHERE active = true AND state = '01_in_progress' "
            "  AND COALESCE(allocated_hours, 0) > 0 AND planned_date_begin IS NOT NULL AND date_deadline IS NOT NULL"
        ),
        "done_tasks_rated_and_dated": (
            "SELECT count(*) FROM project_task "
            "WHERE state = '1_done' AND date_end IS NOT NULL AND date_deadline IS NOT NULL AND COALESCE(rating_last_value, 0) > 0"
        ),
        "timesheets_total": "SELECT count(*) FROM account_analytic_line",
        "timesheets_dec_window": (
            "SELECT count(*) FROM account_analytic_line WHERE date >= :first_day AND date <= :ref_date"
        ),
    }
    params = {
        "ref_date": ref_date,
        "first_day": first_day,
        "win_end": ref_date + timedelta(days=9),
    }
    return {k: int(conn.execute(text(sql), params).scalar_one()) for k, sql in queries.items()}


def seed_diwan_demo(engine: Engine, *, reference_date: date = DEFAULT_REFERENCE_DATE) -> dict[str, Any]:
    with engine.begin() as conn:
        emp_rows = conn.execute(
            text(
                "SELECT id, name, user_id, department_id, job_title "
                "FROM hr_employee WHERE active = true ORDER BY id"
            )
        ).fetchall()
        active_emps = [
            {
                "id": int(r[0]),
                "name": str(r[1] or ""),
                "user_id": int(r[2]) if r[2] is not None else None,
                "department_id": int(r[3]) if r[3] is not None else None,
                "job_title": r[4],
            }
            for r in emp_rows
        ]

        summary: dict[str, Any] = {"reference_date": reference_date.isoformat()}
        summary.update(_backfill_employees(conn, active_emps))
        summary.update(_seed_skills(conn, active_emps))
        summary["public_holidays_inserted"] = _seed_public_holidays(conn, reference_date)
        leaves_inserted, approved_today = _seed_leaves(conn, active_emps, reference_date)
        summary["leaves_inserted"] = leaves_inserted
        summary.update(_seed_attendance(conn, active_emps, reference_date, approved_today))
        summary.update(_backfill_tasks_and_timesheets(conn, active_emps, reference_date))
        summary["totals"] = collect_verification_counts(conn, reference_date)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed realistic current demo data into live Odoo (diwan) DB.")
    parser.add_argument(
        "--reference-date",
        default=DEFAULT_REFERENCE_DATE.isoformat(),
        help="Anchor date in YYYY-MM-DD format (default: 2026-12-30).",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Optional override for DATABASE_URL (defaults to env/.env).",
    )
    args = parser.parse_args(argv)
    ref_date = date.fromisoformat(args.reference_date)
    db_url = resolve_database_url(args.database_url)
    print(f"Seeding diwan demo data on {mask_url_for_log(db_url)} (reference_date={ref_date.isoformat()})...")
    engine = create_engine(db_url)
    try:
        result = seed_diwan_demo(engine, reference_date=ref_date)
    finally:
        engine.dispose()

    print("\nChanges applied in this run:")
    for k, v in result.items():
        if k != "totals":
            print(f"  {k:<40} {v}")
    print("\nDatabase totals after run:")
    for k, v in result["totals"].items():
        print(f"  {k:<40} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
