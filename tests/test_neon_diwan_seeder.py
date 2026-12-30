"""Fast unit tests for scripts/seed_neon_diwan.py generator invariants and URL safety."""

from __future__ import annotations

from datetime import date

import pytest

from scripts.seed_neon_diwan import (
    TABLE_COLUMNS,
    generate_demo_dataset,
    mask_database_url,
    normalize_database_url,
)


def test_url_normalization_and_masking() -> None:
    raw_sa = "postgresql+psycopg://neondb_owner:SuperSecretPass99@ep-demo.us-east-2.aws.neon.tech:5432/diwan?sslmode=require"
    assert normalize_database_url(raw_sa).startswith("postgresql://neondb_owner:")

    raw_pg = "postgres://user:MyPass!123@db.example.com/diwan"
    assert normalize_database_url(raw_pg) == "postgresql://user:MyPass!123@db.example.com/diwan"

    masked = mask_database_url(raw_sa)
    assert "SuperSecretPass99" not in masked
    assert "ep-demo.us-east-2.aws.neon.tech:5432/diwan" in masked
    assert "***" in masked

    with pytest.raises(ValueError):
        normalize_database_url("   ")


def test_generator_is_deterministic_and_matches_table_columns() -> None:
    ref = date(2026, 12, 31)
    ds1 = generate_demo_dataset(ref)
    ds2 = generate_demo_dataset(ref)
    assert ds1 == ds2

    for table_name, cols in TABLE_COLUMNS:
        rows = getattr(ds1, table_name)
        assert len(rows) > 0, f"{table_name} should not be empty"
        for row in rows:
            assert len(row) == len(cols), f"{table_name} row length mismatch"


def test_dataset_counts_and_domain_invariants() -> None:
    ref = date(2026, 12, 31)
    ds = generate_demo_dataset(ref)
    counts = ds.row_counts()

    # Org & workforce structure
    assert counts["res_company"] == 1
    assert counts["hr_department"] == 6
    assert counts["crm_team"] == 6
    assert counts["hr_employee"] == 42
    assert counts["res_users"] == 42
    assert counts["resource_calendar"] == 1
    assert counts["resource_calendar_attendance"] == 15

    # Every employee has a non-empty real job title & unique work email
    titles = [row[3] for row in ds.hr_employee]
    emails = [row[2] for row in ds.hr_employee]
    assert all(t and t.strip() and "unspecified" not in t.lower() for t in titles)
    assert len(set(emails)) == 42

    # Skills taxonomy & employee skills
    assert counts["hr_skill_type"] == 6
    assert counts["hr_skill_level"] == 30
    assert counts["hr_skill"] == 24
    assert counts["hr_employee_skill"] >= 195
    assert {row[3] for row in ds.hr_skill_level} == {25, 50, 70, 85, 95}

    # Projects, tags, tasks (48 active + 112 done = 160)
    assert counts["project_project"] == 8
    assert counts["project_tags"] == 16
    assert counts["project_task"] == 160
    assert counts["project_task_user_rel"] == 160

    active_tasks = [t for t in ds.project_task if t[6] == "01_in_progress"]
    done_tasks = [t for t in ds.project_task if t[6] == "1_done"]
    assert len(active_tasks) == 48
    assert len(done_tasks) == 112

    # Done tasks: ~82% on-time, ratings 3.7..5.0
    on_time = sum(1 for t in done_tasks if t[13] is not None and t[12] is not None and t[13] <= t[12])
    on_time_ratio = on_time / len(done_tasks)
    assert 0.78 <= on_time_ratio <= 0.86
    for t in done_tasks:
        assert t[16] is not None and 3.7 <= float(t[16]) <= 5.0

    # Capacity distribution across active tasks
    task_rem_by_id = {t[0]: float(t[10]) for t in active_tasks}
    rem_by_emp: dict[int, float] = {e[0]: 0.0 for e in ds.hr_employee}
    for _, task_id, user_id, _, _ in ds.project_task_user_rel:
        if task_id in task_rem_by_id:
            rem_by_emp[user_id] += task_rem_by_id[task_id]
    comfortable = sum(1 for r in rem_by_emp.values() if r <= 12.0)
    moderate = sum(1 for r in rem_by_emp.values() if 12.0 < r <= 24.0)
    saturated = sum(1 for r in rem_by_emp.values() if r > 24.0)
    assert comfortable == 27  # ~64%
    assert moderate == 9      # ~21%
    assert saturated == 6     # ~14%

    # Leaves: 2 full-window approved, 2 partial-window approved, 4 pending
    assert counts["hr_leave"] == 8
    approved = [lv for lv in ds.hr_leave if lv[4] == "validate"]
    pending = [lv for lv in ds.hr_leave if lv[4] == "confirm"]
    assert len(approved) == 4
    assert len(pending) == 4
    full_window = [lv for lv in approved if (lv[9] - ref).days >= 7]
    partial_window = [lv for lv in approved if 0 <= (lv[9] - ref).days <= 2]
    assert len(full_window) == 2
    assert len(partial_window) == 2

    # Public holidays: 2 rows with resource_id IS NULL on 2027-01-01 & 2027-01-07
    assert counts["resource_calendar_leaves"] == 2
    assert all(h[4] is None for h in ds.resource_calendar_leaves)
    holiday_dates = {h[5].date() for h in ds.resource_calendar_leaves}
    assert holiday_dates == {date(2027, 1, 1), date(2027, 1, 7)}

    # Today's attendance presence mix: 27 checked in, 6 checked out, 4 on leave, 5 absent
    today_att = [a for a in ds.hr_attendance if a[2].date() == ref]
    checked_in = [a for a in today_att if a[3] is None]
    checked_out = [a for a in today_att if a[3] is not None]
    assert len(checked_in) == 27
    assert len(checked_out) == 6
    on_leave_today_ids = {lv[1] for lv in approved}
    assert len(on_leave_today_ids) == 4
    today_att_ids = {a[1] for a in today_att}
    assert on_leave_today_ids.isdisjoint(today_att_ids)
    assert 42 - len(today_att_ids) - len(on_leave_today_ids) == 5

    # Timesheets: 320+ rows
    assert counts["account_analytic_line"] >= 320
