"""Unit and API integration tests for database-aware Task Auto-Fill (POST /api/v1/tasks/autofill)."""

from __future__ import annotations

import json
import uuid
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text

from app.adaptive import resolve
from app.analyzer import contains_arabic, generate_db_task_template
from app.core import ApiKeyConfig, Settings, hash_api_key
from app.domain import Role, Skill, TaskComplexity, TaskPriority
from app.engine import AppContainer
from app.llm import MockLLMProvider
from app.main import create_app
from tests.conftest import make_container

VIEWER_HEADERS = {"X-API-Key": "test-viewer-key"}
MANAGER_HEADERS = {"X-API-Key": "test-manager-key"}
REF_DATE = date(2026, 12, 27)


def _api_settings(base: Settings, *, company_code: str = "NDS") -> Settings:
    return base.model_copy(
        update={
            "api_keys": [
                ApiKeyConfig(
                    name="mgr",
                    role=Role.MANAGER,
                    company_code=company_code,
                    key_sha256=hash_api_key("test-manager-key"),
                ),
                ApiKeyConfig(
                    name="view",
                    role=Role.VIEWER,
                    company_code=company_code,
                    key_sha256=hash_api_key("test-viewer-key"),
                ),
            ],
            "rate_limit_per_minute": 1000,
        }
    )


def _create_odoo_like_sqlite_db(tmp_path: Path) -> tuple[Engine, str]:
    db_file = tmp_path / "diwan_odoo.db"
    url = f"sqlite:///{db_file}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE hr_department (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE hr_employee (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    job_title TEXT,
                    department_id INTEGER,
                    work_email TEXT,
                    active INTEGER DEFAULT 1,
                    FOREIGN KEY(department_id) REFERENCES hr_department(id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE project_task (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    user_id INTEGER,
                    allocated_hours REAL,
                    stage_name TEXT,
                    date_deadline TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO hr_department (id, name) VALUES
                (1, 'Odoo ERP Engineering'),
                (2, 'Healthcare HIS Delivery')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO hr_employee (id, name, job_title, department_id, work_email, active) VALUES
                (10, 'Ahmed Mansour', 'Senior Odoo & Python Developer', 1, 'ahmed@diwan.local', 1),
                (11, 'Salma Ibrahim', 'ERP Accounting & Inventory Specialist', 1, 'salma@diwan.local', 1),
                (12, 'Omar Khaled', 'Healthcare HIS & OWL Frontend Developer', 2, 'omar@diwan.local', 1)
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO project_task (id, name, description, user_id, allocated_hours, stage_name, date_deadline) VALUES
                (1, 'تعديل شاشة صرف الأدوية في أودو', 'ربط شاشة التمريض بالمخازن وتأكيد الصرف', 10, 12.0, 'IN_PROGRESS', '2026-12-30'),
                (2, 'تقرير حركات المخازن والفواتير', 'استخراج تقرير اكسل لحركة المخازن والمحاسبة', 11, 8.0, 'TODO', '2026-12-31'),
                (3, 'Fix Odoo account.move analytic_distribution validation', 'Validate analytic distribution lines in Odoo accounting invoices before posting.', 10, 10.0, 'DONE', '2026-12-20')
                """
            )
        )
    return engine, url


def _sample_catalog() -> list[Skill]:
    items = [
        ("Python", "language", ()),
        ("FastAPI", "backend_framework", ()),
        ("PostgreSQL", "database", ("Postgres",)),
        ("Odoo Development", "erp", ("Odoo",)),
        ("ERP Accounting & Inventory", "erp", ("Inventory", "Accounting")),
        ("Healthcare & HIS", "healthcare", ("HIS", "Clinic")),
    ]
    return [
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, name), name=name, category=cat, aliases=aliases)
        for name, cat, aliases in items
    ]


# ===========================================================================
# 1. Native PostgreSQL — Empty Form (database_template): MockLLM & Offline
# ===========================================================================


def test_autofill_native_pg_empty_form_with_mock_llm(
    test_settings: Settings, pg_engine: Engine
) -> None:
    mock_llm = MockLLMProvider(
        responses=[
            json.dumps(
                {
                    "title": "Optimize PostgreSQL Query Plans for FastAPI Sprint Analytics",
                    "description": (
                        "Profile slow PostgreSQL queries powering the FastAPI sprint workload endpoints, "
                        "add composite indexes, and verify latency reductions with automated regression tests."
                    ),
                    "estimated_hours": 12.0,
                    "complexity": "high",
                    "priority": "high",
                    "target_deadline": "2026-12-31",
                }
            )
        ]
    )
    settings = _api_settings(test_settings)
    app = create_app(settings, make_container(settings, pg_engine, llm=mock_llm))

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/tasks/autofill",
            headers=VIEWER_HEADERS,
            json={"reference_date": REF_DATE.isoformat()},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["mode"] == "database_template"
        assert body["source_adapter"] == "native"
        assert body["source_database"]
        assert body["enhancement_source"] == "llm"
        assert body["title"] == "Optimize PostgreSQL Query Plans for FastAPI Sprint Analytics"
        assert not contains_arabic(body["title"])
        assert not contains_arabic(body["description"])
        assert body["estimated_hours"] == 12.0
        assert body["complexity"] == "high"
        assert body["priority"] == "high"
        assert date.fromisoformat(body["target_deadline"]) >= REF_DATE
        skill_names = {s["skill_name"] for s in body["required_skills"]}
        assert {"PostgreSQL", "FastAPI"} <= skill_names
        assert body["context_summary"]


def test_autofill_native_pg_deterministic_and_exclude_titles_rotation(
    test_settings: Settings, pg_engine: Engine
) -> None:
    settings = _api_settings(test_settings)
    app = create_app(settings, make_container(settings, pg_engine, llm=None))

    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/tasks/autofill",
            headers=VIEWER_HEADERS,
            json={"reference_date": REF_DATE.isoformat()},
        )
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert b1["mode"] == "database_template"
        assert b1["source_adapter"] == "native"
        assert b1["enhancement_source"] == "deterministic"
        assert b1["title"] and not contains_arabic(b1["title"])
        assert b1["description"] and not contains_arabic(b1["description"])
        assert b1["estimated_hours"] > 0
        assert b1["complexity"] in ("low", "medium", "high", "critical")
        assert b1["priority"] in ("low", "medium", "high", "urgent")
        assert date.fromisoformat(b1["target_deadline"]) >= REF_DATE
        assert len(b1["required_skills"]) >= 1

        # Second click passing first title in exclude_titles MUST produce a distinct template
        r2 = client.post(
            "/api/v1/tasks/autofill",
            headers=VIEWER_HEADERS,
            json={
                "exclude_titles": [b1["title"]],
                "reference_date": REF_DATE.isoformat(),
            },
        )
        assert r2.status_code == 200, r2.text
        b2 = r2.json()
        assert b2["mode"] == "database_template"
        assert b2["source_adapter"] == "native"
        assert b2["title"] != b1["title"]
        assert not contains_arabic(b2["title"])
        assert not contains_arabic(b2["description"])
        assert len(b2["required_skills"]) >= 1


# ===========================================================================
# 2. Adaptive SQLite DB (Odoo-like hr_employee + project_task): MockLLM & Offline
# ===========================================================================


def test_autofill_adaptive_odoo_sqlite_mock_llm_and_deterministic(tmp_path: Path) -> None:
    engine, url = _create_odoo_like_sqlite_db(tmp_path)
    try:
        base_settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="test",
            database_url=url,  # type: ignore[arg-type]
            schema_mapping_path=str(tmp_path / "odoo_map.json"),
            checkpointer="none",
            llm_provider="none",
            agent_tool_mode="disabled",
            log_json=False,
        )
        settings = _api_settings(base_settings, company_code="default")
        resolved = resolve(engine, settings, db_url_masked=url)
        assert resolved.kind == "adaptive"

        # 2a) Deterministic mode (llm=None) with Arabic rows in project_task -> strictly English output
        det_container = AppContainer(
            settings,
            resolved.factory,
            None,
            adapter_kind=resolved.kind,
            schema_mapping=resolved.mapping,
        )
        det_app = create_app(settings, det_container)
        with TestClient(det_app) as client:
            r1 = client.post(
                "/api/v1/tasks/autofill",
                headers=VIEWER_HEADERS,
                json={"reference_date": REF_DATE.isoformat()},
            )
            assert r1.status_code == 200, r1.text
            b1 = r1.json()
            assert b1["mode"] == "database_template"
            assert b1["source_adapter"] == "adaptive"
            assert b1["source_database"] == "diwan_odoo"
            assert b1["enhancement_source"] == "deterministic"
            assert b1["title"] and not contains_arabic(b1["title"])
            assert b1["description"] and not contains_arabic(b1["description"])
            assert b1["estimated_hours"] > 0
            assert date.fromisoformat(b1["target_deadline"]) >= REF_DATE
            assert len(b1["required_skills"]) >= 1

            # Second click with exclude_titles produces a distinct English template
            r2 = client.post(
                "/api/v1/tasks/autofill",
                headers=VIEWER_HEADERS,
                json={
                    "exclude_titles": [b1["title"]],
                    "reference_date": REF_DATE.isoformat(),
                },
            )
            assert r2.status_code == 200, r2.text
            b2 = r2.json()
            assert b2["mode"] == "database_template"
            assert b2["source_adapter"] == "adaptive"
            assert b2["title"] != b1["title"]
            assert not contains_arabic(b2["title"])
            assert not contains_arabic(b2["description"])
            assert len(b2["required_skills"]) >= 1

        # 2b) MockLLMProvider mode on adaptive DB
        mock_llm = MockLLMProvider(
            responses=[
                json.dumps(
                    {
                        "title": "Integrate Odoo Nursing Dispensing with Warehouse Stock Moves",
                        "description": (
                            "Build an Odoo Development and Python workflow linking Healthcare & HIS "
                            "nursing dispensing screens with ERP Accounting & Inventory stock moves "
                            "and automated ledger checks."
                        ),
                        "estimated_hours": 16.0,
                        "complexity": "medium",
                        "priority": "high",
                        "target_deadline": "2026-12-30",
                    }
                )
            ]
        )
        llm_container = AppContainer(
            settings,
            resolved.factory,
            mock_llm,
            adapter_kind=resolved.kind,
            schema_mapping=resolved.mapping,
        )
        llm_app = create_app(settings, llm_container)
        with TestClient(llm_app) as client:
            r_llm = client.post(
                "/api/v1/tasks/autofill",
                headers=MANAGER_HEADERS,
                json={"reference_date": REF_DATE.isoformat()},
            )
            assert r_llm.status_code == 200, r_llm.text
            bl = r_llm.json()
            assert bl["mode"] == "database_template"
            assert bl["source_adapter"] == "adaptive"
            assert bl["source_database"] == "diwan_odoo"
            assert bl["enhancement_source"] == "llm"
            assert not contains_arabic(bl["title"])
            assert not contains_arabic(bl["description"])
            assert bl["estimated_hours"] == 16.0
            assert len(bl["required_skills"]) >= 1
    finally:
        engine.dispose()


# ===========================================================================
# 3. Guardrails: Arabic-Leak Repair & Duplicate-Title Repair/Fallback
# ===========================================================================


def test_autofill_guardrails_reject_arabic_and_duplicate_llm_output() -> None:
    excluded = "Build Python & FastAPI Integration for Platform"
    stubborn_llm = MockLLMProvider(
        responses=[
            json.dumps(
                {
                    "title": "مهمة تطوير شاشة التمريض في أودو",
                    "description": "تنفيذ ربط المخازن والتمريض في نظام أودو.",
                    "estimated_hours": 10.0,
                    "complexity": "medium",
                    "priority": "high",
                    "target_deadline": "2026-12-30",
                }
            ),
            # Repair call returns an excluded title -> should fall back to deterministic distinct English template
            json.dumps(
                {
                    "title": excluded,
                    "description": "Build a clean Python and FastAPI integration for Platform workflows.",
                    "estimated_hours": 10.0,
                    "complexity": "medium",
                    "priority": "high",
                    "target_deadline": "2026-12-30",
                }
            ),
        ]
    )

    out = generate_db_task_template(
        source_database="diwan",
        source_adapter="adaptive",
        skill_catalog=_sample_catalog(),
        departments=["Platform", "ERP Delivery"],
        exclude_titles=[excluded],
        reference_date=REF_DATE,
        llm=stubborn_llm,
    )

    assert len(stubborn_llm.calls) == 2
    assert out["mode"] == "database_template"
    assert out["enhancement_source"] == "deterministic"
    assert not contains_arabic(out["title"])
    assert not contains_arabic(out["description"])
    assert out["title"] != excluded
    assert out["target_deadline"] >= REF_DATE
    assert len(out["required_skills"]) >= 1


# ===========================================================================
# 4. Partial Form (complete_partial): Preserves User Text & Fills Missing Fields
# ===========================================================================


def test_autofill_complete_partial_preserves_user_input(
    test_settings: Settings, pg_engine: Engine
) -> None:
    settings = _api_settings(test_settings)
    app = create_app(settings, make_container(settings, pg_engine, llm=None))

    with TestClient(app) as client:
        # 4a) Title only -> keeps exact title, synthesizes description + completes hours/complexity/priority/deadline/skills
        typed_title = "Build Idempotent FastAPI Webhook Receiver for PostgreSQL Billing"
        r_title = client.post(
            "/api/v1/tasks/autofill",
            headers=VIEWER_HEADERS,
            json={
                "title": typed_title,
                "reference_date": REF_DATE.isoformat(),
            },
        )
        assert r_title.status_code == 200, r_title.text
        bt = r_title.json()
        assert bt["mode"] == "complete_partial"
        assert bt["title"] == typed_title
        assert typed_title in bt["description"]
        assert bt["estimated_hours"] > 0
        assert bt["complexity"] in ("low", "medium", "high", "critical")
        assert bt["priority"] in ("low", "medium", "high", "urgent")
        assert date.fromisoformat(bt["target_deadline"]) >= REF_DATE
        skill_names = {s["skill_name"] for s in bt["required_skills"]}
        assert {"FastAPI", "PostgreSQL"} <= skill_names

        # 4b) Description + explicit estimated_hours/priority -> preserves user's description, hours, priority & infers title
        typed_desc = (
            "Migrate legacy React dashboard components to TypeScript with responsive Tailwind CSS "
            "layouts and automated Playwright end-to-end checks."
        )
        r_desc = client.post(
            "/api/v1/tasks/autofill",
            headers=VIEWER_HEADERS,
            json={
                "description": typed_desc,
                "estimated_hours": 14.0,
                "priority": "urgent",
                "reference_date": REF_DATE.isoformat(),
            },
        )
        assert r_desc.status_code == 200, r_desc.text
        bd = r_desc.json()
        assert bd["mode"] == "complete_partial"
        assert bd["description"] == typed_desc
        assert bd["title"] and bd["title"] != "Untitled Task"
        assert bd["estimated_hours"] == 14.0
        assert bd["priority"] == "urgent"
        assert bd["complexity"] in ("low", "medium", "high", "critical")
        assert date.fromisoformat(bd["target_deadline"]) >= REF_DATE
        assert len(bd["required_skills"]) >= 1


def test_autofill_complete_partial_unit_with_mock_llm() -> None:
    mock_llm = MockLLMProvider(
        responses=[
            json.dumps(
                {
                    "suggested_title": "Odoo Warehouse Stock Reconciliation",
                    "required_skills": [
                        {
                            "skill_name": "Odoo Development",
                            "minimum_level": 65,
                            "mandatory": True,
                            "evidence_quote": "Odoo warehouse reconciliation",
                        },
                        {
                            "skill_name": "Python",
                            "minimum_level": 60,
                            "mandatory": False,
                            "evidence_quote": "Python batch job",
                        },
                    ],
                    "complexity": "high",
                    "priority": "high",
                    "estimated_hours": 16.0,
                    "task_category": "backend_development",
                    "missing_information": [],
                    "analysis_confidence": 0.9,
                }
            )
        ]
    )
    typed_desc = "Build a Python batch job for Odoo warehouse reconciliation across stock locations."
    out = generate_db_task_template(
        source_database="diwan",
        source_adapter="adaptive",
        skill_catalog=_sample_catalog(),
        description=typed_desc,
        reference_date=REF_DATE,
        llm=mock_llm,
    )
    assert out["mode"] == "complete_partial"
    assert out["enhancement_source"] == "llm"
    assert out["description"] == typed_desc
    assert out["title"] == "Odoo Warehouse Stock Reconciliation"
    assert out["estimated_hours"] == 16.0
    assert out["complexity"] == TaskComplexity.HIGH
    assert out["priority"] == TaskPriority.HIGH
    assert out["target_deadline"] >= REF_DATE
    assert {s.skill_name for s in out["required_skills"]} >= {"Odoo Development", "Python"}


# ===========================================================================
# 5. Auth Enforcement
# ===========================================================================


def test_autofill_requires_api_key(test_settings: Settings, pg_engine: Engine) -> None:
    settings = _api_settings(test_settings)
    app = create_app(settings, make_container(settings, pg_engine, llm=None))

    with TestClient(app) as client:
        resp = client.post("/api/v1/tasks/autofill", json={})
        assert resp.status_code == 401
