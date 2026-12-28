"""Unit and API integration tests for the Voice-to-Task STT & English AI Enhancement pipeline."""

from __future__ import annotations

import base64
import json
import uuid
from datetime import date

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from app.analyzer import contains_arabic, enhance_voice_task
from app.core import ApiKeyConfig, Settings, hash_api_key
from app.domain import Role, Skill, TaskComplexity, TaskPriority
from app.llm import (
    LLMConfig,
    LLMNotConfiguredError,
    LLMTimeoutError,
    LLMUnavailableError,
    MockLLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    llm_config_from_settings,
)
from app.main import create_app
from tests.conftest import make_container

ARABIC_ODOO_NURSING_TRANSCRIPT = (
    "عايزين نعمل شاشة جديدة للتمريض في أودو ونربطها بصرف الأدوية في المخازن، "
    "تاسك مستعجلة هتاخد يومين وعايزها تخلص بعد يومين"
)

ENGLISH_SPOKEN_TRANSCRIPT = (
    "uh hey we need to build a secure REST API endpoint in FastAPI for bulk PostgreSQL "
    "price list imports with validation and error logging, medium complexity, around 8 hours, due in 3 days"
)

MANAGER_HEADERS = {"X-API-Key": "test-manager-key"}
VIEWER_HEADERS = {"X-API-Key": "test-viewer-key"}


def _sample_erp_catalog() -> list[Skill]:
    names_and_cats = [
        ("Odoo Development", "erp", ("Odoo",)),
        ("Python", "language", ()),
        ("ERP Views & UI", "erp", ("Form View", "Kanban")),
        ("Healthcare & HIS", "healthcare", ("HIS", "Clinical")),
        ("ERP Accounting & Inventory", "erp", ("Inventory", "Warehouse")),
        ("FastAPI", "backend_framework", ()),
        ("PostgreSQL", "database", ("Postgres",)),
        ("REST APIs", "backend", ("REST",)),
        ("Data Import & Excel", "data", ("Excel", "XLSX")),
        ("API Security", "security", ("Authentication",)),
    ]
    return [
        Skill(id=uuid.uuid5(uuid.NAMESPACE_DNS, name), name=name, category=cat, aliases=aliases)
        for name, cat, aliases in names_and_cats
    ]


def _api_settings(base: Settings) -> Settings:
    return base.model_copy(
        update={
            "api_keys": [
                ApiKeyConfig(
                    name="mgr",
                    role=Role.MANAGER,
                    company_code="NDS",
                    key_sha256=hash_api_key("test-manager-key"),
                ),
                ApiKeyConfig(
                    name="view",
                    role=Role.VIEWER,
                    company_code="NDS",
                    key_sha256=hash_api_key("test-viewer-key"),
                ),
            ],
            "rate_limit_per_minute": 1000,
        }
    )


# ===========================================================================
# 1. Egyptian Arabic -> Strict 100% English Enhancement (MockLLM & Offline)
# ===========================================================================


def test_arabic_voice_transcript_enhanced_to_strict_english_with_mock_llm() -> None:
    ref = date(2026, 12, 27)
    mock_llm = MockLLMProvider(
        responses=[
            json.dumps(
                {
                    "title": "Build Nursing Clinical View & Warehouse Medication Dispensing in Odoo",
                    "description": (
                        "Create a dedicated nursing workflow view in Odoo and integrate it directly "
                        "with warehouse medication dispensing and stock move validation. Ensure real-time "
                        "inventory deduction and clinical audit logging upon dispensing."
                    ),
                    "estimated_hours": 16.0,
                    "complexity": "medium",
                    "priority": "urgent",
                    "target_deadline": "2026-12-29",
                }
            )
        ]
    )

    out = enhance_voice_task(
        ARABIC_ODOO_NURSING_TRANSCRIPT,
        skill_catalog=_sample_erp_catalog(),
        llm=mock_llm,
        reference_date=ref,
    )

    assert out["detected_language"] == "ar"
    assert out["enhancement_source"] == "llm"
    assert not contains_arabic(out["title"])
    assert not contains_arabic(out["description"])
    assert out["priority"] in (TaskPriority.HIGH, TaskPriority.URGENT)
    assert out["estimated_hours"] == 16.0
    assert out["target_deadline"] == date(2026, 12, 29)
    assert out["target_deadline"] >= ref
    skill_names = {s.skill_name for s in out["required_skills"]}
    assert {"Odoo Development", "ERP Views & UI", "Healthcare & HIS", "ERP Accounting & Inventory"} <= skill_names


def test_arabic_voice_transcript_deterministic_offline_fallback() -> None:
    ref = date(2026, 12, 27)
    out = enhance_voice_task(
        ARABIC_ODOO_NURSING_TRANSCRIPT,
        skill_catalog=_sample_erp_catalog(),
        llm=None,
        reference_date=ref,
    )

    assert out["detected_language"] == "ar"
    assert out["enhancement_source"] == "deterministic"
    assert out["title"] and not contains_arabic(out["title"])
    assert out["description"] and not contains_arabic(out["description"])
    assert "Odoo" in out["title"] or "Odoo" in out["description"]
    assert out["priority"] == TaskPriority.URGENT
    assert out["estimated_hours"] == 16.0
    assert out["target_deadline"] == date(2026, 12, 29)
    assert out["target_deadline"] >= ref
    skill_names = {s.skill_name for s in out["required_skills"]}
    assert len(skill_names) >= 3
    assert "Odoo Development" in skill_names


def test_strict_english_guardrail_repairs_or_strips_leaked_arabic_from_llm() -> None:
    ref = date(2026, 12, 27)
    # Both initial LLM call and repair call stubbornly include Arabic characters -> guardrail guarantees 0 Arabic chars!
    stubborn_llm = MockLLMProvider(
        responses=[
            json.dumps(
                {
                    "title": "شاشة التمريض في أودو",
                    "description": "نعمل شاشة جديدة للتمريض ونربطها بالمخازن.",
                    "estimated_hours": 16.0,
                    "complexity": "high",
                    "priority": "urgent",
                    "target_deadline": "2026-12-29",
                }
            ),
            json.dumps(
                {
                    "title": "شاشة التمريض Odoo",
                    "description": "ربط التمريض بالمخازن في أودو.",
                    "estimated_hours": 16.0,
                    "complexity": "high",
                    "priority": "urgent",
                    "target_deadline": "2026-12-29",
                }
            ),
        ]
    )

    out = enhance_voice_task(
        ARABIC_ODOO_NURSING_TRANSCRIPT,
        skill_catalog=_sample_erp_catalog(),
        llm=stubborn_llm,
        reference_date=ref,
    )

    assert len(stubborn_llm.calls) == 2
    assert not contains_arabic(out["title"])
    assert not contains_arabic(out["description"])
    assert len(out["title"]) >= 8
    assert len(out["description"]) >= 25


# ===========================================================================
# 2. English Spoken Transcript Enhancement & Weekday Relative Deadlines
# ===========================================================================


def test_english_spoken_transcript_deterministic_and_weekday_resolution() -> None:
    ref = date(2026, 12, 27)  # Sunday
    out = enhance_voice_task(
        ENGLISH_SPOKEN_TRANSCRIPT,
        skill_catalog=_sample_erp_catalog(),
        llm=None,
        reference_date=ref,
    )

    assert out["detected_language"] == "en"
    assert out["enhancement_source"] == "deterministic"
    assert not out["title"].lower().startswith(("uh", "hey", "we need to"))
    assert "REST API" in out["title"] or "FastAPI" in out["title"]
    assert out["estimated_hours"] == 8.0
    assert out["complexity"] == TaskComplexity.MEDIUM
    assert out["target_deadline"] == date(2026, 12, 30)
    skill_names = {s.skill_name for s in out["required_skills"]}
    assert {"FastAPI", "PostgreSQL", "REST APIs"} <= skill_names

    # Relative weekday test ("قبل يوم الخميس" from Sunday 2026-12-27 -> Thursday 2026-12-31)
    thu_out = enhance_voice_task(
        "عايز نعمل ميزة جديدة في أودو تمنع تحويل المريض لعيادة العلاج الطبيعي غير لما يدفع في الخزنة الأول، "
        "والمهمة دي عاجلة جداً وهتاخد حوالي يومين شغل وعايزها تخلص قبل يوم الخميس",
        skill_catalog=_sample_erp_catalog(),
        llm=None,
        reference_date=ref,
    )
    assert thu_out["detected_language"] == "ar"
    assert not contains_arabic(thu_out["title"])
    assert not contains_arabic(thu_out["description"])
    assert thu_out["estimated_hours"] == 16.0
    assert thu_out["priority"] == TaskPriority.URGENT
    assert thu_out["target_deadline"] == date(2026, 12, 31)


# ===========================================================================
# 3. API Endpoint: Audio Base64 STT, Browser Fallback & Input Validation
# ===========================================================================


def test_voice_intake_api_stt_and_dual_source_fallback(
    test_settings: Settings, pg_engine: Engine
) -> None:
    fake_webm = b"\x1a\x45\xdf\xa3fake-opus-audio-bytes"
    data_uri = "data:audio/webm;codecs=opus;base64," + base64.b64encode(fake_webm).decode("ascii")

    mock_llm = MockLLMProvider(
        responses=[
            json.dumps(
                {
                    "title": "Implement FastAPI PostgreSQL Bulk Import Endpoint",
                    "description": (
                        "Build a validated FastAPI REST endpoint for bulk PostgreSQL price imports "
                        "with structured row-level error reporting and transaction safety."
                    ),
                    "estimated_hours": 12.0,
                    "complexity": "medium",
                    "priority": "high",
                    "target_deadline": "2026-12-30",
                }
            )
        ],
        scripted_transcripts=[ARABIC_ODOO_NURSING_TRANSCRIPT],
    )
    settings = _api_settings(test_settings)
    app_with_stt = create_app(settings, make_container(settings, pg_engine, llm=mock_llm))

    with TestClient(app_with_stt) as client:
        # 1) Viewer role allowed; audio_base64 transcribed by Whisper queue
        r1 = client.post(
            "/api/v1/tasks/voice-intake",
            headers=VIEWER_HEADERS,
            json={
                "audio_base64": data_uri,
                "audio_mime_type": "audio/webm;codecs=opus",
                "transcript": "browser interim fallback that should not be used when whisper succeeds",
                "language_hint": "auto",
                "reference_date": "2026-12-27",
            },
        )
        assert r1.status_code == 200, r1.text
        body1 = r1.json()
        assert body1["transcription_source"] == "whisper"
        assert body1["enhancement_source"] == "llm"
        assert body1["detected_language"] == "ar"
        assert body1["transcript"] == ARABIC_ODOO_NURSING_TRANSCRIPT
        assert not contains_arabic(body1["title"])
        assert not contains_arabic(body1["description"])
        assert body1["estimated_hours"] == 12.0
        assert body1["priority"] == "high"
        assert body1["target_deadline"] == "2026-12-30"
        assert len(body1["required_skills"]) >= 1
        assert mock_llm.stt_calls[0]["size"] == len(fake_webm)

        # 2) Queue is now empty -> STT raises LLMNotConfiguredError, endpoint gracefully falls back to client transcript!
        r2 = client.post(
            "/api/v1/tasks/voice-intake",
            headers=MANAGER_HEADERS,
            json={
                "audio_base64": data_uri,
                "transcript": ENGLISH_SPOKEN_TRANSCRIPT,
                "reference_date": "2026-12-27",
            },
        )
        assert r2.status_code == 200, r2.text
        body2 = r2.json()
        assert body2["transcription_source"] == "browser"
        assert body2["detected_language"] == "en"
        assert body2["transcript"] == ENGLISH_SPOKEN_TRANSCRIPT
        assert not contains_arabic(body2["title"])

        # 3) Audio only when STT queue is empty / unconfigured and NO fallback transcript -> clean 503 error
        r3 = client.post(
            "/api/v1/tasks/voice-intake",
            headers=MANAGER_HEADERS,
            json={"audio_base64": data_uri},
        )
        assert r3.status_code == 503
        assert r3.json()["error"]["code"] == "PROVIDER_UNAVAILABLE"

        # 4) Validation: both audio_base64 and transcript empty -> 422 INVALID_INPUT
        r4 = client.post(
            "/api/v1/tasks/voice-intake",
            headers=MANAGER_HEADERS,
            json={"audio_base64": "   ", "transcript": ""},
        )
        assert r4.status_code == 422
        assert r4.json()["error"]["code"] == "INVALID_INPUT"
        assert "Provide audio_base64 or transcript" in r4.json()["error"]["message"]

        # 5) Validation: malformed base64 -> 422 INVALID_INPUT
        r5 = client.post(
            "/api/v1/tasks/voice-intake",
            headers=MANAGER_HEADERS,
            json={"audio_base64": "%%%not-valid-base64%%%"},
        )
        assert r5.status_code == 422
        assert r5.json()["error"]["code"] == "INVALID_INPUT"

        # 6) Validation: > 8 MB decoded audio payload -> 422 INVALID_INPUT
        oversized_b64 = base64.b64encode(b"\x00" * (8 * 1024 * 1024 + 64)).decode("ascii")
        r_big = client.post(
            "/api/v1/tasks/voice-intake",
            headers=MANAGER_HEADERS,
            json={"audio_base64": oversized_b64},
        )
        assert r_big.status_code == 422
        assert r_big.json()["error"]["code"] == "INVALID_INPUT"

        # 7) Unauthenticated -> 401
        r6 = client.post(
            "/api/v1/tasks/voice-intake",
            json={"transcript": "Build Python FastAPI service"},
        )
        assert r6.status_code == 401


def test_voice_intake_api_offline_without_llm(test_settings: Settings, pg_engine: Engine) -> None:
    settings = _api_settings(test_settings)
    app_offline = create_app(settings, make_container(settings, pg_engine, llm=None))

    with TestClient(app_offline) as client:
        r = client.post(
            "/api/v1/tasks/voice-intake",
            headers=VIEWER_HEADERS,
            json={
                "audio_base64": base64.b64encode(b"offline-audio").decode("ascii"),
                "transcript": ARABIC_ODOO_NURSING_TRANSCRIPT,
                "reference_date": "2026-12-27",
            },
        )
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["transcription_source"] == "browser"
        assert data["enhancement_source"] == "deterministic"
        assert data["detected_language"] == "ar"
        assert not contains_arabic(data["title"])
        assert not contains_arabic(data["description"])
        assert data["estimated_hours"] == 16.0
        assert data["priority"] == "urgent"
        assert data["target_deadline"] == "2026-12-29"
        assert len(data["required_skills"]) >= 1


# ===========================================================================
# 4. OpenAICompatibleProvider.transcribe_audio Unit Tests (Multipart & Fallback)
# ===========================================================================


def test_openai_compatible_transcribe_audio_multipart_and_whisper_fallback() -> None:
    seen_requests: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ct = request.headers.get("content-type", "")
        auth = request.headers.get("authorization", "")
        raw_body = request.read()
        seen_requests.append((ct, auth, raw_body))

        assert request.url.path.endswith("/audio/transcriptions")
        assert ct.startswith("multipart/form-data; boundary=")
        assert auth == "Bearer test-groq-or-openai-key"
        assert b'filename="voice.webm"' in raw_body

        # First call uses whisper-large-v3-turbo -> simulate OpenAI 404 model_not_found
        if b"whisper-large-v3-turbo" in raw_body:
            return httpx.Response(404, json={"error": {"message": "The model does not exist"}})

        assert b"whisper-1" in raw_body
        return httpx.Response(200, json={"text": "  Build FastAPI OAuth2 endpoint urgent  "})

    cfg = LLMConfig(
        provider="openai_compatible",
        model="llama-3.3-70b-versatile",
        base_url="https://api.example.test/v1",
        api_key="test-groq-or-openai-key",
        stt_model="whisper-large-v3-turbo",
        max_retries=1,
    )
    provider = OpenAICompatibleProvider(cfg, transport=httpx.MockTransport(handler), sleep=lambda _: None)

    text = provider.transcribe_audio(
        b"webm-binary-payload",
        mime_type="audio/webm;codecs=opus",
        language_hint="auto",
    )
    assert text == "Build FastAPI OAuth2 endpoint urgent"
    assert len(seen_requests) == 2
    # "auto" must NOT send a "language" form field so Whisper handles bilingual code-switching
    assert b'name="language"' not in seen_requests[0][2]


def test_openai_compatible_transcribe_audio_language_hint_and_error_mapping() -> None:
    def ar_handler(request: httpx.Request) -> httpx.Response:
        body = request.read()
        assert b'name="language"\r\n\r\nar' in body
        assert b'filename="voice.wav"' in body
        return httpx.Response(200, json={"text": "تاسك أودو عاجلة"})

    cfg = llm_config_from_settings(
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            llm_provider="openai_compatible",
            llm_base_url="https://api.groq.test/openai/v1",
            llm_api_key="secret-key",  # type: ignore[arg-type]
            llm_model="llama-3.3-70b-versatile",
        )
    )
    assert cfg.stt_model == "whisper-large-v3-turbo"

    p_ok = OpenAICompatibleProvider(cfg, transport=httpx.MockTransport(ar_handler), sleep=lambda _: None)
    assert p_ok.transcribe_audio(b"RIFF....WAVE", mime_type="audio/wav", language_hint="ar") == "تاسك أودو عاجلة"

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    p_timeout = OpenAICompatibleProvider(
        LLMConfig(
            provider="openai_compatible",
            model="m",
            base_url="https://api.groq.test/openai/v1",
            max_retries=0,
        ),
        transport=httpx.MockTransport(timeout_handler),
        sleep=lambda _: None,
    )
    with pytest.raises(LLMTimeoutError):
        p_timeout.transcribe_audio(b"audio")

    def server_err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "overloaded"})

    p_503 = OpenAICompatibleProvider(
        LLMConfig(
            provider="openai_compatible",
            model="m",
            base_url="https://api.groq.test/openai/v1",
            max_retries=0,
        ),
        transport=httpx.MockTransport(server_err_handler),
        sleep=lambda _: None,
    )
    with pytest.raises(LLMUnavailableError):
        p_503.transcribe_audio(b"audio")

    ollama = OllamaProvider(
        LLMConfig(provider="ollama", model="qwen2.5", base_url="http://localhost:11434"),
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
    )
    with pytest.raises(LLMNotConfiguredError):
        ollama.transcribe_audio(b"audio")
