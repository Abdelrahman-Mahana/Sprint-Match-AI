# خريطة الطريق البصرية الكاملة لانتقال الـ Request بين الملفات
### *(SprintMatch AI — Visual Request Roadmap)*

> [!NOTE]
> الخريطة مطابقة لهيكل الملفات الفعلي الحالي في المشروع (**10 ملفات بايثون في `app/` + واجهة `app/static/index.html`**).

---

## 1) الخريطة الرئيسية: رحلة الـ Request من أول الـ Task حتى النتيجة

```mermaid
flowchart TD
    UI["1. app/static/index.html : runRecommendationAgent()"] -->|"POST /api/v1/agent/recommend/stream"| MW["2. app/main.py : request_id_middleware()"]
    MW --> DEPS["3. app/routes.py + app/config.py : Auth, RateLimit & RequestContext"]
    DEPS --> API["4. app/routes.py : recommend_stream() + app/models.py : RecommendationRequest"]
    API --> SVC["5. app/agent.py : RecommendationService.astream()"]
    SVC --> RT["app/agent.py : AgentRuntime + CheckpointStore + app/llm.py : metered()"]
    RT --> G["LangGraph 15-Node StateGraph Execution - app/agent.py"]

    subgraph GRAPH ["رحلة العقد الـ 15 داخل app/agent.py"]
        N1["6. validate_request() - uow.ping()"] --> N2["7. load_task_context() - app/engine.py : TaskService + resolve_window()"]
        N2 --> N3["8. task_analysis() - app/engine.py : TaskAnalyzer.analyze() + app/llm.py"]
        N3 -->|"READY"| N4["9. workforce_research_agent() <-> tool_execution (20 Tools in app/tools.py)"]
        N4 --> N5["10. load_authoritative_data() - app/database.py or app/adaptive_db.py"]
        N5 --> N6["11. build_employee_context() - app/engine.py : assess_skill()"]
        N6 --> N78["12. calculate_availability() + calculate_workload() - app/engine.py"]
        N78 --> N9["13. eligibility_filter() - app/engine.py : evaluate_eligibility()"]
        N9 -->|"Eligible >= 1"| N10["14. performance_analysis() - app/engine.py : summarize_performance()"]
        N10 --> N11["15. recommendation_engine() - app/engine.py : RecommendationEngine"]
        N11 --> N12["16. explanation_agent() - app/engine.py : generate_explanation()"]
        N12 --> N13["17. final_validation() + build_response()"]
        N13 --> N15["18. save_recommendation() - persist_run() - app/database.py"]
    end

    G --> SSE["19. SSE Result Event - app/static/index.html : renderRecommendationResults()"]
    SSE -.->|"بقرار يدوي فقط من المدير"| ASSIGN["20. POST /api/v1/tasks/assign - app/routes.py : assign_task_to_employee()"]
```

---

## 2) تفصيل حلقة البحث والأدوات الـ 20 (`ReAct Loop` + `Adaptive DB`)

```mermaid
flowchart LR
    NODE["app/agent.py : workforce_research_agent()"] -->|"AIMessage with tool_calls"| ROUTE{"after_research()"}
    ROUTE -->|"Within Budget: 5 rounds, 20 calls, 10 profiles"| POLICY["app/tools.py : ToolCallPolicy (7 Safety Gates)"]
    ROUTE -->|"Done or Disabled"| GROUND["_ground() drops unseen employee_code"]

    POLICY -->|"Read-Only + Timeout + Bounded JSON"| QUERY["app/tools.py : AgentQueryService"]
    QUERY -->|"Deterministic Core"| ENG["app/engine.py : RecommendationPipeline & WorkforceCalculator"]
    QUERY -->|"native mode"| NATIVE["app/database.py : SqlAlchemyUnitOfWork"]
    QUERY -->|"adaptive mode"| ADAPT["app/adaptive_db.py : AdaptiveUnitOfWork & SchemaDiscovery"]

    POLICY -->|"ToolMessage + SSE tool event"| NODE
```

---

## 3) التسلسل الزمني لتبادل الرسائل والبث الحي (`Sequence Diagram`)

```mermaid
sequenceDiagram
    actor PM as Manager UI (index.html)
    participant MW as main.py & routes.py
    participant AG as agent.py (LangGraph)
    participant TL as tools.py (20 Tools)
    participant EN as engine.py (Deterministic Core)
    participant LLM as llm.py (Optional)
    participant DB as database.py & adaptive_db.py

    PM->>MW: POST /api/v1/agent/recommend/stream (X-API-Key + Task JSON)
    MW->>MW: request_id_middleware + SHA-256 Auth + RateLimiter + Tenant Scope
    MW->>AG: RecommendationService.astream() + AsyncPostgresSaver
    AG-->>PM: SSE event: started

    AG->>DB: validate_request() and load_task_context()
    AG->>EN: task_analysis() - split_instruction_like + SkillCatalogIndex
    opt Missing fields and LLM enabled
        EN->>LLM: complete_structured(LLMTaskAnalysisOutput)
        LLM-->>EN: Validated suggestions + evidence quotes
    end
    AG-->>PM: SSE event: node (task_analysis + inferred_fields)

    loop Bounded ReAct Loop (Max 5 rounds / 20 calls)
        AG->>LLM: workforce_research_agent()
        LLM-->>AG: Request read-only tool call
        AG->>TL: ToolCallPolicy (Allowlist, Schema, Role, Cache, Budget, Timeout)
        TL->>DB: Read-only query via AgentQueryService
        DB-->>TL: Bounded JSON (max 12K chars)
        TL-->>AG: ToolMessage
        AG-->>PM: SSE event: tool
    end

    AG->>DB: load_authoritative_data() into RunWorkspace
    AG->>EN: assess_skill() - WorkforceCalculator - evaluate_eligibility()
    AG-->>PM: SSE event: node (eligibility counts and exclusion reasons)

    opt At least 1 eligible candidate
        AG->>DB: performance_analysis() from task_outcomes
        AG->>EN: summarize_performance() with Bayesian Shrinkage
    end

    AG->>EN: recommendation_engine() - 7 Weighted Criteria + Tie-Breakers
    AG->>EN: explanation_agent() - Deterministic or Grounded LLM Rationale
    AG->>DB: final_validation() - Re-query DB and re-score Rank 1
    AG->>DB: save_recommendation() - persist_run() into internal DB
    AG-->>PM: SSE event: result (Full RecommendationResponse)
    PM->>PM: renderRecommendationResults()

    opt Manager clicks Confirm Assignment
        PM->>MW: POST /api/v1/tasks/assign
        MW->>DB: Write TaskAssignmentModel in task_assignments
    end
```

---

## 4) جدول الملفات الـ 11 في `app/` ودور كل ملف في الرحلة

| # | الملف الفعلي | الدور الرئيسي في الرحلة | أهم الدوال / الكلاسات |
|---|---|---|---|
| **1** | [app/static/index.html](file:///c:/extra-addons17/scram%20agent/app/static/index.html) | واجهة المستخدم وبث SSE | [`runRecommendationAgent()`](file:///c:/extra-addons17/scram%20agent/app/static/index.html#L3503)، [`renderRecommendationResults()`](file:///c:/extra-addons17/scram%20agent/app/static/index.html#L3718)، [`/api/v1/tasks/assign`](file:///c:/extra-addons17/scram%20agent/app/static/index.html#L4258) |
| **2** | [app/main.py](file:///c:/extra-addons17/scram%20agent/app/main.py) | تشغيل FastAPI والـ Middleware | [`create_app()`](file:///c:/extra-addons17/scram%20agent/app/main.py#L67)، [`request_id_middleware()`](file:///c:/extra-addons17/scram%20agent/app/main.py#L139) |
| **3** | [app/config.py](file:///c:/extra-addons17/scram%20agent/app/config.py) | الإعدادات والأمان واللوجات | [`ApiKeyAuthenticator`](file:///c:/extra-addons17/scram%20agent/app/config.py#L360)، [`RateLimiter`](file:///c:/extra-addons17/scram%20agent/app/config.py#L377)، [`Settings`](file:///c:/extra-addons17/scram%20agent/app/config.py#L62) |
| **4** | [app/routes.py](file:///c:/extra-addons17/scram%20agent/app/routes.py) | نقاط نهاية الـ API والصلاحيات | [`get_principal()`](file:///c:/extra-addons17/scram%20agent/app/routes.py#L121)، [`recommend_stream()`](file:///c:/extra-addons17/scram%20agent/app/routes.py#L352)، [`assign_task_to_employee()`](file:///c:/extra-addons17/scram%20agent/app/routes.py#L644) |
| **5** | [app/models.py](file:///c:/extra-addons17/scram%20agent/app/models.py) | نماذج Domain وPydantic وORM | `RecommendationRequest`، `RecommendationResponse`، `ScoringConfig`، `UnitOfWork` |
| **6** | [app/agent.py](file:///c:/extra-addons17/scram%20agent/app/agent.py) | الـ LangGraph كاملًا (15 عقدة + SSE) | [`RecommendationService`](file:///c:/extra-addons17/scram%20agent/app/agent.py#L1849)، [`build_graph()`](file:///c:/extra-addons17/scram%20agent/app/agent.py#L1554)، [`AgentRuntime`](file:///c:/extra-addons17/scram%20agent/app/agent.py#L1623) |
| **7** | [app/tools.py](file:///c:/extra-addons17/scram%20agent/app/tools.py) | الـ 20 أداة Read-Only وحواجزها | [`ToolCallPolicy`](file:///c:/extra-addons17/scram%20agent/app/tools.py#L1250)، [`AgentQueryService`](file:///c:/extra-addons17/scram%20agent/app/tools.py#L332)، [`RunWorkspace`](file:///c:/extra-addons17/scram%20agent/app/tools.py#L160) |
| **8** | [app/engine.py](file:///c:/extra-addons17/scram%20agent/app/engine.py) | المحرك الذكي والحسابي الحتمي | [`TaskAnalyzer`](file:///c:/extra-addons17/scram%20agent/app/engine.py#L1035)، [`WorkforceCalculator`](file:///c:/extra-addons17/scram%20agent/app/engine.py#L1940)، [`RecommendationEngine`](file:///c:/extra-addons17/scram%20agent/app/engine.py#L2675) |
| **9** | [app/llm.py](file:///c:/extra-addons17/scram%20agent/app/llm.py) | بوابة مزودي الـ LLM وقياس التوكنز | [`build_llm_provider()`](file:///c:/extra-addons17/scram%20agent/app/llm.py#L1056)، [`ProviderChatModel`](file:///c:/extra-addons17/scram%20agent/app/llm.py#L947)، [`metered()`](file:///c:/extra-addons17/scram%20agent/app/llm.py#L57) |
| **10** | [app/database.py](file:///c:/extra-addons17/scram%20agent/app/database.py) | مستودعات PostgreSQL الأصلية | [`SqlAlchemyUnitOfWorkFactory`](file:///c:/extra-addons17/scram%20agent/app/database.py#L1374)، [`SqlRecommendationRepository`](file:///c:/extra-addons17/scram%20agent/app/database.py#L1008) |
| **11** | [app/adaptive_db.py](file:///c:/extra-addons17/scram%20agent/app/adaptive_db.py) | الاستكشاف التكيفي وقراءة أي SQL DB | [`resolve()`](file:///c:/extra-addons17/scram%20agent/app/adaptive_db.py#L3446)، [`SchemaDiscovery`](file:///c:/extra-addons17/scram%20agent/app/adaptive_db.py#L778)، [`AdaptiveUnitOfWork`](file:///c:/extra-addons17/scram%20agent/app/adaptive_db.py#L3190) |
