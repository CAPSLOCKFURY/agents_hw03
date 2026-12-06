# Автономна агентна система підтримки інтернет-магазину (LangGraph + Google Gemini)

Production-подібна реалізація автономної LLM-агентної системи на базі **LangGraph**, **Google Gemini**, **Pydantic v2**, **ChromaDB** та **SqliteSaver** для предметної області **E-Commerce Order & Refund Support** (управління замовленнями, перевірка складів, розрахунок та виконання повернень коштів).

---

## Реалізовані вимоги

### Обов'язкові компоненти
- **5 доменних інструментів (tools)** із формальними Pydantic v2 схемами (`BaseModel`, `Field`, `field_validator`), обробкою помилок та стандартизованим JSON-виходом `{"status": "ok" | "error", "data": ... / "error": ...}` (`src/tools.py`).
- **ReAct-агент у LangGraph** (`src/react_agent.py`) із явним циклом `agent -> safe_tools / risky_tools -> agent`, системним промптом, захисними механізмами (`max_steps=10`, `timeout_seconds=120.0`, детекція повторних викликів інструментів) та JSON-логуванням траєкторії (`trajectory.json`).
- **Plan-and-Execute агент** (`src/plan_execute_agent.py`) із трьома вузлами `planner -> executor -> replanner`, структурованими виходами (`with_structured_output`) на базі Pydantic-моделей `Plan` та `ReplanDecision`, а також виконанням кроків через вкладений ReAct-агент.
- **Checkpointer (`SqliteSaver`)** (`src/hitl_and_checkpoint.py`): збереження стану між запитами, отримання знімку через `graph.get_state()` та відновлення діалогу після перезапуску графа з тим самим файлом SQLite.
- **Agentic RAG із ChromaDB** (`src/knowledge_base.py`): векторна база знань із **10 регламентними документами** українською мовою та RAG-інструментом `search_knowledge_base`; агент самостійно вирішує, коли звертатися до бази знань.
- **Human-in-the-Loop (HITL)** (`src/hitl_and_checkpoint.py`): переривання виконання `interrupt_before=["risky_tools"]` перед ризиковим фінансовим інструментом `process_refund`, повна демонстрація сценаріїв **approve** (затвердження) та **reject** (відхилення через `update_state`).
- **Автоматизовані тести `pytest`** (`tests/test_agent_system.py`): 24 тести, що покривають валідацію всіх Pydantic-схем, інструменти, fallback, ChromaDB, ReAct-цикл і захисти, Plan-and-Execute, SqliteSaver, HITL, async-версію та Mermaid-візуалізацію.

### Додаткові (бонусні) компоненти
1. **Порівняння ReAct vs Plan-and-Execute** на одній багатокроковій задачі (`compare_react_vs_plan_execute`).
2. **Async-версія агента** (`build_async_react_graph`, `run_async_react_agent` з `AsyncSqliteSaver` та `ainvoke`).
3. **Візуалізація графів LangGraph** через `graph.get_graph().draw_mermaid()`.
4. **Дворівнева fallback-стратегія**:
   - На рівні доменного інструменту `check_inventory`: при збої основного API складу (`odesa` / `all`) автоматичне перемикання на резервну репліку (`backup_warehouse_replica`).
   - На рівні LLM (`ResilientGeminiChatModel` у `src/config.py`): автоматична ротація між моделями Google Gemini при тимчасових помилках `503 UNAVAILABLE` або `429 RESOURCE_EXHAUSTED`.

---

## Структура проєкту

```text
agents_hw03/
├── .env.example                 # Шаблон змінних середовища (GEMINI_API_KEY, GEMINI_MODEL)
├── .gitignore                   # Виключає .env, task/, локальні *.db, кеш
├── pytest.ini                   # Конфігурація pytest та pytest-asyncio
├── requirements.txt             # Залежності проєкту
├── main.py                      # Демонстраційний скрипт усіх сценаріїв (Gemini API / --demo-offline)
├── trajectory.json              # Збережений JSON-лог траєкторій виконання та метрик
├── README.md                    # Документація проєкту
├── src/
│   ├── __init__.py
│   ├── config.py                # Зчитування .env, ResilientGeminiChatModel (Google Gemini)
│   ├── knowledge_base.py        # ChromaDB + 10 регламентних документів + локальні n-gram ембедінги
│   ├── tools.py                 # 5 доменних інструментів із Pydantic v2, field_validator та fallback
│   ├── react_agent.py           # ReAct-граф (sync + async), захисти, JSON-логування, draw_mermaid()
│   ├── plan_execute_agent.py    # Plan-and-Execute граф (Plan, ReplanDecision, planner/executor/replanner)
│   └── hitl_and_checkpoint.py   # SqliteSaver, AsyncSqliteSaver, HITL (approve/reject), бенчмарк
└── tests/
    └── test_agent_system.py     # 24 тести pytest
```

---

## Доменні інструменти (Pydantic v2)

| Інструмент | Схема валідації (`field_validator`) | Призначення | Ризиковий (HITL) |
|---|---|---|---|
| `get_order_details` | `OrderDetailsInput` (`^ORD-\d{4,6}$`) | Отримати деталі замовлення, статус, VIP-рівень, SKU, суму | Ні |
| `check_inventory` | `CheckInventoryInput` (`^SKU-[A-Z0-9]{3,10}$`, склад у `{kyiv, lviv, odesa, dnipro, all}`) | Перевірити залишки на складах + автоматичний fallback при збої вузла | Ні |
| `calculate_refund_eligibility` | `CalculateRefundInput` (`order_id`, `reason`, `preferred_method`) | Розрахувати право на повернення, утримання та бонуси (VIP / `store_credit`) | Ні |
| `search_knowledge_base` | `SearchKnowledgeBaseInput` (`query >= 3 символів`, `top_k 1..8`, `category`) | Agentic RAG пошук у ChromaDB (10 документів політик магазину) | Ні |
| `process_refund` | `ProcessRefundInput` (`0 < amount_uah <= 100000`, `reason >= 5 символів`, антифрод) | Фінансова транзакція повернення коштів клієнту | **Так (`interrupt_before`)** |

---

## Архітектура графів LangGraph (Mermaid)

### 1. ReAct + Human-in-the-Loop (`interrupt_before=["risky_tools"]`)

```mermaid
graph TD;
	__start__([__start__])
	agent(agent)
	safe_tools(safe_tools)
	risky_tools["risky_tools (__interrupt = before)"]
	__end__([__end__])
	__start__ --> agent;
	agent -.-> __end__;
	agent -.-> risky_tools;
	agent -.-> safe_tools;
	risky_tools --> agent;
	safe_tools --> agent;
```

### 2. Plan-and-Execute (`planner -> executor -> replanner`)

```mermaid
graph TD;
	__start__([__start__])
	planner(planner)
	executor(executor)
	replanner(replanner)
	__end__([__end__])
	__start__ --> planner;
	executor --> replanner;
	planner --> executor;
	replanner -.-> __end__;
	replanner -.-> executor;
```

---

## Встановлення та запуск

### 1. Встановлення залежностей
```bash
pip install -r requirements.txt
```

### 2. Налаштування API-ключа Google Gemini
Скопіюйте `.env.example` у `.env` та вкажіть свій ключ:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-flash-lite-latest
```
> Файл `.env` додано до `.gitignore` і не потрапляє до репозиторію.

### 3. Запуск демонстрації
```bash
# Основний запуск на реальній моделі Google Gemini (ключ із .env)
python main.py

# Детермінований локальний прогін без витрати денної квоти Gemini API
python main.py --demo-offline
```

### 4. Запуск тестів
```bash
python -m pytest -v
```

---

## Приклади роботи та результати

### Agentic RAG (жива перевірка на Google Gemini `gemini-flash-lite-latest`)
- **Простий фактологічний запит** (*«Який статус та яка сума у замовлення ORD-1002?»*):
  - Викликані інструменти: `['get_order_details']` — агент **самостійно вирішив не звертатися** до ChromaDB.
- **Запит, що потребує правил магазину** (*«Клієнт Ірина (ORD-1003) передумала (`changed_mind`)... уточни правила щодо незворотних категорій»*):
  - Викликані інструменти: `['get_order_details', 'search_knowledge_base', 'calculate_refund_eligibility']` — агент **самостійно звернувся** до ChromaDB, знайшов документ `policy_non_returnable` (категорія `hygiene`) та коректно обґрунтував відмову.

### Порівняння ReAct vs Plan-and-Execute на одній задачі
Задача: *повна перевірка пошкодженого замовлення VIP-клієнта `ORD-1001`, перевірка залишків на всіх складах (із fallback для вузла `odesa`), пошук політики компенсації >5000 грн у ChromaDB та розрахунок суми для `store_credit`.*

| Агент | Кроків верхнього рівня | Викликів інструментів | Fallback на складах | Особливості |
|---|---:|---:|---|---|
| **ReAct** | 5 | 4 (`get_order_details`, `check_inventory`, `search_knowledge_base`, `calculate_refund_eligibility`) | Так (`backup_warehouse_replica`) | Гнучкий послідовний цикл, менше накладних LLM-викликів |
| **Plan-and-Execute** | 2 (2 ітерації `replanner`) | 4 (ті самі інструменти через вкладений ReAct) | Так (`backup_warehouse_replica`) | Явна декомпозиція (`Plan`), контроль прогресу (`ReplanDecision`), структурованіший підсумок |

### Human-in-the-Loop (`interrupt_before=["risky_tools"]`)
- **APPROVE (`ORD-1002`, 4 500 грн):** граф зупинився перед `risky_tools` (`next_nodes=['risky_tools']`), до підтвердження `REFUND_LEDGER` порожній; після `approve_hitl_run()` виконалась транзакція `REF-0001`.
- **REJECT (`ORD-1001`, 32 000 грн):** граф зупинився перед `risky_tools`; після `reject_hitl_run()` інструмент `process_refund` **не виконувався** (у `REFUND_LEDGER` запису немає), а агент сформував коректну відповідь із правилами ескалації.

---

## Результати тестування (`pytest -v`)

```text
============================= test session starts =============================
platform win32 -- Python 3.11.3, pytest-9.2.0, pluggy-1.7.0
configfile: pytest.ini
plugins: anyio-4.15.1, langsmith-0.14.11, asyncio-1.5.0
collected 24 items

tests/test_agent_system.py::test_order_details_schema_valid_and_normalized PASSED [  4%]
tests/test_agent_system.py::test_order_details_schema_invalid[1001] PASSED [  8%]
tests/test_agent_system.py::test_order_details_schema_invalid[ORD-12] PASSED [ 12%]
tests/test_agent_system.py::test_order_details_schema_invalid[ORDER-1001] PASSED [ 16%]
tests/test_agent_system.py::test_order_details_schema_invalid[ORD-ABCDEF] PASSED [ 20%]
tests/test_agent_system.py::test_order_details_schema_invalid[] PASSED   [ 25%]
tests/test_agent_system.py::test_check_inventory_schema_valid_and_invalid_warehouse PASSED [ 29%]
tests/test_agent_system.py::test_calculate_refund_schema_validation PASSED [ 33%]
tests/test_agent_system.py::test_search_kb_schema_validation PASSED      [ 37%]
tests/test_agent_system.py::test_process_refund_schema_limits_and_validators PASSED [ 41%]
tests/test_agent_system.py::test_plan_and_replan_decision_schemas PASSED [ 45%]
tests/test_agent_system.py::test_get_order_details_tool_ok_and_not_found PASSED [ 50%]
tests/test_agent_system.py::test_check_inventory_primary_and_fallback_strategy PASSED [ 54%]
tests/test_agent_system.py::test_calculate_refund_eligibility_business_rules PASSED [ 58%]
tests/test_agent_system.py::test_process_refund_tool_execution_and_duplicate_protection PASSED [ 62%]
tests/test_agent_system.py::test_knowledge_base_chromadb_seed_and_search PASSED [ 66%]
tests/test_agent_system.py::test_react_cycle_with_tool_execution_and_json_log PASSED [ 70%]
tests/test_agent_system.py::test_react_guardrail_repeat_loop_detection PASSED [ 75%]
tests/test_agent_system.py::test_react_guardrail_max_steps_and_timeout PASSED [ 79%]
tests/test_agent_system.py::test_plan_and_execute_flow_with_replan PASSED [ 83%]
tests/test_agent_system.py::test_sqlite_checkpointer_persistence_and_get_state PASSED [ 87%]
tests/test_agent_system.py::test_hitl_approve_and_reject PASSED          [ 91%]
tests/test_agent_system.py::test_async_react_agent_with_async_sqlite_saver PASSED [ 95%]
tests/test_agent_system.py::test_mermaid_graph_visualization PASSED      [100%]

============================= 24 passed in 5.00s ==============================
```
