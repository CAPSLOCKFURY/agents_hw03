"""
Автоматизовані тести pytest для автономної агентної системи:
- Валідація Pydantic v2 схем (>= 5 тестів на коректні та некоректні входи)
- Тести доменних інструментів (JSON-структура, обробка помилок, fallback-стратегія)
- Тести Agentic RAG (ChromaDB, >= 8 документів, пошук та фільтрація)
- Тести ReAct-циклу та захисних механізмів (max_steps, timeout, детекція повторів, JSON-лог)
- Тести Plan-and-Execute (planner -> executor -> replanner)
- Тести Checkpointer (SqliteSaver + get_state + відновлення після перезапуску)
- Тести Human-in-the-Loop (interrupt_before: approve та reject)
- Тести бонусних можливостей (AsyncSqliteSaver + ainvoke, Mermaid-візуалізація)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ValidationError

from src.hitl_and_checkpoint import (
    approve_hitl_run,
    create_sqlite_checkpointer,
    inspect_checkpoint_state,
    reject_hitl_run,
    run_async_react_agent,
    start_hitl_run,
)
from src.knowledge_base import KNOWLEDGE_BASE_DOCUMENTS, KnowledgeBase
from src.plan_execute_agent import Plan, ReplanDecision, build_plan_execute_graph
from src.react_agent import (
    build_react_graph,
    get_graph_mermaid,
    make_initial_react_input,
    run_react_agent,
)
from src.tools import (
    ALL_TOOLS,
    REFUND_LEDGER,
    SAFE_TOOLS,
    CalculateRefundInput,
    CheckInventoryInput,
    OrderDetailsInput,
    ProcessRefundInput,
    SearchKnowledgeBaseInput,
    calculate_refund_eligibility,
    check_inventory,
    get_order_details,
    process_refund,
    reset_mock_databases,
    search_knowledge_base,
)


@pytest.fixture(autouse=True)
def _reset_dbs():
    """Перед кожним тестом скидаємо демонстраційні БД у початковий стан."""
    reset_mock_databases()
    yield
    reset_mock_databases()


# =============================================================================
# Детермінований FakeChatModel для швидких офлайн-тестів LangGraph без мережі
# =============================================================================


class ScriptedChatModel(BaseChatModel):
    """Керована заглушка LLM із підтримкою bind_tools та with_structured_output."""

    responses: list[Any]
    cursor: int = 0
    structured_responses: dict[str, list[Any]] = {}
    delay_seconds: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        idx = min(self.cursor, len(self.responses) - 1)
        self.cursor += 1
        msg = self.responses[idx]
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
        schema_name = schema.__name__
        items = list(self.structured_responses.get(schema_name, []))
        state = {"i": 0}

        class _StructuredRunnable:
            def invoke(self, _input: Any) -> Any:
                idx = min(state["i"], len(items) - 1)
                state["i"] += 1
                return items[idx]

        return _StructuredRunnable()


# =============================================================================
# 1. Тести валідації Pydantic v2 схем (коректні та некоректні входи)
# =============================================================================


def test_order_details_schema_valid_and_normalized():
    model = OrderDetailsInput(order_id="  ord-1001 ")
    assert model.order_id == "ORD-1001"


@pytest.mark.parametrize("bad_id", ["1001", "ORD-12", "ORDER-1001", "ORD-ABCDEF", ""])
def test_order_details_schema_invalid(bad_id: str):
    with pytest.raises(ValidationError):
        OrderDetailsInput(order_id=bad_id)


def test_check_inventory_schema_valid_and_invalid_warehouse():
    valid = CheckInventoryInput(sku="sku-lap2025", warehouse="KYIV")
    assert valid.sku == "SKU-LAP2025"
    assert valid.warehouse == "kyiv"

    with pytest.raises(ValidationError):
        CheckInventoryInput(sku="SKU-LAP2025", warehouse="kharkiv")

    with pytest.raises(ValidationError):
        CheckInventoryInput(sku="BADSKU", warehouse="kyiv")


def test_calculate_refund_schema_validation():
    valid = CalculateRefundInput(order_id="ORD-1002", reason="damaged", preferred_method="store_credit")
    assert valid.order_id == "ORD-1002"
    assert valid.preferred_method == "store_credit"

    with pytest.raises(ValidationError):
        CalculateRefundInput(order_id="ORD-1002", reason="unknown_reason")  # type: ignore[arg-type]


def test_search_kb_schema_validation():
    valid = SearchKnowledgeBaseInput(query="  політика повернення VIP  ", top_k=4, category="VIP")
    assert valid.query == "політика повернення VIP"
    assert valid.category == "vip"

    with pytest.raises(ValidationError):
        SearchKnowledgeBaseInput(query="  ", top_k=3)

    with pytest.raises(ValidationError):
        SearchKnowledgeBaseInput(query="гарантія", top_k=3, category="invalid_cat")


def test_process_refund_schema_limits_and_validators():
    valid = ProcessRefundInput(
        order_id="ord-1002",
        amount_uah=4500.556,
        reason="Підтверджене пошкодження під час доставки",
        refund_method="original_card",
    )
    assert valid.order_id == "ORD-1002"
    assert valid.amount_uah == 4500.56

    with pytest.raises(ValidationError):
        ProcessRefundInput(order_id="ORD-1002", amount_uah=-100, reason="Негативна сума")

    with pytest.raises(ValidationError):
        ProcessRefundInput(order_id="ORD-1002", amount_uah=150000, reason="Понад ліміт")

    with pytest.raises(ValidationError):
        ProcessRefundInput(order_id="ORD-1002", amount_uah=500, reason="   ")


def test_plan_and_replan_decision_schemas():
    plan = Plan(goal="Перевірити повернення", steps=["  Крок 1 ", "Крок 2"])
    assert plan.steps == ["Крок 1", "Крок 2"]

    with pytest.raises(ValidationError):
        Plan(goal="Порожній план", steps=["   "])

    decision = ReplanDecision(action="finish", reasoning="Усі дані зібрано", final_response="Готово")
    assert decision.action == "finish"


# =============================================================================
# 2. Тести доменних інструментів (JSON-формат, помилки, fallback-стратегія)
# =============================================================================


def test_get_order_details_tool_ok_and_not_found():
    ok_res = json.loads(get_order_details.invoke({"order_id": "ORD-1001"}))
    assert ok_res["status"] == "ok"
    assert ok_res["data"]["customer_tier"] == "vip"
    assert ok_res["data"]["sku"] == "SKU-LAP2025"

    err_res = json.loads(get_order_details.invoke({"order_id": "ORD-9999"}))
    assert err_res["status"] == "error"
    assert err_res["error"]["code"] == "ORDER_NOT_FOUND"


def test_check_inventory_primary_and_fallback_strategy():
    # Київ доступний напряму через основний сервіс
    primary_res = json.loads(check_inventory.invoke({"sku": "SKU-HDP500", "warehouse": "kyiv"}))
    assert primary_res["status"] == "ok"
    assert primary_res["data"]["fallback_triggered"] is False
    assert primary_res["data"]["data_source"] == "primary_warehouse_api"
    assert primary_res["data"]["total_available"] == 12

    # Одеса в основному API дає збій -> спрацьовує автоматичний fallback на резервну репліку!
    fallback_res = json.loads(check_inventory.invoke({"sku": "SKU-HDP500", "warehouse": "odesa"}))
    assert fallback_res["status"] == "ok"
    assert fallback_res["data"]["fallback_triggered"] is True
    assert fallback_res["data"]["data_source"] == "backup_warehouse_replica"
    assert fallback_res["data"]["stock_by_warehouse"]["odesa"] == 7


def test_calculate_refund_eligibility_business_rules():
    # VIP + damaged + >5000 грн + store_credit -> 100% повернення + 5% (damaged) + 5% (store_credit)
    vip_res = json.loads(
        calculate_refund_eligibility.invoke(
            {"order_id": "ORD-1001", "reason": "damaged", "preferred_method": "store_credit"}
        )
    )
    assert vip_res["status"] == "ok"
    assert vip_res["data"]["eligible"] is True
    assert vip_res["data"]["recommended_refund_uah"] == 32000.0
    assert vip_res["data"]["extra_bonus_store_credit_uah"] == 3200.0

    # Незворотна категорія hygiene + changed_mind -> відмова
    hyg_res = json.loads(
        calculate_refund_eligibility.invoke({"order_id": "ORD-1003", "reason": "changed_mind"})
    )
    assert hyg_res["status"] == "ok"
    assert hyg_res["data"]["eligible"] is False

    # Вже повернене замовлення ORD-1005 -> відмова (антифрод)
    dup_res = json.loads(
        calculate_refund_eligibility.invoke({"order_id": "ORD-1005", "reason": "damaged"})
    )
    assert dup_res["status"] == "ok"
    assert dup_res["data"]["eligible"] is False


def test_process_refund_tool_execution_and_duplicate_protection():
    res1 = json.loads(
        process_refund.invoke(
            {
                "order_id": "ORD-1002",
                "amount_uah": 4500.0,
                "reason": "Пошкодження товару при транспортуванні",
                "refund_method": "original_card",
            }
        )
    )
    assert res1["status"] == "ok"
    assert res1["data"]["transaction_id"] == "REF-0001"
    assert len(REFUND_LEDGER) == 1

    # Повторне повернення того ж замовлення має бути заблоковано
    res2 = json.loads(
        process_refund.invoke(
            {
                "order_id": "ORD-1002",
                "amount_uah": 4500.0,
                "reason": "Повторна спроба повернення",
                "refund_method": "original_card",
            }
        )
    )
    assert res2["status"] == "error"
    assert res2["error"]["code"] == "ALREADY_REFUNDED"


# =============================================================================
# 3. Тести Agentic RAG (ChromaDB)
# =============================================================================


def test_knowledge_base_chromadb_seed_and_search():
    kb = KnowledgeBase(persist_directory=None, collection_name="test_kb_collection")
    assert kb.count() == len(KNOWLEDGE_BASE_DOCUMENTS)
    assert kb.count() >= 8

    # Пошук VIP-політики
    vip_hits = kb.search("привілеї VIP клієнтів 30 днів безкоштовна зворотна доставка", top_k=2)
    assert len(vip_hits) == 2
    assert any(hit["id"] == "policy_vip_benefits" for hit in vip_hits)

    # Виклик через RAG-інструмент із фільтрацією за категорією
    tool_res = json.loads(
        search_knowledge_base.invoke({"query": "засоби гігієни повернення", "top_k": 2, "category": "restrictions"})
    )
    assert tool_res["status"] == "ok"
    assert tool_res["data"]["matches"][0]["id"] == "policy_non_returnable"


# =============================================================================
# 4. Тести ReAct-циклу, захисних механізмів та JSON-логування
# =============================================================================


def test_react_cycle_with_tool_execution_and_json_log(tmp_path: Path):
    fake_llm = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "tc_1", "name": "get_order_details", "args": {"order_id": "ORD-1001"}}],
            ),
            AIMessage(content="Замовлення ORD-1001 доставлено, клієнт VIP, сума 32000 грн."),
        ]
    )
    traj_file = tmp_path / "test_trajectory.json"
    result = run_react_agent(
        "Перевір замовлення ORD-1001",
        llm=fake_llm,
        tools=SAFE_TOOLS,
        trajectory_path=traj_file,
    )

    assert result["termination_reason"] == "completed"
    assert result["steps"] == 2
    assert result["tools_used"] == ["get_order_details"]
    assert "ORD-1001" in result["final_answer"]
    assert traj_file.exists()
    loaded = json.loads(traj_file.read_text(encoding="utf-8"))
    assert loaded["agent_type"] == "ReAct"
    assert len(loaded["trajectory"]) >= 3


def test_react_guardrail_repeat_loop_detection():
    # Модель намагається двічі викликати get_order_details з однаковими аргументами
    fake_llm = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "tc_1", "name": "get_order_details", "args": {"order_id": "ORD-1001"}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "tc_2", "name": "get_order_details", "args": {"order_id": "ORD-1001"}}],
            ),
        ]
    )
    result = run_react_agent("Запит із зацикленням", llm=fake_llm, tools=SAFE_TOOLS, max_steps=10)
    assert result["termination_reason"] == "repeat_loop_detected"
    assert any(ev.get("guard_event") == "repeat_loop_detected" for ev in result["trajectory"])


def test_react_guardrail_max_steps_and_timeout():
    # Перевірка max_steps=2 з різними викликами
    fake_llm_steps = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "tc_1", "name": "get_order_details", "args": {"order_id": "ORD-1001"}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "tc_2", "name": "get_order_details", "args": {"order_id": "ORD-1002"}}],
            ),
        ]
    )
    res_steps = run_react_agent("Тест ліміту кроків", llm=fake_llm_steps, tools=SAFE_TOOLS, max_steps=2)
    assert res_steps["termination_reason"] == "max_steps_reached"

    # Перевірка timeout
    fake_llm_slow = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "tc_1", "name": "get_order_details", "args": {"order_id": "ORD-1001"}}],
            ),
            AIMessage(content="Фінал"),
        ],
        delay_seconds=0.06,
    )
    res_timeout = run_react_agent(
        "Тест таймауту",
        llm=fake_llm_slow,
        tools=SAFE_TOOLS,
        timeout_seconds=0.03,
    )
    assert res_timeout["termination_reason"] == "timeout_exceeded"


# =============================================================================
# 5. Тест Plan-and-Execute (planner -> executor -> replanner)
# =============================================================================


def test_plan_and_execute_flow_with_replan():
    fake_llm = ScriptedChatModel(
        responses=[
            # Виконання кроку 1 вкладеним ReAct-агентом
            AIMessage(
                content="",
                tool_calls=[{"id": "e1", "name": "get_order_details", "args": {"order_id": "ORD-1001"}}],
            ),
            AIMessage(content="Деталі ORD-1001 отримано: VIP, ноутбук, 32000 грн."),
            # Виконання оновленого кроку 2 після replan
            AIMessage(
                content="",
                tool_calls=[{"id": "e2", "name": "check_inventory", "args": {"sku": "SKU-LAP2025", "warehouse": "lviv"}}],
            ),
            AIMessage(content="На складі Львів є 3 ноутбуки SKU-LAP2025."),
        ],
        structured_responses={
            "Plan": [
                Plan(
                    goal="Перевірити замовлення ORD-1001 і наявність заміни",
                    steps=["Отримати деталі замовлення ORD-1001", "Перевірити склад Київ"],
                )
            ],
            "ReplanDecision": [
                ReplanDecision(
                    action="replan",
                    reasoning="На складі Київ може бути 0 — перевіряємо Львів.",
                    updated_steps=["Перевірити наявність SKU-LAP2025 на складі Львів"],
                ),
                ReplanDecision(
                    action="finish",
                    reasoning="Зібрано деталі замовлення та підтверджено наявність 3 одиниць у Львові.",
                    final_response="Замовлення ORD-1001 належить VIP-клієнту; доступна заміна зі складу Львів (3 шт).",
                ),
            ],
        },
    )

    graph = build_plan_execute_graph(llm=fake_llm, tools=SAFE_TOOLS)
    final_state = graph.invoke(
        {
            "input": "Перевір ORD-1001 і знайди заміну",
            "goal": "",
            "plan": [],
            "past_steps": [],
            "replan_count": 0,
            "response": None,
            "trajectory": [],
        }
    )

    assert len(final_state["past_steps"]) == 2
    assert final_state["replan_count"] == 2
    assert "Львів" in (final_state["response"] or "")


# =============================================================================
# 6. Тести Checkpointer (SqliteSaver) та Human-in-the-Loop (approve + reject)
# =============================================================================


def test_sqlite_checkpointer_persistence_and_get_state(tmp_path: Path):
    db_file = tmp_path / "state.db"
    thread_id = "test-persist-thread"

    saver1, conn1 = create_sqlite_checkpointer(db_file)
    try:
        llm1 = ScriptedChatModel(responses=[AIMessage(content="Запам'ятав замовлення ORD-1001.")])
        g1 = build_react_graph(llm=llm1, tools=SAFE_TOOLS, checkpointer=saver1)
        g1.invoke(make_initial_react_input("Перевір ORD-1001"), config={"configurable": {"thread_id": thread_id}})
        snap1 = inspect_checkpoint_state(g1, thread_id)
        assert snap1["messages_count"] == 2
        assert snap1["checkpoint_id"] is not None
    finally:
        conn1.close()

    # Нове з'єднання та новий граф — стан відновлюється з того самого файлу SQLite
    saver2, conn2 = create_sqlite_checkpointer(db_file)
    try:
        llm2 = ScriptedChatModel(responses=[AIMessage(content="Продовжуємо роботу з ORD-1001.")])
        g2 = build_react_graph(llm=llm2, tools=SAFE_TOOLS, checkpointer=saver2)
        restored = inspect_checkpoint_state(g2, thread_id)
        assert restored["messages_count"] == 2
        assert restored["checkpoint_id"] == snap1["checkpoint_id"]
    finally:
        conn2.close()


def test_hitl_approve_and_reject(tmp_path: Path):
    db_file = tmp_path / "hitl.db"
    saver, conn = create_sqlite_checkpointer(db_file)
    try:
        # --- Сценарій APPROVE ---
        llm_approve = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "risk_1",
                            "name": "process_refund",
                            "args": {
                                "order_id": "ORD-1002",
                                "amount_uah": 4500.0,
                                "reason": "Підтверджене пошкодження товару",
                                "refund_method": "original_card",
                            },
                        }
                    ],
                ),
                AIMessage(content="Повернення 4500 грн за ORD-1002 успішно виконано."),
            ]
        )
        g_approve = build_react_graph(llm=llm_approve, tools=ALL_TOOLS, checkpointer=saver, enable_hitl=True)
        started_a = start_hitl_run(g_approve, "Поверни кошти за ORD-1002", thread_id="hitl-a")
        assert started_a["interrupted"] is True
        assert started_a["snapshot"]["next_nodes"] == ["risky_tools"]
        assert len(REFUND_LEDGER) == 0  # Ще НЕ виконано до підтвердження!

        resolved_a = approve_hitl_run(g_approve, thread_id="hitl-a")
        assert resolved_a["decision"] == "approved"
        assert len(REFUND_LEDGER) == 1
        assert REFUND_LEDGER[0]["order_id"] == "ORD-1002"

        # --- Сценарій REJECT ---
        llm_reject = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "risk_2",
                            "name": "process_refund",
                            "args": {
                                "order_id": "ORD-1001",
                                "amount_uah": 32000.0,
                                "reason": "Запит клієнта на повернення ноутбука",
                                "refund_method": "original_card",
                            },
                        }
                    ],
                ),
                AIMessage(content="Оператор відхилив автоматичне повернення. Передано на ескалацію."),
            ]
        )
        g_reject = build_react_graph(llm=llm_reject, tools=ALL_TOOLS, checkpointer=saver, enable_hitl=True)
        started_b = start_hitl_run(g_reject, "Поверни кошти за ORD-1001", thread_id="hitl-b")
        assert started_b["interrupted"] is True

        resolved_b = reject_hitl_run(g_reject, thread_id="hitl-b", rejection_reason="Потрібна перевірка чека")
        assert resolved_b["decision"] == "rejected"
        # Реєстр повернень НЕ змінився (ORD-1001 не був списаний!)
        assert len(REFUND_LEDGER) == 1
        assert "відхилив" in resolved_b["final_answer"].lower() or "ескалац" in resolved_b["final_answer"].lower()
    finally:
        conn.close()


# =============================================================================
# 7. Бонусні тести: AsyncSqliteSaver + ainvoke та Mermaid-візуалізація
# =============================================================================


@pytest.mark.asyncio
async def test_async_react_agent_with_async_sqlite_saver(tmp_path: Path):
    fake_llm = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "a1", "name": "check_inventory", "args": {"sku": "SKU-HDP500", "warehouse": "odesa"}}],
            ),
            AIMessage(content="Через резервну базу на складі Одеса знайдено 7 одиниць SKU-HDP500."),
        ]
    )
    res = await run_async_react_agent(
        "Перевір склад Одеса для SKU-HDP500",
        db_path=tmp_path / "async.db",
        llm=fake_llm,
        tools=SAFE_TOOLS,
    )
    assert res["agent_type"] == "AsyncReAct"
    assert res["checkpoint_id"] is not None
    assert "7" in res["final_answer"]


def test_mermaid_graph_visualization():
    fake_llm = ScriptedChatModel(responses=[AIMessage(content="OK")])
    react_mermaid = get_graph_mermaid(build_react_graph(llm=fake_llm, tools=ALL_TOOLS, enable_hitl=True))
    plan_mermaid = get_graph_mermaid(build_plan_execute_graph(llm=fake_llm, tools=SAFE_TOOLS))

    assert "agent" in react_mermaid and "safe_tools" in react_mermaid and "risky_tools" in react_mermaid
    assert "planner" in plan_mermaid and "executor" in plan_mermaid and "replanner" in plan_mermaid
