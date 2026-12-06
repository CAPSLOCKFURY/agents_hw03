"""
Головний демонстраційний скрипт автономної агентної системи підтримки інтернет-магазину.
За замовчуванням працює на реальній моделі Google Gemini (API-ключ із .env).
Додатково підтримує прапорець `--demo-offline` для детермінованого локального прогону
без витрати квот API. Зберігає повний JSON-лог траєкторії у trajectory.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.config import PROJECT_ROOT, get_gemini_model_name, get_llm
from src.hitl_and_checkpoint import (
    compare_react_vs_plan_execute,
    demo_checkpoint_persistence_and_recovery,
    demo_hitl_approve_and_reject,
    run_async_react_agent,
)
from src.knowledge_base import get_knowledge_base
from src.plan_execute_agent import Plan, ReplanDecision, build_plan_execute_graph
from src.react_agent import build_react_graph, get_graph_mermaid, run_react_agent, save_trajectory
from src.tools import ALL_TOOLS, REFUND_LEDGER, SAFE_TOOLS, reset_mock_databases


class OfflineDemoChatModel(BaseChatModel):
    """
    Детермінована локальна модель для режиму `--demo-offline`, яка відтворює
    реалістичні виклики інструментів, structured outputs та відповіді українською мовою.
    """

    @property
    def _llm_type(self) -> str:
        return "offline-demo-gemini-simulator"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = self._decide_next_message(messages)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _decide_next_message(self, messages: list[BaseMessage]) -> AIMessage:
        human_texts = [str(m.content) for m in messages if m.type == "human"]
        last_human = human_texts[-1] if human_texts else ""
        full_human = "\n".join(human_texts)
        called_tools = [m.name for m in messages if isinstance(m, ToolMessage)]
        tool_contents = [str(m.content) for m in messages if isinstance(m, ToolMessage)]

        # Обробка відхилення HITL (HUMAN_REJECTED)
        if any("HUMAN_REJECTED" in c for c in tool_contents):
            return AIMessage(
                content=(
                    "Оператор відхилив автоматичне повернення коштів за замовленням ORD-1001 "
                    "(сума перевищує 10 000 грн — потрібне фото пошкодження та схвалення керівника зміни). "
                    "За правилами ескалації ви можете надати фото на escalation@shop-support.ua "
                    "або обрати альтернативу: безкоштовний обмін зі складу Львів (3 шт у наявності) "
                    "чи гарантійне обслуговування."
                )
            )

        # Обробка успішного виконання process_refund
        if "process_refund" in called_tools:
            return AIMessage(
                content=(
                    "Повернення коштів успішно виконано після підтвердження оператора! "
                    "Транзакція REF-0001 на суму 4 500 грн за замовленням ORD-1002 оформлена на картку "
                    "original_card (зарахування 1–3 банківські дні)."
                )
            )

        # Вкладений крок Plan-and-Execute
        if "ВИКОНАЙ ЗАРАЗ ТІЛЬКИ ЦЕЙ КРОК:" in last_human:
            step_part = last_human.split("ВИКОНАЙ ЗАРАЗ ТІЛЬКИ ЦЕЙ КРОК:", 1)[1]
            if "деталі замовлення" in step_part.lower() or "склад" in step_part.lower():
                if "get_order_details" not in called_tools and "ORD-1001" in full_human:
                    return AIMessage(
                        content="",
                        tool_calls=[{"id": "pe_1", "name": "get_order_details", "args": {"order_id": "ORD-1001"}}],
                    )
                if "check_inventory" not in called_tools:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {"id": "pe_2", "name": "check_inventory", "args": {"sku": "SKU-LAP2025", "warehouse": "all"}}
                        ],
                    )
                return AIMessage(
                    content=(
                        "Замовлення ORD-1001: VIP-клієнт Олена Коваленко, Ноутбук Ultrabook Pro 14 "
                        "(SKU-LAP2025, 32 000 грн, 5 днів з доставки). Залишки через резервний fallback-склад: "
                        "Київ — 0, Львів — 3, Одеса — 2, Дніпро — 1 (усього 6 шт)."
                    )
                )
            if "базі знань" in step_part.lower() or "розраху" in step_part.lower():
                if "search_knowledge_base" not in called_tools:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "pe_3",
                                "name": "search_knowledge_base",
                                "args": {"query": "пошкоджений товар дорожче 5000 грн компенсація бонус", "top_k": 2},
                            }
                        ],
                    )
                if "calculate_refund_eligibility" not in called_tools:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "pe_4",
                                "name": "calculate_refund_eligibility",
                                "args": {
                                    "order_id": "ORD-1001",
                                    "reason": "damaged",
                                    "preferred_method": "store_credit",
                                },
                            }
                        ],
                    )
                return AIMessage(
                    content=(
                        "Політика підтверджує 100% повернення без утримань + 5% бонусу за пошкоджений товар >5000 грн "
                        "+ 5% бонусу за store_credit. До повернення: 32 000 грн та 3 200 грн бонусів у store_credit."
                    )
                )

        # Async запит про склад Одеса
        if "SKU-HDP500" in last_human and "odesa" in last_human.lower():
            if "check_inventory" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "as_1", "name": "check_inventory", "args": {"sku": "SKU-HDP500", "warehouse": "odesa"}}
                    ],
                )
            return AIMessage(
                content=(
                    "На складі Одеса (odesa) доступно 7 одиниць товару SKU-HDP500. "
                    "Оскільки основний API складу був недоступний, автоматично спрацював fallback на резервну репліку."
                )
            )

        # Checkpointer Turn 2 (пам'ять попереднього замовлення ORD-1001)
        if "цей самий товар із попереднього замовлення" in last_human:
            if "check_inventory" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "cp_2", "name": "check_inventory", "args": {"sku": "SKU-LAP2025", "warehouse": "all"}}
                    ],
                )
            return AIMessage(
                content=(
                    "Так, ноутбук Ultrabook Pro 14 (SKU-LAP2025 із замовлення ORD-1001) є в наявності "
                    "на складах для обміну: Львів — 3 шт, Одеса — 2 шт (через резервний fallback), Дніпро — 1 шт."
                )
            )

        # HITL сценарій APPROVE / REJECT (з проханням викликати process_refund)
        if "process_refund" in last_human:
            order_id = "ORD-1002" if "ORD-1002" in last_human else "ORD-1001"
            amount = 4500.0 if order_id == "ORD-1002" else 32000.0
            if "get_order_details" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": f"h1_{order_id}", "name": "get_order_details", "args": {"order_id": order_id}}],
                )
            if "calculate_refund_eligibility" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"h2_{order_id}",
                            "name": "calculate_refund_eligibility",
                            "args": {"order_id": order_id, "reason": "damaged", "preferred_method": "original_card"},
                        }
                    ],
                )
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"h3_{order_id}",
                        "name": "process_refund",
                        "args": {
                            "order_id": order_id,
                            "amount_uah": amount,
                            "reason": f"Пошкодження товару в замовленні {order_id}",
                            "refund_method": "original_card",
                        },
                    }
                ],
            )

        # Складна задача порівняння ReAct (ORD-1001, 4 підпункти)
        if "ORD-1001" in last_human and "store_credit" in last_human:
            if "get_order_details" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "get_order_details", "args": {"order_id": "ORD-1001"}}],
                )
            if "check_inventory" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c2", "name": "check_inventory", "args": {"sku": "SKU-LAP2025", "warehouse": "all"}}
                    ],
                )
            if "search_knowledge_base" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "c3",
                            "name": "search_knowledge_base",
                            "args": {"query": "пошкоджений товар 5000 грн бонус заміна", "top_k": 2},
                        }
                    ],
                )
            if "calculate_refund_eligibility" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "c4",
                            "name": "calculate_refund_eligibility",
                            "args": {"order_id": "ORD-1001", "reason": "damaged", "preferred_method": "store_credit"},
                        }
                    ],
                )
            return AIMessage(
                content=(
                    "Рекомендація по замовленню ORD-1001 (VIP-клієнт Олена Коваленко, Ноутбук Ultrabook Pro 14):\n"
                    "1. Деталі: доставлено 5 днів тому, сума 32 000 грн.\n"
                    "2. Склади (із fallback-реплікою через збій вузла odesa): Київ — 0, Львів — 3, Одеса — 2, Дніпро — 1.\n"
                    "3. Політика пошкоджених товарів >5000 грн: 100% повернення без утримань + 5% компенсаційного бонусу.\n"
                    "4. Розрахунок при store_credit: повернення 32 000 грн + 3 200 грн бонусів (5% за пошкодження + 5% за store_credit).\n"
                    "Фінансова операція очікує схвалення оператора (Human-in-the-Loop)."
                )
            )

        # Agentic RAG запит із політикою (ORD-1003)
        if "ORD-1003" in last_human:
            if "get_order_details" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "r1", "name": "get_order_details", "args": {"order_id": "ORD-1003"}}],
                )
            if "search_knowledge_base" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "r2",
                            "name": "search_knowledge_base",
                            "args": {"query": "незворотні категорії засоби гігієни changed_mind", "top_k": 2},
                        }
                    ],
                )
            if "calculate_refund_eligibility" not in called_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "r3",
                            "name": "calculate_refund_eligibility",
                            "args": {"order_id": "ORD-1003", "reason": "changed_mind"},
                        }
                    ],
                )
            return AIMessage(
                content=(
                    "Замовлення ORD-1003 (Електрична зубна щітка CleanPro, 1 800 грн) належить до категорії "
                    "'hygiene' (засоби гігієни). Згідно з правилами магазину (документ policy_non_returnable), "
                    "товари гігієни належної якості не підлягають поверненню з причини 'changed_mind'. "
                    "Повернення можливе лише у разі підтвердженого браку або помилки комплектації."
                )
            )

        # Простий запит (ORD-1002 або ORD-1001) БЕЗ RAG
        order_id = "ORD-1002" if "ORD-1002" in last_human else "ORD-1001"
        if "get_order_details" not in called_tools:
            return AIMessage(
                content="",
                tool_calls=[{"id": f"s_{order_id}", "name": "get_order_details", "args": {"order_id": order_id}}],
            )
        if order_id == "ORD-1002":
            return AIMessage(
                content="Замовлення ORD-1002 (Бездротові навушники SoundMax, Максим Шевченко): статус delivered, сума 4 500 грн."
            )
        return AIMessage(
            content="Замовлення ORD-1001: клієнт Олена Коваленко (VIP), Ноутбук Ultrabook Pro 14 (SKU-LAP2025), 32 000 грн, статус delivered."
        )

    def bind_tools(self, tools: Any, **kwargs: Any) -> "OfflineDemoChatModel":
        return self

    def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
        schema_name = schema.__name__

        class _OfflineStructured:
            def invoke(self, messages: Any) -> Any:
                prompt = "\n".join(str(getattr(m, "content", m)) for m in messages)
                if schema_name == "Plan":
                    return Plan(
                        goal="Провести повний аналіз пошкодженого замовлення ORD-1001, перевірити склади та розрахувати компенсацію",
                        steps=[
                            "Отримати деталі замовлення ORD-1001 та перевірити наявність SKU-LAP2025 на всіх складах (all).",
                            "Уточнити в базі знань політику щодо пошкоджених товарів >5000 грн і розрахувати суму повернення при store_credit.",
                        ],
                    )
                if "Виконані кроки:" in prompt and "Ітерація переплановування: 1" in prompt:
                    return ReplanDecision(
                        action="continue",
                        reasoning="Отримано деталі замовлення та залишки на складах (включно з резервним fallback); переходимо до перевірки політики та розрахунку суми.",
                        updated_steps=[],
                        final_response=None,
                    )
                return ReplanDecision(
                    action="finish",
                    reasoning="Усі факти зібрано: деталі замовлення, залишки на 4 складах, правила бази знань та точний розрахунок компенсації.",
                    updated_steps=[],
                    final_response=(
                        "Комплексна рекомендація (Plan-and-Execute) для VIP-клієнта Олени Коваленко (ORD-1001):\n"
                        "- Замовлення: Ноутбук Ultrabook Pro 14 (SKU-LAP2025), 32 000 грн, доставлено 5 днів тому.\n"
                        "- Залишки для заміни (спрацював fallback на резервний склад через збій вузла odesa): "
                        "Львів — 3 шт, Одеса — 2 шт, Дніпро — 1 шт (Київ — 0 шт).\n"
                        "- Політика магазину: для пошкоджених товарів >5000 грн діє 100% повернення без утримань + 5% бонусу.\n"
                        "- Розрахунок для store_credit: 32 000 грн повернення + 3 200 грн бонусів (5% пошкодження + 5% за store_credit).\n"
                        "- Виконання фінансового повернення потребує підтвердження оператора (Human-in-the-Loop)."
                    ),
                )

        return _OfflineStructured()


def _section(title: str) -> None:
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Демонстрація автономної агентної системи (LangGraph + Gemini)")
    parser.add_argument(
        "--demo-offline",
        action="store_true",
        help="Запустити в локальному детермінованому режимі без викликів зовнішнього Gemini API.",
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    reset_mock_databases()
    if args.demo_offline:
        model_name = f"{get_gemini_model_name()} (offline-demo mode)"
        llm: BaseChatModel = OfflineDemoChatModel()
    else:
        model_name = get_gemini_model_name()
        llm = get_llm()

    kb = get_knowledge_base()
    _section(f"ІНІЦІАЛІЗАЦІЯ СИСТЕМИ | Модель: {model_name} | Документів у ChromaDB: {kb.count()}")

    # -------------------------------------------------------------------------
    # 1. Agentic RAG: демонстрація автономного вибору звернення до ChromaDB
    # -------------------------------------------------------------------------
    _section("1. Agentic RAG (ChromaDB): коли агент сам вирішує шукати в базі знань")

    simple_query = "Який статус та яка сума у замовлення ORD-1002?"
    rag_simple = run_react_agent(simple_query, llm=llm, tools=SAFE_TOOLS)
    print(f"[Запит без потреби в RAG]: {simple_query}")
    print(f"  Викликані інструменти: {rag_simple['tools_used']}")
    print(f"  Відповідь: {rag_simple['final_answer'][:350]}")

    policy_query = (
        "Клієнт Ірина (замовлення ORD-1003) просто передумала (changed_mind) і хоче повернути товар. "
        "Перевір замовлення, уточни правила магазину в базі знань щодо незворотних категорій і поясни рішення."
    )
    rag_policy = run_react_agent(policy_query, llm=llm, tools=SAFE_TOOLS)
    print(f"\n[Запит із потребою в RAG]: {policy_query}")
    print(f"  Викликані інструменти: {rag_policy['tools_used']}")
    print(f"  Відповідь: {rag_policy['final_answer'][:400]}")

    # -------------------------------------------------------------------------
    # 2. Порівняння ReAct vs Plan-and-Execute на одній багатокроковій задачі
    #    (включно з fallback-стратегією при перевірці складів!)
    # -------------------------------------------------------------------------
    _section("2. Порівняння ReAct vs Plan-and-Execute (плюс Fallback на складах)")

    complex_task = (
        "VIP-клієнт отримав пошкоджений товар у замовленні ORD-1001. "
        "1) Перевір деталі замовлення; "
        "2) Перевір наявність цього SKU на всіх складах (all) для можливої заміни; "
        "3) Уточни в базі знань політику щодо пошкоджених товарів дорожче 5000 грн; "
        "4) Розрахуй точну суму повернення та бонусів при способі store_credit. "
        "Повернення коштів поки НЕ виконуй — дай структуровану рекомендацію."
    )
    comparison = compare_react_vs_plan_execute(complex_task, llm=llm)
    print("Порівняльна таблиця метрик:")
    for row in comparison["metrics"]:
        print(
            f"  - {row['agent']:<17} | кроки={row['steps']} | "
            f"викликів tools={row['tool_calls_count']} | час={row['elapsed_seconds']}s | "
            f"довжина відповіді={row['answer_chars']} символів"
        )
        print(f"    інструменти: {row['tools_used']}")

    print("\n[Відповідь ReAct]:\n" + comparison["react_result"]["final_answer"])
    print("\n[Відповідь Plan-and-Execute]:\n" + comparison["plan_execute_result"]["final_answer"])

    # -------------------------------------------------------------------------
    # 3. Checkpointer (SqliteSaver): збереження, get_state(), відновлення
    # -------------------------------------------------------------------------
    _section("3. Checkpointer (SqliteSaver): збереження та відновлення після переривання")

    checkpoint_db = PROJECT_ROOT / "agent_checkpoints.db"
    if checkpoint_db.exists():
        checkpoint_db.unlink()

    checkpoint_demo = demo_checkpoint_persistence_and_recovery(
        db_path=checkpoint_db,
        llm=llm,
        thread_id="session-ord-1001",
    )
    print(
        f"  Крок 1 snapshot: messages={checkpoint_demo['snapshot_after_turn_1']['messages_count']}, "
        f"checkpoint_id={checkpoint_demo['snapshot_after_turn_1']['checkpoint_id']}"
    )
    print(
        f"  Відновлений snapshot (нове з'єднання): "
        f"messages={checkpoint_demo['restored_snapshot_before_turn_2']['messages_count']}"
    )
    print(f"  Відповідь 2 (із пам'яттю про попередній запит): {checkpoint_demo['turn_2_answer']}")

    # -------------------------------------------------------------------------
    # 4. Human-in-the-Loop (interrupt_before=["risky_tools"]): APPROVE + REJECT
    # -------------------------------------------------------------------------
    _section("4. Human-in-the-Loop (interrupt_before): APPROVE та REJECT")

    reset_mock_databases()
    hitl_db = PROJECT_ROOT / "hitl_checkpoints.db"
    if hitl_db.exists():
        hitl_db.unlink()

    hitl_demo = demo_hitl_approve_and_reject(db_path=hitl_db, llm=llm)
    app_int = hitl_demo["approve_scenario"]["interrupt_state"]
    app_res = hitl_demo["approve_scenario"]["resolution"]
    print(
        f"[APPROVE] Зупинено перед risky_tools: {app_int['interrupted']} | "
        f"Очікувані виклики: {app_int['snapshot']['pending_tool_calls']}"
    )
    print(f"[APPROVE] Фінальна відповідь: {app_res['final_answer']}")

    rej_int = hitl_demo["reject_scenario"]["interrupt_state"]
    rej_res = hitl_demo["reject_scenario"]["resolution"]
    print(
        f"\n[REJECT] Зупинено перед risky_tools: {rej_int['interrupted']} | "
        f"Очікувані виклики: {rej_int['snapshot']['pending_tool_calls']}"
    )
    print(f"[REJECT] Фінальна відповідь: {rej_res['final_answer']}")
    print(f"\nРеєстр фактично виконаних повернень (REFUND_LEDGER): {json.dumps(REFUND_LEDGER, ensure_ascii=False)}")

    # -------------------------------------------------------------------------
    # 5. Бонус: Async ReAct-агент із AsyncSqliteSaver та ainvoke()
    # -------------------------------------------------------------------------
    _section("5. Бонус: Async ReAct-агент (AsyncSqliteSaver + ainvoke)")

    async_db = PROJECT_ROOT / "async_checkpoints.db"
    if async_db.exists():
        async_db.unlink()

    async_res = asyncio.run(
        run_async_react_agent(
            "Перевір залишки товару SKU-HDP500 на складі odesa.",
            db_path=async_db,
            llm=llm,
            tools=SAFE_TOOLS,
        )
    )
    print(f"  Async checkpoint_id: {async_res['checkpoint_id']} | час: {async_res['elapsed_seconds']}s")
    print(f"  Відповідь: {async_res['final_answer']}")

    # -------------------------------------------------------------------------
    # 6. Бонус: Візуалізація графів через draw_mermaid()
    # -------------------------------------------------------------------------
    _section("6. Бонус: Візуалізація графів LangGraph (Mermaid)")

    react_mermaid = get_graph_mermaid(build_react_graph(llm=llm, tools=ALL_TOOLS, enable_hitl=True))
    plan_mermaid = get_graph_mermaid(build_plan_execute_graph(llm=llm, tools=SAFE_TOOLS))
    print("--- ReAct + HITL Graph (Mermaid) ---\n" + react_mermaid)
    print("--- Plan-and-Execute Graph (Mermaid) ---\n" + plan_mermaid)

    # -------------------------------------------------------------------------
    # 7. Збереження комплексного JSON-логу траєкторії у trajectory.json
    # -------------------------------------------------------------------------
    full_trajectory = {
        "model": model_name,
        "execution_mode": "offline-demo" if args.demo_offline else "live-gemini",
        "knowledge_base_docs_count": kb.count(),
        "agentic_rag_demo": {
            "without_rag": rag_simple,
            "with_rag": rag_policy,
        },
        "react_vs_plan_execute": comparison,
        "checkpoint_demo": checkpoint_demo,
        "hitl_demo": {
            "approve_interrupted": app_int["interrupted"],
            "approve_pending_calls": app_int["snapshot"]["pending_tool_calls"],
            "approve_final_answer": app_res["final_answer"],
            "reject_interrupted": rej_int["interrupted"],
            "reject_pending_calls": rej_int["snapshot"]["pending_tool_calls"],
            "reject_final_answer": rej_res["final_answer"],
            "refund_ledger": list(REFUND_LEDGER),
        },
        "async_react_demo": async_res,
        "mermaid_diagrams": {
            "react_graph": react_mermaid,
            "plan_execute_graph": plan_mermaid,
        },
    }
    out_path = save_trajectory(full_trajectory, PROJECT_ROOT / "trajectory.json")
    _section(f"ГОТОВО! Повний JSON-лог траєкторії збережено у: {out_path}")


if __name__ == "__main__":
    main()
