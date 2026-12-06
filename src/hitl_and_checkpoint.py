"""
Модуль для:
1. Checkpointer (SqliteSaver) — збереження стану між запитами, get_state(), відновлення після переривання.
2. Human-in-the-Loop (HITL) — interrupt_before=["risky_tools"], сценарії approve та reject.
3. Бонусної async-версії агента (AsyncSqliteSaver + ainvoke).
4. Бонусного числового порівняння ReAct vs Plan-and-Execute на одній задачі.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.config import extract_text_content, get_llm
from src.plan_execute_agent import run_plan_execute_agent
from src.react_agent import (
    build_async_react_graph,
    build_react_graph,
    make_initial_react_input,
    run_react_agent,
)
from src.tools import ALL_TOOLS, RISKY_TOOL_NAMES, SAFE_TOOLS


# =============================================================================
# 1. Checkpointer (SqliteSaver): створення, збереження, get_state() та відновлення
# =============================================================================


def create_sqlite_checkpointer(db_path: str | Path) -> tuple[SqliteSaver, sqlite3.Connection]:
    """
    Створює персистентний SqliteSaver для LangGraph.
    Повертає кортеж (checkpointer, sqlite_connection) для коректного закриття після роботи.
    """
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def inspect_checkpoint_state(graph: Any, thread_id: str) -> dict[str, Any]:
    """Повертає стислий структурований знімок стану графа через graph.get_state()."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    values = snapshot.values or {}
    messages = values.get("messages", [])
    last_msg = messages[-1] if messages else None
    pending_tool_calls = getattr(last_msg, "tool_calls", None) or []

    return {
        "thread_id": thread_id,
        "checkpoint_id": snapshot.config.get("configurable", {}).get("checkpoint_id"),
        "next_nodes": list(snapshot.next),
        "messages_count": len(messages),
        "steps": values.get("steps", 0),
        "termination_reason": values.get("termination_reason"),
        "pending_tool_calls": [
            {"id": tc.get("id"), "name": tc.get("name"), "args": tc.get("args", {})}
            for tc in pending_tool_calls
        ],
    }


def demo_checkpoint_persistence_and_recovery(
    db_path: str | Path,
    *,
    llm: BaseChatModel | None = None,
    thread_id: str = "demo-checkpoint-thread",
) -> dict[str, Any]:
    """
    Демонструє роботу SqliteSaver:
    - Крок 1: Перший запит зберігається у SQLite.
    - Крок 2: Отримання знімка через get_state().
    - Крок 3: Імітація перезапуску застосунку (закриття з'єднання та створення НОВОГО графа з тією ж БД).
    - Крок 4: Продовження діалогу в тому самому thread_id — агент пам'ятає контекст попереднього запиту!
    """
    active_llm = llm or get_llm()
    config = {"configurable": {"thread_id": thread_id}}

    # Сесія 1
    saver1, conn1 = create_sqlite_checkpointer(db_path)
    try:
        graph1 = build_react_graph(
            llm=active_llm,
            tools=SAFE_TOOLS,
            checkpointer=saver1,
            enable_hitl=False,
        )
        state1 = graph1.invoke(
            make_initial_react_input("Перевір деталі замовлення ORD-1001 і повідом, який там товар та статус клієнта."),
            config=config,
        )
        answer1 = extract_text_content(state1["messages"][-1].content)
        snapshot_after_turn1 = inspect_checkpoint_state(graph1, thread_id)
    finally:
        conn1.close()

    # Сесія 2 (нове підключення до тієї ж SQLite БД — відновлення стану!)
    saver2, conn2 = create_sqlite_checkpointer(db_path)
    try:
        graph2 = build_react_graph(
            llm=active_llm,
            tools=SAFE_TOOLS,
            checkpointer=saver2,
            enable_hitl=False,
        )
        restored_snapshot_before_turn2 = inspect_checkpoint_state(graph2, thread_id)

        # Задаємо уточнювальне питання БЕЗ повторення номера замовлення чи SKU
        state2 = graph2.invoke(
            {
                "messages": [
                    HumanMessage(
                        content="А чи є цей самий товар із попереднього замовлення в наявності на складах для обміну?"
                    )
                ],
                "steps": 0,
                "started_at": time.monotonic(),
                "termination_reason": None,
            },
            config=config,
        )
        answer2 = extract_text_content(state2["messages"][-1].content)
        snapshot_after_turn2 = inspect_checkpoint_state(graph2, thread_id)
    finally:
        conn2.close()

    return {
        "thread_id": thread_id,
        "db_path": str(db_path),
        "turn_1_answer": answer1,
        "snapshot_after_turn_1": snapshot_after_turn1,
        "restored_snapshot_before_turn_2": restored_snapshot_before_turn2,
        "turn_2_answer": answer2,
        "snapshot_after_turn_2": snapshot_after_turn2,
    }


# =============================================================================
# 2. Human-in-the-Loop (HITL): interrupt_before=["risky_tools"], approve + reject
# =============================================================================


def start_hitl_run(
    graph: Any,
    user_query: str,
    thread_id: str,
) -> dict[str, Any]:
    """
    Запускає HITL-граф до зупинки перед ризиковим вузлом risky_tools (або до завершення).
    Повертає інформацію про переривання та очікувані ризикові виклики.
    """
    config = {"configurable": {"thread_id": thread_id}}
    graph.invoke(make_initial_react_input(user_query), config=config)
    snapshot = inspect_checkpoint_state(graph, thread_id)
    interrupted = "risky_tools" in snapshot["next_nodes"]
    return {
        "interrupted": interrupted,
        "snapshot": snapshot,
    }


def approve_hitl_run(graph: Any, thread_id: str) -> dict[str, Any]:
    """
    Затверджує (approve) очікувану ризикову операцію та відновлює виконання графа з checkpoint.
    """
    config = {"configurable": {"thread_id": thread_id}}
    final_state = graph.invoke(None, config=config)
    snapshot = inspect_checkpoint_state(graph, thread_id)
    return {
        "decision": "approved",
        "final_answer": extract_text_content(final_state["messages"][-1].content),
        "snapshot": snapshot,
        "trajectory": final_state.get("trajectory", []),
    }


def reject_hitl_run(
    graph: Any,
    thread_id: str,
    rejection_reason: str = "Оператор відхилив автоматичне повернення коштів — потрібна додаткова перевірка чека.",
) -> dict[str, Any]:
    """
    Відхиляє (reject) очікувану ризикову операцію без її виконання:
    підставляє ToolMessage із відмовою через graph.update_state(..., as_node="risky_tools")
    і дозволяє агенту коректно повідомити клієнта та запропонувати альтернативи.
    """
    config = {"configurable": {"thread_id": thread_id}}
    state_snapshot = graph.get_state(config)
    messages = state_snapshot.values.get("messages", [])
    last_msg = messages[-1] if messages else None
    tool_calls = getattr(last_msg, "tool_calls", None) or []

    rejection_messages: list[ToolMessage] = []
    rejection_events: list[dict[str, Any]] = []
    for tc in tool_calls:
        payload = json.dumps(
            {
                "status": "error",
                "error": {
                    "code": "HUMAN_REJECTED",
                    "message": rejection_reason,
                    "tool_name": tc["name"],
                    "rejected_args": tc.get("args", {}),
                },
            },
            ensure_ascii=False,
        )
        rejection_messages.append(
            ToolMessage(
                content=payload,
                name=tc["name"],
                tool_call_id=tc["id"],
            )
        )
        rejection_events.append(
            {
                "node": "risky_tools",
                "hitl_decision": "rejected",
                "tool_name": tc["name"],
                "rejected_args": tc.get("args", {}),
                "reason": rejection_reason,
            }
        )

    # Оновлюємо стан так, наче вузол risky_tools повернув відмову оператора (без реального виклику process_refund!)
    graph.update_state(
        config,
        {
            "messages": rejection_messages,
            "trajectory": rejection_events,
        },
        as_node="risky_tools",
    )

    # Продовжуємо виконання графа, щоб агент обробив відмову та відповів клієнту
    final_state = graph.invoke(None, config=config)
    snapshot = inspect_checkpoint_state(graph, thread_id)
    return {
        "decision": "rejected",
        "rejection_reason": rejection_reason,
        "final_answer": extract_text_content(final_state["messages"][-1].content),
        "snapshot": snapshot,
        "trajectory": final_state.get("trajectory", []),
    }


def demo_hitl_approve_and_reject(
    db_path: str | Path,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """
    Повна демонстрація Human-in-the-Loop із SqliteSaver:
    - Сценарій A (APPROVE): повернення по замовленню ORD-1002 (пошкоджені навушники) — оператор затверджує.
    - Сценарій B (REJECT): повернення по замовленню ORD-1001 (дорогий ноутбук) — оператор відхиляє.
    """
    active_llm = llm or get_llm()
    saver, conn = create_sqlite_checkpointer(db_path)
    try:
        hitl_graph = build_react_graph(
            llm=active_llm,
            tools=ALL_TOOLS,
            checkpointer=saver,
            enable_hitl=True,
        )

        # Сценарій A: APPROVE
        query_approve = (
            "Клієнт отримав пошкоджений товар у замовленні ORD-1002. Перевір деталі замовлення, "
            "розрахуй допустиму суму повернення на картку (original_card) і виконай повернення коштів через process_refund."
        )
        start_a = start_hitl_run(hitl_graph, query_approve, thread_id="hitl-approve-demo")
        result_a = approve_hitl_run(hitl_graph, thread_id="hitl-approve-demo")

        # Сценарій B: REJECT
        query_reject = (
            "Клієнт просить терміново виконати повернення коштів на картку за замовленням ORD-1001 "
            "через пошкодження (damaged). Перевір замовлення, розрахуй суму та ініціюй process_refund."
        )
        start_b = start_hitl_run(hitl_graph, query_reject, thread_id="hitl-reject-demo")
        result_b = reject_hitl_run(
            hitl_graph,
            thread_id="hitl-reject-demo",
            rejection_reason="Сума перевищує 10 000 грн — потрібне фото пошкодження та схвалення керівника зміни.",
        )

        return {
            "approve_scenario": {"interrupt_state": start_a, "resolution": result_a},
            "reject_scenario": {"interrupt_state": start_b, "resolution": result_b},
        }
    finally:
        conn.close()


# =============================================================================
# 3. Бонусна вимога: Async-версія агента (AsyncSqliteSaver + ainvoke)
# =============================================================================


async def run_async_react_agent(
    user_query: str,
    db_path: str | Path,
    *,
    llm: BaseChatModel | None = None,
    tools: list[Any] | None = None,
    thread_id: str = "async-demo-thread",
) -> dict[str, Any]:
    """Асинхронний запуск ReAct-агента з AsyncSqliteSaver та ainvoke()."""
    active_llm = llm or get_llm()
    active_tools = list(tools) if tools is not None else list(SAFE_TOOLS)
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    async with AsyncSqliteSaver.from_conn_string(path_str) as async_saver:
        graph = build_async_react_graph(
            llm=active_llm,
            tools=active_tools,
            checkpointer=async_saver,
            enable_hitl=False,
        )
        config = {"configurable": {"thread_id": thread_id}}
        final_state = await graph.ainvoke(make_initial_react_input(user_query), config=config)
        snapshot = await graph.aget_state(config)
        elapsed = round(time.monotonic() - t0, 3)

        return {
            "agent_type": "AsyncReAct",
            "thread_id": thread_id,
            "query": user_query,
            "final_answer": extract_text_content(final_state["messages"][-1].content),
            "steps": final_state.get("steps", 0),
            "checkpoint_id": snapshot.config.get("configurable", {}).get("checkpoint_id"),
            "elapsed_seconds": elapsed,
            "trajectory": final_state.get("trajectory", []),
        }


# =============================================================================
# 4. Бонусна вимога: Числове порівняння ReAct vs Plan-and-Execute на одній задачі
# =============================================================================


def compare_react_vs_plan_execute(
    task_query: str,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """
    Запускає ReAct та Plan-and-Execute на одній складній багатокроковій задачі
    і повертає структуровану таблицю числових метрик.
    """
    active_llm = llm or get_llm()

    react_res = run_react_agent(
        task_query,
        llm=active_llm,
        tools=SAFE_TOOLS,
        max_steps=10,
    )
    plan_res = run_plan_execute_agent(
        task_query,
        llm=active_llm,
        tools=SAFE_TOOLS,
        max_replan_iterations=6,
    )

    comparison = {
        "task_query": task_query,
        "metrics": [
            {
                "agent": "ReAct",
                "steps": react_res["steps"],
                "tool_calls_count": len(react_res["tools_used"]),
                "tools_used": react_res["tools_used"],
                "elapsed_seconds": react_res["elapsed_seconds"],
                "answer_chars": len(react_res["final_answer"]),
            },
            {
                "agent": "Plan-and-Execute",
                "steps": plan_res["executed_steps_count"],
                "replan_iterations": plan_res["replan_iterations"],
                "tool_calls_count": len(plan_res["tools_used"]),
                "tools_used": plan_res["tools_used"],
                "elapsed_seconds": plan_res["elapsed_seconds"],
                "answer_chars": len(plan_res["final_answer"]),
            },
        ],
        "react_result": react_res,
        "plan_execute_result": plan_res,
    }
    return comparison
