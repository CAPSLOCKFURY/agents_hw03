"""
ReAct-агент у LangGraph із циклом LLM -> tools -> LLM, захисними механізмами
(max_steps, timeout, детекція повторних викликів), JSON-логуванням траєкторії,
розділенням safe/risky інструментів (для Human-in-the-Loop) та async-підтримкою.
"""

from __future__ import annotations

import json
import operator
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.config import extract_text_content, get_llm
from src.tools import ALL_TOOLS, RISKY_TOOL_NAMES

REACT_SYSTEM_PROMPT = """Ти — професійний автономний агент підтримки клієнтів інтернет-магазину.
Твоє завдання — точно, ввічливо та українською мовою допомагати із замовленнями, перевіркою залишків,
розрахунком повернень та відповідями на питання щодо правил магазину.

Правила роботи з інструментами:
1. Якщо запит стосується конкретного замовлення (ORD-XXXX), спершу отримай його деталі через `get_order_details`.
2. Звертайся до `search_knowledge_base` (Agentic RAG) ЛИШЕ тоді, коли потрібне знання правил, політик,
   гарантій, VIP-привілеїв, обмежень, SLA доставки або процедур ескалації. Для простих фактів про замовлення
   чи залишки на складі не викликай базу знань без потреби.
3. Перед виконанням ризикового фінансового повернення `process_refund` ОБОВ'ЯЗКОВО перевір замовлення
   та розрахуй правомірність і суму через `calculate_refund_eligibility`.
4. Якщо інструмент `process_refund` відхилено оператором (Human-in-the-Loop reject), НЕ викликай його повторно —
   поясни клієнту причину та запропонуй дозволені альтернативи згідно з політикою ескалації.
5. Уникай повторних викликів одного й того самого інструменту з ідентичними аргументами.
6. Формуй чітку, структуровану фінальну відповідь українською мовою з конкретними цифрами та статусами.
"""


class ReActAgentState(TypedDict):
    """Стан LangGraph для ReAct-агента із захисними лічильниками та траєкторією."""

    messages: Annotated[list[BaseMessage], add_messages]
    steps: int
    started_at: float
    tool_call_history: Annotated[list[str], operator.add]
    termination_reason: str | None
    trajectory: Annotated[list[dict[str, Any]], operator.add]


def _make_call_signature(tool_name: str, args: dict[str, Any]) -> str:
    """Формує канонічну сигнатуру виклику інструменту для детекції зациклення."""
    canonical_args = json.dumps(args or {}, sort_keys=True, ensure_ascii=False)
    return f"{tool_name}::{canonical_args}"


def _execute_tool_calls(
    last_message: AIMessage,
    tools_by_name: dict[str, Any],
    node_name: str,
    step: int,
    started_at: float,
) -> dict[str, Any]:
    """Виконує список tool_calls із останнього повідомлення LLM та формує лог траєкторії."""
    tool_messages: list[ToolMessage] = []
    events: list[dict[str, Any]] = []
    signatures: list[str] = []

    for call in last_message.tool_calls:
        name = call["name"]
        args = call.get("args", {})
        call_id = call.get("id", f"call_{step}_{name}")
        sig = _make_call_signature(name, args)
        signatures.append(sig)

        t0 = time.monotonic()
        tool_obj = tools_by_name.get(name)
        if tool_obj is None:
            result_str = json.dumps(
                {
                    "status": "error",
                    "error": {"code": "UNKNOWN_TOOL", "message": f"Невідомий інструмент '{name}'."},
                },
                ensure_ascii=False,
            )
        else:
            try:
                raw_result = tool_obj.invoke(args)
                result_str = raw_result if isinstance(raw_result, str) else json.dumps(raw_result, ensure_ascii=False)
            except Exception as exc:
                result_str = json.dumps(
                    {
                        "status": "error",
                        "error": {"code": "TOOL_EXECUTION_ERROR", "message": str(exc)},
                    },
                    ensure_ascii=False,
                )

        duration_ms = round((time.monotonic() - t0) * 1000, 2)
        parsed_result: Any
        try:
            parsed_result = json.loads(result_str)
        except Exception:
            parsed_result = result_str

        tool_messages.append(
            ToolMessage(
                content=result_str,
                name=name,
                tool_call_id=call_id,
            )
        )
        events.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": node_name,
                "step": step,
                "elapsed_sec": round(time.monotonic() - started_at, 3),
                "tool_name": name,
                "tool_args": args,
                "is_risky": name in RISKY_TOOL_NAMES,
                "duration_ms": duration_ms,
                "result": parsed_result,
            }
        )

    return {
        "messages": tool_messages,
        "tool_call_history": signatures,
        "trajectory": events,
    }


def build_react_graph(
    llm: BaseChatModel | None = None,
    tools: list[Any] | None = None,
    *,
    max_steps: int = 10,
    timeout_seconds: float = 120.0,
    max_repeat_calls: int = 1,
    checkpointer: Any = None,
    enable_hitl: bool = False,
    system_prompt: str = REACT_SYSTEM_PROMPT,
):
    """
    Будує скомпільований LangGraph для ReAct-агента.

    Особливості:
    - Явний цикл agent -> safe_tools / risky_tools -> agent.
    - Захисні механізми: max_steps, timeout_seconds, детекція повторних викликів.
    - При enable_hitl=True додає interrupt_before=["risky_tools"] для підтвердження ризикових операцій.
    """
    active_llm = llm or get_llm()
    active_tools = list(tools) if tools is not None else list(ALL_TOOLS)
    tools_by_name = {t.name: t for t in active_tools}
    llm_with_tools = active_llm.bind_tools(active_tools)

    def agent_node(state: ReActAgentState) -> dict[str, Any]:
        """Вузол міркування LLM із перевіркою лімітів кроків, таймауту та повторів."""
        current_step = state.get("steps", 0)
        started_at = state.get("started_at") or time.monotonic()
        elapsed = time.monotonic() - started_at

        # Захист 1: перевищення ліміту кроків
        if current_step >= max_steps:
            msg = (
                f"Виконання зупинено захисним механізмом: досягнуто максимальної кількості кроків ({max_steps}). "
                "Будь ласка, уточніть запит або передайте звернення оператору."
            )
            return {
                "messages": [AIMessage(content=msg)],
                "termination_reason": "max_steps_reached",
                "trajectory": [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "node": "agent",
                        "step": current_step,
                        "elapsed_sec": round(elapsed, 3),
                        "guard_event": "max_steps_reached",
                        "details": {"max_steps": max_steps},
                    }
                ],
            }

        # Захист 2: перевищення таймауту виконання
        if elapsed > timeout_seconds:
            msg = (
                f"Виконання зупинено захисним механізмом: перевищено ліміт часу ({timeout_seconds:.0f} с). "
                "Спробуйте повторити запит пізніше."
            )
            return {
                "messages": [AIMessage(content=msg)],
                "termination_reason": "timeout_exceeded",
                "trajectory": [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "node": "agent",
                        "step": current_step,
                        "elapsed_sec": round(elapsed, 3),
                        "guard_event": "timeout_exceeded",
                        "details": {"timeout_seconds": timeout_seconds},
                    }
                ],
            }

        # Виклик LLM із системним промптом
        prompt_messages = [SystemMessage(content=system_prompt), *state["messages"]]
        t0 = time.monotonic()
        ai_response: AIMessage = llm_with_tools.invoke(prompt_messages)
        llm_duration_ms = round((time.monotonic() - t0) * 1000, 2)
        next_step = current_step + 1

        # Захист 3: детекція повторних ідентичних викликів інструментів
        history = state.get("tool_call_history", [])
        tool_calls = getattr(ai_response, "tool_calls", None) or []
        repeated_calls: list[str] = []
        for tc in tool_calls:
            sig = _make_call_signature(tc["name"], tc.get("args", {}))
            if history.count(sig) >= max_repeat_calls:
                repeated_calls.append(sig)

        if repeated_calls:
            guard_msg = (
                "Виконання зупинено захисним механізмом: виявлено повторний виклик інструменту "
                f"з ідентичними параметрами ({', '.join(repeated_calls)}). "
                "Сформую відповідь на основі вже зібраних даних або рекомендую звернутися до оператора."
            )
            return {
                "messages": [AIMessage(content=guard_msg)],
                "steps": next_step,
                "started_at": started_at,
                "termination_reason": "repeat_loop_detected",
                "trajectory": [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "node": "agent",
                        "step": next_step,
                        "elapsed_sec": round(time.monotonic() - started_at, 3),
                        "llm_duration_ms": llm_duration_ms,
                        "guard_event": "repeat_loop_detected",
                        "repeated_signatures": repeated_calls,
                    }
                ],
            }

        termination = None if tool_calls else "completed"
        return {
            "messages": [ai_response],
            "steps": next_step,
            "started_at": started_at,
            "termination_reason": termination,
            "trajectory": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "agent",
                    "step": next_step,
                    "elapsed_sec": round(time.monotonic() - started_at, 3),
                    "llm_duration_ms": llm_duration_ms,
                    "planned_tool_calls": [
                        {"name": tc["name"], "args": tc.get("args", {})} for tc in tool_calls
                    ],
                    "assistant_text_preview": extract_text_content(ai_response.content)[:250],
                }
            ],
        }

    def safe_tools_node(state: ReActAgentState) -> dict[str, Any]:
        """Вузол виконання безпечних (read-only) доменних інструментів."""
        last_msg = state["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        return _execute_tool_calls(
            last_message=last_msg,
            tools_by_name=tools_by_name,
            node_name="safe_tools",
            step=state.get("steps", 0),
            started_at=state.get("started_at") or time.monotonic(),
        )

    def risky_tools_node(state: ReActAgentState) -> dict[str, Any]:
        """Вузол виконання ризикових інструментів (переривається через HITL interrupt_before)."""
        last_msg = state["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        return _execute_tool_calls(
            last_message=last_msg,
            tools_by_name=tools_by_name,
            node_name="risky_tools",
            step=state.get("steps", 0),
            started_at=state.get("started_at") or time.monotonic(),
        )

    def route_after_agent(state: ReActAgentState) -> Literal["safe_tools", "risky_tools", "__end__"]:
        """Маршрутизує виконання до безпечних інструментів, ризикового вузла або завершення."""
        if state.get("termination_reason"):
            return END
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if not tool_calls:
            return END
        if any(tc["name"] in RISKY_TOOL_NAMES for tc in tool_calls):
            return "risky_tools"
        return "safe_tools"

    builder = StateGraph(ReActAgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("safe_tools", safe_tools_node)
    builder.add_node("risky_tools", risky_tools_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "safe_tools": "safe_tools",
            "risky_tools": "risky_tools",
            END: END,
        },
    )
    builder.add_edge("safe_tools", "agent")
    builder.add_edge("risky_tools", "agent")

    interrupt_nodes = ["risky_tools"] if enable_hitl else None
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_nodes,
    )


def build_async_react_graph(
    llm: BaseChatModel | None = None,
    tools: list[Any] | None = None,
    *,
    max_steps: int = 10,
    timeout_seconds: float = 120.0,
    max_repeat_calls: int = 1,
    checkpointer: Any = None,
    enable_hitl: bool = False,
    system_prompt: str = REACT_SYSTEM_PROMPT,
):
    """
    Бонусна вимога: асинхронна версія ReAct-графа для використання з AsyncSqliteSaver та ainvoke().
    """
    active_llm = llm or get_llm()
    active_tools = list(tools) if tools is not None else list(ALL_TOOLS)
    tools_by_name = {t.name: t for t in active_tools}
    llm_with_tools = active_llm.bind_tools(active_tools)

    async def async_agent_node(state: ReActAgentState) -> dict[str, Any]:
        current_step = state.get("steps", 0)
        started_at = state.get("started_at") or time.monotonic()
        elapsed = time.monotonic() - started_at

        if current_step >= max_steps:
            return {
                "messages": [AIMessage(content=f"Досягнуто ліміту кроків ({max_steps}).")],
                "termination_reason": "max_steps_reached",
                "trajectory": [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "node": "agent",
                        "step": current_step,
                        "elapsed_sec": round(elapsed, 3),
                        "guard_event": "max_steps_reached",
                    }
                ],
            }

        if elapsed > timeout_seconds:
            return {
                "messages": [AIMessage(content=f"Перевищено таймаут ({timeout_seconds:.0f} с).")],
                "termination_reason": "timeout_exceeded",
                "trajectory": [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "node": "agent",
                        "step": current_step,
                        "elapsed_sec": round(elapsed, 3),
                        "guard_event": "timeout_exceeded",
                    }
                ],
            }

        prompt_messages = [SystemMessage(content=system_prompt), *state["messages"]]
        t0 = time.monotonic()
        ai_response: AIMessage = await llm_with_tools.ainvoke(prompt_messages)
        llm_duration_ms = round((time.monotonic() - t0) * 1000, 2)
        next_step = current_step + 1

        history = state.get("tool_call_history", [])
        tool_calls = getattr(ai_response, "tool_calls", None) or []
        repeated_calls = [
            _make_call_signature(tc["name"], tc.get("args", {}))
            for tc in tool_calls
            if history.count(_make_call_signature(tc["name"], tc.get("args", {}))) >= max_repeat_calls
        ]
        if repeated_calls:
            return {
                "messages": [AIMessage(content=f"Виявлено повторний виклик інструменту: {repeated_calls}")],
                "steps": next_step,
                "started_at": started_at,
                "termination_reason": "repeat_loop_detected",
                "trajectory": [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "node": "agent",
                        "step": next_step,
                        "elapsed_sec": round(time.monotonic() - started_at, 3),
                        "guard_event": "repeat_loop_detected",
                        "repeated_signatures": repeated_calls,
                    }
                ],
            }

        return {
            "messages": [ai_response],
            "steps": next_step,
            "started_at": started_at,
            "termination_reason": None if tool_calls else "completed",
            "trajectory": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "agent",
                    "step": next_step,
                    "elapsed_sec": round(time.monotonic() - started_at, 3),
                    "llm_duration_ms": llm_duration_ms,
                    "planned_tool_calls": [
                        {"name": tc["name"], "args": tc.get("args", {})} for tc in tool_calls
                    ],
                    "assistant_text_preview": extract_text_content(ai_response.content)[:250],
                }
            ],
        }

    async def async_safe_tools_node(state: ReActAgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        return _execute_tool_calls(
            last_message=last_msg,
            tools_by_name=tools_by_name,
            node_name="safe_tools",
            step=state.get("steps", 0),
            started_at=state.get("started_at") or time.monotonic(),
        )

    async def async_risky_tools_node(state: ReActAgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        return _execute_tool_calls(
            last_message=last_msg,
            tools_by_name=tools_by_name,
            node_name="risky_tools",
            step=state.get("steps", 0),
            started_at=state.get("started_at") or time.monotonic(),
        )

    def route_after_agent(state: ReActAgentState) -> Literal["safe_tools", "risky_tools", "__end__"]:
        if state.get("termination_reason"):
            return END
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if not tool_calls:
            return END
        if any(tc["name"] in RISKY_TOOL_NAMES for tc in tool_calls):
            return "risky_tools"
        return "safe_tools"

    builder = StateGraph(ReActAgentState)
    builder.add_node("agent", async_agent_node)
    builder.add_node("safe_tools", async_safe_tools_node)
    builder.add_node("risky_tools", async_risky_tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"safe_tools": "safe_tools", "risky_tools": "risky_tools", END: END},
    )
    builder.add_edge("safe_tools", "agent")
    builder.add_edge("risky_tools", "agent")

    interrupt_nodes = ["risky_tools"] if enable_hitl else None
    return builder.compile(checkpointer=checkpointer, interrupt_before=interrupt_nodes)


def make_initial_react_input(user_query: str) -> dict[str, Any]:
    """Створює початковий словник стану для запуску ReAct-агента."""
    return {
        "messages": [HumanMessage(content=user_query)],
        "steps": 0,
        "started_at": time.monotonic(),
        "tool_call_history": [],
        "termination_reason": None,
        "trajectory": [],
    }


def run_react_agent(
    user_query: str,
    *,
    llm: BaseChatModel | None = None,
    tools: list[Any] | None = None,
    max_steps: int = 10,
    timeout_seconds: float = 120.0,
    checkpointer: Any = None,
    thread_id: str | None = None,
    trajectory_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Високорівневий запуск ReAct-агента з вимірюванням часу та опціональним збереженням JSON-траєкторії.
    """
    graph = build_react_graph(
        llm=llm,
        tools=tools,
        max_steps=max_steps,
        timeout_seconds=timeout_seconds,
        checkpointer=checkpointer,
        enable_hitl=False,
    )
    t0 = time.monotonic()
    config: dict[str, Any] = {}
    if thread_id is not None:
        config["configurable"] = {"thread_id": thread_id}

    final_state = graph.invoke(make_initial_react_input(user_query), config=config or None)
    elapsed = round(time.monotonic() - t0, 3)

    final_answer = extract_text_content(final_state["messages"][-1].content)
    tools_used = [
        ev["tool_name"] for ev in final_state.get("trajectory", []) if "tool_name" in ev
    ]

    result = {
        "agent_type": "ReAct",
        "query": user_query,
        "final_answer": final_answer,
        "steps": final_state.get("steps", 0),
        "tools_used": tools_used,
        "termination_reason": final_state.get("termination_reason") or "completed",
        "elapsed_seconds": elapsed,
        "trajectory": final_state.get("trajectory", []),
    }

    if trajectory_path is not None:
        save_trajectory(result, trajectory_path)

    return result


def save_trajectory(data: dict[str, Any], path: str | Path) -> Path:
    """Зберігає JSON-лог траєкторії виконання агента у файл."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def get_graph_mermaid(graph: Any) -> str:
    """Бонусна вимога: генерує Mermaid-діаграму структури графа LangGraph."""
    return graph.get_graph().draw_mermaid()
