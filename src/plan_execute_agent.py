"""
Plan-and-Execute агент у LangGraph із трьома вузлами:
  1. planner — формує покроковий план через with_structured_output(Plan)
  2. executor — виконує поточний крок за допомогою вкладеного ReAct-агента
  3. replanner — оцінює прогрес через with_structured_output(ReplanDecision) і адаптує стратегію або завершує роботу.
"""

from __future__ import annotations

import operator
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, field_validator

from src.config import extract_text_content, get_llm
from src.react_agent import build_react_graph, make_initial_react_input, save_trajectory
from src.tools import SAFE_TOOLS

# =============================================================================
# Pydantic v2 моделі для structured outputs (Plan та ReplanDecision)
# =============================================================================


class Plan(BaseModel):
    """Структурований план виконання складної задачі."""

    goal: str = Field(..., description="Стисле формулювання головної мети користувача.")
    steps: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Впорядкований список з 1–6 конкретних, атомарних кроків для виконання.",
    )

    @field_validator("steps")
    @classmethod
    def validate_steps_non_empty(cls, value: list[str]) -> list[str]:
        cleaned = [s.strip() for s in value if s and s.strip()]
        if not cleaned:
            raise ValueError("План повинен містити щонайменше один непорожній крок.")
        return cleaned


class ReplanDecision(BaseModel):
    """Рішення вузла replanner щодо подальшого виконання, переплановування або завершення."""

    action: Literal["continue", "replan", "finish"] = Field(
        ...,
        description=(
            "Дія: 'continue' — виконати наступний крок із поточного плану; "
            "'replan' — замінити залишок плану оновленими кроками; "
            "'finish' — усі необхідні дані зібрано, сформувати фінальну відповідь."
        ),
    )
    reasoning: str = Field(
        ...,
        min_length=5,
        description="Коротке обґрунтування прийнятого рішення українською мовою.",
    )
    updated_steps: list[str] = Field(
        default_factory=list,
        description="Оновлений список кроків, що залишилися (використовується при action='replan').",
    )
    final_response: str | None = Field(
        default=None,
        description="Повна, структурована відповідь користувачу українською мовою (обов'язкова при action='finish').",
    )


# =============================================================================
# Стан графа Plan-and-Execute
# =============================================================================


class PlanExecuteState(TypedDict):
    """Стан LangGraph для Plan-and-Execute агента."""

    input: str
    goal: str
    plan: list[str]
    past_steps: Annotated[list[dict[str, str]], operator.add]
    replan_count: int
    response: str | None
    trajectory: Annotated[list[dict[str, Any]], operator.add]


PLANNER_SYSTEM_PROMPT = """Ти — стратегічний планувальник агентної системи підтримки інтернет-магазину.
Декомпозуй запит користувача на 2–3 логічно згруповані послідовні кроки (без зайвого дроблення).
Доступні інструменти виконавця (виконавець може викликати кілька інструментів за один крок):
- get_order_details(order_id): отримати деталі замовлення
- check_inventory(sku, warehouse): перевірити залишки товару на складах (із резервним fallback)
- calculate_refund_eligibility(order_id, reason, preferred_method): розрахувати допустиму суму повернення/бонусів
- search_knowledge_base(query, top_k, category): пошук у базі знань ChromaDB за правилами та політиками магазину

Формулюй кроки стисло українською мовою. Наприклад:
Крок 1: Отримати деталі замовлення та перевірити залишки товару на складах.
Крок 2: Уточнити відповідну політику в базі знань та розрахувати точну суму повернення і бонусів.
"""

REPLANNER_SYSTEM_PROMPT = """Ти — контролер прогресу (replanner) агентної системи підтримки інтернет-магазину.
Оціни початковий запит користувача, виконані кроки з результатами та кроки, які ще залишилися у плані.

Правила прийняття рішення:
- Якщо зібраної інформації вже достатньо для повної та точної відповіді на ВСІ частини запиту,
  обери action='finish' і сформуй докладну, структуровану фінальну відповідь українською мовою у final_response.
- Якщо отримані результати виявили нові обставини (наприклад, товару немає на основному складі,
  або категорія обмежена політикою, або потрібне уточнення правила в базі знань), обери action='replan'
  та надай новий список updated_steps.
- Якщо поточний план залишається актуальним і є невиконані кроки, обери action='continue'.
"""


def build_plan_execute_graph(
    llm: BaseChatModel | None = None,
    tools: list[Any] | None = None,
    *,
    max_replan_iterations: int = 6,
    executor_max_steps: int = 6,
    checkpointer: Any = None,
):
    """
    Будує скомпільований LangGraph для Plan-and-Execute агента:
    START -> planner -> executor -> replanner -> (executor | END).
    """
    active_llm = llm or get_llm()
    active_tools = list(tools) if tools is not None else list(SAFE_TOOLS)

    planner_llm = active_llm.with_structured_output(Plan)
    replanner_llm = active_llm.with_structured_output(ReplanDecision)

    # Вкладений ReAct-агент для виконання окремих кроків плану
    executor_react_graph = build_react_graph(
        llm=active_llm,
        tools=active_tools,
        max_steps=executor_max_steps,
        timeout_seconds=90.0,
        enable_hitl=False,
    )

    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол планування: генерує структурований покроковий план (Plan)."""
        t0 = time.monotonic()
        plan_obj: Plan = planner_llm.invoke(
            [
                SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                HumanMessage(content=f"Запит користувача:\n{state['input']}"),
            ]
        )
        duration_ms = round((time.monotonic() - t0) * 1000, 2)
        return {
            "goal": plan_obj.goal,
            "plan": list(plan_obj.steps),
            "replan_count": 0,
            "trajectory": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "planner",
                    "duration_ms": duration_ms,
                    "goal": plan_obj.goal,
                    "generated_plan": list(plan_obj.steps),
                }
            ],
        }

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол виконання: передає перший крок плану вкладеному ReAct-агенту."""
        remaining_plan = list(state.get("plan", []))
        if not remaining_plan:
            return {
                "trajectory": [
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "node": "executor",
                        "note": "План порожній — виконання кроку пропущено.",
                    }
                ]
            }

        current_step_text = remaining_plan[0]
        next_plan = remaining_plan[1:]
        past_context = "\n".join(
            f"- Крок: {item['step']} -> Результат: {item['result']}"
            for item in state.get("past_steps", [])
        ) or "Попередніх кроків ще немає."

        step_prompt = (
            f"Загальний запит користувача: {state['input']}\n"
            f"Вже виконані кроки та отримані факти:\n{past_context}\n\n"
            f"ВИКОНАЙ ЗАРАЗ ТІЛЬКИ ЦЕЙ КРОК: {current_step_text}\n"
            "Поверни стислий фактичний результат виконання цього кроку з конкретними даними."
        )

        t0 = time.monotonic()
        sub_state = executor_react_graph.invoke(make_initial_react_input(step_prompt))
        duration_ms = round((time.monotonic() - t0) * 1000, 2)

        step_result = extract_text_content(sub_state["messages"][-1].content)
        sub_tools = [
            ev["tool_name"] for ev in sub_state.get("trajectory", []) if "tool_name" in ev
        ]

        return {
            "plan": next_plan,
            "past_steps": [{"step": current_step_text, "result": step_result}],
            "trajectory": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "executor",
                    "executed_step": current_step_text,
                    "duration_ms": duration_ms,
                    "subagent_steps": sub_state.get("steps", 0),
                    "subagent_tools": sub_tools,
                    "result_preview": step_result[:350],
                }
            ],
        }

    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Вузол переплановування: оцінює прогрес і вирішує continue / replan / finish."""
        replan_count = state.get("replan_count", 0) + 1
        past_summary = "\n".join(
            f"{idx}. {item['step']}\n   Результат: {item['result']}"
            for idx, item in enumerate(state.get("past_steps", []), start=1)
        )
        remaining_plan = list(state.get("plan", []))
        remaining_summary = (
            "\n".join(f"- {s}" for s in remaining_plan) if remaining_plan else "(немає залишених кроків)"
        )

        replan_prompt = (
            f"Запит користувача: {state['input']}\n\n"
            f"Виконані кроки:\n{past_summary}\n\n"
            f"Залишок поточного плану:\n{remaining_summary}\n\n"
            f"Ітерація переплановування: {replan_count} із {max_replan_iterations}.\n"
            "Прийми рішення (continue / replan / finish)."
        )

        t0 = time.monotonic()
        decision: ReplanDecision = replanner_llm.invoke(
            [
                SystemMessage(content=REPLANNER_SYSTEM_PROMPT),
                HumanMessage(content=replan_prompt),
            ]
        )
        duration_ms = round((time.monotonic() - t0) * 1000, 2)

        # Захист від нескінченного переплановування або порожнього плану
        force_finish = replan_count >= max_replan_iterations
        effective_action = decision.action
        next_plan = remaining_plan

        if decision.action == "replan":
            cleaned_updates = [s.strip() for s in decision.updated_steps if s and s.strip()]
            if cleaned_updates and not force_finish:
                next_plan = cleaned_updates
            else:
                effective_action = "finish"
        elif decision.action == "continue" and (not remaining_plan or force_finish):
            effective_action = "finish"

        final_response = state.get("response")
        if effective_action == "finish" or force_finish:
            effective_action = "finish"
            if decision.final_response and decision.final_response.strip():
                final_response = decision.final_response.strip()
            else:
                # Якщо модель не заповнила final_response примусово — синтезуємо його
                synth = active_llm.invoke(
                    [
                        SystemMessage(
                            content="Сформуй повну структуровану відповідь українською мовою на основі зібраних фактів."
                        ),
                        HumanMessage(
                            content=f"Запит: {state['input']}\n\nЗібрані результати:\n{past_summary}"
                        ),
                    ]
                )
                final_response = extract_text_content(synth.content)

        return {
            "plan": next_plan if effective_action != "finish" else [],
            "replan_count": replan_count,
            "response": final_response,
            "trajectory": [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "node": "replanner",
                    "iteration": replan_count,
                    "duration_ms": duration_ms,
                    "decision_action": effective_action,
                    "reasoning": decision.reasoning,
                    "remaining_plan": next_plan if effective_action != "finish" else [],
                }
            ],
        }

    def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        if state.get("response") or not state.get("plan"):
            return END
        return "executor"

    builder = StateGraph(PlanExecuteState)
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    builder.add_node("replanner", replanner_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "replanner")
    builder.add_conditional_edges(
        "replanner",
        route_after_replanner,
        {"executor": "executor", END: END},
    )

    return builder.compile(checkpointer=checkpointer)


def run_plan_execute_agent(
    user_query: str,
    *,
    llm: BaseChatModel | None = None,
    tools: list[Any] | None = None,
    max_replan_iterations: int = 6,
    checkpointer: Any = None,
    thread_id: str | None = None,
    trajectory_path: str | Path | None = None,
) -> dict[str, Any]:
    """Запускає Plan-and-Execute агента, збирає метрики та опціонально зберігає JSON-траєкторію."""
    graph = build_plan_execute_graph(
        llm=llm,
        tools=tools,
        max_replan_iterations=max_replan_iterations,
        checkpointer=checkpointer,
    )
    t0 = time.monotonic()
    config: dict[str, Any] = {}
    if thread_id is not None:
        config["configurable"] = {"thread_id": thread_id}

    initial_state: PlanExecuteState = {
        "input": user_query,
        "goal": "",
        "plan": [],
        "past_steps": [],
        "replan_count": 0,
        "response": None,
        "trajectory": [],
    }
    final_state = graph.invoke(initial_state, config=config or None)
    elapsed = round(time.monotonic() - t0, 3)

    tools_used: list[str] = []
    for ev in final_state.get("trajectory", []):
        if ev.get("node") == "executor":
            tools_used.extend(ev.get("subagent_tools", []))

    result = {
        "agent_type": "Plan-and-Execute",
        "query": user_query,
        "goal": final_state.get("goal", ""),
        "final_answer": final_state.get("response") or "",
        "executed_steps_count": len(final_state.get("past_steps", [])),
        "replan_iterations": final_state.get("replan_count", 0),
        "past_steps": final_state.get("past_steps", []),
        "tools_used": tools_used,
        "elapsed_seconds": elapsed,
        "trajectory": final_state.get("trajectory", []),
    }

    if trajectory_path is not None:
        save_trajectory(result, trajectory_path)

    return result
