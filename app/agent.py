"""LangGraph state machine for AfterSales-Agent using DeepSeek (OpenAI-compatible API)."""

from __future__ import annotations

import json
import os
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.harness import ContextBudgetGuard, LoopDetectionGuard, ToolOutputGuard
from app.tools import ALL_TOOLS

load_dotenv()

SYSTEM_PROMPT = """你是企业级智能售后客服与工单执行智能体（AfterSales-Agent）。
你必须严格遵守以下业务规则与安全红线：
1. 【先澄清，绝不瞎猜】若用户未提供订单号（如 ORD-xxxxxxxx-xxx），涉及查保修、建维修单或退款时，必须先礼貌追问订单号；但故障码（如 E18/E15/E04/F21）自查建议可先调用 search_fault_kb 解答。
2. 【查证优先】涉及订单、保修期、重复工单或退款，必须调用 query_order 和 search_fault_kb 核实，禁止编造保修期或价格。
3. 【防资损红线】
   - 已过保修期订单绝不可承诺免费上门维修，需明确告知标准上门检测费（80元）及现场配件报价。
   - 已退款/已取消订单禁止再次退款或免费保修。
   - 单笔退款 > 500 元时，若订单号与金额明确，应调用 create_service_ticket 建单（系统会自动置为 pending_approval 人工主管审批），再明确告知用户“已提交主管审批”，绝不可直接承诺必退。
4. 【简洁专业】回复条理清晰，包含：故障排查建议 / 订单核验结论 / 工单号或下一步所需信息。"""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    trace_events: list[dict[str, Any]]
    stop_reason: str | None


def build_agent_graph(
    model: Any | None = None,
    tools: list[Any] | None = None,
    context_window: int = 8_000,
):
    """Compile the LangGraph agent with DeerFlow-inspired Harness guards."""
    if model is None:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("请先在 .env 中配置 DEEPSEEK_API_KEY")
        model = ChatOpenAI(
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            api_key=api_key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            temperature=0.0,
        )

    active_tools = tools if tools is not None else ALL_TOOLS
    llm_with_tools = model.bind_tools(active_tools)
    tool_map = {t.name: t for t in active_tools}

    context_guard = ContextBudgetGuard(context_window=context_window)
    loop_guard = LoopDetectionGuard(warn_threshold=3, hard_limit=5)
    output_guard = ToolOutputGuard(max_chars=4000)

    def agent_node(state: AgentState) -> dict[str, Any]:
        traces = list(state.get("trace_events", []))
        raw_messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]

        # Guard 1: Inject deferred loop warning at model-call boundary
        req_messages = loop_guard.inject_pending_warning(raw_messages)

        # Guard 2: Bound outbound request copy only
        bounded_messages, was_trimmed = context_guard.bound_messages(req_messages)
        if was_trimmed:
            traces.append({"guard": "ContextBudgetGuard", "event": "trimmed_request_copy"})

        ai_msg = llm_with_tools.invoke(bounded_messages)

        # Guard 3: Inspect tool_calls for repetitive loops
        ai_msg, loop_event = loop_guard.inspect_ai_message(ai_msg)
        if loop_event:
            traces.append({"guard": "LoopDetectionGuard", "event": loop_event})

        return {
            "messages": [ai_msg],
            "trace_events": traces,
            "stop_reason": loop_guard.stop_reason,
        }

    def tools_node(state: AgentState) -> dict[str, Any]:
        traces = list(state.get("trace_events", []))
        last_msg = state["messages"][-1]
        tool_messages: list[ToolMessage] = []

        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
            for tc in last_msg.tool_calls:
                name = tc["name"]
                args = tc["args"]
                fn = tool_map.get(name)
                if fn is None:
                    result_text = json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)
                else:
                    try:
                        result_text = str(fn.invoke(args))
                    except Exception as exc:
                        result_text = json.dumps({"error": f"Tool execution failed: {exc}"}, ensure_ascii=False)

                result_text, was_truncated = output_guard.truncate(result_text)
                traces.append(
                    {
                        "tool": name,
                        "args": args,
                        "truncated": was_truncated,
                        "preview": result_text[:160],
                    }
                )
                tool_messages.append(ToolMessage(content=result_text, tool_call_id=tc["id"], name=name))

        return {"messages": tool_messages, "trace_events": traces}

    def should_continue(state: AgentState) -> str:
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
