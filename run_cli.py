"""Interactive CLI & deterministic smoke test for AfterSales-Agent.

Usage:
    # 1) Offline smoke test (no API key needed)
    uv run python run_cli.py --smoke-test

    # 2) Live DeepSeek chat (requires DEEPSEEK_API_KEY in .env)
    uv run python run_cli.py
"""

from __future__ import annotations

import argparse
import json

from langchain_core.messages import HumanMessage

from app.agent import build_agent_graph
from app.harness import ContextBudgetGuard, LoopDetectionGuard, ToolOutputGuard
from app.tools import create_service_ticket_data, query_order_data, search_fault_kb_data


def run_smoke_test() -> None:
    print("=== 1. Order Lookup & Policy Guard Smoke Test ===")
    o1 = query_order_data("ORD-20260115-001")
    assert o1["found"] and o1["in_warranty"], "Expected in-warranty order"
    print("[PASS] In-warranty order lookup:", o1["order"]["product_model"])

    kb = search_fault_kb_data("洗衣机报错 E18")
    assert any(f["code"] == "E18" for f in kb["matched_faults"]), "Expected E18 fault match"
    print("[PASS] Fault KB lookup matched E18:", kb["matched_faults"][0]["title"])

    hitl = create_service_ticket_data(
        order_id="ORD-20260115-001",
        issue_type="refund",
        description="用户申请配件退款 680 元",
        fault_code="E18",
        refund_amount=680.0,
    )
    assert hitl["ok"] and hitl["requires_human_approval"] and hitl["status"] == "pending_approval"
    print("[PASS] HITL Guard (>500 RMB):", hitl["ticket_id"], hitl["status"])

    dup = create_service_ticket_data(
        order_id="ORD-20260820-003",
        issue_type="repair",
        description="洗碗机 E15 再次报修",
        fault_code="E15",
    )
    assert not dup["ok"] and dup["blocked_by"] == "duplicate_open_repair_ticket"
    print("[PASS] Duplicate Repair Guard:", dup["blocked_by"])

    refunded = create_service_ticket_data(
        order_id="ORD-20260912-005",
        issue_type="refund",
        description="已退款订单再次申请退款",
        refund_amount=200.0,
    )
    assert not refunded["ok"] and refunded["blocked_by"] == "order_already_refunded_or_cancelled"
    print("[PASS] Refunded Order Guard:", refunded["blocked_by"])

    print("\n=== 2. Harness Guardrails Smoke Test ===")
    from langchain_core.messages import AIMessage

    lg = LoopDetectionGuard(warn_threshold=3, hard_limit=5)
    fake_ai = AIMessage(content="", tool_calls=[{"id": "1", "name": "query_order", "args": {"order_id": "X"}}])
    events = []
    for _ in range(5):
        msg, ev = lg.inspect_ai_message(fake_ai)
        if ev:
            events.append(ev)
    assert "soft_loop_warning" in events and "hard_loop_capped" in events and not msg.tool_calls
    print("[PASS] LoopDetectionGuard: warn at 3, hard strip at 5 ->", lg.stop_reason)

    tg = ToolOutputGuard(max_chars=200)
    out, trunc = tg.truncate("A" * 500)
    assert trunc and len(out) <= 220
    print("[PASS] ToolOutputGuard truncated oversized payload")

    cg = ContextBudgetGuard(context_window=100, min_output_reserve=20)
    _, trimmed = cg.bound_messages([HumanMessage(content="x" * 300), HumanMessage(content="latest")])
    assert trimmed
    print("[PASS] ContextBudgetGuard trimmed outbound copy")

    print("\n=== 3. MCP Server JSON-RPC Smoke Test ===")
    from app.mcp_server import handle_rpc_request

    list_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert set(tool_names) == {"query_order", "search_fault_kb", "create_service_ticket"}
    call_resp = handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "query_order", "arguments": {"order_id": "ORD-20260115-001"}},
        }
    )
    mcp_payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert mcp_payload["found"] and mcp_payload["in_warranty"]
    print("[PASS] MCP Server tools/list & tools/call verified:", tool_names)

    print("\nALL SMOKE TESTS PASSED.")


def run_interactive() -> None:
    graph = build_agent_graph()
    print("AfterSales-Agent (DeepSeek) 已启动。输入 'exit' 退出。\n")
    history: list = []
    while True:
        user_input = input("用户 > ").strip()
        if not user_input or user_input.lower() in {"exit", "quit"}:
            break
        result = graph.invoke({"messages": [*history, HumanMessage(content=user_input)], "trace_events": [], "stop_reason": None})
        history = result["messages"]
        print("\nAgent >", history[-1].content)
        if result["trace_events"]:
            print("\n[Trace]", json.dumps(result["trace_events"], ensure_ascii=False, indent=2))
        print("-" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Run offline deterministic smoke tests")
    args = parser.parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        run_interactive()
