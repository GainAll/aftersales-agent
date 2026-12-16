"""Minimal standard-library MCP (Model Context Protocol) stdio JSON-RPC 2.0 Server.

Exposes AfterSales-Agent's read-only lookup tools and policy-guarded ticket writer:
- query_order (read-only)
- search_fault_kb (read-only)
- create_service_ticket (policy-guarded + HITL > 500 RMB)

Run:
    uv run python -m app.mcp_server
"""

from __future__ import annotations

import json
import sys
from typing import Any

from app.tools import create_service_ticket_data, query_order_data, search_fault_kb_data

SERVER_INFO = {"name": "aftersales-mcp-server", "version": "0.1.0"}
PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "query_order",
        "description": "查询订单详情、是否在保修期内、以及是否已有未完结售后工单（只读）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "订单号，例如 ORD-20260115-001"},
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "search_fault_kb",
        "description": "检索家电故障码（如 E18/E15/E04/F21）自查步骤及官方保修、退款业务规则。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "故障码或问题描述"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "create_service_ticket",
        "description": "受控创建维修或退款售后工单。超过 500 元退款将自动进入人工主管审批（pending_approval）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "issue_type": {"type": "string", "enum": ["repair", "refund", "consultation"]},
                "description": {"type": "string"},
                "fault_code": {"type": "string", "default": ""},
                "refund_amount": {"type": "number", "default": 0.0},
            },
            "required": ["order_id", "issue_type", "description"],
        },
    },
]


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "query_order":
        return query_order_data(order_id=str(args["order_id"]))
    if name == "search_fault_kb":
        return search_fault_kb_data(query=str(args["query"]))
    if name == "create_service_ticket":
        return create_service_ticket_data(
            order_id=str(args["order_id"]),
            issue_type=str(args["issue_type"]),
            description=str(args["description"]),
            fault_code=str(args.get("fault_code", "")),
            refund_amount=float(args.get("refund_amount", 0.0)),
        )
    raise ValueError(f"Unknown tool: {name}")


def handle_rpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized" or req_id is None:
        return None

    if method == "initialize":
        result: Any = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS_SPEC}
    elif method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            payload = _call_tool(name, args)
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                "isError": False,
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
    else:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def serve_stdio() -> None:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        else:
            resp = handle_rpc_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
