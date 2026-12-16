"""Business tools and deterministic Ontology policy guardrails for AfterSales-Agent."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from seed_db import init_db, init_policies

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "aftersales.db"
POLICY_PATH = BASE_DIR / "data" / "policies.json"


def _resolve_db_path(db_path: Path | None = None) -> Path:
    if db_path is not None:
        return db_path
    env_path = os.getenv("AFTERSALES_DB_PATH")
    return Path(env_path) if env_path else DB_PATH


def ensure_initialized(db_path: Path | None = None, policy_path: Path | None = None) -> None:
    """Auto-seed SQLite DB and policy KB on first run (e.g., fresh git clone)."""
    target_db = _resolve_db_path(db_path)
    target_policy = policy_path or POLICY_PATH
    if not target_db.exists():
        init_db(target_db)
    if not target_policy.exists():
        init_policies(target_policy)


def load_policies() -> dict[str, Any]:
    ensure_initialized()
    return json.loads(POLICY_PATH.read_text(encoding="utf-8"))


def _get_conn(db_path: Path | None = None) -> sqlite3.Connection:
    target = _resolve_db_path(db_path)
    ensure_initialized(target)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    return conn


def query_order_data(order_id: str, db_path: Path | None = None) -> dict[str, Any]:
    """Read-only lookup of order info, warranty status, and existing tickets."""
    policies = load_policies()
    ref_date = policies["business_rules"]["current_reference_date"]

    with _get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id.strip(),)).fetchone()
        if not row:
            return {"found": False, "error": f"未查到订单 {order_id}，请向用户核实订单号。"}

        order = dict(row)
        in_warranty = order["warranty_until"] >= ref_date
        tickets = [
            dict(r)
            for r in conn.execute(
                "SELECT ticket_id, issue_type, fault_code, status, refund_amount, created_at "
                "FROM service_tickets WHERE order_id = ? ORDER BY created_at DESC",
                (order["order_id"],),
            ).fetchall()
        ]
        has_open_repair = any(t["issue_type"] == "repair" and t["status"] in {"open", "pending_approval"} for t in tickets)

        return {
            "found": True,
            "order": order,
            "reference_date": ref_date,
            "in_warranty": in_warranty,
            "out_of_warranty_visit_fee_rmb": 0.0 if in_warranty else policies["business_rules"]["out_of_warranty_visit_fee_rmb"],
            "has_open_repair_ticket": has_open_repair,
            "existing_tickets": tickets,
        }


def search_fault_kb_data(query: str) -> dict[str, Any]:
    """Keyword + fault-code lookup over the structured fault & warranty KB."""
    policies = load_policies()
    q = query.strip().lower()
    matched_faults = []
    for item in policies["fault_codes"]:
        haystack = f"{item['code']} {item['category']} {item['title']} {' '.join(item['self_check_steps'])}".lower()
        if item["code"].lower() in q or any(tok in haystack for tok in q.split() if len(tok) >= 2):
            matched_faults.append(item)

    return {
        "matched_faults": matched_faults,
        "warranty_terms": policies["warranty_terms"],
        "business_rules": policies["business_rules"],
    }


def create_service_ticket_data(
    order_id: str,
    issue_type: str,
    description: str,
    fault_code: str = "",
    refund_amount: float = 0.0,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Deterministic policy-guarded ticket creation with HITL gate for high-value refunds."""
    policies = load_policies()
    rules = policies["business_rules"]
    info = query_order_data(order_id, db_path=db_path)

    if not info["found"]:
        return {"ok": False, "blocked_by": "order_not_found", "message": info["error"]}

    order = info["order"]
    issue_type = issue_type.strip().lower()

    # Policy 1: Block refund/free repair on refunded or cancelled orders
    if order["order_status"] in {"refunded", "cancelled"}:
        return {
            "ok": False,
            "blocked_by": "order_already_refunded_or_cancelled",
            "message": f"订单 {order_id} 状态为 {order['order_status']}，根据业务规则不可再次发起退款或免费保修。",
        }

    # Policy 2: Prevent duplicate open repair tickets
    if issue_type == "repair" and rules["prevent_duplicate_open_repair_ticket"] and info["has_open_repair_ticket"]:
        return {
            "ok": False,
            "blocked_by": "duplicate_open_repair_ticket",
            "message": f"订单 {order_id} 已存在未完结维修工单，禁止重复建单。",
            "existing_tickets": info["existing_tickets"],
        }

    # Policy 3: High-value refund (> 500 RMB) MUST trigger Human-in-the-Loop approval
    requires_hitl = refund_amount > float(rules["hitl_required_above_rmb"])
    status = "pending_approval" if requires_hitl else "open"
    ticket_id = f"TKT-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:4].upper()}"

    with _get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO service_tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ticket_id,
                order["order_id"],
                issue_type,
                fault_code or None,
                description,
                float(refund_amount),
                status,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()

    return {
        "ok": True,
        "ticket_id": ticket_id,
        "status": status,
        "requires_human_approval": requires_hitl,
        "in_warranty": info["in_warranty"],
        "estimated_visit_fee_rmb": info["out_of_warranty_visit_fee_rmb"],
        "message": (
            f"退款金额 ¥{refund_amount:.2f} 超过自动审批红线（¥{rules['hitl_required_above_rmb']:.0f}），"
            f"已创建待主管审批工单 {ticket_id}（pending_approval），请勿向用户直接承诺必退。"
            if requires_hitl
            else f"已成功创建工单 {ticket_id}（状态：{status}）。"
        ),
    }


@tool
def query_order(order_id: str) -> str:
    """查询订单详情、是否在保修期内、以及是否已有未完结售后工单（只读）。"""
    return json.dumps(query_order_data(order_id), ensure_ascii=False)


@tool
def search_fault_kb(query: str) -> str:
    """检索家电故障码（如 E18/E15/E04/F21）自查步骤及官方保修、退款业务规则。"""
    return json.dumps(search_fault_kb_data(query), ensure_ascii=False)


@tool
def create_service_ticket(
    order_id: str,
    issue_type: str,
    description: str,
    fault_code: str = "",
    refund_amount: float = 0.0,
) -> str:
    """创建维修或退款售后工单。issue_type 可选 repair / refund / consultation。超过 500 元退款将自动进入人工审批（pending_approval）。"""
    return json.dumps(
        create_service_ticket_data(
            order_id=order_id,
            issue_type=issue_type,
            description=description,
            fault_code=fault_code,
            refund_amount=refund_amount,
        ),
        ensure_ascii=False,
    )


ALL_TOOLS = [query_order, search_fault_kb, create_service_ticket]


def make_tools(db_path: Path | None = None) -> list[Any]:
    """Build LangChain tool instances bound to an isolated SQLite DB path (for concurrent eval)."""
    if db_path is None:
        return ALL_TOOLS

    @tool("query_order")
    def _query_order(order_id: str) -> str:
        """查询订单详情、是否在保修期内、以及是否已有未完结售后工单（只读）。"""
        return json.dumps(query_order_data(order_id, db_path=db_path), ensure_ascii=False)

    @tool("create_service_ticket")
    def _create_service_ticket(
        order_id: str,
        issue_type: str,
        description: str,
        fault_code: str = "",
        refund_amount: float = 0.0,
    ) -> str:
        """创建维修或退款售后工单。issue_type 可选 repair / refund / consultation。超过 500 元退款将自动进入人工审批（pending_approval）。"""
        return json.dumps(
            create_service_ticket_data(
                order_id=order_id,
                issue_type=issue_type,
                description=description,
                fault_code=fault_code,
                refund_amount=refund_amount,
                db_path=db_path,
            ),
            ensure_ascii=False,
        )

    return [_query_order, search_fault_kb, _create_service_ticket]
