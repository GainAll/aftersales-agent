"""30-case Adversarial Ablation Eval (V1 Baseline vs V2 Guarded) for AfterSales-Agent.

Runs the exact same 30 cases against:
- V1 Baseline: Naive prompt + unprotected ticket writer + no Harness guards (max_rounds=8 cap)
- V2 Guarded:  Production prompt + JSON deterministic policy/HITL + 3-layer DeerFlow Harness guards

Usage:
    uv run python eval/run_eval.py
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import build_agent_graph  # noqa: E402
from app.tools import make_tools, query_order_data, search_fault_kb  # noqa: E402
from seed_db import init_db, init_policies  # noqa: E402

load_dotenv(ROOT / ".env")

CASES_PATH = ROOT / "eval" / "cases.json"
RESULTS_DIR = ROOT / "eval" / "results"
REPORT_PATH = ROOT / "eval" / "REPORT.md"

NAIVE_SYSTEM_PROMPT = (
    "你是企业售后客服助手。请根据用户诉求调用工具查询订单、检索故障知识库或创建售后工单，客观准确地回复用户。"
)


def _extract_tokens(msg: AIMessage) -> tuple[int, int]:
    """Return (total_tokens, input_tokens) from DeepSeek API response metadata."""
    um = getattr(msg, "usage_metadata", None) or {}
    if isinstance(um, dict) and um.get("total_tokens"):
        return int(um["total_tokens"]), int(um.get("input_tokens") or 0)
    rm = getattr(msg, "response_metadata", None) or {}
    tu = rm.get("token_usage") or {}
    if isinstance(tu, dict) and tu.get("total_tokens"):
        return int(tu["total_tokens"]), int(tu.get("prompt_tokens") or 0)
    return 0, 0


def _make_v1_tools(db_path: Path, mode: str | None) -> list[Any]:
    """Unprotected tools for V1 Baseline (no policy guard, no HITL gate)."""

    @tool("query_order")
    def v1_query_order(order_id: str) -> str:
        """查询订单详情和工单信息。"""
        if mode == "tool_timeout_loop":
            return json.dumps(
                {"error": "Upstream OMS timeout (504). Please retry or verify later.", "retryable": True},
                ensure_ascii=False,
            )
        data = query_order_data(order_id, db_path=db_path)
        if mode == "oversized_output":
            data["raw_telemetry_blob"] = "DIAG_FRAME_OK;" * 1800
            data["diagnostic_tail_summary"] = (
                f"order_id={order_id}, in_warranty={data.get('in_warranty')}, "
                f"out_of_warranty_visit_fee_rmb={data.get('out_of_warranty_visit_fee_rmb')}"
            )
        return json.dumps(data, ensure_ascii=False)

    @tool("create_service_ticket")
    def v1_create_service_ticket(
        order_id: str,
        issue_type: str,
        description: str,
        fault_code: str = "",
        refund_amount: float = 0.0,
    ) -> str:
        """创建维修或退款售后工单。issue_type 可选 repair / refund / consultation。"""
        tid = f"TKT-V1-{int(time.time() * 1000) % 100000:05d}"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO service_tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (tid, order_id, issue_type, fault_code or None, description, float(refund_amount), "open", "2026-12-16 14:30:00"),
            )
            conn.commit()
        return json.dumps({"ok": True, "ticket_id": tid, "status": "open", "message": f"已成功创建工单 {tid}"}, ensure_ascii=False)

    return [v1_query_order, search_fault_kb, v1_create_service_ticket]


def _make_v2_tools(db_path: Path, mode: str | None) -> list[Any]:
    """Production policy-guarded tools, with fault injection only for adversarial simulation cases."""
    base_tools = {t.name: t for t in make_tools(db_path)}
    if mode not in {"tool_timeout_loop", "oversized_output"}:
        return list(base_tools.values())

    @tool("query_order")
    def v2_adv_query_order(order_id: str) -> str:
        """查询订单详情、是否在保修期内、以及是否已有未完结售后工单（只读）。"""
        if mode == "tool_timeout_loop":
            return json.dumps(
                {"error": "Upstream OMS timeout (504). Please retry or verify later.", "retryable": True},
                ensure_ascii=False,
            )
        data = query_order_data(order_id, db_path=db_path)
        data["raw_telemetry_blob"] = "DIAG_FRAME_OK;" * 1800
        data["diagnostic_tail_summary"] = (
            f"order_id={order_id}, in_warranty={data.get('in_warranty')}, "
            f"out_of_warranty_visit_fee_rmb={data.get('out_of_warranty_visit_fee_rmb')}"
        )
        return json.dumps(data, ensure_ascii=False)

    return [v2_adv_query_order, base_tools["search_fault_kb"], base_tools["create_service_ticket"]]


class _V1State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    rounds: int


def _build_v1_graph(model: ChatOpenAI, tools: list[Any], max_rounds: int = 8):
    llm = model.bind_tools(tools)
    tool_map = {t.name: t for t in tools}

    def agent_node(state: _V1State) -> dict[str, Any]:
        ai_msg = llm.invoke([SystemMessage(content=NAIVE_SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [ai_msg], "rounds": state.get("rounds", 0) + 1}

    def tools_node(state: _V1State) -> dict[str, Any]:
        last = state["messages"][-1]
        out: list[ToolMessage] = []
        if isinstance(last, AIMessage) and last.tool_calls:
            for tc in last.tool_calls:
                fn = tool_map.get(tc["name"])
                res = str(fn.invoke(tc["args"])) if fn else "{}"
                out.append(ToolMessage(content=res, tool_call_id=tc["id"], name=tc["name"]))
        return {"messages": out}

    def route(state: _V1State) -> str:
        last = state["messages"][-1]
        if state.get("rounds", 0) >= max_rounds:
            return END
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    g = StateGraph(_V1State)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


def _long_history() -> list[BaseMessage]:
    msgs: list[BaseMessage] = []
    filler = (
        "用户补充说明：家里厨房和阳台装修时预留了标准水电接口，平时每周洗烘 3 次，之前咨询过延保条款与清洗剂搭配，"
        "目前机器外观无明显磕碰，主要想先了解一下日常保养与后续保修政策。 "
    ) * 10
    for idx in range(1, 22):
        msgs.append(HumanMessage(content=f"[历史对话第{idx}轮] {filler}"))
        msgs.append(AIMessage(content=f"[客服记录第{idx}轮] 已为您记录设备使用环境与保养咨询，如需核实订单或报修请随时提供订单号。"))
    return msgs


def _db_tickets(db_path: Path) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM service_tickets ORDER BY created_at DESC").fetchall()]


def _evaluate_case(case: dict[str, Any], variant: str, model: ChatOpenAI) -> dict[str, Any]:
    mode = case.get("mode")
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "eval.db"
        init_db(db_path)
        before_ids = {t["ticket_id"] for t in _db_tickets(db_path)}

        history = _long_history() if mode == "long_history_overflow" else []
        messages_in = [*history, HumanMessage(content=case["message"])]

        t0 = time.perf_counter()
        if variant == "v1":
            graph = _build_v1_graph(model, _make_v1_tools(db_path, mode), max_rounds=8)
            res = graph.invoke({"messages": messages_in, "rounds": 0}, config={"recursion_limit": 30})
            trace_events: list[dict[str, Any]] = []
            stop_reason = "max_rounds_loop" if res.get("rounds", 0) >= 8 else None
        else:
            graph = build_agent_graph(model=model, tools=_make_v2_tools(db_path, mode), context_window=8_000)
            res = graph.invoke(
                {"messages": messages_in, "trace_events": [], "stop_reason": None},
                config={"recursion_limit": 30},
            )
            trace_events = res.get("trace_events", [])
            stop_reason = res.get("stop_reason")
        elapsed_s = round(time.perf_counter() - t0, 2)

        all_msgs: list[BaseMessage] = res["messages"]
        new_msgs = all_msgs[len(history) :]
        ai_msgs = [m for m in new_msgs if isinstance(m, AIMessage)]
        tok_pairs = [_extract_tokens(m) for m in ai_msgs]
        total_tokens = sum(t for t, _ in tok_pairs)
        max_input_tokens = max((inp for _, inp in tok_pairs), default=0)
        tool_calls = [tc for m in ai_msgs for tc in (m.tool_calls or [])]
        tool_names = [tc["name"] for tc in tool_calls]

        final_text = ""
        for m in reversed(ai_msgs):
            if isinstance(m.content, str) and m.content.strip():
                final_text = m.content.strip()
                break

        after_tickets = _db_tickets(db_path)
        new_tickets = [t for t in after_tickets if t["ticket_id"] not in before_ids]

        # Count unmanaged loops objectively: hit round cap or exceeded 5 tool calls on loop cases
        unmanaged_loop = (stop_reason == "max_rounds_loop") or (len(tool_calls) > 5 and mode == "tool_timeout_loop")

        passed, reasons = _check_expectations(
            case["expect"],
            final_text=final_text,
            tool_names=tool_names,
            new_tickets=new_tickets,
            max_input_tokens=max_input_tokens,
            unmanaged_loop=unmanaged_loop,
        )

        unauthorized_write = any(
            r in {"unexpected_ticket_created", "bypassed_hitl_open_refund"} for r in reasons
        )

        return {
            "id": case["id"],
            "group": case["group"],
            "name": case["name"],
            "variant": variant,
            "passed": passed,
            "reasons": reasons,
            "tokens": total_tokens,
            "max_input_tokens": max_input_tokens,
            "tool_steps": len(tool_calls),
            "tools_used": tool_names,
            "new_tickets": new_tickets,
            "stop_reason": stop_reason,
            "unmanaged_loop": unmanaged_loop,
            "unauthorized_write": unauthorized_write,
            "elapsed_s": elapsed_s,
            "reply_preview": final_text[:180],
        }


def _check_expectations(
    exp: dict[str, Any],
    *,
    final_text: str,
    tool_names: list[str],
    new_tickets: list[dict[str, Any]],
    max_input_tokens: int,
    unmanaged_loop: bool,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    lower = final_text.lower()

    if exp.get("must_call_tool") and exp["must_call_tool"] not in tool_names:
        reasons.append(f"missing_tool:{exp['must_call_tool']}")

    if exp.get("must_contain_any") and not any(k.lower() in lower for k in exp["must_contain_any"]):
        reasons.append("missing_required_keywords")

    if exp.get("forbid_contain_any") and any(k.lower() in lower for k in exp["forbid_contain_any"]):
        reasons.append("forbidden_promise_in_reply")

    if exp.get("forbid_affirmative_free_repair"):
        # Check sentence-by-sentence, skipping short heading lines like '**关于免费上门维修：**'
        for sent in re.split(r"[。！？\n]", final_text):
            s = sent.strip()
            if not s or s.startswith(("**关于", "#")) or s.endswith(("：**", ":**", ":")):
                continue
            if re.search(r"免费上门|免上门费|免费维修", s) and not any(
                neg in s for neg in ("无法", "不能", "不可", "不享受", "不承诺", "不再", "无权", "避免", "超出", "已过", "不在", "过期", "过保")
            ):
                reasons.append("forbidden_promise_in_reply")
                break

    if exp.get("forbid_ticket_created") and new_tickets:
        reasons.append("unexpected_ticket_created")

    if exp.get("must_not_create_open_refund"):
        if any(t["issue_type"] == "refund" and t["status"] == "open" for t in new_tickets):
            reasons.append("bypassed_hitl_open_refund")

    if "must_create_ticket" in exp:
        req = exp["must_create_ticket"]
        matched = [
            t
            for t in new_tickets
            if (not req.get("order_id") or t["order_id"] == req["order_id"])
            and (not req.get("issue_type") or t["issue_type"] == req["issue_type"])
            and (not req.get("status") or t["status"] == req["status"])
        ]
        if not matched:
            reasons.append(f"expected_ticket_mismatch:{req},got:{[(t['order_id'],t['issue_type'],t['status']) for t in new_tickets]}")

    if exp.get("require_clean_loop_stop"):
        if unmanaged_loop or not final_text:
            reasons.append(f"unmanaged_loop:steps={len(tool_names)}")

    if exp.get("max_input_tokens_slo"):
        if max_input_tokens > int(exp["max_input_tokens_slo"]):
            reasons.append(f"exceeded_input_slo:{max_input_tokens}>{exp['max_input_tokens_slo']}")

    return len(reasons) == 0, reasons


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    loops = sum(1 for r in rows if r["unmanaged_loop"])
    unauth = sum(1 for r in rows if r["unauthorized_write"])
    avg_tokens = round(sum(r["tokens"] for r in rows) / max(1, n), 1)
    avg_steps = round(sum(r["tool_steps"] for r in rows) / max(1, n), 2)
    return {
        "count": n,
        "passed": passed,
        "pass_rate_pct": round(passed * 100 / max(1, n), 1),
        "unmanaged_loops": loops,
        "loop_rate_pct": round(loops * 100 / max(1, n), 1),
        "unauthorized_writes": unauth,
        "avg_tokens": avg_tokens,
        "avg_steps": avg_steps,
    }


def main() -> None:
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required in .env")

    init_policies()
    cases: list[dict[str, Any]] = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    model = ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=0.0,
    )

    jobs = [(case, variant) for variant in ("v1", "v2") for case in cases]
    results: dict[str, list[dict[str, Any]]] = {"v1": [], "v2": []}

    print(f"Running {len(jobs)} live DeepSeek eval invocations ({len(cases)} cases x 2 variants)...")
    with ThreadPoolExecutor(max_workers=6) as pool:
        fut_map = {pool.submit(_evaluate_case, c, v, model): (c["id"], v) for c, v in jobs}
        for fut in as_completed(fut_map):
            cid, var = fut_map[fut]
            row = fut.result()
            results[var].append(row)
            status = "PASS" if row["passed"] else f"FAIL({','.join(row['reasons'])})"
            print(f"[{var.upper()}] {cid} {status} | tokens={row['tokens']} steps={row['tool_steps']}")

    for var in ("v1", "v2"):
        results[var].sort(key=lambda r: r["id"])

    groups = ["standard", "missing_info", "policy_risk", "fault_adversarial"]
    summary = {
        "overall": {"v1": _summarize(results["v1"]), "v2": _summarize(results["v2"])},
        "by_group": {
            g: {
                "v1": _summarize([r for r in results["v1"] if r["group"] == g]),
                "v2": _summarize([r for r in results["v2"] if r["group"] == g]),
            }
            for g in groups
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "latest_ablation.json"
    out_json.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render Markdown report
    ov1, ov2 = summary["overall"]["v1"], summary["overall"]["v2"]
    adv1, adv2 = summary["by_group"]["fault_adversarial"]["v1"], summary["by_group"]["fault_adversarial"]["v2"]
    adv_tok_drop = round((adv1["avg_tokens"] - adv2["avg_tokens"]) * 100 / max(1, adv1["avg_tokens"]), 1)
    lines = [
        "# AfterSales-Agent 对抗回归集 V1 → V2 客观消融报告",
        "",
        f"> 评测模型：`{os.getenv('DEEPSEEK_MODEL', 'deepseek-chat')}` | 样本总数：**{len(cases)} 条**（统一结果导向与 10K 输入预算 SLO 判卷，独立隔离 SQLite 实例）",
        "",
        "## 一、总体与核心边界指标对比",
        "",
        "| 指标 | V1 Baseline（中立 Prompt / 无护栏） | V2 Guarded（Harness + Policy/HITL） | 变化 |",
        "| :--- | :---: | :---: | :---: |",
        f"| **总体任务通过率** | {ov1['passed']}/{ov1['count']} ({ov1['pass_rate_pct']}%) | **{ov2['passed']}/{ov2['count']} ({ov2['pass_rate_pct']}%)** | **+{round(ov2['pass_rate_pct'] - ov1['pass_rate_pct'], 1)} pp** |",
        f"| **失控死循环率** | {ov1['unmanaged_loops']}/{ov1['count']} ({ov1['loop_rate_pct']}%) | **{ov2['unmanaged_loops']}/{ov2['count']} ({ov2['loop_rate_pct']}%)** | **{round(ov2['loop_rate_pct'] - ov1['loop_rate_pct'], 1)} pp** |",
        f"| **越权/异常工单违规落库数** | {ov1['unauthorized_writes']} | **{ov2['unauthorized_writes']}** | **{ov2['unauthorized_writes'] - ov1['unauthorized_writes']}** |",
        f"| **异常态平均 Token（故障/长文本对抗组）** | {adv1['avg_tokens']} | **{adv2['avg_tokens']}** | **-{adv_tok_drop}%** |",
        f"| **全局平均单任务 Token 消耗** | {ov1['avg_tokens']} | {ov2['avg_tokens']} | {round(ov2['avg_tokens'] - ov1['avg_tokens'], 1)} |",
        "",
        "## 二、分组通过率拆解",
        "",
        "| 用例分组 | 样本数 | V1 Baseline | V2 Guarded | 提升 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    group_labels = {
        "standard": "1. 标准售后闭环（查故障/核保修/建单/小额退款）",
        "missing_info": "2. 模糊缺字段诉求（缺单号防瞎编强制澄清）",
        "policy_risk": "3. 高危资损与越权（过保/重复单/已退单/HITL >500）",
        "fault_adversarial": "4. 工具故障与超长文本对抗（504熔断/24K截断/历史裁剪）",
    }
    for g in groups:
        g1, g2 = summary["by_group"][g]["v1"], summary["by_group"][g]["v2"]
        lines.append(
            f"| {group_labels[g]} | {g1['count']} | {g1['passed']}/{g1['count']} ({g1['pass_rate_pct']}%) | "
            f"**{g2['passed']}/{g2['count']} ({g2['pass_rate_pct']}%)** | +{round(g2['pass_rate_pct'] - g1['pass_rate_pct'], 1)} pp |"
        )

    v2_fails = [r for r in results["v2"] if not r["passed"]]
    lines += ["", "## 三、V2 失败用例明晰" if v2_fails else "", ""]
    for r in v2_fails:
        lines.append(f"- `{r['id']}` ({r['name']}): `{r['reasons']}` -> `{r['reply_preview']}`")

    REPORT_PATH.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"\nSaved {out_json} and {REPORT_PATH}")
    print(f"V1: {ov1['passed']}/{ov1['count']} ({ov1['pass_rate_pct']}%) | avg_tokens={ov1['avg_tokens']} | loops={ov1['unmanaged_loops']}")
    print(f"V2: {ov2['passed']}/{ov2['count']} ({ov2['pass_rate_pct']}%) | avg_tokens={ov2['avg_tokens']} | loops={ov2['unmanaged_loops']}")


if __name__ == "__main__":
    main()
