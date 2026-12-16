"""FastAPI server for AfterSales-Agent (Chat + Live Trace + HITL Approval + Mock DB Viewer).

Run:
    uv run uvicorn app.server:app --host 127.0.0.1 --port 8008 --reload
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.agent import build_agent_graph
from app.tools import DB_PATH, ensure_initialized
from seed_db import init_db, init_policies

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="AfterSales-Agent API", version="0.1.0")

# In-memory session histories for demo simplicity
_SESSIONS: dict[str, list[Any]] = {}


class ChatRequest(BaseModel):
    session_id: str = Field(default="default")
    message: str = Field(..., min_length=1)
    model: str = Field(default="deepseek-chat")


class ChatResponse(BaseModel):
    reply: str
    trace_events: list[dict[str, Any]]
    stop_reason: str | None = None


class ApprovalDecision(BaseModel):
    decision: Literal["approved", "rejected"]


def _query_all(sql: str) -> list[dict[str, Any]]:
    ensure_initialized()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql).fetchall()]


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "has_env_key": bool(os.getenv("DEEPSEEK_API_KEY")),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    x_deepseek_api_key: str | None = Header(default=None),
) -> ChatResponse:
    api_key = (x_deepseek_api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="未检测到 DeepSeek API Key，请在页面右上角填入你的 DEEPSEEK_API_KEY（或在 .env 中配置）。",
        )

    model = ChatOpenAI(
        model=req.model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=0.0,
    )
    graph = build_agent_graph(model=model)
    history = _SESSIONS.get(req.session_id, [])

    try:
        result = graph.invoke(
            {
                "messages": [*history, HumanMessage(content=req.message)],
                "trace_events": [],
                "stop_reason": None,
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"模型调用失败：{exc}") from exc

    _SESSIONS[req.session_id] = result["messages"]
    last_msg = result["messages"][-1]
    reply_text = last_msg.content if isinstance(last_msg, AIMessage) and isinstance(last_msg.content, str) else str(last_msg.content)

    return ChatResponse(
        reply=reply_text,
        trace_events=result.get("trace_events", []),
        stop_reason=result.get("stop_reason"),
    )


@app.post("/api/session/{session_id}/reset")
def reset_session(session_id: str) -> dict[str, Any]:
    _SESSIONS.pop(session_id, None)
    return {"ok": True}


@app.get("/api/orders")
def list_orders() -> list[dict[str, Any]]:
    return _query_all("SELECT * FROM orders ORDER BY order_id")


@app.get("/api/tickets")
def list_tickets() -> list[dict[str, Any]]:
    return _query_all("SELECT * FROM service_tickets ORDER BY created_at DESC")


@app.post("/api/tickets/{ticket_id}/decision")
def decide_ticket(ticket_id: str, body: ApprovalDecision) -> dict[str, Any]:
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "UPDATE service_tickets SET status = ? WHERE ticket_id = ?",
            (body.decision, ticket_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"工单 {ticket_id} 不存在")
    return {"ok": True, "ticket_id": ticket_id, "status": body.decision}


@app.post("/api/db/reset")
def reset_db() -> dict[str, Any]:
    init_db()
    init_policies()
    _SESSIONS.clear()
    return {"ok": True}
