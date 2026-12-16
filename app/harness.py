"""Lightweight, readable Harness guardrails directly modeled after ByteDance DeerFlow v2.

Implements three core production guards:
1. ContextBudgetGuard: trims oldest turns on the outbound request copy ONLY (never mutates persisted state).
2. LoopDetectionGuard: sliding-window fingerprint of (tool_name, args); warns at 3 repeats, strips tool_calls at 5.
3. ToolOutputGuard: head+tail truncation so a single oversized tool return never blows the context window.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


def approx_tokens(messages: list[BaseMessage]) -> int:
    """Fast heuristic token estimator (~2 chars/token for mixed Chinese + JSON)."""
    total_chars = 0
    for msg in messages:
        content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content, ensure_ascii=False)
        total_chars += len(content)
    return max(1, total_chars // 2)


@dataclass
class ContextBudgetGuard:
    """Mirrors DeerFlow ContextBudgetMiddleware: bounds outbound request copy only."""

    context_window: int = 32_000
    output_reserve_ratio: float = 0.1
    min_output_reserve: int = 1024

    def bound_messages(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        reserve = max(self.min_output_reserve, int(self.context_window * self.output_reserve_ratio))
        budget = max(1, self.context_window - reserve)

        if approx_tokens(messages) <= budget:
            return list(messages), False

        # Preserve leading SystemMessage(s) and trim oldest non-system turns first
        system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
        rest = [m for m in messages if not isinstance(m, SystemMessage)]
        trimmed = list(rest)

        while len(trimmed) > 1 and approx_tokens(system_msgs + trimmed) > budget:
            trimmed.pop(0)

        return system_msgs + trimmed, True


@dataclass
class LoopDetectionGuard:
    """Mirrors DeerFlow LoopDetectionMiddleware: soft warn at 3, hard strip at 5."""

    warn_threshold: int = 3
    hard_limit: int = 5
    window_size: int = 20
    _window: deque[str] = field(default_factory=lambda: deque(maxlen=20))
    pending_warning: str | None = None
    stop_reason: str | None = None

    def _fingerprint(self, tool_calls: list[dict[str, Any]]) -> str:
        normalized = [
            {"name": tc.get("name", ""), "args": tc.get("args", {})}
            for tc in tool_calls
        ]
        raw = json.dumps(normalized, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def inject_pending_warning(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Inject warning at model-call boundary (after ToolMessages) to avoid HTTP 400 pairing errors."""
        if not self.pending_warning:
            return messages
        warn_msg = HumanMessage(content=self.pending_warning)
        self.pending_warning = None
        return [*messages, warn_msg]

    def inspect_ai_message(self, ai_msg: AIMessage) -> tuple[AIMessage, str | None]:
        if not ai_msg.tool_calls:
            return ai_msg, None

        fp = self._fingerprint(ai_msg.tool_calls)
        self._window.append(fp)
        count = Counter(self._window)[fp]

        if count >= self.hard_limit:
            self.stop_reason = "loop_capped"
            # Strip tool_calls so the graph terminates cleanly instead of crashing
            capped = AIMessage(
                content=(
                    ai_msg.content
                    or "检测到重复工具调用达到安全上限，已自动熔断止损。请人工核实当前订单或工具状态后继续处理。"
                ),
                tool_calls=[],
            )
            return capped, "hard_loop_capped"

        if count >= self.warn_threshold:
            self.pending_warning = (
                "[Harness Warning] 你正在重复调用相同参数和工具。请立即停止重复尝试，基于已有信息向用户总结或追问缺失信息。"
            )
            return ai_msg, "soft_loop_warning"

        return ai_msg, None


@dataclass
class ToolOutputGuard:
    """Mirrors DeerFlow ToolOutputBudgetMiddleware fallback: head+tail truncation."""

    max_chars: int = 4000

    def truncate(self, text: str) -> tuple[str, bool]:
        if len(text) <= self.max_chars:
            return text, False
        head = self.max_chars // 2
        tail = self.max_chars - head - 80
        truncated = (
            f"{text[:head]}\n\n...[ToolOutputGuard truncated {len(text) - self.max_chars} chars]...\n\n{text[-tail:]}"
        )
        return truncated, True
