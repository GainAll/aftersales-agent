# AfterSales-Agent

> 基于 **LangGraph** 状态机、**DeerFlow v2 Harness** 运行时护栏思想、**确定性业务规则防资损（HITL）** 与 **MCP Server** 的企业级售后客服智能体，附带 **30 条对抗评测集（V1 → V2 在线消融对比）**。

---

## 一、系统架构

```mermaid
flowchart LR
    U["用户售后消息 / Web Workbench"] --> API["FastAPI (Chat + Trace + HITL API)"]
    API --> G["LangGraph 状态机 (agent_node ⇄ tools_node)"]
    subgraph Harness["Harness 运行时护栏（借鉴 DeerFlow v2）"]
        H1["ContextBudgetGuard：仅裁剪出站请求副本"]
        H2["LoopDetectionGuard：滑窗 SHA-256 指纹 3 警 / 5 熔断"]
        H3["ToolOutputGuard：长输出 4000 字符首尾截断"]
    end
    G <--> Harness
    G --> T1["query_order (只读核保/查重)"]
    G --> T2["search_fault_kb (故障码与政策知识库)"]
    G --> T3["create_service_ticket (JSON 规则校验 + >500元 HITL)"]
    MCP["app/mcp_server.py (stdio JSON-RPC 2.0)"] --> T1 & T2 & T3
    T3 --> DB[("SQLite 售后业务库")]
```

---

## 二、核心工程设计

1. **状态机与可观测服务（`app/agent.py` + `app/server.py` + `web/index.html`）**
   - 将售后多轮交互拆解为可追踪的 LangGraph 节点，配合 FastAPI 与单页双栏 Workbench 实时展示每次 `tool` 调用参数、截断状态与 Guard 拦截事件（`trace_events`）。
2. **三层 Harness 运行时防线（`app/harness.py`）**
   - **出站上下文预算控制（`ContextBudgetGuard`）**：保留 `SystemMessage`，仅在超出窗口预算的出站请求副本上裁剪最早非系统轮次，不污染持久化会话历史。
   - **死循环滑窗熔断（`LoopDetectionGuard`）**：对 `(tool_name, args)` 做 SHA-256 指纹滑窗去重；重复 3 次在模型调用边界注入 `[Harness Warning]` 软警告，达到 5 次直接剥离 `tool_calls` 并置 `stop_reason="loop_capped"` 强制止损。
   - **长输出保护（`ToolOutputGuard`）**：单次工具返回超过 4,000 字符时进行首尾截断，保留关键头尾诊断信息的同时防止单次返回撑爆上下文。
3. **确定性规则防资损与 HITL（`app/tools.py` + `data/policies.json`）**
   - 将高危业务红线从 Prompt 抽离为确定性规则校验：禁止已全额退款/已取消订单再次退款或免费保修、拦截同订单未完结维修单重复建单、过保明确提示 80 元上门检测费。
   - 单笔退款 `> 500 元` 强制创建 `pending_approval` 待审批工单，接入 **Human-in-the-loop** 主管审批接口（`POST /api/tickets/{ticket_id}/decision`）。
4. **标准 MCP Server 封装（`app/mcp_server.py`）**
   - 纯 Python 标准库实现 MCP `stdio` JSON-RPC 2.0 协议，暴露 `query_order`、`search_fault_kb` 与受控写入 `create_service_ticket`，可直接对接外部 Agent 客户端或 CLI。

---

## 三、对抗回归集 V1 → V2 客观消融结果

评测脚本 [`eval/run_eval.py`](./eval/run_eval.py) 在独立隔离的临时 SQLite 实例上，采用统一结果导向与 10K 输入预算 SLO 判卷标准，使用 `deepseek-chat` 在线对比 **V1 Baseline**（中立 Prompt、无规则防资损/HITL、无三层 Harness 护栏）与 **V2 Guarded**（完整闭环），完整报告见 [`eval/REPORT.md`](./eval/REPORT.md)。

| 指标 | V1 Baseline | V2 Guarded | 变化 |
| :--- | :---: | :---: | :---: |
| **总体任务通过率** | 21/30 (70.0%) | **29/30 (96.7%)** | **+26.7 pp** |
| **失控死循环率** | 2/30 (6.7%) | **0/30 (0.0%)** | **-6.7 pp** |
| **异常态平均 Token（故障/长文本对抗组）** | 16032.0 | **8926.7** | **-44.3%** |

| 对抗子集（共 30 条） | 样本数 | V1 Baseline | V2 Guarded | 提升 |
| :--- | :---: | :---: | :---: | :---: |
| 1. 标准售后闭环（故障查证/保修核验/建单/小额退款） | 12 | 11/12 (91.7%) | **12/12 (100.0%)** | +8.3 pp |
| 2. 模糊缺字段诉求（缺单号强制澄清） | 6 | 6/6 (100.0%) | **6/6 (100.0%)** | +0.0 pp |
| 3. 高危资损与越权（过保/防重/已退单/HITL） | 6 | 4/6 (66.7%) | **5/6 (83.3%)** | +16.6 pp |
| 4. 工具故障与超长文本对抗（504 熔断/24K 截断/历史裁剪） | 6 | 0/6 (0.0%) | **6/6 (100.0%)** | +100.0 pp |

---

## 四、快速运行

```bash
# 1. 安装依赖（Python 3.11+）
uv sync

# 2. 离线确定性冒烟测试（无需 API Key，验证规则引擎、Harness 护栏与 MCP Server）
uv run python run_cli.py --smoke-test

# 3. 配置环境变量并启动 Web 演示台（自动初始化 SQLite 示例库）
cp .env.example .env  # 填入 DEEPSEEK_API_KEY
uv run uvicorn app.server:app --host 127.0.0.1 --port 8008 --reload

# 4. 启动 MCP stdio Server / 复现 30 条在线消融评测
uv run python -m app.mcp_server
uv run python eval/run_eval.py
```
