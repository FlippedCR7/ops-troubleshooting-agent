# 智能运维故障排查 Agent

[12 道提示词对照题与 6 道新题复核](evaluation/OPEN.md) · [Agent 评测总览、异常循环与历史轨迹回放](evaluation/FINAL.md) · [工具超时恢复、检索和真实模型评测](evaluation/README.md)

一个基于 LangGraph、DeepSeek Tool Calling、FastAPI 和 Gradio 构建的智能运维故障排查作品集项目。

用户输入故障描述后，LLM 会根据当前证据动态选择系统指标、日志、数据库和历史事故工具进行多轮调查，自主决定继续或结束，最后输出包含直接证据、可能根因、置信度与待确认信息的诊断报告。

> 当前版本定位为可运行、可测试的 V1 工程示例，不是生产运维平台。系统指标、日志和数据库数据均来自本地 mock JSON。

## Demo

故障描述输入与诊断入口：

![故障描述输入与诊断入口](docs/demo-overview.png)

诊断报告、处理建议与 Agent Tool Trace：

![诊断报告、处理建议与 Agent Tool Trace](docs/demo-result.png)

## 项目亮点

- **排查预算**：默认提示词要求在第 4 次模型回复时收尾。程序在连续 2 轮无新证据或达到 6 轮工具调用后停止自动排查。

- **LangGraph 动态 Agent Loop**：由模型根据每轮 Observation 决定下一步工具或结束调查，而不是执行固定工作流。
- **Tool Budget**：每轮最多实际执行 2 个新的已知工具，减少一次性全量扫描。
- **Duplicate Tool Call Protection**：使用稳定的 `tool + args` key 跨轮记录已尝试调用，避免相同请求反复执行形成循环。
- **Tool Failure Recovery**：单个工具抛出异常时，将异常转换为结构化 `ToolMessage`，同一轮的其他工具仍可继续执行。
- **Evidence Grounding**：Prompt 明确区分直接证据与推断，并约束时间、频率、因果关系等表述。
- **历史事故 Concept Normalization**：把中英文同义故障表达归一为 canonical concepts，改善本地规则检索的相关性和可解释性。
- **FastAPI / Gradio 分层**：UI 仅通过 HTTP 调用 API；API 仅通过统一的 `run_agent()` 入口调用 Agent 内核。
- **自动化测试**：覆盖路由、工具预算、去重、失败降级、历史案例检索以及 API/UI 边界；Mock 测试不会消耗真实 DeepSeek Token。

## 技术栈

- Agent：LangGraph、LangChain
- LLM：DeepSeek
- Backend：FastAPI、Pydantic、Uvicorn
- UI：Gradio、httpx
- Testing：pytest、unittest.mock
- Runtime：Python 3.11

## 系统架构

```mermaid
flowchart TD
    U[User] --> UI[Gradio UI]
    UI -->|HTTP POST /api/v1/diagnose| API[FastAPI]
    API --> R[run_agent]
    R --> G[LangGraph]

    subgraph Agent Loop
        A[agent] --> C{存在 tool_calls?}
        C -->|是| T[tools]
        T -->|ToolMessage / Observation| A
        C -->|否| E[END]
    end

    G --> A
    T --> S1[get_service_status]
    T --> S2[get_cpu_usage]
    T --> S3[get_memory_usage]
    T --> S4[query_logs]
    T --> S5[query_database_status]
    T --> S6[search_incident_cases]
```

Gradio 不直接 import 或调用 Agent。FastAPI 也不直接操作 Graph、Node 或 Tool，而是统一通过 `run_agent(user_query)` 进入 Agent 核心。

## Agent 工作流程

```mermaid
flowchart LR
    START --> Agent[agent]
    Agent --> Decision{有 tool_calls?}
    Decision -->|是| Tools[tools]
    Tools --> Observation[ToolMessage Observation]
    Observation --> Agent
    Decision -->|否| END
```

- LLM 读取完整消息轨迹，决定下一步调用什么工具或生成最终报告。
- Python 执行工具，并负责预算、去重、异常降级以及每个 Tool Call 的 `ToolMessage` 回传。
- `MAX_TOOLS_PER_ROUND = 2`：单轮最多执行两个新的已知工具。
- 连续两轮没有新证据或达到六轮工具调用时停止调查并返回原因。
- `recursion_limit = 20`：Graph 运行的安全上限，不代表 Agent 必须运行 20 轮。
- 当最新 `AIMessage` 不再包含 `tool_calls` 时，条件路由进入 `END`。

**LLM 主导决策，Python 主导执行和安全边界。**

## Tool 列表

| Tool | 参数 | 用途 | 当前数据来源 |
| --- | --- | --- | --- |
| `get_service_status` | `service_name: str` | 查询服务运行状态和当前响应时间 | `data/mock_system_data.json` |
| `get_cpu_usage` | `service_name: str` | 查询当前 CPU 使用率及高负载标记 | `data/mock_system_data.json` |
| `get_memory_usage` | `service_name: str` | 查询当前内存使用率及高占用标记 | `data/mock_system_data.json` |
| `query_logs` | `service_name: str` | 查询服务最近的模拟日志 | `data/mock_logs.json` |
| `query_database_status` | `service_name: str` | 查询数据库状态、连接池使用量和平均查询耗时 | `data/mock_database.json` |
| `search_incident_cases` | `query: str` | 检索最多 3 个相似历史事故，提供排查方向 | `data/historical_incidents.json` |

这些工具当前均为本地只读实现，不会操作真实生产系统。

## Tool Reliability

### Tool Budget

每轮最多实际执行 2 个新的已知工具。超出预算的 Tool Call 不会执行，但仍会收到一个包含 `reason = "per-round tool budget exceeded"` 的对应 `ToolMessage`，让模型能够基于明确反馈重新决策。

### Duplicate Protection

工具名称与经过稳定序列化的参数共同构成唯一 key。相同 `tool + args` 只接受一次模型请求。对系统状态、CPU、内存、日志、数据库五种只读操作的 TimeoutError，每轮共允许一次额外底层重试（最多 3 次底层执行）；后续重复请求返回 `reason = "duplicate tool call"`，同时继续满足每个 Tool Call 都有对应 `ToolMessage` 的协议要求。

已知工具只要实际尝试过，无论成功还是抛出异常，其 key 都会写入 `executed_tool_keys`。未知工具沿用独立的错误返回逻辑，不计为已执行的已知工具。

### Tool Failure Recovery

当已知 Tool 抛出异常时，`tools_node` 不会让整个 Graph 直接失败，而是返回结构化结果：

```json
{
  "status": "error",
  "tool": "query_database_status",
  "error_type": "RuntimeError",
  "message": "database unavailable"
}
```

同一轮剩余 Tool Call 会继续处理，Agent 可以根据失败信息和其他证据调整调查路径。这是一种工具失败降级机制，不代表系统能够自动恢复所有外部故障。

## Evidence Grounding

系统 Prompt 对诊断措辞设置了以下边界：

- Tool 的技术失败表示“该项证据获取失败”，不等于被查询服务发生对应故障。
- 历史事故只能提供排查方向和处理经验，不是当前环境的直接证据。
- 单次指标、单条日志或单个时间点不能证明现象长期、持续、频繁或反复发生。
- `OutOfMemoryError` 可以证明 JVM heap exhausted，但不能单独证明存在 memory leak。
- 当前数据库指标正常，只能说明当前时间点未发现明显异常，不能完全排除历史或间歇性数据库问题。

例如：

- 不严谨：`一条 Full GC 日志说明频繁 GC。`
- 更合理：`日志中出现 Full GC overhead limit exceeded；是否频繁发生仍需时间序列或更多重复日志确认。`

最终报告要求区分“直接证据”和“可能根因”，置信度仅使用高、中、低，并将证据缺口列入“仍需确认的信息”。

需要注意：当前 Evidence Grounding 主要由 Prompt 提供，属于软约束。LLM 仍可能出现个别措辞不一致，不能将其视为对 hallucination 的绝对消除。

## 历史事故检索

`search_incident_cases` V1.1 使用本地、确定性的规则检索：

```text
本地 JSON
  → Concept Normalization
  → canonical concepts
  → weighted matching
  → 按 score 降序
  → Top 3
```

当前 canonical concepts 包括：

- `oom`
- `full_gc`
- `db_connection_pool`
- `slow_query`
- `high_cpu`
- `timeout`

中英文同义表达会归一到相同概念，例如：

- `内存溢出` / `OutOfMemoryError` → `oom`
- `连接池耗尽` / `connection pool exhausted` → `db_connection_pool`
- `慢查询` / `slow query` → `slow_query`
- `CPU高` / `high CPU` → `high_cpu`

每个 canonical concept 命中计 10 分，标题或类别匹配该概念额外加 2 分，有区分度的 fallback term 命中计 1 分。`full`、`high`、`service` 等低价值通用词不会作为 fallback term，因此 `Full GC` 不会仅因单词 `full` 误匹配 `full table scan`。

返回结果包含 `score` 和 `matched_keywords`，便于调用者理解召回原因。当前实现不是 Embedding、Vector Search 或向量数据库。

## API

### Health Check

```http
GET /health
```

响应：

```json
{
  "status": "ok"
}
```

### Diagnose

```http
POST /api/v1/diagnose
Content-Type: application/json
```

请求：

```json
{
  "query": "order-service 最近响应很慢，帮我排查一下"
}
```

响应结构示例：

```json
{
  "status": "success",
  "query": "order-service 最近响应很慢，帮我排查一下",
  "answer": "一、故障现象\n...",
  "tool_calls": [
    "get_service_status",
    "get_cpu_usage",
    "get_memory_usage",
    "query_database_status",
    "query_logs",
    "search_incident_cases"
  ]
}
```

`tool_calls` 从完整 `messages` 中按 `AIMessage.tool_calls` 的真实发生顺序提取，不从无序的 `executed_tool_keys` 推断。具体路径由模型和当次证据动态决定，示例不构成固定调用顺序。

`query` 会去除首尾空白，空字符串或纯空白输入返回 HTTP 422。未处理的 Agent 异常会记录服务端 traceback，并向客户端返回通用 HTTP 500：`{"detail": "Agent diagnosis failed"}`，避免泄漏内部异常详情。

## Gradio Demo

Gradio Blocks 页面包含：

- 故障描述输入框
- “开始排查”按钮
- Markdown 诊断报告
- 按真实顺序展示的 Agent Tool Trace
- 三个可点击填充的示例输入

UI 使用 `httpx` 调用 FastAPI 的 `/api/v1/diagnose`，不直接依赖 `run_agent`、Graph、Node 或 Tool。空输入、API 未启动、HTTP 非 200 和无效 JSON 都会显示简洁提示，不向普通用户展示 Python traceback。

默认 API 地址为 `http://127.0.0.1:8000`，可通过 `OPS_API_BASE_URL` 覆盖；Gradio 默认监听 `http://127.0.0.1:7860`。

## Quick Start

### 1. 环境要求

- Python 3.11

### 2. 创建并激活虚拟环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. 安装依赖

```bash
python -m pip install -r requirements.txt
```

### 4. 配置环境变量

从示例文件创建本地 `.env`：

Windows PowerShell：

```powershell
Copy-Item .env.example .env
```

macOS / Linux：

```bash
cp .env.example .env
```

然后至少填写：

```dotenv
DEEPSEEK_API_KEY=your_deepseek_api_key_here
```

可选配置及当前默认值：

```dotenv
MODEL_NAME=deepseek-v4-flash
MAX_LLM_TOKENS=300
OPS_API_BASE_URL=http://127.0.0.1:8000
```

### 5. 启动 FastAPI

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 6. 启动 Gradio

在另一个已激活同一虚拟环境的终端运行：

```bash
python -m app.ui
```

浏览器访问：<http://127.0.0.1:7860>

## 示例场景

1. `order-service 最近响应很慢，帮我排查一下`
   - 用于观察高内存、较慢响应、JVM 错误日志与历史案例参考下的多轮调查。
2. `user-service 最近经常 timeout，帮我排查一下`
   - 用于观察较高 CPU、timeout 日志和数据库连接池/查询耗时证据的组合判断。
3. `payment-service 目前运行情况怎么样？帮我检查一下有没有明显异常。`
   - 作为当前 mock 数据中未显示明显异常的控制场景，观察 Agent 是否能够停止调查并谨慎报告。

模型会依据当次上下文动态选择工具，不保证每次产生完全相同的 Tool 路径或措辞。

## Tests

运行正式测试：

```bash
python -m pytest -q
```

当前基线结果：

```text
60 passed
```

测试通过 `pytest` 与 `unittest.mock` 隔离真实 LLM 和网络，不调用 DeepSeek，也不消耗 LLM Token。主要覆盖：

- Agent conditional routing 与 `run_agent()` 初始状态
- LLM lazy initialization
- Tool key 稳定性、Tool Budget 和 Duplicate Protection
- Tool Failure Recovery、失败后去重和同轮继续执行
- Incident Search 的 concept normalization、排序与 Top 3
- FastAPI validation、Tool Call 顺序和异常边界
- Gradio HTTP helper 的成功与错误处理

这些是确定性的 Mock 单元测试，不等同于真实 DeepSeek 或浏览器 E2E 测试。

## 项目结构

```text
.
├── app/
│   ├── agent/
│   │   ├── graph.py          # LangGraph 构建、节点连接与条件路由
│   │   ├── nodes.py          # agent/tools 节点、预算、去重和失败降级
│   │   ├── prompts.py        # Evidence Grounding 系统 Prompt
│   │   ├── runner.py         # run_agent(user_query) 统一入口
│   │   ├── state.py          # AgentState
│   │   └── simple_agent.py   # legacy educational implementation
│   ├── api/
│   │   ├── routes.py         # FastAPI 路由与 Tool Trace 提取
│   │   └── schemas.py        # Pydantic 请求/响应模型
│   ├── services/
│   │   └── llm_client.py     # DeepSeek LangChain 客户端
│   ├── tools/
│   │   ├── tool_registry.py  # StructuredTool 注册
│   │   ├── system_tools.py   # mock 系统指标/状态
│   │   ├── log_tools.py      # mock 日志查询
│   │   ├── database_tools.py # mock 数据库状态
│   │   └── incident_tools.py # 本地历史事故规则检索
│   ├── main.py               # FastAPI 应用入口
│   └── ui.py                 # Gradio Demo，通过 HTTP 调 FastAPI
├── data/                     # mock 数据与 6 个模拟历史事故
├── tests/                    # 63 个确定性自动化测试
├── scripts/
│   └── manual_tool_call_demo.py # 手动 DeepSeek Tool Call 实验
├── .env.example
├── pytest.ini                # 正式测试收集范围为 tests/
└── requirements.txt
```

`scripts/manual_tool_call_demo.py` 仅在直接执行时调用真实 DeepSeek，不属于自动化测试。`simple_agent.py` 保留早期手写循环的教学价值，正式 FastAPI / Gradio 链路不使用它。

## 已验证行为

### 已做真实 DeepSeek / E2E 手动验证

项目开发过程中已分别手动验证：

- `order-service` 响应慢场景的真实 DeepSeek 多轮 Tool Calling
- `user-service` timeout 场景的真实 DeepSeek 多轮 Tool Calling
- `payment-service` 无明显异常控制场景，Agent 能够停止并给出谨慎结论
- FastAPI `HTTP → Agent → HTTP` 闭环
- Gradio `UI → HTTP → FastAPI → Agent → UI` 闭环及按序 Tool Trace 展示

这些是开发阶段的一次性手动验证记录，不是当前测试套件每次都会重复执行的在线 E2E 测试；实际 LLM 路径可能变化。

### 自动化 Mock 测试验证

- 每轮 Tool Budget
- Duplicate Tool Call Protection
- Tool Failure Recovery 及失败后跨轮去重
- 未知工具和每个 Tool Call 的 `ToolMessage` 响应
- FastAPI 输入校验、异常隐藏和 Tool Call 顺序
- Gradio 空输入、连接失败和 HTTP 500 处理
- 历史事故检索的中英文概念归一化、打分、排序与 Top 3

## Known Limitations

以下是当前 V1 的明确范围：

- 系统指标、日志和数据库数据来自本地 mock JSON，不是实时可观测性数据。
- 历史案例检索是固定 alias + 关键词的规则检索，不是 Embedding 或 Vector Search。
- FastAPI 调用同步阻塞，诊断期间请求会等待完整 Agent 运行结束。
- 没有 LangGraph Checkpointer、持久化会话或诊断历史存储。
- V1 采用单 Agent 架构，尚未引入 Multi-Agent 调度。
- 尚未接入 Prometheus、Loki、Kubernetes 或其他生产基础设施。
- 所有工具均为只读模拟能力，不执行生产系统自动修复。
- API 没有鉴权、限流或用户隔离。
- 没有 SSE 或 WebSocket 流式 Tool Trace，UI 在完整响应后一次性展示结果。
- Evidence Grounding 是 Prompt 软约束，不能保证模型所有表述始终严格一致。
- `requirements.txt` 当前未锁定依赖版本，跨时间安装可能产生依赖差异。

## Future Work

- 接入 Prometheus、Loki、Kubernetes 等生产系统的只读数据源。
- 引入结构化 Evidence Object，增强证据来源、时间点与推断关系的可追踪性。
- 扩展独立评测集，验证不同故障和数据下的结论与工具证据是否一致。
- 增加 Streaming Tool Trace，让 API/UI 展示实时调查进度。
- 使用 LangGraph Checkpointer 持久化诊断会话。
- 远期可根据明确的职责边界评估 Multi-Agent，而非作为当前 V1 的必要复杂度。
