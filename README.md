# RecallFlow — 企业知识库与 Agentic RAG 平台

RecallFlow 是基于 **Python（FastAPI + SQLAlchemy 2.0 Async + Pydantic v2 + uv）**、**PostgreSQL + pgvector**、**Redis**、**MinIO** 与 **React + TypeScript** 构建的企业知识库与 Agentic RAG 平台，覆盖多租户权限隔离、原生 PDF 版面解析与 L0/L1/L2 渐进式上下文、多轮查询改写与多路混合检索重排、检查点无状态人工审批、跨会话长期记忆语义演化、三层自动化评测、Shell 沙箱隔离、多 Agent 并发调研协作、Wiki 协同以及内置 Streamable HTTP MCP Server。

## 系统架构

```mermaid
flowchart TB
    Web["Web 前端 (React + TypeScript + Vite)"]
    MCPClient["外部 AI 客户端 (Claude Desktop / Cursor)"]

    subgraph Backend["Python 后端 (FastAPI + SQLAlchemy 2.0 Async)"]
        API["REST API (/api/v1) 与 SSE 流式推送"]
        Harness["Agent Harness (生命周期编排与检查点暂停恢复)"]
        Runtime["Agent Runtime (ReAct 循环 / 上下文压缩 / 工具沙箱卸载)"]
        RAG["RAG 内核 (PyMuPDF / L0-L1-L2 / 查询改写 / 混合检索重排)"]
        Eval["三层自动化评测内核 (检索 / 生成忠实度 / Agent 轨迹)"]
        MCP["内置 Streamable HTTP MCP Server"]
    end

    subgraph Async["异步消费工作协程 (Redis Stream)"]
        Ingest["文档解析、L0/L1/L2 索引与向量化消费"]
        MemEvolve["长期记忆语义冲突检测与合并演化消费"]
    end

    subgraph Infra["基础设施"]
        PG["PostgreSQL 16 + pgvector (逻辑外键 / GIN tsvector / HNSW)"]
        Redis["Redis (Stream 消息队列 / 缓存 / 限流)"]
        MinIO["MinIO (原始文档对象存储)"]
    end

    Web -->|REST / SSE| API
    MCPClient -->|Streamable HTTP + API Key| MCP
    API --> Harness
    Harness --> Runtime
    Runtime --> RAG
    API --> Eval
    MCP --> RAG
    API --> MinIO
    API --> Redis
    Redis --> Ingest
    Redis --> MemEvolve
    Ingest --> PG
    Ingest --> MinIO
    MemEvolve --> PG
    RAG --> PG
    Eval --> PG
```

## 核心特性

1. **多租户权限隔离与统一协议规范**
   - 启动自动初始化默认工作空间 `default` 与管理员账号 `admin`（密码 `admin`）。
   - 全库采用 Snowflake 64 位整型主键与逻辑外键，查询严格按 ID 批量二次查询并在内存中组装。
   - 常规 JSON 业务接口统一返回 HTTP `200` 与 `{code, data, msg}` 结构，64 位整型 ID 在 JSON 序列化时自动转为字符串避免前端精度丢失。

2. **原生 PDF 版面解析与 L0 / L1 / L2 渐进式上下文**
   - 基于 `PyMuPDF` 原生提取 PDF 标题层级树、内嵌 Markdown 表格与页码坐标，同时支持 Markdown、HTML、TXT、JSON、CSV、XLSX、DOCX 与可选外部 VLM 解析。
   - 入库流水线自动构建 **L0（文档级摘要）→ L1（章节目录大纲与页码范围）→ L2（父子分片与向量/全文索引）** 三层结构，Agent 可先浏览 L0/L1 定位文档与章节，再定向读取 L2 正文。

3. **多轮查询改写、多路混合检索与只读 SQLite 表格分析**
   - 检索入口按需执行多轮指代消解与复合问题子查询分解，并发执行 `pgvector` 余弦检索与 PostgreSQL `tsvector`（融合 jieba 分词）关键词检索，经加权 RRF 融合、Rerank 重排与父块回溯合并，生成带 `[1]`、`[2]` 角标的精确引用。
   - CSV/XLSX 统计分析自动导入内存只读 SQLite，并通过原生 `set_authorizer` 拦截一切写入与扩展加载操作。
   - 向量层原生支持内置 384 维确定性特征向量，并兼容外部 OpenAI 协议向量服务（含 `Qwen3-Embedding-0.6B`、`qwen3.7-text-embedding`、`BAAI/bge-m3`、`BAAI/bge-large-zh-v1.5` 的查询指令格式与维度适配）。

4. **检查点持久化 HITL 人工审批与超长工具输出沙箱卸载**
   - 遵循 `Application → Harness → Runtime` 分层：命中需人工审批的高风险工具（`update_chunk_content`、`save_memory`）时，将完整运行上下文序列化为检查点写入 `agent_checkpoints` 表，返回 `paused` 状态并立即释放 HTTP 连接；前端刷新页面或跨实例后均可随时选择“批准 / 修改参数后批准 / 拒绝”，由 `Harness.resume()` 从断点无损续跑。
   - 工具输出超出字符预算时自动写入会话沙箱文件 `tool_outputs/<call_id>.txt`，上下文仅保留头尾预览、总行数与文件路径，Agent 可随时调用 `sandbox_read_file` 按行区间或 `shell_exec` 检索中间内容。

5. **跨会话长期记忆语义演化**
   - 提炼候选记忆后先混合检索该用户 Top-5 相似有效记忆，判定执行 `ADD`（新增）、`UPDATE`（合并改写并递增版本）、`INVALIDATE`（标记冲突旧记忆失效并记录 `superseded_by` 替代关系，支持界面一键恢复）或 `NOOP`（语义重复跳过）。

6. **三层自动化评测与全链路 Trace 回放**
   - 支持检索层（`Recall@K`、`MRR`、`NDCG@K`）、生成与引用层（`Faithfulness`、`Answer Relevance`、`Citation Precision`）与 Agent 轨迹层（工具选择准确率、平均步数、单题 Token 消耗与端到端 P95 耗时）三层评测，并支持与历史基线运行做指标差值对比。
   - 持久化记录对话级 `agent_traces` 与步骤级 `agent_trace_spans`，支持按会话回放排查问题。

## 快速启动

### 1. 启动基础设施容器（PostgreSQL + pgvector、Redis、MinIO）

```bash
make infra
```

### 2. 执行数据库迁移并启动 Python 后端（默认端口 `38080`）

```bash
cp backend/configs/.env.example backend/.env
make migrate
make server
```

### 3. 启动 Web 前端（默认端口 `38173`）

```bash
cd frontend && npm ci && npm run dev
```

打开浏览器访问 `http://127.0.0.1:38173`，使用默认账号 `admin`、密码 `admin` 登录。

## 运行测试与离线评测

```bash
# 运行全部真实基础设施与模型集成测试
make test

# 运行本地命令行离线基准评测（支持 standard 12题 / large 54题 / wiki_rag 36题三组对照）
cd backend && uv run python -m app.cli.eval --suite standard --mode retrieval_only --top-k 5
cd backend && uv run python -m app.cli.eval --suite large --mode retrieval_only --top-k 5 --output .scratch/bench/large-54.json
cd backend && uv run python -m app.cli.eval --suite wiki_rag --top-k 5 --output .scratch/bench/wiki-rag.json

# 运行海量长文档混合候选池独立压力评测（真实入库搜索，含11篇真实长文档/240页PDF + Wiki + 可配置合成近似干扰长文，默认自动清理临时租户）
# 小规模冒烟验证（支持 --concurrencies 一次入库多档并发、--snowflake-node-id 显式指定雪花节点避免与服务/测试冲突）：
cd backend && uv run python -m app.cli.stress_eval --synthetic-docs 40 --sections-per-doc 8 --synthetic-wiki-pages 20 --concurrencies 1,4 --rounds 2 --top-k 5 --output .scratch/bench/scale-stress-smoke.json

# 大规模千篇级数万子块多档并发压测（>=1000篇合成干扰长文 + 11篇真实长文档 + Wiki 一次入库、1/4/8 三档并发分开输出，结束后自动清理）：
cd backend && uv run python -m app.cli.stress_eval --synthetic-docs 1000 --sections-per-doc 10 --synthetic-wiki-pages 60 --concurrencies 1,4,8 --rounds 2 --top-k 5 --ingest-concurrency 4 --output .scratch/bench/scale-stress-1000.json

# 可选：使用环境变量 DeepSeek 执行跨来源题有/无 Wiki 在线回答与 Token Usage 对照（密钥不落库/文件/日志）
cd backend && DEEPSEEK_API_KEY=sk-... uv run python -m app.cli.eval --suite wiki_rag --online-deepseek-compare --online-limit 4

# 前端类型检查与生产构建
make frontend-build
```

## 相关文档

- [系统架构设计](docs/ARCHITECTURE.md)
- [数据库表结构说明](backend/migrations/schema.md)
- [HTTP / SSE / MCP 接口说明](docs/API_SPEC.md)
