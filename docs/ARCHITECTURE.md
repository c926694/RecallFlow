# RecallFlow 系统架构设计

## 1. 仓库与目录布局

项目采用前后端一体仓库布局：

- `backend/`：Python 后端服务（FastAPI + SQLAlchemy 2.0 Async + Pydantic v2 + `uv`）。
- `frontend/`：React + TypeScript + Vite 前端工作台。
- `deployments/`：Docker Compose、Dockerfile 与 Nginx 反向代理编排。
- `docs/`：系统架构与接口说明文档。

### 后端分层与单向依赖

```mermaid
flowchart TD
    Entry["app/{main.py,worker.py,cli/eval.py}"] --> Boot["app/bootstrap"]
    Boot --> Trans["app/transport/http"]
    Boot --> Mod["app/modules/{user,knowledge,chat,eval}"]
    Boot --> Infra["app/infra/{db,redis,mq,storage,llm,vector}"]

    Mod --> Trans
    Mod --> Common["app/common"]
    Mod --> Infra
    Mod --> Core["app/core/{agent,rag,eval}"]

    Infra --> Common
    Core -. 仅通过 Protocol 注入存储与模型 .-> Infra
```

- `app/core/{agent,rag,eval}/` 零依赖业务模块、ORM 模型与 Web 框架，全部外部能力通过 `typing.Protocol` 注入。
- 业务模块严格划分为 `user`、`knowledge`、`chat`、`eval` 四个高内聚域，模块间通过 `app/bootstrap/dependencies.py` 装配接口协作，不跨模块直查数据库表。

## 2. Agent 运行时与检查点无状态 HITL

```mermaid
sequenceDiagram
    participant Client as Web 前端
    participant ChatSvc as ChatService
    participant Harness as Harness
    participant Runtime as RuntimeEngine
    participant DB as PostgreSQL

    Client->>ChatSvc: POST /api/v1/sessions/{id}/chat/stream
    ChatSvc->>Harness: run(RunRequest)
    Harness->>Runtime: execute(ExecInput)
    Runtime-->>Harness: status=PAUSED + Checkpoint
    Harness->>DB: 写入 agent_approvals(pending) 与 agent_checkpoints(paused)
    Harness-->>Client: SSE hitl_request + paused（立即关闭连接）

    Note over Client,DB: 用户刷新页面或稍后返回，GET /sessions/{id} 恢复待审批卡片

    Client->>ChatSvc: POST /sessions/{id}/approvals/{aid}/resume (approve/edit_args/reject)
    ChatSvc->>Harness: resume(ResumeRequest)
    Harness->>DB: 原子更新 pending -> approved/rejected 并加载 Checkpoint
    Harness->>Runtime: resume(checkpoint, decision)
    Runtime-->>Client: SSE hitl_resolved + 后续工具步骤 + answer_delta + done
```

## 3. 文档摄入 L0 / L1 / L2 与混合检索流水线

1. **解析与分层索引**：`ParserRegistry`（含 `PyMuPDF` 原生 PDF 版面与表格解析、`python-docx`、`openpyxl`、`BeautifulSoup4`）输出带 `heading_path`、`page_num`、`start_offset`、`end_offset` 的结构化章节；`build_parent_child_chunks` 一次性生成 L0 摘要、L1 章节目录大纲与 L2 父子分片。
2. **多路召回与重排**：`QueryRewriter` 按需对多轮指代或复合问题改写分解，经 `asyncio.gather` 并发执行 `pgvector` 余弦检索与 `tsvector` 全文检索，按知识库权重执行 RRF 融合与 Rerank 重排，再批量查询父分片并合并同文档相邻区间。

## 4. 长期记忆语义演化与三层自动化评测

- **记忆演化**：`MemoryEvolutionManager` 提炼候选记忆后，经精确去重与 Top-5 相似有效记忆混合召回，执行 `ADD`、`UPDATE`、`INVALIDATE`（标记失效并记录 `superseded_by`）或 `NOOP`，保留完整历史并支持一键恢复。
- **三层评测**：`EvalRunner` 并发评测检索层（`Recall@K`、`MRR`、`NDCG@K`）、生成与引用层（`Faithfulness`、`Answer Relevance`、`Citation Precision`）与 Agent 轨迹层（工具准确率、平均步数、单题 Token、P95 耗时），并输出相对历史基线的差值对比。
