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

- **记忆演化与召回预算**：`MemoryEvolutionManager` 提炼候选记忆后，经精确去重与 Top-5 相似有效记忆混合召回，执行 `ADD`、`UPDATE`、`INVALIDATE`（标记失效并记录 `superseded_by`）或 `NOOP`，保留完整历史并支持一键恢复；对话前召回通过 `score_and_select_memories` 结合相关性与指数时间衰减（默认半衰期 30 天），严格排除 `status != active` 的失效记忆，并按 `MEMORY_INJECT_MAX_TOKENS` / `MEMORY_INJECT_MAX_CHARS` 限制系统提示词注入预算。
- **三层评测**：`EvalRunner` 并发评测检索层（`Recall@K`、`MRR`、`NDCG@K`）、生成与引用层（`Faithfulness`、`Answer Relevance`、`Citation Precision`）与 Agent 轨迹层（工具准确率、平均步数、单题 Token、P95 耗时），并输出相对历史基线的差值对比。

## 5. 五项运行时与检索安全增强

1. **Harness / Runtime 生命周期钩子与有界并发**：`app/core/agent/hooks.py` 提供可注入 `LifecycleHook`（覆盖 `before/after_run`、`before/after_resume`、`on_pause`、`before/after_iteration`、`before/after_model`、`before/after_tool`、`on_error`）；`RuntimeEngine` 通过 `asyncio.Semaphore(max_tool_concurrency)` 限制只读工具批次并发数，并在审批断点保存 `remaining_tool_calls` 与并发配置，确保多次暂停/恢复严格保持原调用顺序。
2. **文档与 Wiki 融合检索及同库一跳双链扩展**：`KnowledgeService.search_knowledge_bases`（显式传入空列表 `kb_ids=[]` 时严格返回空结果，不回退全库）与 `search_knowledge` 在授权知识库内同步检索已发布 Wiki 页面（基于语料 IDF 实词权重与多子句分段覆盖度评分，过滤泛词弱匹配），仅在高置信种子且同一 `(tenant_id, kb_id)` 已发布页面边界内结合链接锚点语境执行出链/反链一跳扩展；`fuse_document_and_wiki_contexts` 限制一跳扩展占槽上限并校验互补候选最低置信度与末位分差，防止弱匹配挤掉高置信文档，在 `Citation` 中完整透出 `source_type`、`wiki_slug`、`linked_from_slug`、`link_direction`、`wiki_version` 与 `source_doc_ids`；对话层全部 `wiki_*` 工具统一强制校验会话 `kb_map` 与已发布状态。
3. **版本化 Wiki + RAG 三组对照基准与无落盘密钥在线对照**：`backend/testdata/eval/wiki_rag_benchmark_v1.json`（及 `wiki_rag_v1_docs/`）在保留原 12 题与 54 题基准集基础上，提供 36 条覆盖纯文档、纯 Wiki、同库双链（出链+反链）、多源融合、近似归档/办公干扰及无答案/草稿/跨租户隔离的人工标注样本；`app/core/eval/` 与 `app/cli/eval.py --suite wiki_rag` 在全新隔离测试租户下基于真实 `search_knowledge_bases` 最终返回的 `contexts` 与 `citations`（严格校验库标识、文档/Wiki 来源类型与原文证据片段，不依赖 `trace`）对比 `doc_hybrid_rerank`、`doc_plus_wiki`、`doc_plus_wiki_one_hop` 三组来源/证据 `Recall@5`、`MRR`、无答案误召率、P95 延迟、分组指标与未命中明细，并支持可选 `--online-deepseek-compare` 仅从进程环境变量 `DEEPSEEK_API_KEY`（不写数据库、文件或日志）执行跨来源有/无 Wiki 回答与 Token Usage 对照。
4. **沙箱资源限制、有界输出与可选受限 Docker 模式**：`SandboxManager` 使用分块有界读取流（`max_stdout_bytes` / `max_stderr_bytes`）防止巨量输出 OOM，在本地模式通过 `preexec_fn` 施加 `RLIMIT_CPU` / `RLIMIT_FSIZE` / `RLIMIT_NOFILE`（Linux 额外施加 `RLIMIT_AS` / `RLIMIT_NPROC`），在超时与协程取消（`CancelledError`）两条路径下均回收进程组与容器并显式上报/记录清理异常；可选 `SANDBOX_MODE=docker` 以 `--network none --read-only --cap-drop ALL --security-opt no-new-privileges:true --memory --cpus --pids-limit` 启动受限容器，不可用时 Fail-Closed。
5. **可配置 Streamable HTTP MCP 客户端**：`app/core/agent/mcp/{client,manager,adapter}.py` 实现 JSON/SSE 双格式 Streamable HTTP 客户端（不吞 `notifications/initialized` 握手错误、SSE 按请求 `id` 增量匹配后立即关闭连接、受总耗时与响应字节上限约束）与工具发现/调用，实际接入 `ChatService` 工具注册（运行与审批恢复双路径）；部署级 `MCP_CLIENT_ENABLED=false` 为硬开关且 `MCP_CLIENT_ALLOWED_HOSTS` 留空时默认拒绝一切外部地址（Fail-Closed）；启用后由租户管理员经 `GET/PUT /api/v1/mcp/clients` 配置工具白名单、超时与人工审批，更换服务 URL 时不复用旧密钥，且仅携带服务端独立配置的凭据，严禁透传用户 JWT 或 Cookie。
