# RecallFlow HTTP / SSE / MCP 接口说明

所有常规业务 REST 接口挂载在 `/api/v1` 前缀下，统一返回 HTTP `200` 与 JSON 结构 `{"code": 0, "data": ..., "msg": "ok"}`；非零 `code` 表示业务或系统错误。SSE 流式接口、`/healthz` 与 `/mcp/{endpoint_id}` 按原生 HTTP 协议状态码返回。

## 1. 认证、租户配置与 MCP 端点

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 校验 PostgreSQL 与 Redis 连通性 |
| `POST` | `/api/v1/auth/register` | 注册用户或新建独立工作空间 |
| `POST` | `/api/v1/auth/login` | 登录获取 JWT 令牌 |
| `GET` | `/api/v1/auth/me` | 获取当前登录用户与工作空间信息 |
| `GET` / `PUT` | `/api/v1/tenant/settings` | 读取（脱敏）或更新租户级外部模型与搜索配置 |
| `GET` | `/api/v1/tenant/runtime-status` | 查询当前租户实际生效的模型运行时状态 |
| `POST` / `GET` | `/api/v1/mcp/endpoints` | 创建（一次性返回明文 API Key）或列出 MCP 端点 |
| `PUT` / `DELETE` | `/api/v1/mcp/endpoints/{endpoint_id}` | 更新或删除 MCP 端点 |
| `GET` / `PUT` | `/api/v1/mcp/clients` | 读取（脱敏，含 `deployment_enabled` 状态）或更新外部 Streamable HTTP MCP 客户端配置（仅管理员；受部署级硬开关 `MCP_CLIENT_ENABLED` 与显式主机白名单 `MCP_CLIENT_ALLOWED_HOSTS` 约束，更换 URL 不复用旧密钥） |
| `POST` | `/mcp/{endpoint_id}` | Streamable HTTP JSON-RPC 2.0 MCP 协议端点（`X-API-Key` 或 `Bearer` 认证） |

## 2. 知识库、文档 L0/L1/L2 与 Wiki 协同

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` / `GET` | `/api/v1/kbs` | 创建或列出当前用户可见的知识库 |
| `GET` / `PUT` / `DELETE` | `/api/v1/kbs/{kb_id}` | 查询、更新或删除知识库 |
| `POST` | `/api/v1/kbs/{kb_id}/documents/upload` | 上传文档至 MinIO 并投递 Redis Stream 异步入库（支持 SHA256 去重与 `overwrite=true`） |
| `GET` | `/api/v1/kbs/{kb_id}/documents` | 列出知识库文档、L0 摘要、L1 大纲与入库状态 |
| `GET` / `DELETE` | `/api/v1/documents/{doc_id}` | 获取文档详情或删除文档及关联分片 |
| `POST` | `/api/v1/documents/{doc_id}/retry` | 重试失败文档入库 |
| `GET` | `/api/v1/documents/{doc_id}/chunks` | 查看文档 L2 父子分片列表 |
| `PUT` | `/api/v1/chunks/{chunk_id}` | 在线修正分片正文并增量重算向量与全文索引 |
| `POST` | `/api/v1/kbs/{kb_id}/search` | 调试混合/向量/关键词检索、改写查询、重排名次变化，以及可选文档 + Wiki 同库一跳双链融合（`include_wiki`、`expand_wiki_links`） |
| `GET` / `POST` | `/api/v1/kbs/{kb_id}/wiki/pages` | 列出或创建 Wiki 协同页面 |
| `GET` / `PUT` / `DELETE` | `/api/v1/kbs/{kb_id}/wiki/pages/{slug}` | 获取详情与反向链接、乐观锁更新（冲突码 `30101`）或删除页面 |
| `GET` / `POST` | `/api/v1/kbs/{kb_id}/wiki/pages/{slug}/revisions` · `/rollback` | 查看历史快照与版本回滚 |
| `GET` / `POST` | `/api/v1/kbs/{kb_id}/wiki/graph` · `/lint` | 获取双向链接图谱或执行断链巡检 |
| `GET` / `POST` / `PUT` | `/api/v1/kbs/{kb_id}/wiki/issues` · `/{issue_id}` | 管理与解决 Wiki 协同问题单 |

## 3. 对话、检查点审批恢复、长期记忆、沙箱、协作与追踪

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` / `GET` | `/api/v1/sessions` | 创建或列出对话会话 |
| `GET` / `PUT` / `DELETE` | `/api/v1/sessions/{session_id}` | 获取会话详情（含 `pending_approval` 与 `paused_steps`）、更新或删除会话 |
| `POST` | `/api/v1/sessions/{session_id}/chat/stream` | 发起 Agentic RAG 流式 SSE 对话（命中审批工具时推送 `hitl_request` 与 `paused` 并结束连接） |
| `POST` | `/api/v1/sessions/{session_id}/approvals/{approval_id}/resume` | 批准、修改参数后批准或拒绝审批单，并经 SSE 从持久化检查点无损续跑 |
| `GET` / `POST` | `/api/v1/agent/approvals` · `/{approval_id}/resolve` | 查询审批单或非流式处理审批单 |
| `GET` / `POST` / `PUT` / `DELETE` | `/api/v1/memories` · `/{memory_id}` | 管理长期记忆（支持 `status=active|invalidated|all`） |
| `POST` | `/api/v1/memories/{memory_id}/restore` | 恢复冲突失效的历史记忆 |
| `POST` | `/api/v1/sessions/{session_id}/extract-memories` | 触发指定会话的长期记忆语义演化任务 |
| `GET` / `POST` / `DELETE` | `/api/v1/sessions/{session_id}/sandbox/...` | 会话隔离沙箱文件浏览、命令执行、审计日志与重置 |
| `GET` / `POST` | `/api/v1/sessions/{session_id}/agents` · `/{run_id}/interrupt` | 查询多 Agent 协作状态快照或中止子任务 |
| `GET` | `/api/v1/traces` · `/{trace_id}` | 按会话或追踪标识查询全链路执行时间线与检索分数 |

## 4. 三层自动化评测

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` / `GET` / `DELETE` | `/api/v1/eval/datasets` · `/{dataset_id}` | 管理评测数据集 |
| `POST` | `/api/v1/eval/datasets/seed-benchmark` | 一键导入企业语料与 12 题基准评测集 |
| `POST` | `/api/v1/eval/datasets/seed-large-benchmark` | 一键导入 11 篇大规模真实企业文档语料与 54 题基准评测集 |
| `POST` | `/api/v1/eval/datasets/{dataset_id}/run` | 运行 `retrieval_only` 或 `full_pipeline` 三层评测，可选传入 `baseline_run_id` 生成基线差异报告 |
| `GET` | `/api/v1/eval/runs` · `/{run_id}` | 查询历史评测运行记录与逐条用例详情 |

### 命令行独立基准评测入口（`app.cli.eval`）

- 12 题 / 54 题传统基准：`cd backend && uv run python -m app.cli.eval --suite standard|large --mode retrieval_only --top-k 5`
- 36 题版本化多库文档 + Wiki 三组对照基准（隔离测试租户，输出可复现 JSON）：`cd backend && uv run python -m app.cli.eval --suite wiki_rag --top-k 5 --output .scratch/wiki_rag_report.json`
- 可选环境变量 DeepSeek 跨来源有/无 Wiki 在线回答与 Usage 对照（密钥仅驻留进程内存，不写数据库、文件或日志）：`cd backend && DEEPSEEK_API_KEY=sk-... uv run python -m app.cli.eval --suite wiki_rag --online-deepseek-compare --online-limit 4`
