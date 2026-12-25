# RecallFlow 数据库表结构说明

数据库采用 PostgreSQL 16 与 `pgvector` 扩展。全部业务表均使用 Snowflake 64 位整型主键（`BIGINT`）与逻辑外键，不含物理 `FOREIGN KEY` 约束；所有跨表关联在应用层先查询目标 ID 列表，再以 `WHERE id IN (...)` 批量二次查询并在内存中组装。

## 表清单总览

| 表名 | 所属模块 | 核心用途 |
| --- | --- | --- |
| `tenants` | `user` | 租户工作空间、唯一 `slug`（默认 `default`）与租户级外部模型配置 |
| `users` | `user` | 租户成员账号、角色与 bcrypt 密码哈希 |
| `mcp_endpoints` | `user` | 内置 Streamable HTTP MCP 端点、API Key 哈希、知识库授权与限流配置 |
| `knowledge_bases` | `knowledge` | 知识库权限范围、父子分块大小、向量/关键词权重与重排配置 |
| `documents` | `knowledge` | 文档元信息、SHA256 去重哈希、L0 摘要、L1 章节目录大纲与异步入库状态 |
| `document_chunks` | `knowledge` | L2 父子分片正文、章节路径、页码、起止字符位置、`tsv` 全文索引与 `vector(384)` 向量索引 |
| `wiki_pages` | `knowledge` | 知识库 Wiki 协同页面、层级目录、双向链接与乐观锁版本号 |
| `wiki_revisions` | `knowledge` | Wiki 页面历史版本快照，支持版本回滚 |
| `wiki_issues` | `knowledge` | Wiki 协同问题单与自动断链巡检记录 |
| `chat_sessions` | `chat` | 多轮对话会话、绑定知识库列表与上下文滚动压缩摘要 |
| `chat_messages` | `chat` | 对话历史消息、引用来源、推理步骤与 Token 统计 |
| `agent_checkpoints` | `chat` | Agent 运行时检查点，用于 HITL 人工审批无状态暂停与跨实例恢复 |
| `agent_approvals` | `chat` | 高风险工具审批单，记录批准、修改参数后批准与拒绝结果 |
| `user_memories` | `chat` | 跨会话长期记忆，含 `status`（`active`/`invalidated`）、`superseded_by` 与 `version` 演化追踪 |
| `agent_traces` | `chat` | 对话级全链路追踪主记录 |
| `agent_trace_spans` | `chat` | 步骤级全链路追踪与检索重排名次变化记录 |
| `sandbox_executions` | `chat` | 会话级 Shell 沙箱执行与文件操作审计记录 |
| `agent_collab_runs` | `chat` | 多 Agent 并发调研子任务运行状态与消耗统计 |
| `agent_collab_messages` | `chat` | 多 Agent 协作父子异步信箱消息 |
| `eval_datasets` | `eval` | 离线评测基准集（问题、参考答案、期望文档、期望分片与期望工具） |
| `eval_runs` | `eval` | 三层评测运行报告（检索层、生成与引用层、Agent 轨迹层与历史基线差异） |

## 关键索引设计

- `idx_tenants_slug`：`UNIQUE (slug)` 支持按工作空间标识快速定位租户。
- `idx_users_tenant_username`：`UNIQUE (tenant_id, username)` 保证同租户内账号唯一。
- `idx_documents_tenant_kb_hash`：`UNIQUE (tenant_id, kb_id, file_hash)` 零行锁保证同知识库文档上传幂等去重。
- `idx_chunks_tsv`：`GIN (tsv)` 支撑中文分词与英文词项全文关键词召回。
- `idx_chunks_embedding`：`HNSW (embedding vector_cosine_ops)` 支撑 384 维向量近似最近邻余弦相似度召回。
- `idx_memories_scope`：`(tenant_id, user_id, status)` 过滤当前用户的有效长期记忆。
- `idx_checkpoints_approval`：`(tenant_id, approval_id)` 支持人工审批后按检查点秒级无状态恢复。
- `idx_approvals_session_status`：`(tenant_id, session_id, status)` 支持页面刷新后立即展示待处理审批单。
