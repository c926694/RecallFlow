from typing import Sequence, Union

from alembic import op

revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS tenants (
    id BIGINT PRIMARY KEY,
    slug TEXT NOT NULL,
    name TEXT NOT NULL,
    model_config JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_tenants_slug ON tenants (slug);
COMMENT ON TABLE tenants IS '租户工作空间与外部模型配置表';
COMMENT ON COLUMN tenants.id IS '租户唯一标识（Snowflake 64 位整数）';
COMMENT ON COLUMN tenants.slug IS '租户对外短标识，默认工作空间使用 default';
COMMENT ON COLUMN tenants.name IS '工作空间显示名称';
COMMENT ON COLUMN tenants.model_config IS '租户级外部模型与搜索服务配置（JSONB）';
COMMENT ON COLUMN tenants.created_at IS '创建时间';
COMMENT ON COLUMN tenants.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS users (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    username TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'member',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_tenant_username ON users (tenant_id, username);
COMMENT ON TABLE users IS '租户成员账号与身份认证表';
COMMENT ON COLUMN users.id IS '用户唯一标识';
COMMENT ON COLUMN users.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN users.username IS '同租户内唯一登录账号';
COMMENT ON COLUMN users.password_hash IS 'bcrypt 加密密码哈希';
COMMENT ON COLUMN users.role IS '租户内角色，取值为 admin 或 member';
COMMENT ON COLUMN users.created_at IS '注册时间';
COMMENT ON COLUMN users.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS knowledge_bases (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    owner_user_id BIGINT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    visibility TEXT NOT NULL DEFAULT 'tenant',
    parent_chunk_size INT NOT NULL DEFAULT 1200,
    chunk_size INT NOT NULL DEFAULT 400,
    chunk_overlap INT NOT NULL DEFAULT 80,
    embedding_model TEXT NOT NULL DEFAULT 'local-hash-384',
    vector_weight DOUBLE PRECISION NOT NULL DEFAULT 0.65,
    keyword_weight DOUBLE PRECISION NOT NULL DEFAULT 0.35,
    rerank_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    rerank_top_k INT NOT NULL DEFAULT 6,
    score_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.05,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_knowledge_bases_tenant_created ON knowledge_bases (tenant_id, created_at DESC, id);
COMMENT ON TABLE knowledge_bases IS '知识库所有权、可见范围与混合检索参数配置表';
COMMENT ON COLUMN knowledge_bases.id IS '知识库唯一标识';
COMMENT ON COLUMN knowledge_bases.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN knowledge_bases.owner_user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN knowledge_bases.name IS '知识库显示名称';
COMMENT ON COLUMN knowledge_bases.description IS '知识库用途描述';
COMMENT ON COLUMN knowledge_bases.visibility IS '可见范围：tenant 表示租户共享，private 表示仅创建者可见';
COMMENT ON COLUMN knowledge_bases.parent_chunk_size IS '父分片最大字符数';
COMMENT ON COLUMN knowledge_bases.chunk_size IS '子分片最大字符数';
COMMENT ON COLUMN knowledge_bases.chunk_overlap IS '子分片相邻重叠字符数';
COMMENT ON COLUMN knowledge_bases.embedding_model IS '知识库默认向量模型名称';
COMMENT ON COLUMN knowledge_bases.vector_weight IS '混合检索中向量召回权重';
COMMENT ON COLUMN knowledge_bases.keyword_weight IS '混合检索中关键词召回权重';
COMMENT ON COLUMN knowledge_bases.rerank_enabled IS '是否启用相关性重排';
COMMENT ON COLUMN knowledge_bases.rerank_top_k IS '重排后返回的最大条数';
COMMENT ON COLUMN knowledge_bases.score_threshold IS '重排最低相关性分数阈值';
COMMENT ON COLUMN knowledge_bases.created_at IS '创建时间';
COMMENT ON COLUMN knowledge_bases.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS documents (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    kb_id BIGINT NOT NULL,
    uploader_user_id BIGINT NOT NULL,
    filename TEXT NOT NULL,
    file_ext TEXT NOT NULL,
    mime_type TEXT NOT NULL DEFAULT '',
    file_size BIGINT NOT NULL DEFAULT 0,
    file_hash TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT NOT NULL DEFAULT '',
    page_count INT NOT NULL DEFAULT 1,
    parent_chunk_count INT NOT NULL DEFAULT 0,
    child_chunk_count INT NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT '',
    outline JSONB NOT NULL DEFAULT '[]'::jsonb,
    version INT NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_tenant_kb_hash ON documents (tenant_id, kb_id, file_hash);
CREATE INDEX IF NOT EXISTS idx_documents_kb_created ON documents (tenant_id, kb_id, created_at DESC);
COMMENT ON TABLE documents IS '文档元信息、L0摘要、L1章节大纲与异步入库状态表';
COMMENT ON COLUMN documents.id IS '文档唯一标识';
COMMENT ON COLUMN documents.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN documents.kb_id IS '逻辑外键，关联 knowledge_bases.id';
COMMENT ON COLUMN documents.uploader_user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN documents.filename IS '原始文件名';
COMMENT ON COLUMN documents.file_ext IS '文件扩展名';
COMMENT ON COLUMN documents.mime_type IS '文件 MIME 类型';
COMMENT ON COLUMN documents.file_size IS '文件字节数';
COMMENT ON COLUMN documents.file_hash IS '文件内容 SHA256 哈希，用于去重与覆盖重传';
COMMENT ON COLUMN documents.storage_key IS '对象存储路径键';
COMMENT ON COLUMN documents.status IS '入库状态：pending、parsing、chunking、embedding、ready、failed';
COMMENT ON COLUMN documents.error_message IS '失败错误详情';
COMMENT ON COLUMN documents.page_count IS '文档总页数';
COMMENT ON COLUMN documents.parent_chunk_count IS '父分片数量';
COMMENT ON COLUMN documents.child_chunk_count IS '子分片数量';
COMMENT ON COLUMN documents.summary IS 'L0 文档级摘要';
COMMENT ON COLUMN documents.outline IS 'L1 章节目录大纲树（包含标题路径、页码范围与分片统计）';
COMMENT ON COLUMN documents.version IS '文档覆盖重传版本号';
COMMENT ON COLUMN documents.created_at IS '上传时间';
COMMENT ON COLUMN documents.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    kb_id BIGINT NOT NULL,
    doc_id BIGINT NOT NULL,
    parent_chunk_id BIGINT NOT NULL DEFAULT 0,
    chunk_type TEXT NOT NULL,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    heading_path TEXT NOT NULL DEFAULT '',
    page_num INT NOT NULL DEFAULT 1,
    start_offset INT NOT NULL DEFAULT 0,
    end_offset INT NOT NULL DEFAULT 0,
    visibility TEXT NOT NULL DEFAULT 'tenant',
    owner_user_id BIGINT NOT NULL DEFAULT 0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    tsv TSVECTOR,
    embedding vector(384),
    token_count INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_chunks_scope ON document_chunks (tenant_id, kb_id, chunk_type);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON document_chunks (doc_id, chunk_type, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_parent ON document_chunks (tenant_id, parent_chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON document_chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON document_chunks USING HNSW (embedding vector_cosine_ops);
COMMENT ON TABLE document_chunks IS 'L2 文档父子分片、全文索引与语义向量表';
COMMENT ON COLUMN document_chunks.id IS '分片唯一标识';
COMMENT ON COLUMN document_chunks.tenant_id IS '逻辑外键，关联 tenants.id，强制租户检索隔离';
COMMENT ON COLUMN document_chunks.kb_id IS '逻辑外键，关联 knowledge_bases.id，强制知识库检索隔离';
COMMENT ON COLUMN document_chunks.doc_id IS '逻辑外键，关联 documents.id';
COMMENT ON COLUMN document_chunks.parent_chunk_id IS '子分片指向的父分片逻辑外键，父分片为 0';
COMMENT ON COLUMN document_chunks.chunk_type IS '分片层级类型：parent 或 child';
COMMENT ON COLUMN document_chunks.chunk_index IS '文档内分片顺序编号';
COMMENT ON COLUMN document_chunks.content IS '分片正文内容';
COMMENT ON COLUMN document_chunks.heading_path IS '章节标题层级路径';
COMMENT ON COLUMN document_chunks.page_num IS '分片所在页码（从 1 开始）';
COMMENT ON COLUMN document_chunks.start_offset IS '正文在原文中的起始字符位置';
COMMENT ON COLUMN document_chunks.end_offset IS '正文在原文中的结束字符位置';
COMMENT ON COLUMN document_chunks.visibility IS '从知识库同步的可见范围权限';
COMMENT ON COLUMN document_chunks.owner_user_id IS '知识库所有者用户标识，用于私有知识库权限过滤';
COMMENT ON COLUMN document_chunks.metadata IS '分片扩展元数据（JSONB）';
COMMENT ON COLUMN document_chunks.tsv IS '全文关键词检索向量';
COMMENT ON COLUMN document_chunks.embedding IS '子分片 384 维语义向量';
COMMENT ON COLUMN document_chunks.token_count IS '估算 Token 数量';
COMMENT ON COLUMN document_chunks.created_at IS '创建时间';
COMMENT ON COLUMN document_chunks.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS chat_sessions (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    title TEXT NOT NULL DEFAULT '新对话',
    kb_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    compaction_summary TEXT NOT NULL DEFAULT '',
    compacted_until_msg_id BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sessions_owner ON chat_sessions (tenant_id, user_id, updated_at DESC, id);
COMMENT ON TABLE chat_sessions IS '多轮对话会话、授权知识库与上下文压缩摘要表';
COMMENT ON COLUMN chat_sessions.id IS '会话唯一标识';
COMMENT ON COLUMN chat_sessions.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN chat_sessions.user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN chat_sessions.title IS '会话标题';
COMMENT ON COLUMN chat_sessions.kb_ids IS '本会话绑定的知识库标识数组';
COMMENT ON COLUMN chat_sessions.compaction_summary IS '上下文滚动压缩生成的结构化摘要';
COMMENT ON COLUMN chat_sessions.compacted_until_msg_id IS '逻辑外键，摘要覆盖的最后一条消息标识，无压缩时为 0';
COMMENT ON COLUMN chat_sessions.created_at IS '创建时间';
COMMENT ON COLUMN chat_sessions.updated_at IS '最近活跃时间';

CREATE TABLE IF NOT EXISTS chat_messages (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    session_id BIGINT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations JSONB NOT NULL DEFAULT '[]'::jsonb,
    agent_steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    trace_id BIGINT NOT NULL DEFAULT 0,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages (tenant_id, session_id, created_at, id);
COMMENT ON TABLE chat_messages IS '会话历史消息、引用来源与推理步骤表';
COMMENT ON COLUMN chat_messages.id IS '消息唯一标识';
COMMENT ON COLUMN chat_messages.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN chat_messages.session_id IS '逻辑外键，关联 chat_sessions.id';
COMMENT ON COLUMN chat_messages.role IS '消息角色：user、assistant 或 system';
COMMENT ON COLUMN chat_messages.content IS '消息正文内容';
COMMENT ON COLUMN chat_messages.citations IS '引用来源数组（JSONB）';
COMMENT ON COLUMN chat_messages.agent_steps IS '推理步骤摘要数组（JSONB）';
COMMENT ON COLUMN chat_messages.trace_id IS '逻辑外键，关联 agent_traces.id';
COMMENT ON COLUMN chat_messages.prompt_tokens IS '本轮输入 Token 数';
COMMENT ON COLUMN chat_messages.completion_tokens IS '本轮输出 Token 数';
COMMENT ON COLUMN chat_messages.created_at IS '创建时间';

CREATE TABLE IF NOT EXISTS agent_checkpoints (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    session_id BIGINT NOT NULL,
    trace_id BIGINT NOT NULL,
    approval_id BIGINT NOT NULL,
    status TEXT NOT NULL DEFAULT 'paused',
    iteration INT NOT NULL DEFAULT 1,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_approval ON agent_checkpoints (tenant_id, approval_id);
CREATE INDEX IF NOT EXISTS idx_checkpoints_session ON agent_checkpoints (tenant_id, session_id, status);
COMMENT ON TABLE agent_checkpoints IS 'Agent 运行时断点检查点表，用于 HITL 无状态暂停与恢复';
COMMENT ON COLUMN agent_checkpoints.id IS '检查点唯一标识';
COMMENT ON COLUMN agent_checkpoints.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN agent_checkpoints.user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN agent_checkpoints.session_id IS '逻辑外键，关联 chat_sessions.id';
COMMENT ON COLUMN agent_checkpoints.trace_id IS '逻辑外键，关联 agent_traces.id';
COMMENT ON COLUMN agent_checkpoints.approval_id IS '逻辑外键，关联 agent_approvals.id';
COMMENT ON COLUMN agent_checkpoints.status IS '检查点状态：paused、resumed 或 expired';
COMMENT ON COLUMN agent_checkpoints.iteration IS '暂停时的 ReAct 迭代轮次';
COMMENT ON COLUMN agent_checkpoints.payload IS '序列化后的完整运行上下文、已完成工具结果与待审批工具调用';
COMMENT ON COLUMN agent_checkpoints.created_at IS '创建时间';
COMMENT ON COLUMN agent_checkpoints.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS agent_approvals (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    session_id BIGINT NOT NULL,
    trace_id BIGINT NOT NULL DEFAULT 0,
    checkpoint_id BIGINT NOT NULL DEFAULT 0,
    tool_name TEXT NOT NULL,
    tool_args JSONB NOT NULL DEFAULT '{}'::jsonb,
    edited_args JSONB,
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    decision TEXT NOT NULL DEFAULT '',
    decision_note TEXT NOT NULL DEFAULT '',
    resolved_by BIGINT NOT NULL DEFAULT 0,
    resolved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_approvals_owner ON agent_approvals (tenant_id, user_id, created_at DESC, id);
CREATE INDEX IF NOT EXISTS idx_approvals_session_status ON agent_approvals (tenant_id, session_id, status);
COMMENT ON TABLE agent_approvals IS '高风险工具人工审批单表，支持批准、修改参数后批准与拒绝';
COMMENT ON COLUMN agent_approvals.id IS '审批单唯一标识';
COMMENT ON COLUMN agent_approvals.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN agent_approvals.user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN agent_approvals.session_id IS '逻辑外键，关联 chat_sessions.id';
COMMENT ON COLUMN agent_approvals.trace_id IS '逻辑外键，关联 agent_traces.id';
COMMENT ON COLUMN agent_approvals.checkpoint_id IS '逻辑外键，关联 agent_checkpoints.id';
COMMENT ON COLUMN agent_approvals.tool_name IS '待审批的工具名称';
COMMENT ON COLUMN agent_approvals.tool_args IS '模型原始生成的工具入参';
COMMENT ON COLUMN agent_approvals.edited_args IS '审批人修改后的工具入参（未修改时为空）';
COMMENT ON COLUMN agent_approvals.reason IS '需要人工审批的风险说明';
COMMENT ON COLUMN agent_approvals.status IS '审批状态：pending、approved、rejected 或 expired';
COMMENT ON COLUMN agent_approvals.decision IS '审批动作类型：approve、edit_args 或 reject';
COMMENT ON COLUMN agent_approvals.decision_note IS '审批备注说明';
COMMENT ON COLUMN agent_approvals.resolved_by IS '逻辑外键，关联审批处理人 users.id';
COMMENT ON COLUMN agent_approvals.resolved_at IS '审批处理时间';
COMMENT ON COLUMN agent_approvals.created_at IS '审批创建时间';

CREATE TABLE IF NOT EXISTS user_memories (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    category TEXT NOT NULL DEFAULT 'fact',
    topic TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    source_session_id BIGINT NOT NULL DEFAULT 0,
    confirmed BOOLEAN NOT NULL DEFAULT TRUE,
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by BIGINT NOT NULL DEFAULT 0,
    version INT NOT NULL DEFAULT 1,
    embedding vector(384),
    tsv TSVECTOR,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_memories_scope ON user_memories (tenant_id, user_id, status);
CREATE INDEX IF NOT EXISTS idx_memories_tsv ON user_memories USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_memories_embedding ON user_memories USING HNSW (embedding vector_cosine_ops);
COMMENT ON TABLE user_memories IS '跨会话长期记忆表，支持语义冲突检测、合并演化与历史版本回滚';
COMMENT ON COLUMN user_memories.id IS '记忆条目唯一标识';
COMMENT ON COLUMN user_memories.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN user_memories.user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN user_memories.category IS '记忆分类：preference、fact、profile 或 habit';
COMMENT ON COLUMN user_memories.topic IS '记忆主题短标题';
COMMENT ON COLUMN user_memories.content IS '记忆正文内容';
COMMENT ON COLUMN user_memories.source_session_id IS '逻辑外键，提炼来源会话 chat_sessions.id';
COMMENT ON COLUMN user_memories.confirmed IS '是否已确认生效';
COMMENT ON COLUMN user_memories.status IS '生命周期状态：active（生效中）或 invalidated（已冲突失效）';
COMMENT ON COLUMN user_memories.superseded_by IS '逻辑外键，记录替代本条记忆的新记忆标识，未失效时为 0';
COMMENT ON COLUMN user_memories.version IS '记忆合并更新递增版本号';
COMMENT ON COLUMN user_memories.embedding IS '记忆内容 384 维语义向量';
COMMENT ON COLUMN user_memories.tsv IS '记忆内容全文检索向量';
COMMENT ON COLUMN user_memories.created_at IS '创建时间';
COMMENT ON COLUMN user_memories.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS mcp_endpoints (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    owner_user_id BIGINT NOT NULL,
    name TEXT NOT NULL,
    api_key_hash TEXT NOT NULL,
    api_key_prefix TEXT NOT NULL,
    allowed_kb_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    allowed_tools JSONB NOT NULL DEFAULT '["search_knowledge","list_documents","read_document"]'::jsonb,
    rate_limit_per_minute INT NOT NULL DEFAULT 60,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    last_used_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_mcp_endpoints_tenant ON mcp_endpoints (tenant_id, created_at DESC);
COMMENT ON TABLE mcp_endpoints IS '内置 Streamable HTTP MCP 端点配置表';
COMMENT ON COLUMN mcp_endpoints.id IS 'MCP 端点唯一标识';
COMMENT ON COLUMN mcp_endpoints.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN mcp_endpoints.owner_user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN mcp_endpoints.name IS '端点显示名称';
COMMENT ON COLUMN mcp_endpoints.api_key_hash IS 'API Key 的 SHA256 哈希值';
COMMENT ON COLUMN mcp_endpoints.api_key_prefix IS 'API Key 脱敏前缀';
COMMENT ON COLUMN mcp_endpoints.allowed_kb_ids IS '授权访问的知识库标识数组';
COMMENT ON COLUMN mcp_endpoints.allowed_tools IS '允许调用的工具名称白名单';
COMMENT ON COLUMN mcp_endpoints.rate_limit_per_minute IS '每分钟请求上限';
COMMENT ON COLUMN mcp_endpoints.enabled IS '是否启用该端点';
COMMENT ON COLUMN mcp_endpoints.last_used_at IS '最近一次调用时间';
COMMENT ON COLUMN mcp_endpoints.created_at IS '创建时间';
COMMENT ON COLUMN mcp_endpoints.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS eval_datasets (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    kb_id BIGINT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    cases JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_by BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_eval_datasets_kb ON eval_datasets (tenant_id, kb_id, created_at DESC);
COMMENT ON TABLE eval_datasets IS '自动化评测基准数据集表';
COMMENT ON COLUMN eval_datasets.id IS '评测集唯一标识';
COMMENT ON COLUMN eval_datasets.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN eval_datasets.kb_id IS '逻辑外键，关联 knowledge_bases.id';
COMMENT ON COLUMN eval_datasets.name IS '评测集名称';
COMMENT ON COLUMN eval_datasets.description IS '评测集说明';
COMMENT ON COLUMN eval_datasets.cases IS '评测用例列表（含问题、参考答案、期望文档、期望分片与期望工具）';
COMMENT ON COLUMN eval_datasets.created_by IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN eval_datasets.created_at IS '创建时间';
COMMENT ON COLUMN eval_datasets.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS eval_runs (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    dataset_id BIGINT NOT NULL,
    kb_id BIGINT NOT NULL,
    top_k INT NOT NULL DEFAULT 5,
    mode TEXT NOT NULL DEFAULT 'retrieval_only',
    baseline_run_id BIGINT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running',
    vector_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    hybrid_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    generation_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    trajectory_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    baseline_diff JSONB NOT NULL DEFAULT '{}'::jsonb,
    case_results JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_by BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_eval_runs_dataset ON eval_runs (tenant_id, dataset_id, created_at DESC);
COMMENT ON TABLE eval_runs IS '三层自动化评测运行记录与基线差异对比表';
COMMENT ON COLUMN eval_runs.id IS '评测运行唯一标识';
COMMENT ON COLUMN eval_runs.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN eval_runs.dataset_id IS '逻辑外键，关联 eval_datasets.id';
COMMENT ON COLUMN eval_runs.kb_id IS '逻辑外键，关联 knowledge_bases.id';
COMMENT ON COLUMN eval_runs.top_k IS '检索评测 Top-K 参数';
COMMENT ON COLUMN eval_runs.mode IS '评测模式：retrieval_only 或 full_pipeline';
COMMENT ON COLUMN eval_runs.baseline_run_id IS '逻辑外键，对比的历史基线评测运行标识，无对比时为 0';
COMMENT ON COLUMN eval_runs.status IS '运行状态：running、completed 或 failed';
COMMENT ON COLUMN eval_runs.vector_metrics IS '纯向量检索层指标汇总';
COMMENT ON COLUMN eval_runs.hybrid_metrics IS '混合检索与重排层指标汇总';
COMMENT ON COLUMN eval_runs.generation_metrics IS '生成与引用层指标汇总（忠实度、相关性、角标准确率）';
COMMENT ON COLUMN eval_runs.trajectory_metrics IS 'Agent 轨迹层指标汇总（工具准确率、平均步数、单题 Token 与 P95 耗时）';
COMMENT ON COLUMN eval_runs.baseline_diff IS '相对历史基线运行的指标差值报告';
COMMENT ON COLUMN eval_runs.case_results IS '逐条用例评测详细结果';
COMMENT ON COLUMN eval_runs.created_by IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN eval_runs.created_at IS '开始时间';
COMMENT ON COLUMN eval_runs.completed_at IS '完成时间';

CREATE TABLE IF NOT EXISTS agent_traces (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    session_id BIGINT NOT NULL,
    message_id BIGINT NOT NULL DEFAULT 0,
    query TEXT NOT NULL,
    final_answer TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'running',
    error_message TEXT NOT NULL DEFAULT '',
    step_count INT NOT NULL DEFAULT 0,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    total_tokens INT NOT NULL DEFAULT 0,
    duration_ms BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_traces_owner ON agent_traces (tenant_id, user_id, created_at DESC, id);
CREATE INDEX IF NOT EXISTS idx_traces_session ON agent_traces (tenant_id, user_id, session_id, created_at DESC, id);
COMMENT ON TABLE agent_traces IS 'Agent 单轮对话全链路追踪主表';
COMMENT ON COLUMN agent_traces.id IS '追踪记录唯一标识';
COMMENT ON COLUMN agent_traces.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN agent_traces.user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN agent_traces.session_id IS '逻辑外键，关联 chat_sessions.id';
COMMENT ON COLUMN agent_traces.message_id IS '逻辑外键，关联 chat_messages.id';
COMMENT ON COLUMN agent_traces.query IS '用户原始提问';
COMMENT ON COLUMN agent_traces.final_answer IS '最终生成回答';
COMMENT ON COLUMN agent_traces.status IS '执行状态：running、paused、completed、failed 或 cancelled';
COMMENT ON COLUMN agent_traces.error_message IS '失败错误信息';
COMMENT ON COLUMN agent_traces.step_count IS 'ReAct 迭代步数';
COMMENT ON COLUMN agent_traces.prompt_tokens IS '累计输入 Token 数';
COMMENT ON COLUMN agent_traces.completion_tokens IS '累计输出 Token 数';
COMMENT ON COLUMN agent_traces.total_tokens IS '累计总 Token 数';
COMMENT ON COLUMN agent_traces.duration_ms IS '全链路耗时（毫秒）';
COMMENT ON COLUMN agent_traces.created_at IS '创建时间';

CREATE TABLE IF NOT EXISTS agent_trace_spans (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    trace_id BIGINT NOT NULL,
    session_id BIGINT NOT NULL,
    seq INT NOT NULL,
    iteration INT NOT NULL DEFAULT 0,
    span_type TEXT NOT NULL,
    name TEXT NOT NULL,
    input_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    output_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    duration_ms BIGINT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ok',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_trace_spans_trace ON agent_trace_spans (tenant_id, trace_id, seq);
COMMENT ON TABLE agent_trace_spans IS 'Agent 全链路追踪步骤记录表';
COMMENT ON COLUMN agent_trace_spans.id IS '步骤记录唯一标识';
COMMENT ON COLUMN agent_trace_spans.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN agent_trace_spans.trace_id IS '逻辑外键，关联 agent_traces.id';
COMMENT ON COLUMN agent_trace_spans.session_id IS '逻辑外键，关联 chat_sessions.id';
COMMENT ON COLUMN agent_trace_spans.seq IS '步骤顺序编号';
COMMENT ON COLUMN agent_trace_spans.iteration IS '所属 ReAct 轮次';
COMMENT ON COLUMN agent_trace_spans.span_type IS '步骤类型：llm_think、tool_call、retrieval、compaction、hitl 或 finalize';
COMMENT ON COLUMN agent_trace_spans.name IS '步骤或工具名称';
COMMENT ON COLUMN agent_trace_spans.input_data IS '步骤入参详情';
COMMENT ON COLUMN agent_trace_spans.output_data IS '步骤出参详情';
COMMENT ON COLUMN agent_trace_spans.prompt_tokens IS '本步输入 Token 数';
COMMENT ON COLUMN agent_trace_spans.completion_tokens IS '本步输出 Token 数';
COMMENT ON COLUMN agent_trace_spans.duration_ms IS '本步耗时（毫秒）';
COMMENT ON COLUMN agent_trace_spans.status IS '本步状态：ok、error 或 blocked';
COMMENT ON COLUMN agent_trace_spans.error_message IS '本步错误信息';
COMMENT ON COLUMN agent_trace_spans.created_at IS '创建时间';

CREATE TABLE IF NOT EXISTS sandbox_executions (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    session_id BIGINT NOT NULL,
    tool_name TEXT NOT NULL,
    command TEXT NOT NULL DEFAULT '',
    work_dir TEXT NOT NULL DEFAULT '.',
    target_path TEXT NOT NULL DEFAULT '',
    exit_code INT NOT NULL DEFAULT 0,
    stdout_preview TEXT NOT NULL DEFAULT '',
    stderr_preview TEXT NOT NULL DEFAULT '',
    duration_ms BIGINT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ok',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sandbox_exec_session ON sandbox_executions (tenant_id, session_id, created_at DESC);
COMMENT ON TABLE sandbox_executions IS 'Shell 沙箱命令执行与文件操作审计表';
COMMENT ON COLUMN sandbox_executions.id IS '审计记录唯一标识';
COMMENT ON COLUMN sandbox_executions.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN sandbox_executions.user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN sandbox_executions.session_id IS '逻辑外键，关联 chat_sessions.id';
COMMENT ON COLUMN sandbox_executions.tool_name IS '调用的沙箱工具名称';
COMMENT ON COLUMN sandbox_executions.command IS '执行的 Shell 命令';
COMMENT ON COLUMN sandbox_executions.work_dir IS '沙箱相对工作目录';
COMMENT ON COLUMN sandbox_executions.target_path IS '沙箱相对目标文件路径';
COMMENT ON COLUMN sandbox_executions.exit_code IS '子进程退出码';
COMMENT ON COLUMN sandbox_executions.stdout_preview IS '标准输出预览';
COMMENT ON COLUMN sandbox_executions.stderr_preview IS '标准错误预览';
COMMENT ON COLUMN sandbox_executions.duration_ms IS '执行耗时（毫秒）';
COMMENT ON COLUMN sandbox_executions.status IS '执行状态：ok、blocked、timeout 或 error';
COMMENT ON COLUMN sandbox_executions.error_message IS '拦截或失败原因';
COMMENT ON COLUMN sandbox_executions.created_at IS '创建时间';

CREATE TABLE IF NOT EXISTS agent_collab_runs (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,
    parent_session_id BIGINT NOT NULL,
    parent_trace_id BIGINT NOT NULL DEFAULT 0,
    group_id TEXT NOT NULL,
    task_name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL,
    kb_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'queued',
    result_summary TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    iterations INT NOT NULL DEFAULT 0,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    duration_ms BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_collab_runs_session ON agent_collab_runs (tenant_id, parent_session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_collab_runs_group ON agent_collab_runs (tenant_id, group_id, task_name);
COMMENT ON TABLE agent_collab_runs IS '多 Agent 协作子任务运行表';
COMMENT ON COLUMN agent_collab_runs.id IS '子任务运行唯一标识';
COMMENT ON COLUMN agent_collab_runs.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN agent_collab_runs.user_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN agent_collab_runs.parent_session_id IS '逻辑外键，关联 chat_sessions.id';
COMMENT ON COLUMN agent_collab_runs.parent_trace_id IS '逻辑外键，关联 agent_traces.id';
COMMENT ON COLUMN agent_collab_runs.group_id IS '同一次协作编排的分组编号';
COMMENT ON COLUMN agent_collab_runs.task_name IS '子 Agent 在当前分组内的唯一短名称';
COMMENT ON COLUMN agent_collab_runs.role IS '子 Agent 角色定位';
COMMENT ON COLUMN agent_collab_runs.prompt IS '派发给子 Agent 的任务指令';
COMMENT ON COLUMN agent_collab_runs.kb_ids IS '继承自父会话的知识库标识列表';
COMMENT ON COLUMN agent_collab_runs.status IS '执行状态：queued、running、succeeded、failed、interrupted';
COMMENT ON COLUMN agent_collab_runs.result_summary IS '子 Agent 执行结果摘要';
COMMENT ON COLUMN agent_collab_runs.error_message IS '失败或中止说明';
COMMENT ON COLUMN agent_collab_runs.iterations IS '子 Agent 推理迭代轮次';
COMMENT ON COLUMN agent_collab_runs.prompt_tokens IS '累计输入 Token 数';
COMMENT ON COLUMN agent_collab_runs.completion_tokens IS '累计输出 Token 数';
COMMENT ON COLUMN agent_collab_runs.duration_ms IS '总执行耗时（毫秒）';
COMMENT ON COLUMN agent_collab_runs.created_at IS '创建时间';
COMMENT ON COLUMN agent_collab_runs.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS agent_collab_messages (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    parent_session_id BIGINT NOT NULL,
    group_id TEXT NOT NULL,
    from_member TEXT NOT NULL,
    to_member TEXT NOT NULL,
    content TEXT NOT NULL,
    is_followup BOOLEAN NOT NULL DEFAULT FALSE,
    consumed BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_collab_messages_group ON agent_collab_messages (tenant_id, group_id, created_at ASC);
COMMENT ON TABLE agent_collab_messages IS '多 Agent 协作父子异步信箱消息表';
COMMENT ON COLUMN agent_collab_messages.id IS '协作消息唯一标识';
COMMENT ON COLUMN agent_collab_messages.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN agent_collab_messages.parent_session_id IS '逻辑外键，关联 chat_sessions.id';
COMMENT ON COLUMN agent_collab_messages.group_id IS '所属协作分组标识';
COMMENT ON COLUMN agent_collab_messages.from_member IS '发送方标识，/root 表示主 Agent';
COMMENT ON COLUMN agent_collab_messages.to_member IS '接收方标识，/root 表示主 Agent';
COMMENT ON COLUMN agent_collab_messages.content IS '协作消息正文';
COMMENT ON COLUMN agent_collab_messages.is_followup IS '标记是否为追问轮次消息';
COMMENT ON COLUMN agent_collab_messages.consumed IS '标记接收方是否已消费';
COMMENT ON COLUMN agent_collab_messages.created_at IS '发送时间';

CREATE TABLE IF NOT EXISTS wiki_pages (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    kb_id BIGINT NOT NULL,
    slug TEXT NOT NULL,
    title TEXT NOT NULL,
    page_type TEXT NOT NULL DEFAULT 'concept',
    folder_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'published',
    summary TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    source_doc_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    outbound_links JSONB NOT NULL DEFAULT '[]'::jsonb,
    version INT NOT NULL DEFAULT 1,
    created_by BIGINT NOT NULL,
    updated_by BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, kb_id, slug)
);
CREATE INDEX IF NOT EXISTS idx_wiki_pages_kb ON wiki_pages (tenant_id, kb_id, folder_path, updated_at DESC);
COMMENT ON TABLE wiki_pages IS '知识库 Wiki 协同页面、目录与双向链接表';
COMMENT ON COLUMN wiki_pages.id IS 'Wiki 页面唯一标识';
COMMENT ON COLUMN wiki_pages.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN wiki_pages.kb_id IS '逻辑外键，关联 knowledge_bases.id';
COMMENT ON COLUMN wiki_pages.slug IS '同知识库内唯一页面短标识';
COMMENT ON COLUMN wiki_pages.title IS 'Wiki 页面标题';
COMMENT ON COLUMN wiki_pages.page_type IS '页面类型：summary、entity、concept、synthesis、comparison、index';
COMMENT ON COLUMN wiki_pages.folder_path IS '目录路径';
COMMENT ON COLUMN wiki_pages.status IS '发布状态：draft 或 published';
COMMENT ON COLUMN wiki_pages.summary IS '页面摘要';
COMMENT ON COLUMN wiki_pages.content IS 'Markdown 正文，支持 [[slug|title]] 双向链接';
COMMENT ON COLUMN wiki_pages.source_doc_ids IS '关联来源文档标识数组';
COMMENT ON COLUMN wiki_pages.outbound_links IS '出站双向链接 slug 数组';
COMMENT ON COLUMN wiki_pages.version IS '乐观锁版本号';
COMMENT ON COLUMN wiki_pages.created_by IS '逻辑外键，关联创建人 users.id';
COMMENT ON COLUMN wiki_pages.updated_by IS '逻辑外键，关联编辑人 users.id';
COMMENT ON COLUMN wiki_pages.created_at IS '创建时间';
COMMENT ON COLUMN wiki_pages.updated_at IS '更新时间';

CREATE TABLE IF NOT EXISTS wiki_revisions (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    kb_id BIGINT NOT NULL,
    page_id BIGINT NOT NULL,
    version INT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    change_summary TEXT NOT NULL DEFAULT '',
    editor_id BIGINT NOT NULL,
    editor_name TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_wiki_revisions_page ON wiki_revisions (tenant_id, page_id, version DESC);
COMMENT ON TABLE wiki_revisions IS 'Wiki 页面历史版本快照表';
COMMENT ON COLUMN wiki_revisions.id IS '快照唯一标识';
COMMENT ON COLUMN wiki_revisions.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN wiki_revisions.kb_id IS '逻辑外键，关联 knowledge_bases.id';
COMMENT ON COLUMN wiki_revisions.page_id IS '逻辑外键，关联 wiki_pages.id';
COMMENT ON COLUMN wiki_revisions.version IS '对应页面版本号';
COMMENT ON COLUMN wiki_revisions.title IS '历史标题快照';
COMMENT ON COLUMN wiki_revisions.content IS '历史正文快照';
COMMENT ON COLUMN wiki_revisions.change_summary IS '本次变更说明';
COMMENT ON COLUMN wiki_revisions.editor_id IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN wiki_revisions.editor_name IS '编辑人账号快照';
COMMENT ON COLUMN wiki_revisions.created_at IS '创建时间';

CREATE TABLE IF NOT EXISTS wiki_issues (
    id BIGINT PRIMARY KEY,
    tenant_id BIGINT NOT NULL,
    kb_id BIGINT NOT NULL,
    page_id BIGINT NOT NULL DEFAULT 0,
    page_slug TEXT NOT NULL DEFAULT '',
    issue_type TEXT NOT NULL DEFAULT 'todo',
    severity TEXT NOT NULL DEFAULT 'medium',
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    is_auto BOOLEAN NOT NULL DEFAULT FALSE,
    resolution_note TEXT NOT NULL DEFAULT '',
    created_by BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_wiki_issues_kb ON wiki_issues (tenant_id, kb_id, status, updated_at DESC);
COMMENT ON TABLE wiki_issues IS 'Wiki 协同问题单与自动巡检记录表';
COMMENT ON COLUMN wiki_issues.id IS '问题单唯一标识';
COMMENT ON COLUMN wiki_issues.tenant_id IS '逻辑外键，关联 tenants.id';
COMMENT ON COLUMN wiki_issues.kb_id IS '逻辑外键，关联 knowledge_bases.id';
COMMENT ON COLUMN wiki_issues.page_id IS '逻辑外键，关联 wiki_pages.id，无关联时为 0';
COMMENT ON COLUMN wiki_issues.page_slug IS '关联页面 slug';
COMMENT ON COLUMN wiki_issues.issue_type IS '问题分类：broken_link、outdated、contradiction、missing_source、todo';
COMMENT ON COLUMN wiki_issues.severity IS '严重级别：low、medium、high';
COMMENT ON COLUMN wiki_issues.title IS '问题标题';
COMMENT ON COLUMN wiki_issues.description IS '问题详细描述';
COMMENT ON COLUMN wiki_issues.status IS '处理状态：open 或 resolved';
COMMENT ON COLUMN wiki_issues.is_auto IS '是否由自动断链巡检生成';
COMMENT ON COLUMN wiki_issues.resolution_note IS '处理结论说明';
COMMENT ON COLUMN wiki_issues.created_by IS '逻辑外键，关联 users.id';
COMMENT ON COLUMN wiki_issues.created_at IS '创建时间';
COMMENT ON COLUMN wiki_issues.updated_at IS '更新时间';
"""


def upgrade() -> None:
    for statement in [stmt.strip() for stmt in SCHEMA_SQL.split(";") if stmt.strip()]:
        op.execute(statement)


def downgrade() -> None:
    tables = [
        "wiki_issues",
        "wiki_revisions",
        "wiki_pages",
        "agent_collab_messages",
        "agent_collab_runs",
        "sandbox_executions",
        "agent_trace_spans",
        "agent_traces",
        "eval_runs",
        "eval_datasets",
        "mcp_endpoints",
        "user_memories",
        "agent_approvals",
        "agent_checkpoints",
        "chat_messages",
        "chat_sessions",
        "document_chunks",
        "documents",
        "knowledge_bases",
        "users",
        "tenants",
    ]
    for table in tables:
        op.execute(f"DROP TABLE IF EXISTS {table}")
