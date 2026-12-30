from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, Boolean, DateTime, Integer, Text, func
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from app.infra.db.session import Base


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="会话唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    title: Mapped[str] = mapped_column(Text, nullable=False, default="新对话", comment="会话标题")
    kb_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list, comment="本会话绑定的知识库标识数组")
    compaction_summary: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="上下文滚动压缩摘要")
    compacted_until_msg_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，摘要覆盖的最后一条消息标识")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="最近活跃时间")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="消息唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    session_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 chat_sessions.id")
    role: Mapped[str] = mapped_column(Text, nullable=False, comment="消息角色：user、assistant 或 system")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="消息正文内容")
    citations: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list, comment="引用来源数组")
    agent_steps: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list, comment="推理步骤摘要数组")
    trace_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，关联 agent_traces.id")
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="本轮输入 Token 数")
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="本轮输出 Token 数")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")


class AgentCheckpoint(Base):
    __tablename__ = "agent_checkpoints"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="检查点唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    session_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 chat_sessions.id")
    trace_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 agent_traces.id")
    approval_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 agent_approvals.id")
    status: Mapped[str] = mapped_column(
        Text, nullable=False, default="paused", comment="检查点状态：paused、resuming、resumed、failed 或 expired"
    )
    iteration: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="暂停时的 ReAct 迭代轮次")
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="序列化运行上下文与待审批调用")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class AgentApproval(Base):
    __tablename__ = "agent_approvals"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="审批单唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    session_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 chat_sessions.id")
    trace_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，关联 agent_traces.id")
    checkpoint_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，关联 agent_checkpoints.id")
    tool_name: Mapped[str] = mapped_column(Text, nullable=False, comment="待审批的工具名称")
    tool_args: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="模型原始生成的工具入参")
    edited_args: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True, comment="审批人修改后的工具入参")
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="需要人工审批的风险说明")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending", comment="审批状态：pending、approved、rejected 或 expired")
    decision: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="审批动作类型：approve、edit_args 或 reject")
    decision_note: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="审批备注说明")
    resolved_by: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，审批处理人 users.id")
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, comment="审批处理时间")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")


class UserMemory(Base):
    __tablename__ = "user_memories"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="记忆条目唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    category: Mapped[str] = mapped_column(Text, nullable=False, default="fact", comment="记忆分类：preference、fact、profile 或 habit")
    topic: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="记忆主题短标题")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="记忆正文内容")
    source_session_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，提炼来源会话 chat_sessions.id")
    confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, comment="是否已确认生效")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="active", comment="生命周期状态：active 或 invalidated")
    superseded_by: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，替代本条记忆的新记忆标识")
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="合并更新版本号")
    embedding: Mapped[Any] = mapped_column(Vector(384), nullable=True, comment="384 维语义向量")
    tsv: Mapped[Any] = mapped_column(TSVECTOR, nullable=True, comment="全文检索向量")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class AgentTrace(Base):
    __tablename__ = "agent_traces"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="追踪记录唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    session_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 chat_sessions.id")
    message_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，关联 chat_messages.id")
    query: Mapped[str] = mapped_column(Text, nullable=False, comment="用户原始提问")
    final_answer: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="最终生成回答")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="running", comment="执行状态")
    error_message: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="失败错误信息")
    step_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="ReAct 迭代步数")
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="累计输入 Token 数")
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="累计输出 Token 数")
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="累计总 Token 数")
    duration_ms: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="全链路耗时（毫秒）")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")


class AgentTraceSpan(Base):
    __tablename__ = "agent_trace_spans"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="步骤记录唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    trace_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 agent_traces.id")
    session_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 chat_sessions.id")
    seq: Mapped[int] = mapped_column(Integer, nullable=False, comment="步骤顺序编号")
    iteration: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="所属 ReAct 轮次")
    span_type: Mapped[str] = mapped_column(Text, nullable=False, comment="步骤类型")
    name: Mapped[str] = mapped_column(Text, nullable=False, comment="步骤或工具名称")
    input_data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="步骤入参详情")
    output_data: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="步骤出参详情")
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="输入 Token 数")
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="输出 Token 数")
    duration_ms: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="耗时（毫秒）")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="ok", comment="本步状态")
    error_message: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="本步错误信息")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")


class SandboxExecution(Base):
    __tablename__ = "sandbox_executions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="审计记录唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    session_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 chat_sessions.id")
    tool_name: Mapped[str] = mapped_column(Text, nullable=False, comment="调用的沙箱工具名称")
    command: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="执行的 Shell 命令")
    work_dir: Mapped[str] = mapped_column(Text, nullable=False, default=".", comment="相对工作目录")
    target_path: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="目标文件路径")
    exit_code: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="子进程退出码")
    stdout_preview: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="标准输出预览")
    stderr_preview: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="标准错误预览")
    duration_ms: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="耗时（毫秒）")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="ok", comment="执行状态")
    error_message: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="拦截或失败原因")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")


class AgentCollabRun(Base):
    __tablename__ = "agent_collab_runs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="子任务运行唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    parent_session_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 chat_sessions.id")
    parent_trace_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，关联 agent_traces.id")
    group_id: Mapped[str] = mapped_column(Text, nullable=False, comment="协作分组编号")
    task_name: Mapped[str] = mapped_column(Text, nullable=False, comment="子 Agent 唯一短名称")
    role: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="子 Agent 角色定位")
    prompt: Mapped[str] = mapped_column(Text, nullable=False, comment="子任务指令")
    kb_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list, comment="继承的知识库标识列表")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued", comment="运行状态")
    result_summary: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="执行结果摘要")
    error_message: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="失败或中止说明")
    iterations: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="推理迭代轮次")
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="累计输入 Token 数")
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="累计输出 Token 数")
    duration_ms: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="总耗时（毫秒）")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class AgentCollabMessage(Base):
    __tablename__ = "agent_collab_messages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="协作消息唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    parent_session_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 chat_sessions.id")
    group_id: Mapped[str] = mapped_column(Text, nullable=False, comment="所属协作分组标识")
    from_member: Mapped[str] = mapped_column(Text, nullable=False, comment="发送方标识")
    to_member: Mapped[str] = mapped_column(Text, nullable=False, comment="接收方标识")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="协作消息正文")
    is_followup: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, comment="是否为追问轮次消息")
    consumed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, comment="是否已被接收方消费")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="发送时间")
