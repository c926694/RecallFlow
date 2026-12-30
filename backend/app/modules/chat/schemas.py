from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.common.snowflake import StrInt
from app.modules.chat.models import (
    AgentApproval,
    AgentCollabMessage,
    AgentCollabRun,
    AgentTrace,
    AgentTraceSpan,
    ChatMessage,
    ChatSession,
    SandboxExecution,
    UserMemory,
)


class CreateSessionReq(BaseModel):
    title: str = ""
    kb_ids: list[StrInt] = Field(default_factory=list)


class UpdateSessionReq(BaseModel):
    title: str | None = None
    kb_ids: list[StrInt] | None = None


class ChatStreamReq(BaseModel):
    query: str = Field(min_length=1)
    kb_ids: list[StrInt] | None = None
    enable_web_search: bool = False
    enable_sandbox: bool = True
    enable_collaboration: bool = False
    enable_mcp_tools: bool = True
    max_steps: int = Field(default=8, ge=1, le=20)


class ResolveApprovalReq(BaseModel):
    approved: bool
    note: str = ""
    edited_args: dict[str, Any] | None = None


class MemoryReq(BaseModel):
    category: Literal["preference", "fact", "profile", "habit"] = "fact"
    topic: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1)


class SandboxExecReq(BaseModel):
    command: str = Field(min_length=1)
    work_dir: str = "."
    timeout_seconds: int = Field(default=30, ge=1, le=120)


class SessionSchema(BaseModel):
    id: StrInt
    title: str
    kb_ids: list[str]
    updated_at: datetime


class ChatMessageSchema(BaseModel):
    id: StrInt
    role: str
    content: str
    citations: list[dict[str, Any]]
    agent_steps: list[dict[str, Any]]
    trace_id: str


class ApprovalSchema(BaseModel):
    id: StrInt
    approval_id: StrInt
    session_id: StrInt
    trace_id: str
    checkpoint_id: str
    tool_name: str
    args: dict[str, Any]
    edited_args: dict[str, Any] | None = None
    reason: str
    status: str
    decision: str
    decision_note: str
    created_at: datetime
    resolved_at: datetime | None = None


class SessionDetailSchema(BaseModel):
    session: SessionSchema
    messages: list[ChatMessageSchema]
    pending_approval: ApprovalSchema | None = None
    paused_steps: list[dict[str, Any]] = Field(default_factory=list)


class MemorySchema(BaseModel):
    id: StrInt
    category: str
    topic: str
    content: str
    source_session_id: str
    status: str
    superseded_by: str
    version: int
    created_at: datetime
    updated_at: datetime


class TraceSchema(BaseModel):
    id: StrInt
    session_id: StrInt
    query: str
    final_answer: str
    status: str
    error_message: str
    step_count: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    duration_ms: int
    created_at: datetime


class SpanSchema(BaseModel):
    id: StrInt
    seq: int
    iteration: int
    span_type: str
    name: str
    input_data: dict[str, Any]
    output_data: dict[str, Any]
    status: str
    duration_ms: int
    prompt_tokens: int
    completion_tokens: int
    error_message: str


class TraceDetailSchema(BaseModel):
    trace: TraceSchema
    spans: list[SpanSchema]


class SandboxExecutionSchema(BaseModel):
    id: StrInt
    tenant_id: StrInt
    user_id: StrInt
    session_id: StrInt
    tool_name: str
    command: str
    work_dir: str
    target_path: str
    exit_code: int
    stdout_preview: str
    stderr_preview: str
    duration_ms: int
    status: str
    error_message: str
    created_at: datetime


class CollabRunSchema(BaseModel):
    id: StrInt
    tenant_id: StrInt
    user_id: StrInt
    parent_session_id: StrInt
    parent_trace_id: str
    group_id: str
    task_name: str
    role: str
    prompt: str
    kb_ids: list[str]
    status: str
    result_summary: str
    error_message: str
    iterations: int
    prompt_tokens: int
    completion_tokens: int
    duration_ms: int
    created_at: datetime
    updated_at: datetime


class CollabMessageSchema(BaseModel):
    id: StrInt
    tenant_id: StrInt
    parent_session_id: StrInt
    group_id: str
    from_member: str
    to_member: str
    content: str
    consumed: bool
    created_at: datetime


class CollabSnapshotSchema(BaseModel):
    runs: list[CollabRunSchema]
    messages: list[CollabMessageSchema]


def to_session_schema(s: ChatSession) -> SessionSchema:
    return SessionSchema(id=s.id, title=s.title, kb_ids=[str(x) for x in (s.kb_ids or [])], updated_at=s.updated_at)


def to_message_schema(m: ChatMessage) -> ChatMessageSchema:
    return ChatMessageSchema(
        id=m.id,
        role=m.role,
        content=m.content,
        citations=list(m.citations or []),
        agent_steps=list(m.agent_steps or []),
        trace_id=str(m.trace_id) if m.trace_id else "",
    )


def to_approval_schema(a: AgentApproval) -> ApprovalSchema:
    return ApprovalSchema(
        id=a.id,
        approval_id=a.id,
        session_id=a.session_id,
        trace_id=str(a.trace_id) if a.trace_id else "",
        checkpoint_id=str(a.checkpoint_id) if a.checkpoint_id else "",
        tool_name=a.tool_name,
        args=dict(a.tool_args or {}),
        edited_args=a.edited_args,
        reason=a.reason,
        status=a.status,
        decision=a.decision,
        decision_note=a.decision_note,
        created_at=a.created_at,
        resolved_at=a.resolved_at,
    )


def to_memory_schema(m: UserMemory) -> MemorySchema:
    return MemorySchema(
        id=m.id,
        category=m.category,
        topic=m.topic,
        content=m.content,
        source_session_id=str(m.source_session_id) if m.source_session_id else "",
        status=m.status,
        superseded_by=str(m.superseded_by) if m.superseded_by else "",
        version=m.version,
        created_at=m.created_at,
        updated_at=m.updated_at,
    )


def to_trace_schema(t: AgentTrace) -> TraceSchema:
    return TraceSchema(
        id=t.id,
        session_id=t.session_id,
        query=t.query,
        final_answer=t.final_answer,
        status=t.status,
        error_message=t.error_message,
        step_count=t.step_count,
        prompt_tokens=t.prompt_tokens,
        completion_tokens=t.completion_tokens,
        total_tokens=t.total_tokens,
        duration_ms=t.duration_ms,
        created_at=t.created_at,
    )


def to_span_schema(s: AgentTraceSpan) -> SpanSchema:
    return SpanSchema(
        id=s.id,
        seq=s.seq,
        iteration=s.iteration,
        span_type=s.span_type,
        name=s.name,
        input_data=dict(s.input_data or {}),
        output_data=dict(s.output_data or {}),
        status=s.status,
        duration_ms=s.duration_ms,
        prompt_tokens=s.prompt_tokens,
        completion_tokens=s.completion_tokens,
        error_message=s.error_message,
    )


def to_sandbox_exec_schema(e: SandboxExecution) -> SandboxExecutionSchema:
    return SandboxExecutionSchema(
        id=e.id,
        tenant_id=e.tenant_id,
        user_id=e.user_id,
        session_id=e.session_id,
        tool_name=e.tool_name,
        command=e.command,
        work_dir=e.work_dir,
        target_path=e.target_path,
        exit_code=e.exit_code,
        stdout_preview=e.stdout_preview,
        stderr_preview=e.stderr_preview,
        duration_ms=e.duration_ms,
        status=e.status,
        error_message=e.error_message,
        created_at=e.created_at,
    )


def to_collab_run_schema(r: AgentCollabRun) -> CollabRunSchema:
    return CollabRunSchema(
        id=r.id,
        tenant_id=r.tenant_id,
        user_id=r.user_id,
        parent_session_id=r.parent_session_id,
        parent_trace_id=str(r.parent_trace_id) if r.parent_trace_id else "",
        group_id=r.group_id,
        task_name=r.task_name,
        role=r.role,
        prompt=r.prompt,
        kb_ids=[str(x) for x in (r.kb_ids or [])],
        status=r.status,
        result_summary=r.result_summary,
        error_message=r.error_message,
        iterations=r.iterations,
        prompt_tokens=r.prompt_tokens,
        completion_tokens=r.completion_tokens,
        duration_ms=r.duration_ms,
        created_at=r.created_at,
        updated_at=r.updated_at,
    )


def to_collab_msg_schema(m: AgentCollabMessage) -> CollabMessageSchema:
    return CollabMessageSchema(
        id=m.id,
        tenant_id=m.tenant_id,
        parent_session_id=m.parent_session_id,
        group_id=m.group_id,
        from_member=m.from_member,
        to_member=m.to_member,
        content=m.content,
        consumed=m.consumed,
        created_at=m.created_at,
    )
