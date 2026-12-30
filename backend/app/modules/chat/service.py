from collections.abc import Callable, Sequence
import time
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.common.snowflake import next_id
from app.common.text import normalize_whitespace
from app.common.tx import within_transaction
from app.core.agent.collaboration.runtime import ChildResult, ChildTask, CollabScope, CollaborationRuntime
from app.core.agent.collaboration.store import CollabMessageRecord, CollabRunRecord
from app.core.agent.events import EVENT_DONE, EVENT_ERROR, EventSink, NullEventSink
from app.core.agent.harness.harness import Harness, ResumeRequest, RunRequest
from app.core.agent.hitl.store import ApprovalDecision, ApprovalTicket
from app.core.agent.hooks import LifecycleHook
from app.core.agent.mcp.adapter import register_mcp_tools
from app.core.agent.mcp.manager import MCPClientManager, MCPClientPolicy
from app.core.agent.memory.manager import DEFAULT_MEMORY_BUDGET_CHARS, DEFAULT_MEMORY_BUDGET_TOKENS
from app.core.agent.runtime.engine import DEFAULT_MAX_TOOL_CONCURRENCY, ExecInput, RuntimeEngine
from app.core.agent.runtime.state import Checkpoint, PendingToolCall
from app.core.agent.sandbox.manager import SandboxAuditRecord, SandboxManager, SandboxScope
from app.core.agent.sandbox.policy import SandboxConfig
from app.core.agent.sandbox.tool import SessionOffloadSink
from app.core.agent.session.store import SessionContext
from app.core.agent.tool.registry import ToolRegistry
from app.core.agent.types import Message, RunStatus, SpanRecord
from app.infra.llm.resolver import ResolvedProviders
from app.infra.logger import logger
from app.infra.mq.events import TOPIC_MEMORY_EXTRACT, MemoryExtractEvent
from app.infra.mq.producer import MQProducer
from app.modules.chat.memory_service import MemoryService
from app.modules.chat.models import (
    AgentApproval,
    AgentCheckpoint,
    AgentCollabMessage,
    AgentCollabRun,
    AgentTrace,
    AgentTraceSpan,
    ChatMessage,
    ChatSession,
    SandboxExecution,
)
from app.modules.chat.prompts import build_system_prompt
from app.modules.chat.repository import Repository
from app.modules.chat.schemas import (
    ApprovalSchema,
    ChatStreamReq,
    CollabSnapshotSchema,
    CreateSessionReq,
    ResolveApprovalReq,
    SandboxExecReq,
    SandboxExecutionSchema,
    SessionDetailSchema,
    SessionSchema,
    TraceDetailSchema,
    TraceSchema,
    UpdateSessionReq,
    to_approval_schema,
    to_collab_msg_schema,
    to_collab_run_schema,
    to_message_schema,
    to_sandbox_exec_schema,
    to_session_schema,
    to_span_schema,
    to_trace_schema,
)
from app.modules.chat.tools import build_agent_tools
from app.modules.knowledge.service import KnowledgeService
from app.modules.knowledge.wiki_service import WikiService
from app.transport.http.response import (
    CODE_APPROVAL_NOT_FOUND,
    CODE_APPROVAL_RESOLVED,
    CODE_COLLAB_INACTIVE,
    CODE_KB_NOT_FOUND,
    CODE_NOT_FOUND,
    CODE_SESSION_NOT_FOUND,
    BizError,
)


class ProviderResolverProtocol(Protocol):
    async def resolve_providers(self, tenant_id: int, override_embedding_model: str = "") -> ResolvedProviders: ...


class MCPClientPolicyProvider(Protocol):
    # 按租户解析管理员配置的外部 Streamable HTTP MCP 客户端策略
    async def resolve_mcp_client_policy(self, tenant_id: int) -> MCPClientPolicy: ...


def _new_checkpoint(
    tenant_id: int, user_id: int, session_id: int, trace_id: int, approval_id: int, iteration: int, payload: dict[str, Any]
) -> AgentCheckpoint:
    return AgentCheckpoint(
        id=next_id(),
        tenant_id=tenant_id,
        user_id=user_id,
        session_id=session_id,
        trace_id=trace_id,
        approval_id=approval_id,
        status="paused",
        iteration=iteration,
        payload=payload,
    )


class _SessionStoreAdapter:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], repo: Repository) -> None:
        self._sf = session_factory
        self._repo = repo

    async def load_context(self, tenant_id: int, user_id: int, session_id: int) -> SessionContext:
        async with self._sf() as session:
            chat_session = await self._repo.find_session(session, tenant_id, user_id, session_id)
            if chat_session is None:
                return SessionContext(session_id=session_id, tenant_id=tenant_id, user_id=user_id)
            msgs = await self._repo.list_messages(
                session, tenant_id, session_id, after_id=chat_session.compacted_until_msg_id
            )
        history = [Message(role=m.role, content=m.content, persisted_id=m.id) for m in msgs]
        return SessionContext(
            session_id=session_id,
            tenant_id=tenant_id,
            user_id=user_id,
            compaction_summary=chat_session.compaction_summary,
            compacted_until_msg_id=chat_session.compacted_until_msg_id,
            history=history,
        )

    async def save_compaction(self, tenant_id: int, session_id: int, summary: str, compacted_until_msg_id: int) -> None:
        async with within_transaction(self._sf) as session:
            await self._repo.update_session_fields(
                session,
                tenant_id,
                session_id,
                {"compaction_summary": summary, "compacted_until_msg_id": compacted_until_msg_id},
            )

    async def save_checkpoint(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        approval_id: int,
        iteration: int,
        payload: dict[str, Any],
    ) -> int:
        checkpoint = _new_checkpoint(tenant_id, user_id, session_id, trace_id, approval_id, iteration, payload)
        async with within_transaction(self._sf) as session:
            await self._repo.create_checkpoint(session, checkpoint)
        return checkpoint.id

    async def load_checkpoint_by_approval(self, tenant_id: int, approval_id: int) -> tuple[int, dict[str, Any]] | None:
        async with self._sf() as session:
            cp = await self._repo.find_checkpoint_by_approval(session, tenant_id, approval_id)
        if cp is None:
            return None
        return cp.id, dict(cp.payload or {})

    async def mark_checkpoint_resumed(self, tenant_id: int, checkpoint_id: int) -> None:
        async with within_transaction(self._sf) as session:
            await self._repo.update_checkpoint_status(session, tenant_id, checkpoint_id, "resumed")

    async def transition_checkpoint(
        self, tenant_id: int, checkpoint_id: int, expected_status: str, status: str
    ) -> None:
        async with within_transaction(self._sf) as session:
            affected = await self._repo.update_checkpoint_status(session, tenant_id, checkpoint_id, status, expected_status)
            if affected != 1:
                raise LookupError(f"检查点 {checkpoint_id} 的状态已变更")


class _ApprovalStoreAdapter:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], repo: Repository) -> None:
        self._sf = session_factory
        self._repo = repo

    async def create_approval(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        tool_name: str,
        tool_args: dict[str, Any],
        reason: str,
    ) -> ApprovalTicket:
        async with within_transaction(self._sf) as session:
            row = await self._create_pending(session, tenant_id, user_id, session_id, trace_id, tool_name, tool_args, reason)
        return ApprovalTicket(
            id=row.id,
            tenant_id=row.tenant_id,
            user_id=row.user_id,
            session_id=row.session_id,
            trace_id=row.trace_id,
            checkpoint_id=row.checkpoint_id,
            tool_name=row.tool_name,
            tool_args=dict(row.tool_args or {}),
            reason=row.reason,
            status=row.status,
        )

    async def save_pause(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        pending: PendingToolCall,
        iteration: int,
        build_payload: Callable[[int], dict[str, Any]],
    ) -> tuple[int, int]:
        # 1. 创建待审批记录并将审批标识写入检查点快照。
        async with within_transaction(self._sf) as session:
            approval = await self._create_pending(
                session, tenant_id, user_id, session_id, trace_id, pending.name, pending.arguments, pending.reason
            )
            checkpoint = _new_checkpoint(
                tenant_id, user_id, session_id, trace_id, approval.id, iteration, build_payload(approval.id)
            )
            await self._repo.create_checkpoint(session, checkpoint)

            # 2. 补全审批单反向关联，随检查点一同提交。
            await self._repo.bind_approval_checkpoint(session, tenant_id, approval.id, checkpoint.id)
        return approval.id, checkpoint.id

    async def _create_pending(
        self,
        session: AsyncSession,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        tool_name: str,
        tool_args: dict[str, Any],
        reason: str,
    ) -> AgentApproval:
        return await self._repo.create_approval(
            session,
            AgentApproval(
                id=next_id(), tenant_id=tenant_id, user_id=user_id, session_id=session_id, trace_id=trace_id,
                checkpoint_id=0, tool_name=tool_name, tool_args=tool_args, reason=reason, status="pending",
            ),
        )

    async def bind_checkpoint(self, tenant_id: int, approval_id: int, checkpoint_id: int) -> None:
        async with within_transaction(self._sf) as session:
            await self._repo.bind_approval_checkpoint(session, tenant_id, approval_id, checkpoint_id)

    async def resolve_approval(
        self, tenant_id: int, user_id: int, approval_id: int, decision: ApprovalDecision
    ) -> ApprovalTicket | None:
        new_status = "approved" if decision.approved else "rejected"
        async with within_transaction(self._sf) as session:
            affected = await self._repo.resolve_pending_approval(
                session,
                tenant_id=tenant_id,
                user_id=user_id,
                approval_id=approval_id,
                status=new_status,
                decision=decision.decision_type,
                note=decision.note,
                edited_args=decision.edited_args,
            )
            if affected == 0:
                return None
            row = await self._repo.find_approval(session, tenant_id, user_id, approval_id)
        if row is None:
            return None
        return ApprovalTicket(
            id=row.id,
            tenant_id=row.tenant_id,
            user_id=row.user_id,
            session_id=row.session_id,
            trace_id=row.trace_id,
            checkpoint_id=row.checkpoint_id,
            tool_name=row.tool_name,
            tool_args=dict(row.tool_args or {}),
            reason=row.reason,
            status=row.status,
            decision=row.decision,
            edited_args=row.edited_args,
            decision_note=row.decision_note,
        )


class _SandboxAuditAdapter:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], repo: Repository) -> None:
        self._sf = session_factory
        self._repo = repo

    async def create_execution(self, record: SandboxAuditRecord) -> None:
        async with within_transaction(self._sf) as session:
            await self._repo.create_sandbox_execution(
                session,
                SandboxExecution(
                    id=next_id(),
                    tenant_id=record.tenant_id,
                    user_id=record.user_id,
                    session_id=record.session_id,
                    tool_name=record.tool_name,
                    command=record.command,
                    work_dir=record.work_dir,
                    target_path=record.target_path,
                    exit_code=record.exit_code,
                    stdout_preview=record.stdout_preview,
                    stderr_preview=record.stderr_preview,
                    duration_ms=record.duration_ms,
                    status=record.status,
                    error_message=record.error_message,
                ),
            )


class _CollabStoreAdapter:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], repo: Repository) -> None:
        self._sf = session_factory
        self._repo = repo

    def _to_run_record(self, r: AgentCollabRun) -> CollabRunRecord:
        return CollabRunRecord(
            id=r.id,
            tenant_id=r.tenant_id,
            user_id=r.user_id,
            parent_session_id=r.parent_session_id,
            parent_trace_id=r.parent_trace_id,
            group_id=r.group_id,
            task_name=r.task_name,
            role=r.role,
            prompt=r.prompt,
            kb_ids=[int(x) for x in (r.kb_ids or []) if str(x).isdigit()],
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

    def _to_msg_record(self, m: AgentCollabMessage) -> CollabMessageRecord:
        return CollabMessageRecord(
            id=m.id,
            tenant_id=m.tenant_id,
            parent_session_id=m.parent_session_id,
            group_id=m.group_id,
            from_member=m.from_member,
            to_member=m.to_member,
            content=m.content,
            is_followup=m.is_followup,
            consumed=m.consumed,
            created_at=m.created_at,
        )

    async def create_run(self, run: CollabRunRecord) -> CollabRunRecord:
        async with within_transaction(self._sf) as session:
            row = await self._repo.create_collab_run(
                session,
                AgentCollabRun(
                    id=run.id,
                    tenant_id=run.tenant_id,
                    user_id=run.user_id,
                    parent_session_id=run.parent_session_id,
                    parent_trace_id=run.parent_trace_id,
                    group_id=run.group_id,
                    task_name=run.task_name,
                    role=run.role,
                    prompt=run.prompt,
                    kb_ids=[str(x) for x in run.kb_ids],
                    status=run.status,
                ),
            )
        return self._to_run_record(row)

    async def update_run(self, run: CollabRunRecord) -> CollabRunRecord:
        async with within_transaction(self._sf) as session:
            await self._repo.update_collab_run(
                session,
                AgentCollabRun(
                    id=run.id,
                    tenant_id=run.tenant_id,
                    user_id=run.user_id,
                    parent_session_id=run.parent_session_id,
                    parent_trace_id=run.parent_trace_id,
                    group_id=run.group_id,
                    task_name=run.task_name,
                    role=run.role,
                    prompt=run.prompt,
                    kb_ids=[str(x) for x in run.kb_ids],
                    status=run.status,
                    result_summary=run.result_summary,
                    error_message=run.error_message,
                    iterations=run.iterations,
                    prompt_tokens=run.prompt_tokens,
                    completion_tokens=run.completion_tokens,
                    duration_ms=run.duration_ms,
                ),
            )
        return run

    async def list_runs_by_group(self, tenant_id: int, group_id: str) -> list[CollabRunRecord]:
        async with self._sf() as session:
            rows = await self._repo.list_collab_runs_by_group(session, tenant_id, group_id)
        return [self._to_run_record(r) for r in rows]

    async def list_runs_by_session(self, tenant_id: int, session_id: int) -> list[CollabRunRecord]:
        async with self._sf() as session:
            rows = await self._repo.list_collab_runs_by_session(session, tenant_id, session_id)
        return [self._to_run_record(r) for r in rows]

    async def create_message(self, msg: CollabMessageRecord) -> CollabMessageRecord:
        async with within_transaction(self._sf) as session:
            row = await self._repo.create_collab_message(
                session,
                AgentCollabMessage(
                    id=msg.id,
                    tenant_id=msg.tenant_id,
                    parent_session_id=msg.parent_session_id,
                    group_id=msg.group_id,
                    from_member=msg.from_member,
                    to_member=msg.to_member,
                    content=msg.content,
                    is_followup=msg.is_followup,
                    consumed=msg.consumed,
                ),
            )
        return self._to_msg_record(row)

    async def list_messages_by_group(self, tenant_id: int, group_id: str) -> list[CollabMessageRecord]:
        async with self._sf() as session:
            rows = await self._repo.list_collab_messages_by_group(session, tenant_id, group_id)
        return [self._to_msg_record(m) for m in rows]

    async def list_messages_by_session(self, tenant_id: int, session_id: int) -> list[CollabMessageRecord]:
        async with self._sf() as session:
            rows = await self._repo.list_collab_messages_by_session(session, tenant_id, session_id)
        return [self._to_msg_record(m) for m in rows]

    async def consume_messages(self, tenant_id: int, group_id: str, to_member: str) -> list[CollabMessageRecord]:
        async with within_transaction(self._sf) as session:
            rows = await self._repo.consume_collab_messages(session, tenant_id, group_id, to_member)
        return [self._to_msg_record(m) for m in rows]


class ChatService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repo: Repository,
        knowledge: KnowledgeService,
        wiki: WikiService,
        memories: MemoryService,
        providers: ProviderResolverProtocol,
        mq: MQProducer,
        sandbox_base_dir: str = ".scratch/sandboxes",
        sandbox_config: SandboxConfig | None = None,
        max_tool_concurrency: int = DEFAULT_MAX_TOOL_CONCURRENCY,
        hooks: Sequence[LifecycleHook] | None = None,
        mcp_clients: MCPClientPolicyProvider | None = None,
        mcp_manager: MCPClientManager | None = None,
        memory_budget_tokens: int = DEFAULT_MEMORY_BUDGET_TOKENS,
        memory_budget_chars: int = DEFAULT_MEMORY_BUDGET_CHARS,
        max_total_tokens: int = 0,
        max_wall_seconds: float = 0.0,
    ) -> None:
        self._session_factory = session_factory
        self._repo = repo
        self._knowledge = knowledge
        self._wiki = wiki
        self._memories = memories
        self._providers = providers
        self._mq = mq
        self._mcp_clients = mcp_clients
        self._mcp_manager = mcp_manager or MCPClientManager()
        self._memory_budget_tokens = memory_budget_tokens
        self._memory_budget_chars = memory_budget_chars
        self._max_total_tokens = max_total_tokens
        self._max_wall_seconds = max_wall_seconds
        self._runtime = RuntimeEngine(max_tool_concurrency=max_tool_concurrency)
        self._session_store = _SessionStoreAdapter(session_factory, repo)
        self._approval_store = _ApprovalStoreAdapter(session_factory, repo)
        self._harness = Harness(
            runtime=self._runtime,
            sessions=self._session_store,
            approvals=self._approval_store,
            hooks=hooks,
        )
        self._sandbox = SandboxManager(
            base_dir=sandbox_base_dir,
            audit_store=_SandboxAuditAdapter(session_factory, repo),
            config=sandbox_config,
        )
        self._collab = CollaborationRuntime(_CollabStoreAdapter(session_factory, repo))

    async def aclose(self) -> None:
        await self._mcp_manager.aclose()

    async def create_session(self, tenant_id: int, user_id: int, req: CreateSessionReq) -> SessionSchema:
        # 1. 校验绑定的知识库均在当前用户可见范围内
        if req.kb_ids:
            visible = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id, list(req.kb_ids))
            if len(visible) != len(set(req.kb_ids)):
                raise BizError(CODE_KB_NOT_FOUND)
        async with within_transaction(self._session_factory) as session:
            item = await self._repo.create_session(
                session,
                ChatSession(
                    id=next_id(),
                    tenant_id=tenant_id,
                    user_id=user_id,
                    title=req.title.strip() or "新对话",
                    kb_ids=[str(x) for x in req.kb_ids],
                ),
            )
        return to_session_schema(item)

    async def list_sessions(self, tenant_id: int, user_id: int) -> list[SessionSchema]:
        async with self._session_factory() as session:
            items = await self._repo.list_sessions(session, tenant_id, user_id)
        return [to_session_schema(s) for s in items]

    async def get_session_detail(self, tenant_id: int, user_id: int, session_id: int) -> SessionDetailSchema:
        # 1. 查询会话记录、历史消息以及可能存在的挂起审批单与检查点步骤
        async with self._session_factory() as session:
            chat_session = await self._repo.find_session(session, tenant_id, user_id, session_id)
            if chat_session is None:
                raise BizError(CODE_SESSION_NOT_FOUND)
            msgs = await self._repo.list_messages(session, tenant_id, session_id)
            pending = await self._repo.find_pending_approval_by_session(session, tenant_id, user_id, session_id)
            paused_steps: list[dict[str, Any]] = []
            if pending is not None:
                cp = await self._repo.find_checkpoint_by_approval(session, tenant_id, pending.id)
                if cp is not None and isinstance(cp.payload, dict):
                    paused_steps = list(cp.payload.get("steps") or [])

        return SessionDetailSchema(
            session=to_session_schema(chat_session),
            messages=[to_message_schema(m) for m in msgs],
            pending_approval=to_approval_schema(pending) if pending is not None else None,
            paused_steps=paused_steps,
        )

    async def update_session(self, tenant_id: int, user_id: int, session_id: int, req: UpdateSessionReq) -> SessionSchema:
        async with self._session_factory() as session:
            chat_session = await self._repo.find_session(session, tenant_id, user_id, session_id)
            if chat_session is None:
                raise BizError(CODE_SESSION_NOT_FOUND)
        updates: dict[str, Any] = {}
        if req.title is not None and req.title.strip():
            updates["title"] = req.title.strip()
        if req.kb_ids is not None:
            if req.kb_ids:
                visible = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id, list(req.kb_ids))
                if len(visible) != len(set(req.kb_ids)):
                    raise BizError(CODE_KB_NOT_FOUND)
            updates["kb_ids"] = [str(x) for x in req.kb_ids]
        if updates:
            async with within_transaction(self._session_factory) as session:
                await self._repo.update_session_fields(session, tenant_id, session_id, updates)
        async with self._session_factory() as session:
            saved = await self._repo.find_session(session, tenant_id, user_id, session_id)
        return to_session_schema(saved)

    async def delete_session(self, tenant_id: int, user_id: int, session_id: int) -> None:
        async with within_transaction(self._session_factory) as session:
            deleted = await self._repo.delete_session(session, tenant_id, user_id, session_id)
            if deleted == 0:
                raise BizError(CODE_SESSION_NOT_FOUND)
            await self._repo.delete_messages_by_session(session, tenant_id, session_id)

    async def run_chat_turn(
        self, tenant_id: int, user_id: int, session_id: int, req: ChatStreamReq, sink: EventSink
    ) -> None:
        started = time.monotonic()
        # 1. 校验会话与本轮授权知识库范围
        async with self._session_factory() as session:
            chat_session = await self._repo.find_session(session, tenant_id, user_id, session_id)
            if chat_session is None:
                await sink.emit(EVENT_ERROR, {"message": "会话不存在"})
                return
            recent_messages = await self._repo.list_messages(session, tenant_id, session_id, limit=4)

        raw_kb_ids = list(req.kb_ids) if req.kb_ids is not None else [int(x) for x in (chat_session.kb_ids or []) if str(x).isdigit()]
        visible_kbs = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id, raw_kb_ids or None)
        kb_map = {kb.id: kb.name for kb in visible_kbs}

        # 2. 创建用户消息与追踪主记录，首轮自动命名默认标题会话
        trace_id = next_id()
        user_msg_id = next_id()
        async with within_transaction(self._session_factory) as session:
            await self._repo.create_message(
                session,
                ChatMessage(
                    id=user_msg_id,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    role="user",
                    content=req.query,
                    citations=[],
                    agent_steps=[],
                    trace_id=trace_id,
                ),
            )
            await self._repo.create_trace(
                session,
                AgentTrace(
                    id=trace_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    session_id=session_id,
                    query=req.query,
                    status="running",
                ),
            )
            if not recent_messages and chat_session.title in {"", "新对话", "新会话"}:
                auto_title = normalize_whitespace(req.query)[:24]
                await self._repo.update_session_fields(session, tenant_id, session_id, {"title": auto_title})

        # 3. 结合相关性与时间衰减召回受预算约束的长期记忆，并装配工具集与可选 MCP 工具
        providers = await self._providers.resolve_providers(tenant_id)
        active_memories = await self._memories.recall_for_prompt(tenant_id, user_id, req.query)
        recent_history = [f"{m.role}: {m.content[:200]}" for m in recent_messages]
        collab_scope = CollabScope(
            tenant_id=tenant_id,
            user_id=user_id,
            parent_session_id=session_id,
            parent_trace_id=trace_id,
            group_id=str(trace_id),
            kb_ids=list(kb_map.keys()),
            sink=sink,
        )
        tools = build_agent_tools(
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            kb_map=kb_map,
            knowledge=self._knowledge,
            wiki=self._wiki,
            memories=self._memories,
            web_search=providers.web_search,
            sandbox=self._sandbox,
            collab=self._collab,
            recent_history=recent_history,
            enable_web_search=req.enable_web_search,
            enable_sandbox=req.enable_sandbox,
            enable_collaboration=req.enable_collaboration,
            collab_scope=collab_scope,
            child_executor=self._make_child_executor(tenant_id, user_id, session_id, kb_map, providers, req.enable_web_search),
        )
        if req.enable_mcp_tools:
            await self._attach_mcp_tools(tenant_id, tools)

        system_prompt = build_system_prompt(
            kb_names=list(kb_map.items()),
            memories=active_memories,
            enable_sandbox=req.enable_sandbox,
            enable_collaboration=req.enable_collaboration,
            memory_budget_tokens=self._memory_budget_tokens,
            memory_budget_chars=self._memory_budget_chars,
        )
        offload_sink = SessionOffloadSink(self._sandbox, SandboxScope(tenant_id, user_id, session_id)) if req.enable_sandbox else None
        scope_options = {
            "kb_ids": [str(k) for k in kb_map.keys()],
            "enable_web_search": req.enable_web_search,
            "enable_sandbox": req.enable_sandbox,
            "enable_collaboration": req.enable_collaboration,
            "enable_mcp_tools": req.enable_mcp_tools,
        }

        try:
            run_resp = await self._harness.run(
                RunRequest(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    session_id=session_id,
                    trace_id=trace_id,
                    query=req.query,
                    system_prompt=system_prompt,
                    chat=providers.chat,
                    tools=tools,
                    chat_configured=providers.chat_configured,
                    max_steps=req.max_steps,
                    sink=sink,
                    offload_sink=offload_sink,
                    scope_options=scope_options,
                    max_total_tokens=self._max_total_tokens,
                    max_wall_seconds=self._max_wall_seconds,
                )
            )
        except Exception as exc:
            logger.exception("执行对话轮次失败: trace_id=%s", trace_id)
            dur = int((time.monotonic() - started) * 1000)
            async with within_transaction(self._session_factory) as session:
                await self._repo.update_trace_fields(
                    session, tenant_id, trace_id, {"status": "failed", "error_message": str(exc), "duration_ms": dur}
                )
            await sink.emit(EVENT_ERROR, {"message": str(exc) or "对话执行失败"})
            return

        dur = int((time.monotonic() - started) * 1000)
        out = run_resp.output

        # 4. 若触发 HITL 检查点暂停，更新 Trace 为 paused 并立即结束 HTTP 流
        if out.status == RunStatus.PAUSED:
            async with within_transaction(self._session_factory) as session:
                await self._repo.update_trace_fields(
                    session,
                    tenant_id,
                    trace_id,
                    {
                        "status": "paused",
                        "step_count": out.iterations,
                        "prompt_tokens": out.usage.prompt_tokens,
                        "completion_tokens": out.usage.completion_tokens,
                        "total_tokens": out.usage.total_tokens,
                        "duration_ms": dur,
                    },
                )
            return

        # 5. 正常完成：持久化助手回答、全链路 Trace 步骤并投递异步长期记忆演化任务
        await self._finish_completed_turn(tenant_id, user_id, session_id, trace_id, user_msg_id, out, dur, sink)

    async def resume_approval_turn(
        self,
        tenant_id: int,
        user_id: int,
        approval_id: int,
        req: ResolveApprovalReq,
        sink: EventSink,
    ) -> ApprovalSchema:
        started = time.monotonic()
        # 1. 查询审批单与检查点范围配置，重新装配业务工具集
        async with self._session_factory() as session:
            approval = await self._repo.find_approval(session, tenant_id, user_id, approval_id)
            if approval is None:
                raise BizError(CODE_APPROVAL_NOT_FOUND)
            if approval.status != "pending":
                raise BizError(CODE_APPROVAL_RESOLVED)
            cp = await self._repo.find_checkpoint_by_approval(session, tenant_id, approval_id)
            if cp is None:
                raise BizError(CODE_APPROVAL_RESOLVED)

        scope_opts = dict((cp.payload or {}).get("scope_options") or {})
        raw_kb_ids = [int(x) for x in (scope_opts.get("kb_ids") or []) if str(x).isdigit()]
        visible_kbs = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id, raw_kb_ids or None)
        kb_map = {kb.id: kb.name for kb in visible_kbs}
        providers = await self._providers.resolve_providers(tenant_id)
        enable_sandbox = bool(scope_opts.get("enable_sandbox", True))
        enable_web_search = bool(scope_opts.get("enable_web_search", False))
        enable_collab = bool(scope_opts.get("enable_collaboration", False))
        enable_mcp_tools = bool(scope_opts.get("enable_mcp_tools", True))

        tools = build_agent_tools(
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=approval.session_id,
            kb_map=kb_map,
            knowledge=self._knowledge,
            wiki=self._wiki,
            memories=self._memories,
            web_search=providers.web_search,
            sandbox=self._sandbox,
            collab=self._collab,
            recent_history=[],
            enable_web_search=enable_web_search,
            enable_sandbox=enable_sandbox,
            enable_collaboration=enable_collab,
            collab_scope=CollabScope(
                tenant_id=tenant_id,
                user_id=user_id,
                parent_session_id=approval.session_id,
                parent_trace_id=approval.trace_id,
                group_id=str(approval.trace_id),
                kb_ids=list(kb_map.keys()),
                sink=sink,
            ),
            child_executor=self._make_child_executor(tenant_id, user_id, approval.session_id, kb_map, providers, enable_web_search),
        )
        if enable_mcp_tools:
            await self._attach_mcp_tools(tenant_id, tools)
        offload_sink = SessionOffloadSink(self._sandbox, SandboxScope(tenant_id, user_id, approval.session_id)) if enable_sandbox else None

        # 2. 调用 Harness.resume 从持久化检查点无损续跑
        decision = ApprovalDecision(
            approved=req.approved,
            note=req.note.strip(),
            edited_args=req.edited_args,
            resolver_user_id=user_id,
        )
        try:
            run_resp = await self._harness.resume(
                ResumeRequest(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    approval_id=approval_id,
                    decision=decision,
                    chat=providers.chat,
                    tools=tools,
                    chat_configured=providers.chat_configured,
                    sink=sink,
                    offload_sink=offload_sink,
                    max_total_tokens=self._max_total_tokens,
                    max_wall_seconds=self._max_wall_seconds,
                )
            )
        except LookupError as exc:
            raise BizError(CODE_APPROVAL_RESOLVED, str(exc)) from exc

        dur = int((time.monotonic() - started) * 1000)
        out = run_resp.output
        if out.status == RunStatus.COMPLETED:
            await self._finish_completed_turn(
                tenant_id, user_id, approval.session_id, approval.trace_id, 0, out, dur, sink
            )

        async with self._session_factory() as session:
            updated = await self._repo.find_approval(session, tenant_id, user_id, approval_id)
        return to_approval_schema(updated)

    async def list_approvals(self, tenant_id: int, user_id: int, status: str = "") -> list[ApprovalSchema]:
        async with self._session_factory() as session:
            items = await self._repo.list_approvals(session, tenant_id, user_id, status=status)
        return [to_approval_schema(a) for a in items]

    async def enqueue_memory_extract(self, tenant_id: int, user_id: int, session_id: int) -> None:
        async with self._session_factory() as session:
            s = await self._repo.find_session(session, tenant_id, user_id, session_id)
            if s is None:
                raise BizError(CODE_SESSION_NOT_FOUND)
        await self._mq.publish(
            TOPIC_MEMORY_EXTRACT,
            MemoryExtractEvent(tenant_id=tenant_id, user_id=user_id, session_id=session_id),
        )

    async def list_traces(self, tenant_id: int, user_id: int, session_id_str: str = "") -> list[TraceSchema]:
        sid = int(session_id_str) if session_id_str.strip().isdigit() else 0
        async with self._session_factory() as session:
            items = await self._repo.list_traces(session, tenant_id, user_id, session_id=sid)
        return [to_trace_schema(t) for t in items]

    async def get_trace_detail(self, tenant_id: int, user_id: int, trace_id: int) -> TraceDetailSchema:
        async with self._session_factory() as session:
            trace = await self._repo.find_trace(session, tenant_id, user_id, trace_id)
            if trace is None:
                raise BizError(CODE_NOT_FOUND)
            spans = await self._repo.list_trace_spans(session, tenant_id, trace_id)
        return TraceDetailSchema(trace=to_trace_schema(trace), spans=[to_span_schema(s) for s in spans])

    async def list_sandbox_files(self, tenant_id: int, user_id: int, session_id: int, rel_path: str = ".") -> list[dict[str, Any]]:
        await self._require_session(tenant_id, user_id, session_id)
        entries = await self._sandbox.list_files(SandboxScope(tenant_id, user_id, session_id), rel_path or ".")
        return [{"path": e.path, "is_dir": e.is_dir, "size": e.size, "mod_time": e.mod_time.isoformat()} for e in entries]

    async def read_sandbox_file(self, tenant_id: int, user_id: int, session_id: int, rel_path: str) -> dict[str, str]:
        await self._require_session(tenant_id, user_id, session_id)
        content = await self._sandbox.read_file(SandboxScope(tenant_id, user_id, session_id), rel_path)
        return {"content": content}

    async def exec_sandbox(self, tenant_id: int, user_id: int, session_id: int, req: SandboxExecReq) -> dict[str, Any]:
        await self._require_session(tenant_id, user_id, session_id)
        res = await self._sandbox.exec_command(
            SandboxScope(tenant_id, user_id, session_id), req.command, req.work_dir, float(req.timeout_seconds)
        )
        return {
            "exit_code": res.exit_code,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "stdout_truncated": res.stdout_truncated,
            "stderr_truncated": res.stderr_truncated,
            "execution_mode": res.execution_mode,
            "duration_ms": res.duration_ms,
            "status": res.status,
            "error_message": res.error_message,
        }

    async def list_sandbox_executions(self, tenant_id: int, user_id: int, session_id: int) -> list[SandboxExecutionSchema]:
        await self._require_session(tenant_id, user_id, session_id)
        async with self._session_factory() as session:
            items = await self._repo.list_sandbox_executions(session, tenant_id, session_id)
        return [to_sandbox_exec_schema(e) for e in items]

    async def reset_sandbox(self, tenant_id: int, user_id: int, session_id: int) -> None:
        await self._require_session(tenant_id, user_id, session_id)
        await self._sandbox.reset(SandboxScope(tenant_id, user_id, session_id))
        async with within_transaction(self._session_factory) as session:
            await self._repo.delete_sandbox_executions(session, tenant_id, session_id)

    async def get_collab_snapshot(self, tenant_id: int, user_id: int, session_id: int) -> CollabSnapshotSchema:
        await self._require_session(tenant_id, user_id, session_id)
        async with self._session_factory() as session:
            runs = await self._repo.list_collab_runs_by_session(session, tenant_id, session_id)
            msgs = await self._repo.list_collab_messages_by_session(session, tenant_id, session_id)
        return CollabSnapshotSchema(
            runs=[to_collab_run_schema(r) for r in runs],
            messages=[to_collab_msg_schema(m) for m in msgs],
        )

    async def interrupt_collab_run(self, tenant_id: int, user_id: int, session_id: int, run_id: str) -> None:
        await self._require_session(tenant_id, user_id, session_id)
        try:
            await self._collab.interrupt(tenant_id, user_id, session_id, run_id)
        except KeyError as exc:
            raise BizError(CODE_NOT_FOUND) from exc
        except RuntimeError as exc:
            raise BizError(CODE_COLLAB_INACTIVE, str(exc)) from exc

    async def run_stateless_agent_eval(
        self, tenant_id: int, user_id: int, kb_id: int, query: str, max_steps: int = 5
    ) -> dict[str, Any]:
        # 供离线三层评测直接驱动 Runtime 执行完整 RAG + Agent 轨迹
        started = time.monotonic()
        kbs = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id, [kb_id])
        kb_map = {kb.id: kb.name for kb in kbs}
        providers = await self._providers.resolve_providers(tenant_id)
        tools = build_agent_tools(
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=0,
            kb_map=kb_map,
            knowledge=self._knowledge,
            wiki=self._wiki,
            memories=self._memories,
            web_search=providers.web_search,
            sandbox=self._sandbox,
            collab=self._collab,
            recent_history=[],
            enable_web_search=False,
            enable_sandbox=False,
            enable_collaboration=False,
        )
        system_prompt = build_system_prompt(kb_names=list(kb_map.items()), memories=[])
        output = await self._runtime.execute(
            ExecInput(
                query=query,
                messages=[Message(role="system", content=system_prompt), Message(role="user", content=query)],
                chat=providers.chat,
                tools=tools,
                max_steps=max_steps,
                sink=NullEventSink(),
                max_total_tokens=self._max_total_tokens,
                max_wall_seconds=self._max_wall_seconds,
            )
        )
        called_tools = [s.data["tool_name"] for s in output.steps if s.type == "tool_call" and "tool_name" in s.data]
        contexts = [c.snippet for c in output.citations if c.snippet]
        return {
            "answer": output.answer,
            "contexts": contexts,
            "citations": output.citations,
            "called_tools": called_tools,
            "steps": output.iterations,
            "total_tokens": output.usage.total_tokens,
            "latency_ms": (time.monotonic() - started) * 1000.0,
        }

    def _make_child_executor(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        kb_map: dict[int, str],
        providers: ResolvedProviders,
        enable_web_search: bool,
    ):
        async def _run_child(task: ChildTask) -> ChildResult:
            child_tools = build_agent_tools(
                tenant_id=tenant_id,
                user_id=user_id,
                session_id=session_id,
                kb_map=kb_map,
                knowledge=self._knowledge,
                wiki=self._wiki,
                memories=self._memories,
                web_search=providers.web_search,
                sandbox=self._sandbox,
                collab=self._collab,
                recent_history=[],
                enable_web_search=enable_web_search,
                enable_sandbox=False,
                enable_collaboration=True,
                collab_scope=task.scope,
                is_child=True,
                child_name=task.task_name,
            )
            prompt = task.prompt
            if task.role:
                prompt = f"你的角色：{task.role}\n\n任务说明：\n{prompt}"
            if task.history:
                prompt = "过往协作上下文：\n" + "\n---\n".join(task.history) + f"\n\n当前指令：\n{prompt}"
            sys_prompt = build_system_prompt(kb_names=list(kb_map.items()), memories=[])
            out = await self._runtime.execute(
                ExecInput(
                    query=prompt,
                    messages=[Message(role="system", content=sys_prompt), Message(role="user", content=prompt)],
                    chat=providers.chat,
                    tools=child_tools,
                    max_steps=6,
                    sink=NullEventSink(),
                    max_total_tokens=self._max_total_tokens,
                    max_wall_seconds=self._max_wall_seconds,
                )
            )
            return ChildResult(
                summary=out.answer.strip(),
                iterations=out.iterations,
                prompt_tokens=out.usage.prompt_tokens,
                completion_tokens=out.usage.completion_tokens,
            )

        return _run_child

    async def _finish_completed_turn(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        user_msg_id: int,
        out: Any,
        duration_ms: int,
        sink: EventSink,
    ) -> None:
        assistant_msg_id = next_id()
        cit_dicts = [c.to_dict() for c in out.citations]
        step_dicts = [s.to_dict() for s in out.steps]
        span_models = [
            AgentTraceSpan(
                id=next_id(),
                tenant_id=tenant_id,
                trace_id=trace_id,
                session_id=session_id,
                seq=sp.seq,
                iteration=sp.iteration,
                span_type=sp.span_type,
                name=sp.name,
                input_data=sp.input_data,
                output_data=sp.output_data,
                prompt_tokens=sp.prompt_tokens,
                completion_tokens=sp.completion_tokens,
                duration_ms=sp.duration_ms,
                status=sp.status,
                error_message=sp.error_message,
            )
            for sp in out.spans
        ]

        async with within_transaction(self._session_factory) as session:
            await self._repo.create_message(
                session,
                ChatMessage(
                    id=assistant_msg_id,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    role="assistant",
                    content=out.answer,
                    citations=cit_dicts,
                    agent_steps=step_dicts,
                    trace_id=trace_id,
                    prompt_tokens=out.usage.prompt_tokens,
                    completion_tokens=out.usage.completion_tokens,
                ),
            )
            await self._repo.update_trace_fields(
                session,
                tenant_id,
                trace_id,
                {
                    "message_id": assistant_msg_id,
                    "final_answer": out.answer,
                    "status": "completed",
                    "step_count": out.iterations,
                    "prompt_tokens": out.usage.prompt_tokens,
                    "completion_tokens": out.usage.completion_tokens,
                    "total_tokens": out.usage.total_tokens,
                    "duration_ms": duration_ms,
                },
            )
            await self._repo.insert_trace_spans(session, span_models)

        try:
            await self._mq.publish(
                TOPIC_MEMORY_EXTRACT,
                MemoryExtractEvent(tenant_id=tenant_id, user_id=user_id, session_id=session_id, message_id=user_msg_id),
            )
        except Exception:
            logger.warning("投递长期记忆提炼事件失败: session_id=%s", session_id)

        await sink.emit(
            EVENT_DONE,
            {
                "message_id": str(assistant_msg_id),
                "trace_id": str(trace_id),
                "citations": cit_dicts,
                "usage": {
                    "prompt_tokens": out.usage.prompt_tokens,
                    "completion_tokens": out.usage.completion_tokens,
                    "total_tokens": out.usage.total_tokens,
                },
            },
        )

    async def _attach_mcp_tools(self, tenant_id: int, registry: ToolRegistry) -> list[str]:
        if self._mcp_clients is None:
            return []
        policy = await self._mcp_clients.resolve_mcp_client_policy(tenant_id)
        if not policy.enabled or not policy.servers:
            return []
        registered, errors = await register_mcp_tools(registry, self._mcp_manager, policy, tenant_id=tenant_id)
        for srv_name, err_msg in errors.items():
            logger.warning("发现外部 MCP 服务工具失败: tenant_id=%s server=%s err=%s", tenant_id, srv_name, err_msg)
        return registered

    async def _require_session(self, tenant_id: int, user_id: int, session_id: int) -> ChatSession:
        async with self._session_factory() as session:
            item = await self._repo.find_session(session, tenant_id, user_id, session_id)
            if item is None:
                raise BizError(CODE_SESSION_NOT_FOUND)
            return item
