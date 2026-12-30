from datetime import datetime, timezone
from typing import Any, Protocol

from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.common.text import extract_keyword_query_terms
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
    UserMemory,
)


class Repository(Protocol):
    # 创建对话会话记录
    async def create_session(self, session: AsyncSession, item: ChatSession) -> ChatSession: ...

    # 查询用户的全部对话会话列表
    async def list_sessions(self, session: AsyncSession, tenant_id: int, user_id: int) -> list[ChatSession]: ...

    # 查询单个归属当前用户的会话
    async def find_session(self, session: AsyncSession, tenant_id: int, user_id: int, session_id: int) -> ChatSession | None: ...

    # 更新会话标题、知识库绑定或压缩摘要字段
    async def update_session_fields(self, session: AsyncSession, tenant_id: int, session_id: int, values: dict[str, Any]) -> int: ...

    # 删除会话记录
    async def delete_session(self, session: AsyncSession, tenant_id: int, user_id: int, session_id: int) -> int: ...

    # 插入对话消息记录
    async def create_message(self, session: AsyncSession, msg: ChatMessage) -> ChatMessage: ...

    # 按时间升序查询会话历史消息，可从压缩边界之后读取或限制只取最近几条
    async def list_messages(
        self, session: AsyncSession, tenant_id: int, session_id: int, after_id: int = 0, limit: int = 0
    ) -> list[ChatMessage]: ...

    # 删除会话下全部消息
    async def delete_messages_by_session(self, session: AsyncSession, tenant_id: int, session_id: int) -> None: ...

    # 插入 Agent 检查点记录
    async def create_checkpoint(self, session: AsyncSession, cp: AgentCheckpoint) -> AgentCheckpoint: ...

    # 按审批单标识查询暂停中的检查点
    async def find_checkpoint_by_approval(self, session: AsyncSession, tenant_id: int, approval_id: int) -> AgentCheckpoint | None: ...

    # 更新检查点状态，可要求当前状态与预期一致，返回受影响行数
    async def update_checkpoint_status(
        self, session: AsyncSession, tenant_id: int, checkpoint_id: int, status: str, expected_status: str = ""
    ) -> int: ...

    # 创建人工审批单记录
    async def create_approval(self, session: AsyncSession, approval: AgentApproval) -> AgentApproval: ...

    # 绑定检查点标识到审批单
    async def bind_approval_checkpoint(self, session: AsyncSession, tenant_id: int, approval_id: int, checkpoint_id: int) -> None: ...

    # 列出当前用户的审批单列表
    async def list_approvals(self, session: AsyncSession, tenant_id: int, user_id: int, status: str = "") -> list[AgentApproval]: ...

    # 查询会话当前待处理的最新审批单
    async def find_pending_approval_by_session(self, session: AsyncSession, tenant_id: int, user_id: int, session_id: int) -> AgentApproval | None: ...

    # 按主键查询单个审批单
    async def find_approval(self, session: AsyncSession, tenant_id: int, user_id: int, approval_id: int) -> AgentApproval | None: ...

    # 按条件原子更新 pending 审批单为终态，返回受影响行数
    async def resolve_pending_approval(
        self,
        session: AsyncSession,
        tenant_id: int,
        user_id: int,
        approval_id: int,
        status: str,
        decision: str,
        note: str,
        edited_args: dict[str, Any] | None,
    ) -> int: ...

    # 插入长期记忆条目
    async def create_memory(self, session: AsyncSession, mem: UserMemory, tsv_text: str) -> UserMemory: ...

    # 列出用户长期记忆（支持分类、状态与关键词筛选）
    async def list_memories(
        self, session: AsyncSession, tenant_id: int, user_id: int, category: str = "", query: str = "", status: str = "active"
    ) -> list[UserMemory]: ...

    # 按主键查询单条记忆
    async def find_memory(self, session: AsyncSession, tenant_id: int, user_id: int, memory_id: int) -> UserMemory | None: ...

    # 检查是否存在完全相同的有效记忆正文
    async def has_exact_active_memory(self, session: AsyncSession, tenant_id: int, user_id: int, content: str) -> bool: ...

    # 更新长期记忆正文、分类、向量与版本号
    async def update_memory_fields(
        self,
        session: AsyncSession,
        tenant_id: int,
        user_id: int,
        memory_id: int,
        values: dict[str, Any],
        tsv_text: str | None = None,
    ) -> int: ...

    # 删除长期记忆记录
    async def delete_memory(self, session: AsyncSession, tenant_id: int, user_id: int, memory_id: int) -> int: ...

    # 向量与全文混合召回用户的有效长期记忆
    async def search_active_memories(
        self, session: AsyncSession, tenant_id: int, user_id: int, vector: list[float], query_text: str, limit: int
    ) -> list[tuple[UserMemory, float]]: ...

    # 创建全链路追踪主记录
    async def create_trace(self, session: AsyncSession, trace: AgentTrace) -> AgentTrace: ...

    # 更新全链路追踪主记录
    async def update_trace_fields(self, session: AsyncSession, tenant_id: int, trace_id: int, values: dict[str, Any]) -> None: ...

    # 批量插入追踪步骤记录
    async def insert_trace_spans(self, session: AsyncSession, spans: list[AgentTraceSpan]) -> None: ...

    # 查询全链路追踪列表
    async def list_traces(self, session: AsyncSession, tenant_id: int, user_id: int, session_id: int = 0) -> list[AgentTrace]: ...

    # 查询单条追踪主记录
    async def find_trace(self, session: AsyncSession, tenant_id: int, user_id: int, trace_id: int) -> AgentTrace | None: ...

    # 查询追踪关联的全部有序步骤记录
    async def list_trace_spans(self, session: AsyncSession, tenant_id: int, trace_id: int) -> list[AgentTraceSpan]: ...

    # 插入沙箱执行审计记录
    async def create_sandbox_execution(self, session: AsyncSession, item: SandboxExecution) -> SandboxExecution: ...

    # 列出指定会话的沙箱执行审计记录
    async def list_sandbox_executions(self, session: AsyncSession, tenant_id: int, session_id: int, limit: int = 50) -> list[SandboxExecution]: ...

    # 删除指定会话的沙箱执行审计记录
    async def delete_sandbox_executions(self, session: AsyncSession, tenant_id: int, session_id: int) -> None: ...

    # 创建协作子任务运行记录
    async def create_collab_run(self, session: AsyncSession, run: AgentCollabRun) -> AgentCollabRun: ...

    # 更新协作子任务运行状态与统计
    async def update_collab_run(self, session: AsyncSession, run: AgentCollabRun) -> None: ...

    # 按分组查询协作子任务
    async def list_collab_runs_by_group(self, session: AsyncSession, tenant_id: int, group_id: str) -> list[AgentCollabRun]: ...

    # 按会话查询协作子任务
    async def list_collab_runs_by_session(self, session: AsyncSession, tenant_id: int, session_id: int) -> list[AgentCollabRun]: ...

    # 写入协作信箱消息
    async def create_collab_message(self, session: AsyncSession, msg: AgentCollabMessage) -> AgentCollabMessage: ...

    # 按分组查询协作信箱消息
    async def list_collab_messages_by_group(self, session: AsyncSession, tenant_id: int, group_id: str) -> list[AgentCollabMessage]: ...

    # 按会话查询协作信箱消息
    async def list_collab_messages_by_session(self, session: AsyncSession, tenant_id: int, session_id: int) -> list[AgentCollabMessage]: ...

    # 消费指定成员尚未读取的协作信箱消息
    async def consume_collab_messages(self, session: AsyncSession, tenant_id: int, group_id: str, to_member: str) -> list[AgentCollabMessage]: ...


class SQLRepository:
    # 创建对话会话记录
    async def create_session(self, session: AsyncSession, item: ChatSession) -> ChatSession:
        session.add(item)
        await session.flush()
        return item

    # 查询用户的全部对话会话列表
    async def list_sessions(self, session: AsyncSession, tenant_id: int, user_id: int) -> list[ChatSession]:
        stmt = (
            select(ChatSession)
            .where(ChatSession.tenant_id == tenant_id, ChatSession.user_id == user_id)
            .order_by(ChatSession.updated_at.desc(), ChatSession.id.desc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 查询单个归属当前用户的会话
    async def find_session(
        self, session: AsyncSession, tenant_id: int, user_id: int, session_id: int
    ) -> ChatSession | None:
        stmt = select(ChatSession).where(
            ChatSession.tenant_id == tenant_id, ChatSession.user_id == user_id, ChatSession.id == session_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 更新会话标题、知识库绑定或压缩摘要字段
    async def update_session_fields(
        self, session: AsyncSession, tenant_id: int, session_id: int, values: dict[str, Any]
    ) -> int:
        payload = dict(values)
        payload["updated_at"] = datetime.now(timezone.utc)
        stmt = update(ChatSession).where(ChatSession.tenant_id == tenant_id, ChatSession.id == session_id).values(**payload)
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 删除会话记录
    async def delete_session(self, session: AsyncSession, tenant_id: int, user_id: int, session_id: int) -> int:
        stmt = delete(ChatSession).where(
            ChatSession.tenant_id == tenant_id, ChatSession.user_id == user_id, ChatSession.id == session_id
        )
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 插入对话消息记录
    async def create_message(self, session: AsyncSession, msg: ChatMessage) -> ChatMessage:
        session.add(msg)
        await session.flush()
        return msg

    # 按时间升序查询会话历史消息，可从压缩边界之后读取或限制只取最近几条
    async def list_messages(
        self, session: AsyncSession, tenant_id: int, session_id: int, after_id: int = 0, limit: int = 0
    ) -> list[ChatMessage]:
        stmt = select(ChatMessage).where(ChatMessage.tenant_id == tenant_id, ChatMessage.session_id == session_id)
        if after_id > 0:
            stmt = stmt.where(ChatMessage.id > after_id)
        if limit > 0:
            stmt = stmt.order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc()).limit(limit)
            return list(reversed((await session.execute(stmt)).scalars().all()))
        stmt = stmt.order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        return list((await session.execute(stmt)).scalars().all())

    # 删除会话下全部消息
    async def delete_messages_by_session(self, session: AsyncSession, tenant_id: int, session_id: int) -> None:
        await session.execute(
            delete(ChatMessage).where(ChatMessage.tenant_id == tenant_id, ChatMessage.session_id == session_id)
        )

    # 插入 Agent 检查点记录
    async def create_checkpoint(self, session: AsyncSession, cp: AgentCheckpoint) -> AgentCheckpoint:
        session.add(cp)
        await session.flush()
        return cp

    # 按审批单标识查询暂停中的检查点
    async def find_checkpoint_by_approval(
        self, session: AsyncSession, tenant_id: int, approval_id: int
    ) -> AgentCheckpoint | None:
        stmt = select(AgentCheckpoint).where(
            AgentCheckpoint.tenant_id == tenant_id,
            AgentCheckpoint.approval_id == approval_id,
            AgentCheckpoint.status == "paused",
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 更新检查点状态，可要求当前状态与预期一致，返回受影响行数
    async def update_checkpoint_status(
        self, session: AsyncSession, tenant_id: int, checkpoint_id: int, status: str, expected_status: str = ""
    ) -> int:
        stmt = (
            update(AgentCheckpoint)
            .where(AgentCheckpoint.tenant_id == tenant_id, AgentCheckpoint.id == checkpoint_id)
            .values(status=status, updated_at=datetime.now(timezone.utc))
        )
        if expected_status:
            stmt = stmt.where(AgentCheckpoint.status == expected_status)
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 创建人工审批单记录
    async def create_approval(self, session: AsyncSession, approval: AgentApproval) -> AgentApproval:
        session.add(approval)
        await session.flush()
        return approval

    # 绑定检查点标识到审批单
    async def bind_approval_checkpoint(
        self, session: AsyncSession, tenant_id: int, approval_id: int, checkpoint_id: int
    ) -> None:
        stmt = (
            update(AgentApproval)
            .where(AgentApproval.tenant_id == tenant_id, AgentApproval.id == approval_id)
            .values(checkpoint_id=checkpoint_id)
        )
        await session.execute(stmt)

    # 列出当前用户的审批单列表
    async def list_approvals(
        self, session: AsyncSession, tenant_id: int, user_id: int, status: str = ""
    ) -> list[AgentApproval]:
        stmt = select(AgentApproval).where(AgentApproval.tenant_id == tenant_id, AgentApproval.user_id == user_id)
        if status:
            stmt = stmt.where(AgentApproval.status == status)
        stmt = stmt.order_by(AgentApproval.created_at.desc(), AgentApproval.id.desc())
        return list((await session.execute(stmt)).scalars().all())

    # 查询会话当前待处理的最新审批单
    async def find_pending_approval_by_session(
        self, session: AsyncSession, tenant_id: int, user_id: int, session_id: int
    ) -> AgentApproval | None:
        stmt = (
            select(AgentApproval)
            .where(
                AgentApproval.tenant_id == tenant_id,
                AgentApproval.user_id == user_id,
                AgentApproval.session_id == session_id,
                AgentApproval.status == "pending",
            )
            .order_by(AgentApproval.created_at.desc())
            .limit(1)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 按主键查询单个审批单
    async def find_approval(
        self, session: AsyncSession, tenant_id: int, user_id: int, approval_id: int
    ) -> AgentApproval | None:
        stmt = select(AgentApproval).where(
            AgentApproval.tenant_id == tenant_id, AgentApproval.user_id == user_id, AgentApproval.id == approval_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 按条件原子更新 pending 审批单为终态，返回受影响行数
    async def resolve_pending_approval(
        self,
        session: AsyncSession,
        tenant_id: int,
        user_id: int,
        approval_id: int,
        status: str,
        decision: str,
        note: str,
        edited_args: dict[str, Any] | None,
    ) -> int:
        stmt = (
            update(AgentApproval)
            .where(
                AgentApproval.tenant_id == tenant_id,
                AgentApproval.user_id == user_id,
                AgentApproval.id == approval_id,
                AgentApproval.status == "pending",
            )
            .values(
                status=status,
                decision=decision,
                decision_note=note,
                edited_args=edited_args,
                resolved_by=user_id,
                resolved_at=datetime.now(timezone.utc),
            )
        )
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 插入长期记忆条目
    async def create_memory(self, session: AsyncSession, mem: UserMemory, tsv_text: str) -> UserMemory:
        mem.tsv = func.to_tsvector("simple", tsv_text)
        session.add(mem)
        await session.flush()
        return mem

    # 列出用户长期记忆（支持分类、状态与关键词筛选）
    async def list_memories(
        self,
        session: AsyncSession,
        tenant_id: int,
        user_id: int,
        category: str = "",
        query: str = "",
        status: str = "active",
    ) -> list[UserMemory]:
        stmt = select(UserMemory).where(UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id)
        if status and status != "all":
            stmt = stmt.where(UserMemory.status == status)
        if category and category != "all":
            stmt = stmt.where(UserMemory.category == category)
        if query.strip():
            like = f"%{query.strip()}%"
            stmt = stmt.where(or_(UserMemory.topic.ilike(like), UserMemory.content.ilike(like)))
        stmt = stmt.order_by(UserMemory.updated_at.desc(), UserMemory.id.desc())
        return list((await session.execute(stmt)).scalars().all())

    # 按主键查询单条记忆
    async def find_memory(
        self, session: AsyncSession, tenant_id: int, user_id: int, memory_id: int
    ) -> UserMemory | None:
        stmt = select(UserMemory).where(
            UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id, UserMemory.id == memory_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 检查是否存在完全相同的有效记忆正文
    async def has_exact_active_memory(
        self, session: AsyncSession, tenant_id: int, user_id: int, content: str
    ) -> bool:
        stmt = (
            select(UserMemory.id)
            .where(
                UserMemory.tenant_id == tenant_id,
                UserMemory.user_id == user_id,
                UserMemory.status == "active",
                func.lower(UserMemory.content) == content.lower(),
            )
            .limit(1)
        )
        return (await session.execute(stmt)).scalar_one_or_none() is not None

    # 更新长期记忆正文、分类、向量与版本号
    async def update_memory_fields(
        self,
        session: AsyncSession,
        tenant_id: int,
        user_id: int,
        memory_id: int,
        values: dict[str, Any],
        tsv_text: str | None = None,
    ) -> int:
        payload = dict(values)
        payload["updated_at"] = datetime.now(timezone.utc)
        if tsv_text is not None:
            payload["tsv"] = func.to_tsvector("simple", tsv_text)
        stmt = (
            update(UserMemory)
            .where(UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id, UserMemory.id == memory_id)
            .values(**payload)
        )
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 删除长期记忆记录
    async def delete_memory(self, session: AsyncSession, tenant_id: int, user_id: int, memory_id: int) -> int:
        stmt = delete(UserMemory).where(
            UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id, UserMemory.id == memory_id
        )
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 向量与全文混合召回用户的有效长期记忆
    async def search_active_memories(
        self, session: AsyncSession, tenant_id: int, user_id: int, vector: list[float], query_text: str, limit: int
    ) -> list[tuple[UserMemory, float]]:
        vec_literal = "[" + ",".join(f"{v:.6f}" for v in vector) + "]"
        tsq = " | ".join(extract_keyword_query_terms(query_text)) or None
        sql = text(
            """
            SELECT id,
                   (0.7 * COALESCE(1.0 - (embedding <=> CAST(:vec AS vector)), 0.0)
                    + 0.3 * LEAST(1.0, COALESCE(ts_rank_cd(tsv, to_tsquery('simple', :tsq), 1)::float8, 0.0))) AS score
            FROM user_memories
            WHERE tenant_id = :tenant_id
              AND user_id = :user_id
              AND status = 'active'
              AND confirmed = TRUE
              AND embedding IS NOT NULL
            ORDER BY score DESC, updated_at DESC
            LIMIT :limit
            """
        )
        rows = (
            await session.execute(
                sql, {"tenant_id": tenant_id, "user_id": user_id, "vec": vec_literal, "tsq": tsq, "limit": limit}
            )
        ).mappings().all()
        if not rows:
            return []
        ids = [int(r["id"]) for r in rows]
        score_map = {int(r["id"]): float(r["score"] or 0.0) for r in rows}
        stmt = select(UserMemory).where(
            UserMemory.tenant_id == tenant_id,
            UserMemory.user_id == user_id,
            UserMemory.status == "active",
            UserMemory.confirmed.is_(True),
            UserMemory.id.in_(ids),
        )
        items = {m.id: m for m in (await session.execute(stmt)).scalars().all()}
        return [(items[mid], score_map[mid]) for mid in ids if mid in items]

    # 创建全链路追踪主记录
    async def create_trace(self, session: AsyncSession, trace: AgentTrace) -> AgentTrace:
        session.add(trace)
        await session.flush()
        return trace

    # 更新全链路追踪主记录
    async def update_trace_fields(
        self, session: AsyncSession, tenant_id: int, trace_id: int, values: dict[str, Any]
    ) -> None:
        stmt = update(AgentTrace).where(AgentTrace.tenant_id == tenant_id, AgentTrace.id == trace_id).values(**values)
        await session.execute(stmt)

    # 批量插入追踪步骤记录
    async def insert_trace_spans(self, session: AsyncSession, spans: list[AgentTraceSpan]) -> None:
        if not spans:
            return
        session.add_all(spans)
        await session.flush()

    # 查询全链路追踪列表
    async def list_traces(
        self, session: AsyncSession, tenant_id: int, user_id: int, session_id: int = 0
    ) -> list[AgentTrace]:
        stmt = select(AgentTrace).where(AgentTrace.tenant_id == tenant_id, AgentTrace.user_id == user_id)
        if session_id > 0:
            stmt = stmt.where(AgentTrace.session_id == session_id)
        stmt = stmt.order_by(AgentTrace.created_at.desc(), AgentTrace.id.desc()).limit(100)
        return list((await session.execute(stmt)).scalars().all())

    # 查询单条追踪主记录
    async def find_trace(
        self, session: AsyncSession, tenant_id: int, user_id: int, trace_id: int
    ) -> AgentTrace | None:
        stmt = select(AgentTrace).where(
            AgentTrace.tenant_id == tenant_id, AgentTrace.user_id == user_id, AgentTrace.id == trace_id
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 查询追踪关联的全部有序步骤记录
    async def list_trace_spans(self, session: AsyncSession, tenant_id: int, trace_id: int) -> list[AgentTraceSpan]:
        stmt = (
            select(AgentTraceSpan)
            .where(AgentTraceSpan.tenant_id == tenant_id, AgentTraceSpan.trace_id == trace_id)
            .order_by(AgentTraceSpan.seq.asc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 插入沙箱执行审计记录
    async def create_sandbox_execution(self, session: AsyncSession, item: SandboxExecution) -> SandboxExecution:
        session.add(item)
        await session.flush()
        return item

    # 列出指定会话的沙箱执行审计记录
    async def list_sandbox_executions(
        self, session: AsyncSession, tenant_id: int, session_id: int, limit: int = 50
    ) -> list[SandboxExecution]:
        stmt = (
            select(SandboxExecution)
            .where(SandboxExecution.tenant_id == tenant_id, SandboxExecution.session_id == session_id)
            .order_by(SandboxExecution.created_at.desc())
            .limit(limit)
        )
        return list((await session.execute(stmt)).scalars().all())

    # 删除指定会话的沙箱执行审计记录
    async def delete_sandbox_executions(self, session: AsyncSession, tenant_id: int, session_id: int) -> None:
        await session.execute(
            delete(SandboxExecution).where(
                SandboxExecution.tenant_id == tenant_id, SandboxExecution.session_id == session_id
            )
        )

    # 创建协作子任务运行记录
    async def create_collab_run(self, session: AsyncSession, run: AgentCollabRun) -> AgentCollabRun:
        session.add(run)
        await session.flush()
        return run

    # 更新协作子任务运行状态与统计
    async def update_collab_run(self, session: AsyncSession, run: AgentCollabRun) -> None:
        stmt = (
            update(AgentCollabRun)
            .where(AgentCollabRun.tenant_id == run.tenant_id, AgentCollabRun.id == run.id)
            .values(
                status=run.status,
                result_summary=run.result_summary,
                error_message=run.error_message,
                iterations=run.iterations,
                prompt_tokens=run.prompt_tokens,
                completion_tokens=run.completion_tokens,
                duration_ms=run.duration_ms,
                updated_at=datetime.now(timezone.utc),
            )
        )
        await session.execute(stmt)

    # 按分组查询协作子任务
    async def list_collab_runs_by_group(self, session: AsyncSession, tenant_id: int, group_id: str) -> list[AgentCollabRun]:
        stmt = (
            select(AgentCollabRun)
            .where(AgentCollabRun.tenant_id == tenant_id, AgentCollabRun.group_id == group_id)
            .order_by(AgentCollabRun.created_at.asc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 按会话查询协作子任务
    async def list_collab_runs_by_session(self, session: AsyncSession, tenant_id: int, session_id: int) -> list[AgentCollabRun]:
        stmt = (
            select(AgentCollabRun)
            .where(AgentCollabRun.tenant_id == tenant_id, AgentCollabRun.parent_session_id == session_id)
            .order_by(AgentCollabRun.created_at.desc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 写入协作信箱消息
    async def create_collab_message(self, session: AsyncSession, msg: AgentCollabMessage) -> AgentCollabMessage:
        session.add(msg)
        await session.flush()
        return msg

    # 按分组查询协作信箱消息
    async def list_collab_messages_by_group(
        self, session: AsyncSession, tenant_id: int, group_id: str
    ) -> list[AgentCollabMessage]:
        stmt = (
            select(AgentCollabMessage)
            .where(AgentCollabMessage.tenant_id == tenant_id, AgentCollabMessage.group_id == group_id)
            .order_by(AgentCollabMessage.created_at.asc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 按会话查询协作信箱消息
    async def list_collab_messages_by_session(
        self, session: AsyncSession, tenant_id: int, session_id: int
    ) -> list[AgentCollabMessage]:
        stmt = (
            select(AgentCollabMessage)
            .where(AgentCollabMessage.tenant_id == tenant_id, AgentCollabMessage.parent_session_id == session_id)
            .order_by(AgentCollabMessage.created_at.asc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 消费指定成员尚未读取的协作信箱消息
    async def consume_collab_messages(
        self, session: AsyncSession, tenant_id: int, group_id: str, to_member: str
    ) -> list[AgentCollabMessage]:
        stmt = (
            select(AgentCollabMessage)
            .where(
                AgentCollabMessage.tenant_id == tenant_id,
                AgentCollabMessage.group_id == group_id,
                AgentCollabMessage.to_member == to_member,
                AgentCollabMessage.consumed.is_(False),
            )
            .order_by(AgentCollabMessage.created_at.asc())
        )
        msgs = list((await session.execute(stmt)).scalars().all())
        if msgs:
            ids = [m.id for m in msgs]
            await session.execute(update(AgentCollabMessage).where(AgentCollabMessage.id.in_(ids)).values(consumed=True))
        return msgs
