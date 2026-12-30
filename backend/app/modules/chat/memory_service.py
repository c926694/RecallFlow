from datetime import datetime
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.common.snowflake import next_id
from app.common.text import search_text
from app.common.tx import within_transaction
from app.core.agent.memory.manager import (
    VALID_MEMORY_CATEGORIES,
    CandidateMemory,
    MemoryEvolutionManager,
    MemoryRecallConfig,
    MemoryRecord,
    score_and_select_memories,
)
from app.core.agent.types import Message
from app.infra.llm.resolver import ResolvedProviders
from app.modules.chat.models import UserMemory
from app.modules.chat.repository import Repository
from app.modules.chat.schemas import MemoryReq, MemorySchema, to_memory_schema
from app.transport.http.response import CODE_MEMORY_INVALID, CODE_NOT_FOUND, BizError


class ProviderResolverProtocol(Protocol):
    async def resolve_providers(self, tenant_id: int, override_embedding_model: str = "") -> ResolvedProviders: ...


class _MemoryStoreAdapter:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repo: Repository,
        providers: ProviderResolverProtocol,
    ) -> None:
        self._sf = session_factory
        self._repo = repo
        self._providers = providers

    async def search_active(
        self,
        tenant_id: int,
        user_id: int,
        query: str,
        top_k: int = 5,
        recall_config: MemoryRecallConfig | None = None,
        now: datetime | None = None,
    ) -> list[MemoryRecord]:
        p = await self._providers.resolve_providers(tenant_id)
        vec = (await p.embedding.embed([query], is_query=True))[0]
        candidate_limit = max(top_k * 4, 20)
        async with self._sf() as session:
            pairs = await self._repo.search_active_memories(
                session, tenant_id, user_id, vec, query, candidate_limit
            )
        raw_records = [
            MemoryRecord(
                id=m.id,
                category=m.category,
                topic=m.topic,
                content=m.content,
                status=m.status,
                superseded_by=m.superseded_by,
                version=m.version,
                score=score,
                relevance_score=score,
                updated_at=m.updated_at,
                created_at=m.created_at,
            )
            for m, score in pairs
        ]
        if recall_config is not None:
            return score_and_select_memories(raw_records, config=recall_config, now=now)
        # 默认供演化冲突检测使用：按相关性取 Top-K 且严格排除失效项
        return [r for r in raw_records if r.status == "active"][:top_k]

    async def has_exact_active(self, tenant_id: int, user_id: int, content: str) -> bool:
        async with self._sf() as session:
            return await self._repo.has_exact_active_memory(session, tenant_id, user_id, content)

    async def add_memory(self, tenant_id: int, user_id: int, session_id: int, candidate: CandidateMemory) -> int:
        p = await self._providers.resolve_providers(tenant_id)
        vec = (await p.embedding.embed([candidate.content], is_query=False))[0]
        new_id = next_id()
        async with within_transaction(self._sf) as session:
            await self._repo.create_memory(
                session,
                UserMemory(
                    id=new_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    category=candidate.category,
                    topic=candidate.topic or candidate.content[:20],
                    content=candidate.content,
                    source_session_id=session_id,
                    confirmed=True,
                    status="active",
                    superseded_by=0,
                    version=1,
                    embedding=vec,
                ),
                search_text(f"{candidate.topic} {candidate.content}"),
            )
        return new_id

    async def update_memory(self, tenant_id: int, user_id: int, memory_id: int, topic: str, content: str) -> None:
        p = await self._providers.resolve_providers(tenant_id)
        vec = (await p.embedding.embed([content], is_query=False))[0]
        async with within_transaction(self._sf) as session:
            old = await self._repo.find_memory(session, tenant_id, user_id, memory_id)
            if old is None:
                return
            await self._repo.update_memory_fields(
                session,
                tenant_id,
                user_id,
                memory_id,
                {"topic": topic or old.topic, "content": content, "version": old.version + 1, "embedding": vec},
                tsv_text=search_text(f"{topic or old.topic} {content}"),
            )

    async def invalidate_and_replace(
        self, tenant_id: int, user_id: int, session_id: int, old_memory_id: int, candidate: CandidateMemory
    ) -> int:
        p = await self._providers.resolve_providers(tenant_id)
        vec = (await p.embedding.embed([candidate.content], is_query=False))[0]
        new_id = next_id()
        async with within_transaction(self._sf) as session:
            await self._repo.create_memory(
                session,
                UserMemory(
                    id=new_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    category=candidate.category,
                    topic=candidate.topic or candidate.content[:20],
                    content=candidate.content,
                    source_session_id=session_id,
                    confirmed=True,
                    status="active",
                    superseded_by=0,
                    version=1,
                    embedding=vec,
                ),
                search_text(f"{candidate.topic} {candidate.content}"),
            )
            await self._repo.update_memory_fields(
                session,
                tenant_id,
                user_id,
                old_memory_id,
                {"status": "invalidated", "superseded_by": new_id},
            )
        return new_id


class MemoryService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repo: Repository,
        providers: ProviderResolverProtocol,
        recall_config: MemoryRecallConfig | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._repo = repo
        self._providers = providers
        self._recall_config = recall_config or MemoryRecallConfig()
        self._store = _MemoryStoreAdapter(session_factory, repo, providers)
        self._evolution = MemoryEvolutionManager(self._store)

    async def list_memories(
        self, tenant_id: int, user_id: int, category: str = "", query: str = "", status: str = "active"
    ) -> list[MemorySchema]:
        async with self._session_factory() as session:
            items = await self._repo.list_memories(session, tenant_id, user_id, category=category, query=query, status=status)
        return [to_memory_schema(m) for m in items]

    async def create_memory(
        self, tenant_id: int, user_id: int, req: MemoryReq, source_session_id: int = 0
    ) -> MemorySchema:
        if req.category not in VALID_MEMORY_CATEGORIES:
            raise BizError(CODE_MEMORY_INVALID)
        p = await self._providers.resolve_providers(tenant_id)
        vec = (await p.embedding.embed([req.content.strip()], is_query=False))[0]
        async with within_transaction(self._session_factory) as session:
            item = await self._repo.create_memory(
                session,
                UserMemory(
                    id=next_id(),
                    tenant_id=tenant_id,
                    user_id=user_id,
                    category=req.category,
                    topic=req.topic.strip(),
                    content=req.content.strip(),
                    source_session_id=source_session_id,
                    confirmed=True,
                    status="active",
                    superseded_by=0,
                    version=1,
                    embedding=vec,
                ),
                search_text(f"{req.topic.strip()} {req.content.strip()}"),
            )
        return to_memory_schema(item)

    async def update_memory(self, tenant_id: int, user_id: int, memory_id: int, req: MemoryReq) -> MemorySchema:
        p = await self._providers.resolve_providers(tenant_id)
        vec = (await p.embedding.embed([req.content.strip()], is_query=False))[0]
        async with within_transaction(self._session_factory) as session:
            old = await self._repo.find_memory(session, tenant_id, user_id, memory_id)
            if old is None:
                raise BizError(CODE_NOT_FOUND)
            await self._repo.update_memory_fields(
                session,
                tenant_id,
                user_id,
                memory_id,
                {
                    "category": req.category,
                    "topic": req.topic.strip(),
                    "content": req.content.strip(),
                    "version": old.version + 1,
                    "embedding": vec,
                },
                tsv_text=search_text(f"{req.topic.strip()} {req.content.strip()}"),
            )
            updated = await self._repo.find_memory(session, tenant_id, user_id, memory_id)
        return to_memory_schema(updated)

    async def restore_memory(self, tenant_id: int, user_id: int, memory_id: int) -> MemorySchema:
        # 将冲突失效的历史记忆恢复为有效状态，支持版本回滚
        async with within_transaction(self._session_factory) as session:
            old = await self._repo.find_memory(session, tenant_id, user_id, memory_id)
            if old is None:
                raise BizError(CODE_NOT_FOUND)
            await self._repo.update_memory_fields(
                session, tenant_id, user_id, memory_id, {"status": "active", "superseded_by": 0}
            )
            restored = await self._repo.find_memory(session, tenant_id, user_id, memory_id)
        return to_memory_schema(restored)

    async def delete_memory(self, tenant_id: int, user_id: int, memory_id: int) -> None:
        async with within_transaction(self._session_factory) as session:
            deleted = await self._repo.delete_memory(session, tenant_id, user_id, memory_id)
            if deleted == 0:
                raise BizError(CODE_NOT_FOUND)

    async def search_active(
        self,
        tenant_id: int,
        user_id: int,
        query: str,
        top_k: int = 5,
        max_budget_tokens: int = 0,
        max_budget_chars: int = 0,
        now: datetime | None = None,
    ) -> list[MemoryRecord]:
        cfg = MemoryRecallConfig(
            half_life_days=self._recall_config.half_life_days,
            relevance_weight=self._recall_config.relevance_weight,
            recency_weight=self._recall_config.recency_weight,
            min_relevance_score=self._recall_config.min_relevance_score,
            max_items=top_k,
            max_budget_tokens=max_budget_tokens,
            max_budget_chars=max_budget_chars,
        )
        return await self._store.search_active(tenant_id, user_id, query, top_k=top_k, recall_config=cfg, now=now)

    async def recall_for_prompt(
        self,
        tenant_id: int,
        user_id: int,
        query: str,
        now: datetime | None = None,
    ) -> list[MemoryRecord]:
        # 结合相关性与时间衰减召回有效记忆，并严格限制注入 Token 与字符预算
        return await self._store.search_active(
            tenant_id,
            user_id,
            query,
            top_k=self._recall_config.max_items,
            recall_config=self._recall_config,
            now=now,
        )

    async def extract_and_evolve_session(
        self, tenant_id: int, user_id: int, session_id: int, message_id: int = 0
    ) -> list[dict[str, Any]]:
        # 1. 加载会话对话记录并筛选待提炼片段
        async with self._session_factory() as session:
            chat_session = await self._repo.find_session(session, tenant_id, user_id, session_id)
            if chat_session is None:
                return []
            msgs = await self._repo.list_messages(session, tenant_id, session_id)

        if message_id > 0:
            idx = next((i for i, m in enumerate(msgs) if m.id == message_id), -1)
            if idx < 0:
                return []
            msgs = msgs[max(0, idx - 2) : idx + 1]

        conversation = [Message(role=m.role, content=m.content) for m in msgs if m.role in {"user", "assistant"}]
        if not conversation:
            return []

        # 2. 提炼候选记忆并执行语义冲突检测与四类演化动作
        providers = await self._providers.resolve_providers(tenant_id)
        candidates = await self._evolution.extract_candidates(
            conversation, chat=providers.chat, chat_configured=providers.chat_configured
        )
        if not candidates:
            return []
        return await self._evolution.evolve(
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            candidates=candidates,
            chat=providers.chat,
            chat_configured=providers.chat_configured,
        )
