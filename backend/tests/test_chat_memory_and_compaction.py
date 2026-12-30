import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.common.snowflake import next_id
from app.core.agent.context.compactor import CompactionSettings, ContextCompactor
from app.core.agent.memory.manager import CandidateMemory, MemoryAction, MemoryEvolutionManager, MemoryRecord
from app.core.agent.model.provider import ChatRequest
from app.core.agent.types import Message
from app.modules.chat.models import ChatMessage, ChatSession, UserMemory
from app.modules.chat.repository import SQLRepository
from app.modules.chat.service import _SessionStoreAdapter


@pytest.mark.asyncio
async def test_memory_keywords_boost_partial_matches_in_postgres(client: httpx.AsyncClient) -> None:
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    repo = SQLRepository()
    tenant_id, user_id, outsider, foreign_tenant = (next_id() for _ in range(4))
    vector = [1.0] + [0.0] * 383
    matching_id, fallback_id = next_id(), next_id()
    query = "What kestrel checklist applies to underwater acoustic calibration?"

    async with container.session_factory() as session:
        for memory_id, tenant, owner, keywords in (
            (matching_id, tenant_id, user_id, "kestrel checklist"),
            (fallback_id, tenant_id, user_id, "billing currency"),
            (next_id(), tenant_id, outsider, query),
            (next_id(), foreign_tenant, user_id, query),
        ):
            await repo.create_memory(
                session,
                UserMemory(id=memory_id, tenant_id=tenant, user_id=owner, content=keywords, embedding=vector),
                keywords.lower(),
            )

        rows = await repo.search_active_memories(session, tenant_id, user_id, vector, query, 20)
        assert [record.id for record, _ in rows] == [matching_id, fallback_id]
        assert rows[0][1] > rows[1][1] == pytest.approx(0.7)
        assert await session.scalar(
            text("SELECT tsv @@ plainto_tsquery('simple', :query) FROM user_memories WHERE id = :id"),
            {"query": query, "id": matching_id},
        ) is False
        vector_only = await repo.search_active_memories(session, tenant_id, user_id, vector, "?!", 20)
        assert {record.id for record, _ in vector_only} == {matching_id, fallback_id}
        assert all(score == pytest.approx(0.7) for _, score in vector_only)
        assert await session.scalar(text("SELECT to_regclass('idx_memories_embedding')")) is None


@pytest.mark.parametrize(
    ("category", "original", "candidate", "expected"),
    [
        ("fact", "档案库采用 OpenSearch", "档案库采用 OpenSearch。", MemoryAction.NOOP),
        ("habit", "周四维护显微镜", "周四下午维护显微镜", MemoryAction.UPDATE),
        ("profile", "我现在住在厦门", "我现在住在太原", MemoryAction.INVALIDATE),
        ("fact", "温室使用 LoRaWAN 传感器", "我喜欢周末制作陶器", MemoryAction.ADD),
    ],
)
@pytest.mark.asyncio
async def test_memory_evolution_offline_held_out_cases(
    category: str, original: str, candidate: str, expected: MemoryAction
) -> None:
    manager = MemoryEvolutionManager(None)  # type: ignore[arg-type]
    decision = await manager.decide_evolution(
        CandidateMemory(category=category, topic="", content=candidate),
        [MemoryRecord(id=1, category=category, topic="", content=original)],
    )
    assert decision.action == expected, decision.reason
    if expected in {MemoryAction.UPDATE, MemoryAction.INVALIDATE}:
        assert decision.target_id == 1


@pytest.mark.asyncio
async def test_load_context_uses_sql_message_boundary(client: httpx.AsyncClient) -> None:
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    repo = SQLRepository()
    tenant_id, user_id, session_id, before, boundary, after = (next_id() for _ in range(6))
    async with container.engine.begin() as connection:
        session_factory = async_sessionmaker(connection, expire_on_commit=False)
        async with session_factory() as session:
            await repo.create_session(
                session,
                ChatSession(
                    id=session_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    compacted_until_msg_id=boundary,
                    compaction_summary="校准过程已完成。",
                ),
            )
            for message_id in (before, boundary, after):
                await repo.create_message(
                    session, ChatMessage(id=message_id, tenant_id=tenant_id, session_id=session_id, role="user", content="消息")
                )
            assert [m.id for m in await repo.list_messages(session, tenant_id, session_id)] == [before, boundary, after]
            assert [m.id for m in await repo.list_messages(session, tenant_id, session_id, after_id=boundary)] == [after]
            assert [m.id for m in await repo.list_messages(session, tenant_id, session_id, limit=2)] == [boundary, after]

        context = await _SessionStoreAdapter(session_factory, repo).load_context(tenant_id, user_id, session_id)
        assert context.compaction_summary == "校准过程已完成。"
        assert [m.persisted_id for m in context.history] == [after]
        await connection.rollback()


@pytest.mark.asyncio
async def test_compaction_retains_context_with_rule_summary_when_provider_fails(caplog: pytest.LogCaptureFixture) -> None:
    class FailingSummary:
        async def chat(self, req: ChatRequest) -> None:
            raise TimeoutError("upstream deadline")

    settings = CompactionSettings(max_context_tokens=2048, reserve_tokens=0, keep_recent_tokens=256)
    compactor = ContextCompactor(settings, FailingSummary())  # type: ignore[arg-type]
    messages = [Message(role="system", content="系统指令")]
    messages.extend(
        Message(role="user", content=f"第 {i} 组样本：" + " calibration" * 500, persisted_id=i)
        for i in range(1, 9)
    )
    outcome = await compactor.maybe_compact(messages, "已有摘要")
    assert outcome.compacted
    assert outcome.summary.startswith("已有摘要\n[user] 第 1 组样本：")
    assert outcome.compacted_until_msg_id == 7
    assert outcome.messages[-1] == messages[-1]
    assert "使用截断摘要" in caplog.text
