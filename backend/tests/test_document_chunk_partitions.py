import asyncio
import json
import random

import httpx
import pytest
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.common.snowflake import next_id
from app.common.tenant import DEFAULT_TENANT_ID
from app.modules.knowledge.models import DocumentChunk
from app.modules.knowledge.repository import SQLRepository
from app.modules.knowledge.schemas import KnowledgeBaseReq
from app.modules.user.schemas import RegisterReq


_LOCAL_INDEXES = text(
    """
    SELECT relname, (SELECT amname FROM pg_am WHERE oid = relam) AS method
    FROM pg_class
    WHERE relkind = 'i'
      AND oid IN (SELECT indexrelid FROM pg_index WHERE indrelid = to_regclass(:partition))
    """
)


@pytest.mark.asyncio
async def test_new_tenant_owns_physical_indexes_and_cleanup_drops_them(client: httpx.AsyncClient) -> None:
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    account = await container.user_service.register(
        RegisterReq(username="partition-admin", password="partition-test", tenant_name="分区生命周期测试")
    )
    tenant_id = account.tenant.id
    partition = f"document_chunks_t_{tenant_id}"

    try:
        async with container.session_factory() as session:
            assert await session.scalar(text("SELECT relkind::text FROM pg_class WHERE oid = 'document_chunks'::regclass")) == "p"
            assert await session.scalar(
                text("SELECT inhparent::regclass::text FROM pg_inherits WHERE inhrelid = to_regclass(:partition)"),
                {"partition": partition},
            ) == "document_chunks"
            index_names = {method: name for name, method in await session.execute(_LOCAL_INDEXES, {"partition": partition})}
            assert {"hnsw", "gin"} <= index_names.keys()
            default_indexes = {
                name for name, _ in await session.execute(_LOCAL_INDEXES, {"partition": "document_chunks_t_1"})
            }
            assert {index_names["hnsw"], index_names["gin"]}.isdisjoint(default_indexes)
    finally:
        await container.user_service.delete_ephemeral_tenant(tenant_id)

    async with container.session_factory() as session:
        assert await session.scalar(text("SELECT id FROM tenants WHERE id = :id"), {"id": tenant_id}) is None
        for relation in (partition, index_names["hnsw"], index_names["gin"]):
            assert await session.scalar(text("SELECT to_regclass(:name)"), {"name": relation}) is None
    with pytest.raises(ValueError, match="默认租户"):
        await container.knowledge_service.drop_tenant_chunk_partition(DEFAULT_TENANT_ID)
    async with container.session_factory() as session:
        assert await session.scalar(text("SELECT to_regclass('document_chunks_t_1') IS NOT NULL"))


@pytest.mark.asyncio
async def test_concurrent_chunk_partition_creation_is_idempotent(client: httpx.AsyncClient) -> None:
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    knowledge = container.knowledge_service
    tenant_id = next_id()
    start = asyncio.Barrier(8)

    async def ensure_partition() -> None:
        await start.wait()
        await knowledge.ensure_tenant_chunk_partition(tenant_id)

    try:
        await asyncio.wait_for(asyncio.gather(*(ensure_partition() for _ in range(8))), timeout=15)
        async with container.session_factory() as session:
            assert await session.scalar(
                text("SELECT count(*) FROM pg_inherits WHERE inhrelid = to_regclass(:partition)"),
                {"partition": f"document_chunks_t_{tenant_id}"},
            ) == 1
    finally:
        await knowledge.drop_tenant_chunk_partition(tenant_id)

    for invalid_id in (True, False, 0, -1, "1"):
        with pytest.raises(ValueError, match="正整数"):
            await knowledge.ensure_tenant_chunk_partition(invalid_id)
        with pytest.raises(ValueError, match="正整数"):
            await knowledge.drop_tenant_chunk_partition(invalid_id)


@pytest.mark.asyncio
async def test_kb_creation_and_ingest_provision_a_missing_partition(client: httpx.AsyncClient) -> None:
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    knowledge = container.knowledge_service
    account = await container.user_service.register(
        RegisterReq(username="ingest-admin", password="partition-test", tenant_name="分区入库测试")
    )
    tenant_id, user_id = account.tenant.id, account.user.id
    partition = f"document_chunks_t_{tenant_id}"
    kb = None

    try:
        await knowledge.drop_tenant_chunk_partition(tenant_id)
        kb = await knowledge.create_kb(tenant_id, user_id, KnowledgeBaseReq(name="分区知识库"))
        async with container.session_factory() as session:
            assert await session.scalar(text("SELECT to_regclass(:name) IS NOT NULL"), {"name": partition})

        await knowledge.drop_tenant_chunk_partition(tenant_id)
        doc = await knowledge.upload_document(
            tenant_id, user_id, kb.id, "partition.md", "text/markdown",
            b"# Reactor calibration\n\nVerify the temperature sensor before startup.", publish_event=False,
        )
        await knowledge.ingest_document(tenant_id, kb.id, doc.id, doc.version)
        ingested = await knowledge.get_document(tenant_id, user_id, doc.id)
        assert ingested.status == "ready", ingested.error_message
        assert ingested.parent_chunk_count > 0 and ingested.child_chunk_count > 0
    finally:
        if kb is not None:
            await knowledge.delete_kb(tenant_id, user_id, account.user.role, kb.id)
        await container.user_service.delete_ephemeral_tenant(tenant_id)


@pytest.mark.asyncio
async def test_retrieval_prunes_other_tenants_and_uses_local_search_indexes(client: httpx.AsyncClient) -> None:
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    repo = SQLRepository()
    tenant_a, tenant_b, tenant_missing, kb_id, doc_id, user_id = (next_id() for _ in range(6))
    partition = f"document_chunks_t_{tenant_a}"
    vector = [1.0] + [0.0] * 383
    rng = random.Random(42)
    common = {"kb_id": kb_id, "doc_id": doc_id, "chunk_index": 0}
    content = "Reactor calibration"
    parent_id, a_id, b_id = next_id(), next_id(), next_id()
    chunks = [
        DocumentChunk(id=parent_id, tenant_id=tenant_a, chunk_type="parent", content="Parent A", **common),
        DocumentChunk(id=parent_id, tenant_id=tenant_b, chunk_type="parent", content="Parent B", **common),
        DocumentChunk(
            id=a_id, tenant_id=tenant_a, parent_chunk_id=parent_id,
            chunk_type="child", content=content, embedding=vector, **common,
        ),
        DocumentChunk(
            id=b_id, tenant_id=tenant_b, parent_chunk_id=parent_id,
            chunk_type="child", content=content, embedding=vector, **common,
        ),
    ]
    chunks.extend(
        DocumentChunk(
            id=next_id(), tenant_id=tenant_a, chunk_type="child",
            content="Unrelated material", embedding=[rng.uniform(-1, 1) for _ in range(384)], **common,
        )
        for _ in range(512)
    )

    # 1. 在两个租户写入同向量、同关键词及同 ID 的父块，使用事务回滚清理分区。
    async with container.engine.connect() as connection, AsyncSession(bind=connection) as session:
        await repo.ensure_tenant_chunk_partition(session, tenant_a)
        await repo.ensure_tenant_chunk_partition(session, tenant_b)
        await repo.insert_chunks(session, [(chunk, chunk.content.lower()) for chunk in chunks])
        await repo.analyze_document_chunks(session, tenant_a)

        # 2. 捕获真实仓储执行的 SQL 和绑定参数，原样执行 EXPLAIN。
        statements = []

        def record_search(conn, cursor, statement, parameters, context, executemany) -> None:
            if "FROM document_chunks" in statement and "LIMIT" in statement:
                statements.append((statement, parameters))

        event.listen(connection.sync_connection, "before_cursor_execute", record_search)
        try:
            assert [hit.chunk_id for hit in await repo.vector_search(session, tenant_a, user_id, [kb_id], vector, 1)] == [a_id]
            assert [hit.chunk_id for hit in await repo.keyword_search(session, tenant_a, user_id, [kb_id], content, 1)] == [a_id]
        finally:
            event.remove(connection.sync_connection, "before_cursor_execute", record_search)

        index_by_method = {method: name for name, method in await session.execute(_LOCAL_INDEXES, {"partition": partition})}
        assert len(statements) == 2
        for (statement, params), method in zip(statements, ("hnsw", "gin"), strict=True):
            nodes = await _explain_nodes(connection, statement, params)
            assert {node["Relation Name"] for node in nodes if "Relation Name" in node} == {partition}, nodes

            # 单独检查索引扫描路径，避免小表成本估算优先选择顺序扫描或排序。
            await session.execute(text("SET LOCAL enable_seqscan = off"))
            await session.execute(text("SET LOCAL enable_sort = off" if method == "hnsw" else "SET LOCAL enable_sort = on"))
            index_nodes = await _explain_nodes(connection, statement, params)
            assert {node["Relation Name"] for node in index_nodes if "Relation Name" in node} == {partition}, index_nodes
            assert index_by_method[method] in {node.get("Index Name") for node in index_nodes}, index_nodes
            await session.execute(text("SET LOCAL enable_seqscan = on"))
            await session.execute(text("SET LOCAL enable_sort = on"))

        # 3. 验证父块回溯、缺失分区的三条查询路径也遵守租户隔离。
        parents = await repo.find_parents_by_ids(session, tenant_a, user_id, [kb_id], [parent_id])
        assert [parent.content for parent in parents] == ["Parent A"]
        assert [hit.chunk_id for hit in await repo.vector_search(session, tenant_b, user_id, [kb_id], vector, 1)] == [b_id]
        assert [hit.chunk_id for hit in await repo.keyword_search(session, tenant_b, user_id, [kb_id], content, 1)] == [b_id]
        assert await repo.vector_search(session, tenant_missing, user_id, [kb_id], vector, 1) == []
        assert await repo.keyword_search(session, tenant_missing, user_id, [kb_id], content, 1) == []
        assert await repo.find_parents_by_ids(session, tenant_missing, user_id, [kb_id], [parent_id]) == []


async def _explain_nodes(connection: AsyncConnection, statement: str, params: tuple) -> list[dict]:
    result = await connection.exec_driver_sql(f"EXPLAIN (ANALYZE, FORMAT JSON) {statement}", params)
    plan = result.scalar_one()
    if isinstance(plan, str):
        plan = json.loads(plan)
    nodes = [plan[0]["Plan"]]
    for node in nodes:
        nodes.extend(node.get("Plans", []))
    return nodes
