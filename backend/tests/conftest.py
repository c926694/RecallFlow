import os
from collections.abc import AsyncIterator

import httpx
import pytest_asyncio
from sqlalchemy import text

from app.bootstrap.server import create_app
from app.common.snowflake import MAX_NODE_ID, NODE_SHIFT, configure_default_node
from app.common.tenant import DEFAULT_TENANT_ID
from app.common.tx import within_transaction
from app.config import Settings
from app.modules.knowledge.repository import SQLRepository as KnowledgeSQLRepository

_TENANT_SCOPED_TABLES: tuple[str, ...] = (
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
    "documents",
    "knowledge_bases",
    "users",
)


def _resolve_test_snowflake_node_id() -> int:
    raw = os.getenv("SNOWFLAKE_NODE_ID", "").strip()
    if raw:
        node_id = int(raw)
        if not (0 <= node_id <= MAX_NODE_ID):
            raise ValueError(f"SNOWFLAKE_NODE_ID 必须介于 0 和 {MAX_NODE_ID} 之间")
        return node_id
    # 测试进程默认使用独立分段 [512, 767]，与生产节点(默认1)及压力评测分段([768, 1023])物理隔离
    return 512 + (os.getpid() % 256)


async def _cleanup_created_test_tenants(app: object, preexisting_ids: set[int], test_node_id: int) -> None:
    container = app.state.container  # type: ignore[attr-defined]
    chunk_repo = KnowledgeSQLRepository()
    async with within_transaction(container.session_factory) as session:
        rows = (await session.execute(text("SELECT id FROM tenants"))).scalars().all()
        # 仅清理本次测试节点创建的租户，保留并行服务或压测进程创建的分区。
        stale_ids = [
            tid for tid in rows
            if tid != DEFAULT_TENANT_ID and tid not in preexisting_ids and ((tid >> NODE_SHIFT) & MAX_NODE_ID) == test_node_id
        ]
        if not stale_ids:
            return
        for tenant_id in stale_ids:
            await chunk_repo.drop_tenant_chunk_partition(session, tenant_id)
        for table in _TENANT_SCOPED_TABLES:
            await session.execute(text(f"DELETE FROM {table} WHERE tenant_id = ANY(:tids)"), {"tids": stale_ids})
        await session.execute(text("DELETE FROM tenants WHERE id = ANY(:tids)"), {"tids": stale_ids})


@pytest_asyncio.fixture(scope="session")
async def client() -> AsyncIterator[httpx.AsyncClient]:
    test_node_id = _resolve_test_snowflake_node_id()
    configure_default_node(test_node_id)
    settings = Settings(
        database_url=os.getenv("DATABASE_URL", "postgresql+asyncpg://recallflow:recallflow@127.0.0.1:38432/recallflow"),
        redis_url=os.getenv("REDIS_URL", "redis://127.0.0.1:38379/0"),
        minio_endpoint=os.getenv("MINIO_ENDPOINT", "127.0.0.1:38900"),
        minio_access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        minio_secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        minio_bucket=os.getenv("MINIO_BUCKET", "recallflow-docs"),
        snowflake_node_id=test_node_id,
        embedded_worker=True,
        sandbox_base_dir=".scratch/test_sandboxes",
    )
    app = create_app(settings_override=settings)
    async with app.router.lifespan_context(app):
        async with app.state.container.engine.connect() as conn:
            preexisting_ids = {int(tid) for tid in (await conn.execute(text("SELECT id FROM tenants"))).scalars().all()}
        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=90.0) as ac:
                yield ac
        finally:
            await _cleanup_created_test_tenants(app, preexisting_ids, test_node_id)


@pytest_asyncio.fixture(scope="session")
async def admin_headers(client: httpx.AsyncClient) -> dict[str, str]:
    resp = await client.post("/api/v1/auth/login", json={"username": "admin", "password": "admin"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["code"] == 0, body
    token = body["data"]["token"]
    return {"Authorization": f"Bearer {token}"}
