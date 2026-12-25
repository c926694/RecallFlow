import os
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio

from app.bootstrap.server import create_app
from app.config import Settings


@pytest_asyncio.fixture(scope="session")
async def client() -> AsyncIterator[httpx.AsyncClient]:
    settings = Settings(
        database_url=os.getenv("DATABASE_URL", "postgresql+asyncpg://recallflow:recallflow@127.0.0.1:38432/recallflow"),
        redis_url=os.getenv("REDIS_URL", "redis://127.0.0.1:38379/0"),
        minio_endpoint=os.getenv("MINIO_ENDPOINT", "127.0.0.1:38900"),
        minio_access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        minio_secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        minio_bucket=os.getenv("MINIO_BUCKET", "recallflow-docs"),
        embedded_worker=True,
        sandbox_base_dir=".scratch/test_sandboxes",
    )
    app = create_app(settings_override=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=90.0) as ac:
            yield ac


@pytest_asyncio.fixture(scope="session")
async def admin_headers(client: httpx.AsyncClient) -> dict[str, str]:
    resp = await client.post("/api/v1/auth/login", json={"username": "admin", "password": "admin"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["code"] == 0, body
    token = body["data"]["token"]
    return {"Authorization": f"Bearer {token}"}
