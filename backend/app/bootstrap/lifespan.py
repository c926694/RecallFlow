from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.bootstrap.consumers import ConsumerManager
from app.bootstrap.dependencies import build_container
from app.config import Settings, get_settings
from app.infra.db.session import create_engine_and_session
from app.infra.logger import logger
from app.infra.redis.client import create_redis_client
from app.infra.storage.minio import ObjectStorage


def make_lifespan(settings_override: Settings | None = None):
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = settings_override or get_settings()
        engine, session_factory = create_engine_and_session(settings.database_url)
        redis = create_redis_client(settings.redis_url)
        storage = ObjectStorage(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            bucket=settings.minio_bucket,
            secure=settings.minio_secure,
        )
        await storage.ensure_bucket()

        container = build_container(settings, engine, session_factory, redis, storage)
        await container.user_service.ensure_default_admin()
        app.state.container = container

        consumers = ConsumerManager(container)
        if settings.embedded_worker:
            await consumers.start()
            logger.info("内嵌异步消费工作协程已启动")

        try:
            yield
        finally:
            if settings.embedded_worker:
                await consumers.stop()
            await container.chat_service.aclose()
            await redis.aclose()
            await engine.dispose()

    return lifespan
