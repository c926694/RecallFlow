import asyncio
import signal

from app.bootstrap.consumers import ConsumerManager
from app.bootstrap.dependencies import build_container
from app.config import get_settings
from app.infra.db.session import create_engine_and_session
from app.infra.logger import logger
from app.infra.redis.client import create_redis_client
from app.infra.storage.minio import ObjectStorage


async def main() -> None:
    settings = get_settings()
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
    consumers = ConsumerManager(container)
    await consumers.start()
    logger.info("独立异步 Worker 进程已启动")

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    try:
        await stop.wait()
    finally:
        await consumers.stop()
        await redis.aclose()
        await engine.dispose()
        logger.info("独立异步 Worker 进程已安全退出")


if __name__ == "__main__":
    asyncio.run(main())
