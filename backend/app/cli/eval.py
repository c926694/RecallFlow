import argparse
import asyncio
import json

from app.bootstrap.dependencies import build_container
from app.config import get_settings
from app.infra.db.session import create_engine_and_session
from app.infra.redis.client import create_redis_client
from app.infra.storage.minio import ObjectStorage
from app.modules.eval.schemas import RunEvalReq
from app.modules.user.service import DEFAULT_TENANT_ID


async def _run_cli(mode: str, top_k: int, suite: str) -> None:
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
    try:
        await container.user_service.ensure_default_admin()
        async with session_factory() as session:
            admin = await container.user_service._repo.find_user_by_username(session, DEFAULT_TENANT_ID, "admin")
        if suite == "large":
            seeded = await container.eval_service.seed_large_enterprise_benchmark(DEFAULT_TENANT_ID, admin.id)
        else:
            seeded = await container.eval_service.seed_enterprise_benchmark(DEFAULT_TENANT_ID, admin.id)
        dataset_id = int(seeded["dataset"]["id"])
        run = await container.eval_service.run_dataset(
            DEFAULT_TENANT_ID, admin.id, dataset_id, RunEvalReq(top_k=top_k, mode=mode)
        )
        report = {
            "suite": suite,
            "document_count": len(seeded["documents"]),
            "case_count": len(seeded["dataset"]["cases"]),
            "run_id": str(run.id),
            "mode": run.mode,
            "top_k": run.top_k,
            "vector_metrics": run.vector_metrics,
            "hybrid_metrics": run.hybrid_metrics,
            "generation_metrics": run.generation_metrics,
            "trajectory_metrics": run.trajectory_metrics,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        await redis.aclose()
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="RecallFlow 本地离线基准评测工具")
    parser.add_argument("--suite", choices=["standard", "large"], default="standard")
    parser.add_argument("--mode", choices=["retrieval_only", "full_pipeline"], default="retrieval_only")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(_run_cli(args.mode, args.top_k, args.suite))


if __name__ == "__main__":
    main()
