import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from app.bootstrap.dependencies import build_container
from app.common.snowflake import MAX_NODE_ID, configure_default_node
from app.config import get_settings
from app.infra.db.session import create_engine_and_session
from app.infra.redis.client import create_redis_client
from app.infra.storage.minio import ObjectStorage
from app.modules.eval.schemas import RunEvalReq
from app.modules.user.service import DEFAULT_TENANT_ID


def _write_safe_json_report(report: dict[str, Any], output_path: str) -> None:
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    env_secret = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if env_secret:
        serialized = serialized.replace(env_secret, "[REDACTED]")
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


def _resolve_eval_snowflake_node_id(explicit_node_id: int) -> int:
    if explicit_node_id >= 0:
        if explicit_node_id > MAX_NODE_ID:
            raise ValueError(f"snowflake-node-id 必须介于 0 和 {MAX_NODE_ID} 之间")
        return explicit_node_id
    raw_env = os.getenv("SNOWFLAKE_NODE_ID", "").strip()
    if raw_env:
        env_id = int(raw_env)
        if not (0 <= env_id <= MAX_NODE_ID):
            raise ValueError(f"SNOWFLAKE_NODE_ID 必须介于 0 和 {MAX_NODE_ID} 之间")
        return env_id
    # 离线 eval CLI 默认使用独立雪花节点分段 [256, 511]，与生产、pytest 和 stress_eval 隔离
    return 256 + (os.getpid() % 256)


async def _run_cli(
    mode: str,
    top_k: int,
    suite: str,
    output_path: str = "",
    keep_tenant: bool = False,
    online_deepseek_compare: bool = False,
    online_limit: int = 4,
    online_case_ids: list[str] | None = None,
    snowflake_node_id: int = -1,
) -> dict[str, Any]:
    node_id = _resolve_eval_snowflake_node_id(snowflake_node_id)
    configure_default_node(node_id)
    settings = get_settings().model_copy(update={"snowflake_node_id": node_id})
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
        if suite == "wiki_rag":
            report = await container.eval_service.run_wiki_rag_benchmark(
                top_k=top_k,
                keep_tenant=keep_tenant,
                online_deepseek_compare=online_deepseek_compare,
                online_limit=online_limit,
                online_case_ids=online_case_ids,
            )
            _write_safe_json_report(report, output_path)
            return report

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
        _write_safe_json_report(report, output_path)
        return report
    finally:
        await container.chat_service.aclose()
        await redis.aclose()
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="RecallFlow 本地离线基准评测与可选在线 Wiki 对照工具")
    parser.add_argument("--suite", choices=["standard", "large", "wiki_rag"], default="standard")
    parser.add_argument("--mode", choices=["retrieval_only", "full_pipeline"], default="retrieval_only")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=str, default="", help="可选 JSON 评测报告输出文件路径")
    parser.add_argument("--keep-tenant", action="store_true", help="保留 wiki_rag 创建的临时隔离测试租户")
    parser.add_argument(
        "--online-deepseek-compare",
        action="store_true",
        help="显式开启时从环境变量 DEEPSEEK_API_KEY 读取密钥（不落库/不落盘/不写日志）执行跨来源有/无 Wiki 在线回答与 Usage 对照",
    )
    parser.add_argument("--online-limit", type=int, default=4, help="在线对照抽样跨来源题数上限")
    parser.add_argument("--online-case-ids", type=str, default="", help="可选逗号分隔指定在线对照样本 ID")
    parser.add_argument("--snowflake-node-id", type=int, default=-1, help="显式指定雪花节点号(0~1023)；默认 -1 自动分配至评测独立分段 [256,511]")
    args = parser.parse_args()
    case_ids = [x.strip() for x in args.online_case_ids.split(",") if x.strip()] or None
    asyncio.run(
        _run_cli(
            mode=args.mode,
            top_k=args.top_k,
            suite=args.suite,
            output_path=args.output,
            keep_tenant=args.keep_tenant,
            online_deepseek_compare=args.online_deepseek_compare,
            online_limit=args.online_limit,
            online_case_ids=case_ids,
            snowflake_node_id=args.snowflake_node_id,
        )
    )


if __name__ == "__main__":
    main()
