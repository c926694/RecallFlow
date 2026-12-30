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


def resolve_stress_snowflake_node_id(explicit_node_id: int) -> int:
    # 压力评测进程默认使用独立雪花节点分段 [768, 1023]，也可通过 --snowflake-node-id 或 SNOWFLAKE_NODE_ID 显式指定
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
    return 768 + (os.getpid() % 256)


def parse_concurrency_levels(concurrencies_arg: str, single_concurrency: int) -> list[int]:
    if not concurrencies_arg.strip():
        if single_concurrency <= 0:
            raise ValueError(f"concurrency 必须为正整数，收到：{single_concurrency}")
        return [single_concurrency]
    levels: list[int] = []
    for part in concurrencies_arg.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        val = int(cleaned)
        if val <= 0:
            raise ValueError(f"concurrencies 中包含非法非正整数：{val}")
        if val not in levels:
            levels.append(val)
    if not levels:
        raise ValueError("concurrencies 参数不能为空")
    return levels


async def _run_stress_cli(args: argparse.Namespace) -> dict[str, Any]:
    node_id = resolve_stress_snowflake_node_id(args.snowflake_node_id)
    levels = parse_concurrency_levels(args.concurrencies, args.concurrency)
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
        report = await container.eval_service.run_scale_stress_benchmark(
            synthetic_docs=args.synthetic_docs,
            sections_per_doc=args.sections_per_doc,
            synthetic_wiki_pages=args.synthetic_wiki_pages,
            concurrency=levels[-1],
            concurrency_levels=levels,
            rounds=args.rounds,
            top_k=args.top_k,
            ingest_concurrency=args.ingest_concurrency,
            seed=args.seed,
            keep_tenant=args.keep_tenant,
        )
        serialized = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(serialized + "\n", encoding="utf-8")
        print(serialized)
        return report
    finally:
        await container.chat_service.aclose()
        await redis.aclose()
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RecallFlow 海量长文档与混合候选池离线压力评测工具（全真实入库搜索，默认隔离清理）"
    )
    parser.add_argument("--synthetic-docs", type=int, default=1000, help="合成近似干扰长文档数量（冒烟可用 30~50，压测建议 >=1000）")
    parser.add_argument("--sections-per-doc", type=int, default=10, help="每篇合成长文档的独立章节数（默认 10，约生成 18~24 个子分片/篇）")
    parser.add_argument("--synthetic-wiki-pages", type=int, default=60, help="合成干扰 Wiki 页面数量（默认 60）")
    parser.add_argument("--concurrency", type=int, default=8, help="单档并发检索协程数（默认 8；若提供 --concurrencies 则优先使用多档）")
    parser.add_argument("--concurrencies", type=str, default="", help="可选：一次入库多档并发压测列表，如 1,4,8（各档独立统计输出）")
    parser.add_argument("--rounds", type=int, default=2, help="每档并发下全量 24 题执行轮次（默认 2，总请求 48 次/档）")
    parser.add_argument("--top-k", type=int, default=5, help="校验 Top-K 深度（默认 5）")
    parser.add_argument("--ingest-concurrency", type=int, default=4, help="受控入库并发数（默认 4，保护本机内存与连接池）")
    parser.add_argument("--snowflake-node-id", type=int, default=-1, help="显式指定雪花节点号(0~1023)；默认 -1 自动分配至压测独立分段 [768,1023]")
    parser.add_argument("--seed", type=int, default=20261229, help="确定性随机种子，保证语料可复现")
    parser.add_argument("--output", type=str, default="", help="JSON 评测报告输出路径")
    parser.add_argument("--keep-tenant", action="store_true", help="调试用：保留临时隔离测试租户（默认自动清理）")
    args = parser.parse_args()
    asyncio.run(_run_stress_cli(args))


if __name__ == "__main__":
    main()
