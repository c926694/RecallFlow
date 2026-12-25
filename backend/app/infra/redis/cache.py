import json
from typing import Any

from redis.asyncio import Redis


# 读取单个缓存值并按 JSON 反序列化，未命中返回 None
async def get(client: Redis, key: str) -> Any | None:
    raw = await client.get(key)
    if raw is None:
        return None
    return json.loads(raw)


# 将任意可序列化对象按 JSON 写入缓存并设置过期秒数
async def set(client: Redis, key: str, val: Any, ttl_seconds: int) -> None:
    raw = json.dumps(val, ensure_ascii=False, default=str)
    await client.set(key, raw, ex=ttl_seconds)


# 批量读取多个键并仅返回命中的键值对
async def mget(client: Redis, keys: list[str]) -> dict[str, Any]:
    if not keys:
        return {}
    values = await client.mget(keys)
    result: dict[str, Any] = {}
    for key, raw in zip(keys, values):
        if raw is not None:
            result[key] = json.loads(raw)
    return result


# 批量删除指定缓存键
async def delete(client: Redis, *keys: str) -> None:
    if not keys:
        return
    await client.delete(*keys)
