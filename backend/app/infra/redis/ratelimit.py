import time

from redis.asyncio import Redis


# 基于固定窗口计数器执行限流判定，返回是否放行与剩余次数
async def allow(client: Redis, scope_key: str, limit: int, window_seconds: int = 60) -> tuple[bool, int]:
    bucket = int(time.time() // window_seconds)
    key = f"recallflow:rl:{scope_key}:{bucket}"
    count = await client.incr(key)
    if count == 1:
        await client.expire(key, window_seconds + 5)
    remaining = max(0, limit - int(count))
    return int(count) <= limit, remaining
