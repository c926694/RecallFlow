import uuid

from redis.asyncio import Redis

_RELEASE_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""


async def acquire_lock(client: Redis, key: str, ttl_seconds: int = 30) -> str | None:
    token = uuid.uuid4().hex
    ok = await client.set(f"recallflow:lock:{key}", token, nx=True, ex=ttl_seconds)
    return token if ok else None


async def release_lock(client: Redis, key: str, token: str) -> None:
    await client.eval(_RELEASE_LUA, 1, f"recallflow:lock:{key}", token)
