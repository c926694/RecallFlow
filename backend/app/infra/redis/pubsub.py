from redis.asyncio import Redis


async def publish(client: Redis, channel: str, message: str) -> None:
    await client.publish(channel, message)
