from pydantic import BaseModel
from redis.asyncio import Redis

from app.infra.logger import trace_id_var


class MQProducer:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def publish(self, topic: str, event: BaseModel) -> str:
        fields = {
            "payload": event.model_dump_json(),
            "trace_id": trace_id_var.get(),
        }
        msg_id = await self._redis.xadd(topic, fields, maxlen=10000, approximate=True)
        return str(msg_id)
