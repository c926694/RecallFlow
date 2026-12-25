import asyncio
from collections.abc import Awaitable, Callable

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from app.infra.logger import logger, trace_id_var
from app.infra.mq.message import MQMessage

MessageHandler = Callable[[MQMessage], Awaitable[None]]


class StreamConsumer:
    def __init__(
        self,
        redis: Redis,
        topic: str,
        group: str,
        consumer_name: str,
        handler: MessageHandler,
    ) -> None:
        self._redis = redis
        self._topic = topic
        self._group = group
        self._consumer_name = consumer_name
        self._handler = handler

    async def ensure_group(self) -> None:
        try:
            await self._redis.xgroup_create(self._topic, self._group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def run(self, stop_event: asyncio.Event) -> None:
        await self.ensure_group()
        while not stop_event.is_set():
            try:
                entries = await self._redis.xreadgroup(
                    groupname=self._group,
                    consumername=self._consumer_name,
                    streams={self._topic: ">"},
                    count=10,
                    block=1000,
                )
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("读取消息流失败: %s", self._topic)
                await asyncio.sleep(1.0)
                continue

            if not entries:
                continue

            for _, messages in entries:
                for msg_id, fields in messages:
                    tid = str(fields.get("trace_id", ""))
                    token = trace_id_var.set(tid)
                    try:
                        msg = MQMessage(
                            message_id=str(msg_id),
                            topic=self._topic,
                            payload=str(fields.get("payload", "")),
                            trace_id=tid,
                        )
                        await self._handler(msg)
                        await self._redis.xack(self._topic, self._group, msg_id)
                    except Exception:
                        logger.exception("消费消息失败: topic=%s msg_id=%s", self._topic, msg_id)
                        await self._redis.xack(self._topic, self._group, msg_id)
                    finally:
                        trace_id_var.reset(token)
