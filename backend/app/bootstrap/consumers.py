import asyncio
import socket

from app.bootstrap.dependencies import AppContainer
from app.infra.mq.consumer import StreamConsumer
from app.infra.mq.events import TOPIC_DOC_INGEST, TOPIC_MEMORY_EXTRACT
from app.modules.chat.consumer import MemoryExtractConsumer
from app.modules.knowledge.consumer import DocumentIngestConsumer


class ConsumerManager:
    def __init__(self, container: AppContainer) -> None:
        hostname = socket.gethostname()
        doc_consumer = DocumentIngestConsumer(container.knowledge_service)
        mem_consumer = MemoryExtractConsumer(container.memory_service)
        self._consumers = [
            StreamConsumer(container.redis, TOPIC_DOC_INGEST, "recallflow-doc-workers", f"{hostname}-doc", doc_consumer.handle),
            StreamConsumer(container.redis, TOPIC_MEMORY_EXTRACT, "recallflow-mem-workers", f"{hostname}-mem", mem_consumer.handle),
        ]
        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        for consumer in self._consumers:
            self._tasks.append(asyncio.create_task(consumer.run(self._stop_event)))

    async def stop(self) -> None:
        self._stop_event.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
