from app.infra.logger import logger
from app.infra.mq.events import MemoryExtractEvent
from app.infra.mq.message import MQMessage
from app.modules.chat.memory_service import MemoryService


class MemoryExtractConsumer:
    def __init__(self, memory_service: MemoryService) -> None:
        self._memories = memory_service

    async def handle(self, message: MQMessage) -> None:
        event = MemoryExtractEvent.model_validate_json(message.payload)
        outcomes = await self._memories.extract_and_evolve_session(
            event.tenant_id, event.user_id, event.session_id, message_id=event.message_id
        )
        if outcomes:
            logger.info("长期记忆演化完成: session_id=%s count=%d", event.session_id, len(outcomes))
