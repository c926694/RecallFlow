from app.infra.logger import logger
from app.infra.mq.events import DocIngestEvent
from app.infra.mq.message import MQMessage
from app.modules.knowledge.service import KnowledgeService


class DocumentIngestConsumer:
    def __init__(self, knowledge_service: KnowledgeService) -> None:
        self._knowledge = knowledge_service

    async def handle(self, message: MQMessage) -> None:
        event = DocIngestEvent.model_validate_json(message.payload)
        logger.info("开始处理文档入库任务: doc_id=%s version=%s", event.doc_id, event.version)
        await self._knowledge.ingest_document(event.tenant_id, event.kb_id, event.doc_id, event.version)
