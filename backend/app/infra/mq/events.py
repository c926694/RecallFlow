from pydantic import BaseModel

TOPIC_DOC_INGEST = "recallflow:stream:doc_ingest"
TOPIC_MEMORY_EXTRACT = "recallflow:stream:memory_extract"


class DocIngestEvent(BaseModel):
    tenant_id: int
    kb_id: int
    doc_id: int
    version: int


class MemoryExtractEvent(BaseModel):
    tenant_id: int
    user_id: int
    session_id: int
    message_id: int = 0
