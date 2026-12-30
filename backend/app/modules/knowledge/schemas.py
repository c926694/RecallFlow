from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.common.snowflake import StrInt
from app.modules.knowledge.models import Document, DocumentChunk, KnowledgeBase, WikiIssue, WikiPage, WikiRevision


class KnowledgeBaseReq(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    visibility: Literal["tenant", "private"] = "tenant"
    parent_chunk_size: int = Field(default=1200, ge=100, le=10000)
    chunk_size: int = Field(default=400, ge=50, le=5000)
    chunk_overlap: int = Field(default=80, ge=0, le=1000)
    embedding_model: str = ""
    vector_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    keyword_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    rerank_enabled: bool = True
    rerank_top_k: int = Field(default=6, ge=1, le=100)
    score_threshold: float = Field(default=0.05, ge=0.0, le=1.0)


class KnowledgeBaseSchema(BaseModel):
    id: StrInt
    name: str
    description: str
    visibility: str
    parent_chunk_size: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    vector_weight: float
    keyword_weight: float
    rerank_enabled: bool
    rerank_top_k: int
    score_threshold: float
    document_count: int = 0
    chunk_count: int = 0
    updated_at: datetime


class OutlineNodeSchema(BaseModel):
    heading_path: str
    level: int
    start_page: int
    end_page: int
    chunk_count: int
    token_count: int


class DocumentSchema(BaseModel):
    id: StrInt
    kb_id: StrInt
    filename: str
    file_ext: str
    file_size: int
    status: str
    error_message: str
    page_count: int
    parent_chunk_count: int
    child_chunk_count: int
    summary: str = ""
    outline: list[OutlineNodeSchema] = Field(default_factory=list)
    version: int = 1
    deduplicated: bool = False
    created_at: datetime
    updated_at: datetime


class ChunkSchema(BaseModel):
    id: StrInt
    doc_id: StrInt
    parent_chunk_id: str
    chunk_type: str
    chunk_index: int
    content: str
    heading_path: str
    page_num: int
    start_offset: int
    end_offset: int


class UpdateChunkReq(BaseModel):
    content: str = Field(min_length=1)


class SearchKBReq(BaseModel):
    query: str = Field(min_length=1)
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    top_k: int = Field(default=0, ge=0, le=100)
    rerank: bool | None = None
    history: list[str] = Field(default_factory=list)
    enable_rewrite: bool = False
    include_wiki: bool = True
    expand_wiki_links: bool = True


class WikiPageCreateReq(BaseModel):
    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    content: str = ""
    page_type: Literal["summary", "entity", "concept", "synthesis", "comparison", "index"] = "concept"
    folder_path: str = ""
    status: Literal["draft", "published"] = "published"
    summary: str = ""
    source_doc_ids: list[str] = Field(default_factory=list)
    change_summary: str = ""


class WikiPageUpdateReq(BaseModel):
    title: str | None = None
    content: str | None = None
    page_type: Literal["summary", "entity", "concept", "synthesis", "comparison", "index"] | None = None
    folder_path: str | None = None
    status: Literal["draft", "published"] | None = None
    summary: str | None = None
    source_doc_ids: list[str] | None = None
    change_summary: str = ""
    expected_version: int = Field(ge=1)


class WikiRollbackReq(BaseModel):
    version: int = Field(ge=1)
    expected_version: int = Field(default=0, ge=0)


class WikiIssueCreateReq(BaseModel):
    page_slug: str = ""
    issue_type: Literal["broken_link", "outdated", "contradiction", "missing_source", "todo"] = "todo"
    severity: Literal["low", "medium", "high"] = "medium"
    title: str = Field(min_length=1)
    description: str = ""


class WikiIssueResolveReq(BaseModel):
    status: Literal["resolved"] = "resolved"
    resolution_note: str = Field(min_length=1)


class WikiPageSchema(BaseModel):
    id: StrInt
    tenant_id: StrInt
    kb_id: StrInt
    slug: str
    title: str
    page_type: str
    folder_path: str
    status: str
    summary: str
    content: str
    source_doc_ids: list[str]
    outbound_links: list[str]
    version: int
    created_by: StrInt
    updated_by: StrInt
    created_at: datetime
    updated_at: datetime


class WikiRevisionSchema(BaseModel):
    id: StrInt
    tenant_id: StrInt
    kb_id: StrInt
    page_id: StrInt
    version: int
    title: str
    content: str
    change_summary: str
    editor_id: StrInt
    editor_name: str
    created_at: datetime


class WikiIssueSchema(BaseModel):
    id: StrInt
    tenant_id: StrInt
    kb_id: StrInt
    page_id: str
    page_slug: str
    issue_type: str
    severity: str
    title: str
    description: str
    status: str
    resolution_note: str
    created_by: StrInt
    created_at: datetime
    updated_at: datetime


def to_kb_schema(kb: KnowledgeBase, doc_count: int = 0, chunk_count: int = 0) -> KnowledgeBaseSchema:
    return KnowledgeBaseSchema(
        id=kb.id,
        name=kb.name,
        description=kb.description,
        visibility=kb.visibility,
        parent_chunk_size=kb.parent_chunk_size,
        chunk_size=kb.chunk_size,
        chunk_overlap=kb.chunk_overlap,
        embedding_model=kb.embedding_model,
        vector_weight=kb.vector_weight,
        keyword_weight=kb.keyword_weight,
        rerank_enabled=kb.rerank_enabled,
        rerank_top_k=kb.rerank_top_k,
        score_threshold=kb.score_threshold,
        document_count=doc_count,
        chunk_count=chunk_count,
        updated_at=kb.updated_at,
    )


def to_document_schema(doc: Document, deduplicated: bool = False) -> DocumentSchema:
    outline = [OutlineNodeSchema(**item) for item in (doc.outline or []) if isinstance(item, dict)]
    return DocumentSchema(
        id=doc.id,
        kb_id=doc.kb_id,
        filename=doc.filename,
        file_ext=doc.file_ext,
        file_size=doc.file_size,
        status=doc.status,
        error_message=doc.error_message,
        page_count=doc.page_count,
        parent_chunk_count=doc.parent_chunk_count,
        child_chunk_count=doc.child_chunk_count,
        summary=doc.summary,
        outline=outline,
        version=doc.version,
        deduplicated=deduplicated,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def to_chunk_schema(chunk: DocumentChunk) -> ChunkSchema:
    return ChunkSchema(
        id=chunk.id,
        doc_id=chunk.doc_id,
        parent_chunk_id=str(chunk.parent_chunk_id) if chunk.parent_chunk_id else "",
        chunk_type=chunk.chunk_type,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        heading_path=chunk.heading_path,
        page_num=chunk.page_num,
        start_offset=chunk.start_offset,
        end_offset=chunk.end_offset,
    )


def to_wiki_page_schema(page: WikiPage) -> WikiPageSchema:
    return WikiPageSchema(
        id=page.id,
        tenant_id=page.tenant_id,
        kb_id=page.kb_id,
        slug=page.slug,
        title=page.title,
        page_type=page.page_type,
        folder_path=page.folder_path,
        status=page.status,
        summary=page.summary,
        content=page.content,
        source_doc_ids=list(page.source_doc_ids or []),
        outbound_links=list(page.outbound_links or []),
        version=page.version,
        created_by=page.created_by,
        updated_by=page.updated_by,
        created_at=page.created_at,
        updated_at=page.updated_at,
    )


def to_wiki_revision_schema(rev: WikiRevision) -> WikiRevisionSchema:
    return WikiRevisionSchema(
        id=rev.id,
        tenant_id=rev.tenant_id,
        kb_id=rev.kb_id,
        page_id=rev.page_id,
        version=rev.version,
        title=rev.title,
        content=rev.content,
        change_summary=rev.change_summary,
        editor_id=rev.editor_id,
        editor_name=rev.editor_name,
        created_at=rev.created_at,
    )


def to_wiki_issue_schema(issue: WikiIssue) -> WikiIssueSchema:
    return WikiIssueSchema(
        id=issue.id,
        tenant_id=issue.tenant_id,
        kb_id=issue.kb_id,
        page_id=str(issue.page_id) if issue.page_id else "",
        page_slug=issue.page_slug,
        issue_type=issue.issue_type,
        severity=issue.severity,
        title=issue.title,
        description=issue.description,
        status=issue.status,
        resolution_note=issue.resolution_note,
        created_by=issue.created_by,
        created_at=issue.created_at,
        updated_at=issue.updated_at,
    )
