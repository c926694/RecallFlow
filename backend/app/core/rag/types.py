from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.core.agent.types import Citation


class SearchMode(StrEnum):
    HYBRID = "hybrid"
    SEMANTIC = "semantic"
    KEYWORD = "keyword"


@dataclass(slots=True)
class ParsedSection:
    heading_path: str
    page_num: int
    content: str
    start_offset: int = 0
    end_offset: int = 0


@dataclass(slots=True)
class ParsedDocument:
    title: str
    page_count: int
    sections: list[ParsedSection] = field(default_factory=list)


@dataclass(slots=True)
class OutlineNode:
    heading_path: str
    level: int
    start_page: int
    end_page: int
    chunk_count: int
    token_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "heading_path": self.heading_path,
            "level": self.level,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "chunk_count": self.chunk_count,
            "token_count": self.token_count,
        }


@dataclass(slots=True)
class ChunkNode:
    chunk_type: str
    chunk_index: int
    content: str
    heading_path: str
    page_num: int
    start_offset: int
    end_offset: int
    token_count: int
    parent_index: int = -1


@dataclass(slots=True)
class ChunkingOutput:
    summary: str
    outline: list[OutlineNode]
    parents: list[ChunkNode]
    children: list[ChunkNode]


@dataclass(slots=True)
class ChunkHit:
    chunk_id: int
    kb_id: int
    doc_id: int
    parent_chunk_id: int
    content: str
    heading_path: str
    page_num: int
    start_offset: int
    end_offset: int
    score: float
    doc_name: str = ""


@dataclass(slots=True)
class ParentChunkRecord:
    chunk_id: int
    kb_id: int
    doc_id: int
    content: str
    heading_path: str
    page_num: int
    start_offset: int
    end_offset: int


@dataclass(slots=True)
class WikiPageRecord:
    id: int
    kb_id: int
    slug: str
    title: str
    folder_path: str
    summary: str
    content: str
    outbound_links: list[str] = field(default_factory=list)
    source_doc_ids: list[str] = field(default_factory=list)
    status: str = "published"
    version: int = 1


@dataclass(slots=True)
class RankedHit:
    chunk_id: int
    kb_id: int
    doc_id: int
    rank: int
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": str(self.chunk_id),
            "kb_id": str(self.kb_id),
            "doc_id": str(self.doc_id),
            "rank": self.rank,
            "score": round(self.score, 6),
        }


@dataclass(slots=True)
class RerankChange:
    chunk_id: int
    previous_rank: int
    rank: int
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": str(self.chunk_id),
            "previous_rank": self.previous_rank,
            "rank": self.rank,
            "score": round(self.score, 6),
        }


@dataclass(slots=True)
class RetrievalTrace:
    rewritten_queries: list[str] = field(default_factory=list)
    vector_hits: list[RankedHit] = field(default_factory=list)
    keyword_hits: list[RankedHit] = field(default_factory=list)
    rrf_hits: list[RankedHit] = field(default_factory=list)
    rerank_changes: list[RerankChange] = field(default_factory=list)
    wiki_hits: list[dict[str, Any]] = field(default_factory=list)
    wiki_expanded_hits: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rewritten_queries": self.rewritten_queries,
            "vector_hits": [h.to_dict() for h in self.vector_hits],
            "keyword_hits": [h.to_dict() for h in self.keyword_hits],
            "rrf_hits": [h.to_dict() for h in self.rrf_hits],
            "rerank_changes": [c.to_dict() for c in self.rerank_changes],
            "wiki_hits": self.wiki_hits,
            "wiki_expanded_hits": self.wiki_expanded_hits,
        }


@dataclass(slots=True)
class ContextBlock:
    citation: Citation
    content: str

    def to_dict(self) -> dict[str, Any]:
        data = self.citation.to_dict()
        data["content"] = self.content
        return data


@dataclass(slots=True)
class SearchRequest:
    query: str
    mode: SearchMode = SearchMode.HYBRID
    top_k: int = 0
    rerank: bool | None = None
    history: list[str] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)
    enable_rewrite: bool = False
    include_wiki: bool = True
    expand_wiki_links: bool = True
    max_wiki_neighbors: int = 3


@dataclass(slots=True)
class SearchResult:
    contexts: list[ContextBlock] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    trace: RetrievalTrace = field(default_factory=RetrievalTrace)
