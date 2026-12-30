from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class RunStatus(StrEnum):
    COMPLETED = "completed"
    PAUSED = "paused"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(slots=True)
class Message:
    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""
    name: str = ""
    persisted_id: int = 0


@dataclass(slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


@dataclass(slots=True)
class Citation:
    index: int
    kb_id: int
    kb_name: str
    doc_id: int
    doc_name: str
    chunk_id: int = 0
    page_num: int = 1
    heading_path: str = ""
    start_offset: int = 0
    end_offset: int = 0
    snippet: str = ""
    score: float = 0.0
    source_type: str = "document"
    wiki_slug: str = ""
    linked_from_slug: str = ""
    link_direction: str = ""
    wiki_version: int = 0
    source_doc_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "kb_id": str(self.kb_id),
            "kb_name": self.kb_name,
            "doc_id": str(self.doc_id),
            "doc_name": self.doc_name,
            "chunk_id": str(self.chunk_id) if self.chunk_id else "",
            "page_num": self.page_num,
            "heading_path": self.heading_path,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "snippet": self.snippet,
            "score": self.score,
            "source_type": self.source_type,
            "wiki_slug": self.wiki_slug,
            "linked_from_slug": self.linked_from_slug,
            "link_direction": self.link_direction,
            "wiki_version": self.wiki_version,
            "source_doc_ids": list(self.source_doc_ids),
        }


@dataclass(slots=True)
class StepRecord:
    type: str
    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "data": self.data}


@dataclass(slots=True)
class SpanRecord:
    seq: int
    iteration: int
    span_type: str
    name: str
    input_data: dict[str, Any] = field(default_factory=dict)
    output_data: dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: int = 0
    status: str = "ok"
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "iteration": self.iteration,
            "span_type": self.span_type,
            "name": self.name,
            "input_data": self.input_data,
            "output_data": self.output_data,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error_message": self.error_message,
        }
