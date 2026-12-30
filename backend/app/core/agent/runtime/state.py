from dataclasses import dataclass, field
from typing import Any

from app.core.agent.types import Citation, Message, RunStatus, SpanRecord, StepRecord, ToolCall, Usage


@dataclass(slots=True)
class PendingToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    reason: str


@dataclass(slots=True)
class Checkpoint:
    iteration: int
    max_steps: int
    query: str
    messages: list[Message]
    pending_tool_call: PendingToolCall
    remaining_tool_calls: list[ToolCall] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    spans: list[SpanRecord] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    compaction_summary: str = ""
    scope_options: dict[str, Any] = field(default_factory=dict)
    max_tool_concurrency: int = 0

    def to_payload(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "max_steps": self.max_steps,
            "query": self.query,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "tool_call_id": m.tool_call_id,
                    "name": m.name,
                    "persisted_id": m.persisted_id,
                    "tool_calls": [{"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in m.tool_calls],
                }
                for m in self.messages
            ],
            "pending_tool_call": {
                "call_id": self.pending_tool_call.call_id,
                "name": self.pending_tool_call.name,
                "arguments": self.pending_tool_call.arguments,
                "reason": self.pending_tool_call.reason,
            },
            "remaining_tool_calls": [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in self.remaining_tool_calls
            ],
            "steps": [s.to_dict() for s in self.steps],
            "spans": [s.to_dict() for s in self.spans],
            "citations": [c.to_dict() for c in self.citations],
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
            },
            "compaction_summary": self.compaction_summary,
            "scope_options": self.scope_options,
            "max_tool_concurrency": self.max_tool_concurrency,
        }

    @classmethod
    def from_payload(cls, data: dict[str, Any]) -> "Checkpoint":
        messages = [
            Message(
                role=str(m["role"]),
                content=str(m.get("content", "")),
                tool_call_id=str(m.get("tool_call_id", "")),
                name=str(m.get("name", "")),
                persisted_id=int(m.get("persisted_id", 0)),
                tool_calls=[
                    ToolCall(id=str(tc["id"]), name=str(tc["name"]), arguments=str(tc["arguments"]))
                    for tc in (m.get("tool_calls") or [])
                ],
            )
            for m in (data.get("messages") or [])
        ]
        ptc = data["pending_tool_call"]
        pending = PendingToolCall(
            call_id=str(ptc["call_id"]),
            name=str(ptc["name"]),
            arguments=dict(ptc.get("arguments") or {}),
            reason=str(ptc.get("reason") or ""),
        )
        remaining = [
            ToolCall(id=str(tc["id"]), name=str(tc["name"]), arguments=str(tc["arguments"]))
            for tc in (data.get("remaining_tool_calls") or [])
        ]
        steps = [StepRecord(type=str(s["type"]), data=dict(s.get("data") or {})) for s in (data.get("steps") or [])]
        spans = [
            SpanRecord(
                seq=int(s["seq"]),
                iteration=int(s.get("iteration", 0)),
                span_type=str(s["span_type"]),
                name=str(s["name"]),
                input_data=dict(s.get("input_data") or {}),
                output_data=dict(s.get("output_data") or {}),
                prompt_tokens=int(s.get("prompt_tokens", 0)),
                completion_tokens=int(s.get("completion_tokens", 0)),
                duration_ms=int(s.get("duration_ms", 0)),
                status=str(s.get("status", "ok")),
                error_message=str(s.get("error_message", "")),
            )
            for s in (data.get("spans") or [])
        ]
        citations = [
            Citation(
                index=int(c["index"]),
                kb_id=int(c["kb_id"]),
                kb_name=str(c.get("kb_name", "")),
                doc_id=int(c["doc_id"]),
                doc_name=str(c.get("doc_name", "")),
                chunk_id=int(c["chunk_id"]) if c.get("chunk_id") else 0,
                page_num=int(c.get("page_num", 1)),
                heading_path=str(c.get("heading_path", "")),
                start_offset=int(c.get("start_offset", 0)),
                end_offset=int(c.get("end_offset", 0)),
                snippet=str(c.get("snippet", "")),
                score=float(c.get("score", 0.0)),
                source_type=str(c.get("source_type", "document")),
                wiki_slug=str(c.get("wiki_slug", "")),
                linked_from_slug=str(c.get("linked_from_slug", "")),
                link_direction=str(c.get("link_direction", "")),
                wiki_version=int(c.get("wiki_version", 0) or 0),
                source_doc_ids=[str(x) for x in (c.get("source_doc_ids") or [])],
            )
            for c in (data.get("citations") or [])
        ]
        raw_usage = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
            total_tokens=int(raw_usage.get("total_tokens", 0)),
        )
        return cls(
            iteration=int(data.get("iteration", 1)),
            max_steps=int(data.get("max_steps", 8)),
            query=str(data.get("query", "")),
            messages=messages,
            pending_tool_call=pending,
            remaining_tool_calls=remaining,
            steps=steps,
            spans=spans,
            citations=citations,
            usage=usage,
            compaction_summary=str(data.get("compaction_summary", "")),
            scope_options=dict(data.get("scope_options") or {}),
            max_tool_concurrency=int(data.get("max_tool_concurrency", 0)),
        )


@dataclass(slots=True)
class ExecOutput:
    status: RunStatus
    answer: str = ""
    steps: list[StepRecord] = field(default_factory=list)
    spans: list[SpanRecord] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    iterations: int = 0
    checkpoint: Checkpoint | None = None
    compaction_summary: str = ""
    compacted_until_msg_id: int = 0
