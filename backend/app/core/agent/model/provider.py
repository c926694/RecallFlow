from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.agent.types import Message, ToolCall, Usage


@dataclass(slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(slots=True)
class ChatRequest:
    messages: list[Message]
    tools: list[ToolDefinition] = field(default_factory=list)
    temperature: float = 0.2
    max_tokens: int | None = None


@dataclass(slots=True)
class StreamChunk:
    delta: str = ""
    reasoning_delta: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage | None = None
    done: bool = False


@dataclass(slots=True)
class ChatResponse:
    message: Message
    usage: Usage = field(default_factory=Usage)


class ChatProvider(Protocol):
    # 非流式调用对话模型并返回完整消息与 Token 统计
    async def chat(self, req: ChatRequest) -> ChatResponse: ...

    # 流式调用对话模型并逐片产出文本增量、工具调用与最终用量
    def stream_chat(self, req: ChatRequest) -> AsyncIterator[StreamChunk]: ...
