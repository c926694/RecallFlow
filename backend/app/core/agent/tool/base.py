from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class ToolResult:
    success: bool = True
    output: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""


class OffloadSink(Protocol):
    # 将超长工具原始输出写入当前会话沙箱目录，返回沙箱内相对路径
    async def offload_tool_output(self, call_id: str, content: str) -> str: ...


class Tool(Protocol):
    name: str
    description: str
    parameters: dict[str, Any]
    concurrent_safe: bool
    requires_approval: bool
    approval_reason: str

    # 执行工具并返回结构化结果
    async def execute(self, args: dict[str, Any]) -> ToolResult: ...


ToolHandler = Callable[[dict[str, Any]], Awaitable[ToolResult]]


@dataclass(slots=True)
class FunctionTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    concurrent_safe: bool = True
    requires_approval: bool = False
    approval_reason: str = ""

    async def execute(self, args: dict[str, Any]) -> ToolResult:
        return await self.handler(args)
