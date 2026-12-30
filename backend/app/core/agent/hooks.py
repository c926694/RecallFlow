from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.core.agent.tool.base import ToolResult
from app.core.agent.types import Message, ToolCall, Usage


@dataclass(slots=True)
class HookContext:
    tenant_id: int = 0
    user_id: int = 0
    session_id: int = 0
    trace_id: int = 0
    query: str = ""
    is_resume: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class LifecycleHook:
    # Harness 运行前触发
    async def before_run(self, ctx: HookContext, req: Any) -> None:
        return None

    # Harness 运行完成后触发（含完成或暂停）
    async def after_run(self, ctx: HookContext, resp: Any) -> None:
        return None

    # Harness 从检查点恢复前触发
    async def before_resume(self, ctx: HookContext, req: Any) -> None:
        return None

    # Harness 从检查点恢复后触发
    async def after_resume(self, ctx: HookContext, resp: Any) -> None:
        return None

    # 命中人工审批并保存检查点后触发
    async def on_pause(
        self, ctx: HookContext, approval_id: int, checkpoint_id: int, tool_name: str, args: dict[str, Any]
    ) -> None:
        return None

    # Runtime 单轮迭代开始前触发
    async def before_iteration(self, ctx: HookContext, iteration: int) -> None:
        return None

    # Runtime 单轮迭代结束后触发
    async def after_iteration(self, ctx: HookContext, iteration: int, tool_calls: list[ToolCall]) -> None:
        return None

    # Runtime 调用大模型前触发
    async def before_model(self, ctx: HookContext, iteration: int, messages: list[Message], tool_count: int) -> None:
        return None

    # Runtime 调用大模型完成后触发
    async def after_model(
        self,
        ctx: HookContext,
        iteration: int,
        content: str,
        tool_calls: list[ToolCall],
        usage: Usage,
        duration_ms: int,
    ) -> None:
        return None

    # Runtime 执行单个工具前触发
    async def before_tool(
        self, ctx: HookContext, iteration: int, call_id: str, tool_name: str, args: dict[str, Any]
    ) -> None:
        return None

    # Runtime 执行单个工具后触发（含被拒绝或报错结果）
    async def after_tool(
        self,
        ctx: HookContext,
        iteration: int,
        call_id: str,
        tool_name: str,
        args: dict[str, Any],
        result: ToolResult,
        duration_ms: int,
    ) -> None:
        return None

    # Harness 或 Runtime 捕获未处理异常时触发
    async def on_error(self, ctx: HookContext, stage: str, error: Exception) -> None:
        return None


def merge_hooks(*groups: Sequence[LifecycleHook] | None) -> list[LifecycleHook]:
    # 保持注入顺序并按实例标识去重，避免同一钩子在 Harness 与 Runtime 重复触发
    merged: list[LifecycleHook] = []
    seen: set[int] = set()
    for group in groups:
        if not group:
            continue
        for hook in group:
            hid = id(hook)
            if hid not in seen:
                seen.add(hid)
                merged.append(hook)
    return merged


class HookDispatcher:
    def __init__(self, hooks: Sequence[LifecycleHook] | None = None) -> None:
        self._hooks = list(hooks or [])

    @property
    def hooks(self) -> list[LifecycleHook]:
        return list(self._hooks)

    async def before_run(self, ctx: HookContext, req: Any) -> None:
        for h in self._hooks:
            await h.before_run(ctx, req)

    async def after_run(self, ctx: HookContext, resp: Any) -> None:
        for h in self._hooks:
            await h.after_run(ctx, resp)

    async def before_resume(self, ctx: HookContext, req: Any) -> None:
        for h in self._hooks:
            await h.before_resume(ctx, req)

    async def after_resume(self, ctx: HookContext, resp: Any) -> None:
        for h in self._hooks:
            await h.after_resume(ctx, resp)

    async def on_pause(
        self, ctx: HookContext, approval_id: int, checkpoint_id: int, tool_name: str, args: dict[str, Any]
    ) -> None:
        for h in self._hooks:
            await h.on_pause(ctx, approval_id, checkpoint_id, tool_name, args)

    async def before_iteration(self, ctx: HookContext, iteration: int) -> None:
        for h in self._hooks:
            await h.before_iteration(ctx, iteration)

    async def after_iteration(self, ctx: HookContext, iteration: int, tool_calls: list[ToolCall]) -> None:
        for h in self._hooks:
            await h.after_iteration(ctx, iteration, tool_calls)

    async def before_model(self, ctx: HookContext, iteration: int, messages: list[Message], tool_count: int) -> None:
        for h in self._hooks:
            await h.before_model(ctx, iteration, messages, tool_count)

    async def after_model(
        self,
        ctx: HookContext,
        iteration: int,
        content: str,
        tool_calls: list[ToolCall],
        usage: Usage,
        duration_ms: int,
    ) -> None:
        for h in self._hooks:
            await h.after_model(ctx, iteration, content, tool_calls, usage, duration_ms)

    async def before_tool(
        self, ctx: HookContext, iteration: int, call_id: str, tool_name: str, args: dict[str, Any]
    ) -> None:
        for h in self._hooks:
            await h.before_tool(ctx, iteration, call_id, tool_name, args)

    async def after_tool(
        self,
        ctx: HookContext,
        iteration: int,
        call_id: str,
        tool_name: str,
        args: dict[str, Any],
        result: ToolResult,
        duration_ms: int,
    ) -> None:
        for h in self._hooks:
            await h.after_tool(ctx, iteration, call_id, tool_name, args, result, duration_ms)

    async def on_error(self, ctx: HookContext, stage: str, error: Exception) -> None:
        for h in self._hooks:
            await h.on_error(ctx, stage, error)
