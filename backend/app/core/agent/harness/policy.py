from typing import Any, Protocol

from app.core.agent.tool.registry import ToolRegistry


class Policy(Protocol):
    # 按租户、角色与本轮请求开关筛选允许执行的工具集合
    def filter_tools(self, scope_options: dict[str, Any], all_tools: ToolRegistry) -> ToolRegistry: ...


class AllowAllPolicy:
    def filter_tools(self, scope_options: dict[str, Any], all_tools: ToolRegistry) -> ToolRegistry:
        return all_tools
