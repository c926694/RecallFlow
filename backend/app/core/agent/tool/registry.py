from typing import Any

from app.core.agent.model.provider import ToolDefinition
from app.core.agent.tool.base import OffloadSink, Tool, ToolResult
from app.core.agent.tool.json_repair import repair_json
from app.core.agent.tool.truncate import DEFAULT_MAX_TOOL_OUTPUT, protect_tool_output
from app.core.agent.tool.validate import cast_params, validate_params


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        # 首注册优先，防止后续重复注册覆盖核心工具定义
        if tool.name not in self._tools:
            self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def definitions(self) -> list[ToolDefinition]:
        # 按名称稳定排序输出，保障模型 Prompt Cache 前缀命中率
        return [
            ToolDefinition(name=t.name, description=t.description, parameters=t.parameters)
            for name, t in sorted(self._tools.items())
        ]

    def subset(self, allowed_names: set[str]) -> "ToolRegistry":
        reg = ToolRegistry()
        for name in sorted(self._tools.keys()):
            if name in allowed_names:
                reg.register(self._tools[name])
        return reg

    def parse_and_validate(self, name: str, raw_arguments: str) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            raise ValueError(f"工具不存在：{name}")
        parsed = repair_json(raw_arguments)
        casted = cast_params(parsed, tool.parameters)
        validate_params(casted, tool.parameters)
        return casted

    async def execute_safe(
        self,
        name: str,
        args: dict[str, Any],
        call_id: str,
        max_output_chars: int = DEFAULT_MAX_TOOL_OUTPUT,
        offload_sink: OffloadSink | None = None,
    ) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(success=False, output=f"工具不存在：{name}", error=f"工具不存在：{name}")
        try:
            res = await tool.execute(args)
        except Exception as exc:
            err_msg = str(exc) or exc.__class__.__name__
            return ToolResult(success=False, output=f"工具执行失败：{err_msg}", error=err_msg)

        if res.output:
            protected, offloaded_path = await protect_tool_output(
                res.output, call_id=call_id, max_chars=max_output_chars, offload_sink=offload_sink
            )
            res.output = protected
            if offloaded_path:
                res.data["offloaded_file"] = offloaded_path
        return res
