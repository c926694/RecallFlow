from typing import Any

from app.core.agent.sandbox.manager import SandboxManager, SandboxScope
from app.core.agent.tool.base import FunctionTool, ToolResult
from app.core.agent.tool.registry import ToolRegistry


class SessionOffloadSink:
    def __init__(self, manager: SandboxManager, scope: SandboxScope) -> None:
        self._manager = manager
        self._scope = scope

    async def offload_tool_output(self, call_id: str, content: str) -> str:
        return await self._manager.offload_output(self._scope, call_id, content)


def register_sandbox_tools(registry: ToolRegistry, manager: SandboxManager, scope: SandboxScope) -> None:
    async def _exec(args: dict[str, Any]) -> ToolResult:
        res = await manager.exec_command(
            scope,
            command=str(args["command"]),
            work_dir=str(args.get("work_dir") or "."),
            timeout_seconds=float(args.get("timeout_seconds") or 0),
        )
        text = f"mode={res.execution_mode} status={res.status} exit_code={res.exit_code} duration_ms={res.duration_ms}\n"
        if res.stdout:
            suffix = "\n...[stdout 已按上限截断]" if res.stdout_truncated else ""
            text += f"stdout:\n{res.stdout}{suffix}\n"
        if res.stderr:
            suffix = "\n...[stderr 已按上限截断]" if res.stderr_truncated else ""
            text += f"stderr:\n{res.stderr}{suffix}\n"
        if res.error_message:
            text += f"error: {res.error_message}\n"
        return ToolResult(
            success=res.status == "ok",
            output=text.strip(),
            data={
                "exit_code": res.exit_code,
                "status": res.status,
                "duration_ms": res.duration_ms,
                "execution_mode": res.execution_mode,
                "stdout_truncated": res.stdout_truncated,
                "stderr_truncated": res.stderr_truncated,
            },
            error=res.error_message,
        )

    async def _ls(args: dict[str, Any]) -> ToolResult:
        entries = await manager.list_files(scope, str(args.get("path") or "."))
        lines = [f"{'[DIR]' if e.is_dir else '[FILE]'} {e.path} ({e.size} B)" for e in entries]
        return ToolResult(
            success=True,
            output="\n".join(lines) if lines else "当前目录为空。",
            data={"files": [{"path": e.path, "is_dir": e.is_dir, "size": e.size} for e in entries]},
        )

    async def _read(args: dict[str, Any]) -> ToolResult:
        content = await manager.read_file(
            scope,
            rel_path=str(args["path"]),
            start_line=int(args.get("start_line") or 0),
            end_line=int(args.get("end_line") or 0),
        )
        return ToolResult(success=True, output=content, data={"path": args["path"]})

    async def _write(args: dict[str, Any]) -> ToolResult:
        n = await manager.write_file(
            scope, rel_path=str(args["path"]), content=str(args["content"]), append=bool(args.get("append", False))
        )
        return ToolResult(success=True, output=f"已写入 {args['path']}（{n} 字节）。", data={"path": args["path"], "bytes": n})

    async def _edit(args: dict[str, Any]) -> ToolResult:
        count = await manager.edit_file(scope, str(args["path"]), str(args["old_text"]), str(args["new_text"]))
        return ToolResult(success=True, output=f"已完成 {args['path']} 的 {count} 处替换。", data={"path": args["path"], "replacements": count})

    async def _diff(args: dict[str, Any]) -> ToolResult:
        diff = await manager.diff_file(scope, str(args["path"]), str(args["proposed_content"]))
        return ToolResult(success=True, output=diff or "文件内容无差异。", data={"path": args["path"]})

    registry.register(
        FunctionTool(
            name="shell_exec",
            description="在会话隔离 Shell 沙箱内执行命令（支持 grep、awk、python 数据处理等）",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "minLength": 1},
                    "work_dir": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 120},
                },
                "required": ["command"],
            },
            handler=_exec,
            concurrent_safe=False,
        )
    )
    registry.register(
        FunctionTool(
            name="sandbox_ls",
            description="列出当前会话沙箱工作区内的文件与目录",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
            handler=_ls,
            concurrent_safe=True,
        )
    )
    registry.register(
        FunctionTool(
            name="sandbox_read_file",
            description="读取沙箱工作区内文件内容，支持按起止行号读取超长工具输出文件",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
            handler=_read,
            concurrent_safe=True,
        )
    )
    registry.register(
        FunctionTool(
            name="sandbox_write",
            description="在沙箱工作区写入或追加文本文件",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "content": {"type": "string"},
                    "append": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
            handler=_write,
            concurrent_safe=False,
        )
    )
    registry.register(
        FunctionTool(
            name="sandbox_edit",
            description="精确替换沙箱文件内唯一匹配的文本片段",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "old_text": {"type": "string", "minLength": 1},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=_edit,
            concurrent_safe=False,
        )
    )
    registry.register(
        FunctionTool(
            name="sandbox_diff",
            description="对比沙箱现有文件与拟修改内容的 Unified Diff 差异",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1},
                    "proposed_content": {"type": "string"},
                },
                "required": ["path", "proposed_content"],
            },
            handler=_diff,
            concurrent_safe=True,
        )
    )
