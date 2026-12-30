import re
from typing import Any

import httpx

from app.core.agent.mcp.manager import MCPClientManager, MCPClientPolicy, MCPDiscoveryEntry
from app.core.agent.tool.base import FunctionTool, ToolResult
from app.core.agent.tool.registry import ToolRegistry

_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def make_mcp_tool_name(server_name: str, remote_tool_name: str) -> str:
    srv = _SAFE_TOKEN_RE.sub("_", server_name.strip()).strip("_") or "mcp"
    tool = _SAFE_TOKEN_RE.sub("_", remote_tool_name.strip()).strip("_") or "tool"
    return f"mcp__{srv}__{tool}"


def _normalize_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    normalized = dict(schema)
    normalized.setdefault("type", "object")
    normalized.setdefault("properties", {})
    return normalized


async def register_mcp_tools(
    registry: ToolRegistry,
    manager: MCPClientManager,
    policy: MCPClientPolicy,
    transport: httpx.AsyncBaseTransport | None = None,
    *,
    tenant_id: int = 0,
) -> tuple[list[str], dict[str, str]]:
    report = await manager.discover(policy, transport=transport, tenant_id=tenant_id)
    registered_names: list[str] = []

    for entry in report.entries:
        tool = _adapt_entry(entry, manager, policy.allowed_hosts, transport, tenant_id)
        registry.register(tool)
        registered_names.append(tool.name)

    return registered_names, report.errors


def _adapt_entry(
    entry: MCPDiscoveryEntry,
    manager: MCPClientManager,
    allowed_hosts: list[str],
    transport: httpx.AsyncBaseTransport | None,
    tenant_id: int,
) -> FunctionTool:
    server = entry.server
    remote = entry.tool
    local_name = make_mcp_tool_name(server.name, remote.name)
    needs_approval = bool(server.requires_approval) or (remote.name in set(server.approval_tools))
    approval_reason = (
        f"外部 MCP 工具调用需人工审批：服务 {server.name} / 工具 {remote.name}，请核对入参并确认允许数据外发。"
        if needs_approval
        else ""
    )

    async def _invoke(args: dict[str, Any]) -> ToolResult:
        res = await manager.call_tool(
            server=server,
            tool_name=remote.name,
            arguments=args,
            allowed_hosts=allowed_hosts,
            transport=transport,
            tenant_id=tenant_id,
        )
        return ToolResult(
            success=res.success,
            output=res.output,
            data={"mcp_server": server.name, "mcp_tool": remote.name},
            error=res.error,
        )

    desc = remote.description or f"调用外部 MCP 服务 {server.name} 的 {remote.name} 工具"
    return FunctionTool(
        name=local_name,
        description=f"[MCP:{server.name}] {desc}",
        parameters=_normalize_schema(remote.input_schema),
        handler=_invoke,
        concurrent_safe=bool(server.concurrent_safe),
        requires_approval=needs_approval,
        approval_reason=approval_reason,
    )
