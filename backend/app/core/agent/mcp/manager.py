import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.core.agent.mcp.client import (
    MCPCallResult,
    MCPServerConfig,
    RemoteMCPTool,
    StreamableHTTPMCPClient,
    sanitize_mcp_text,
    validate_mcp_server_name,
)


@dataclass(slots=True)
class MCPClientPolicy:
    enabled: bool = False
    servers: list[MCPServerConfig] = field(default_factory=list)
    allowed_hosts: list[str] = field(default_factory=list)


@dataclass(slots=True)
class MCPDiscoveryEntry:
    server: MCPServerConfig
    tool: RemoteMCPTool


@dataclass(slots=True)
class MCPDiscoveryReport:
    entries: list[MCPDiscoveryEntry] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class _CachedClient:
    client: StreamableHTTPMCPClient
    borrowers: int = 0


class MCPClientManager:
    def __init__(self, transport: httpx.AsyncBaseTransport | None = None, max_cached_clients: int = 32) -> None:
        self._transport = transport
        self._max_cached_clients = max(1, max_cached_clients)
        self._clients: OrderedDict[tuple, _CachedClient] = OrderedDict()
        self._closed = False

    @asynccontextmanager
    async def _borrow_client(
        self,
        tenant_id: int,
        server: MCPServerConfig,
        allowed_hosts: Sequence[str] | None,
        transport: httpx.AsyncBaseTransport | None,
    ) -> AsyncIterator[StreamableHTTPMCPClient]:
        if self._closed:
            raise RuntimeError("MCP 客户端管理器已关闭")
        active_transport = transport if transport is not None else self._transport
        hosts = tuple(sorted(allowed_hosts or ()))
        key = (
            tenant_id, server.name, server.url, server.api_key, server.auth_header, hosts,
            server.timeout_seconds, server.max_response_bytes, id(active_transport), server.max_output_chars,
        )
        cached = self._clients.get(key)
        evicted = None
        if cached is None:
            client = StreamableHTTPMCPClient(server, allowed_hosts=hosts, transport=active_transport)
            if len(self._clients) >= self._max_cached_clients:
                idle_key = next((k for k, entry in self._clients.items() if entry.borrowers == 0), None)
                if idle_key is not None:
                    evicted = self._clients.pop(idle_key)
            if len(self._clients) < self._max_cached_clients:
                cached = self._clients[key] = _CachedClient(client)
        else:
            client = cached.client
        if cached is not None:
            cached.borrowers += 1
            self._clients.move_to_end(key)
        try:
            if evicted is not None:
                await evicted.client.aclose()
            yield client
        finally:
            if cached is None:
                await client.aclose()
            else:
                cached.borrowers -= 1
                if self._closed and cached.borrowers == 0:
                    await client.aclose()

    async def aclose(self) -> None:
        self._closed = True
        idle_clients = [entry.client for entry in self._clients.values() if entry.borrowers == 0]
        self._clients.clear()
        await asyncio.gather(*(client.aclose() for client in idle_clients))

    async def discover(
        self,
        policy: MCPClientPolicy,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        tenant_id: int = 0,
    ) -> MCPDiscoveryReport:
        report = MCPDiscoveryReport()
        # 默认关闭：仅当策略显式开启时才执行外部 MCP 服务发现
        if not policy.enabled:
            return report

        servers: list[tuple[MCPServerConfig, set[str]]] = []
        seen_servers: set[str] = set()
        for server in policy.servers:
            if not server.enabled:
                continue
            whitelist = {t.strip() for t in server.allowed_tools if t.strip()}
            # 严格白名单机制：未配置白名单时不暴露任何远端工具
            if not whitelist:
                continue
            clean_name = server.name.strip()
            if clean_name in seen_servers:
                continue
            seen_servers.add(clean_name)
            servers.append((server, whitelist))

        results = await asyncio.gather(
            *(self._discover_server(tenant_id, server, policy.allowed_hosts, transport) for server, _ in servers)
        )
        for (server, whitelist), (remote_tools, error) in zip(servers, results, strict=True):
            if error:
                report.errors[server.name] = error
            report.entries.extend(MCPDiscoveryEntry(server=server, tool=tool) for tool in remote_tools if tool.name in whitelist)
        return report

    async def _discover_server(
        self,
        tenant_id: int,
        server: MCPServerConfig,
        allowed_hosts: Sequence[str],
        transport: httpx.AsyncBaseTransport | None,
    ) -> tuple[list[RemoteMCPTool], str]:
        try:
            validate_mcp_server_name(server.name)
            async with self._borrow_client(tenant_id, server, allowed_hosts, transport) as client:
                return await client.list_tools(), ""
        except Exception as exc:
            return [], sanitize_mcp_text(str(exc) or exc.__class__.__name__, [server.api_key])

    async def call_tool(
        self,
        server: MCPServerConfig,
        tool_name: str,
        arguments: dict[str, Any],
        allowed_hosts: Sequence[str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        tenant_id: int = 0,
    ) -> MCPCallResult:
        if not server.enabled:
            return MCPCallResult(success=False, output="MCP 服务未启用", is_error=True, error="MCP 服务未启用")
        whitelist = {t.strip() for t in server.allowed_tools if t.strip()}
        if tool_name not in whitelist:
            return MCPCallResult(
                success=False,
                output=f"工具 {tool_name} 不在管理员配置的 MCP 白名单内",
                is_error=True,
                error="工具不在白名单内",
            )
        try:
            async with self._borrow_client(tenant_id, server, allowed_hosts, transport) as client:
                return await client.call_tool(tool_name, arguments)
        except (httpx.TimeoutException, TimeoutError):
            msg = f"外部 MCP 服务 {server.name} 调用超时（>{server.timeout_seconds:g}s）"
            return MCPCallResult(success=False, output=msg, is_error=True, error=msg)
        except Exception as exc:
            msg = sanitize_mcp_text(str(exc) or exc.__class__.__name__, [server.api_key])
            return MCPCallResult(success=False, output=f"外部 MCP 工具调用失败：{msg}", is_error=True, error=msg)
