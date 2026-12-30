import asyncio
import json
from collections import Counter
from dataclasses import replace

import httpx
import pytest

from app.core.agent.mcp.client import MCPServerConfig
from app.core.agent.mcp.manager import MCPClientManager, MCPClientPolicy


def _server(name: str, api_key: str = "") -> MCPServerConfig:
    return MCPServerConfig(
        name=name, url=f"https://mcp.test/{name}", enabled=True, api_key=api_key, allowed_tools=["echo"]
    )


def _rpc(data: dict, result: dict, session_id: str = "") -> httpx.Response:
    headers = {"Mcp-Session-Id": session_id} if session_id else {}
    return httpx.Response(200, headers=headers, json={"jsonrpc": "2.0", "id": data["id"], "result": result})


@pytest.mark.asyncio
async def test_discovery_overlaps_multiple_servers_and_preserves_policy_order() -> None:
    list_barrier = asyncio.Barrier(3)
    completion_order = []

    async def handle(request: httpx.Request) -> httpx.Response:
        server_name = request.url.path.lstrip("/")
        data = json.loads(request.content)
        if data["method"] == "initialize":
            return _rpc(data, {})
        if data["method"] == "notifications/initialized":
            return httpx.Response(204)

        # 串行发现会在第一个服务等待超时，只有同时发出三个发现请求才能通过。
        await asyncio.wait_for(list_barrier.wait(), timeout=1)
        await asyncio.sleep({"slow": 0.04, "broken": 0.02, "fast": 0}[server_name])
        completion_order.append(server_name)
        if server_name == "broken":
            return httpx.Response(503, text="offline")
        return _rpc(data, {"tools": [{"name": "echo"}, {"name": "outside_whitelist"}]})

    servers = [_server(name) for name in ("slow", "broken", "fast")]
    manager = MCPClientManager(transport=httpx.MockTransport(handle))
    try:
        report = await manager.discover(MCPClientPolicy(True, servers, ["mcp.test"]), tenant_id=15)
        assert completion_order == ["fast", "broken", "slow"]
        assert [(entry.server.name, entry.tool.name) for entry in report.entries] == [("slow", "echo"), ("fast", "echo")]
        assert list(report.errors) == ["broken"]
        assert "HTTP 503" in report.errors["broken"]
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_discovered_session_reused_per_tenant_credentials_url_and_whitelist() -> None:
    initializations = []
    notices = Counter()

    async def handle(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        scope = (request.url.path, request.headers.get("x-api-key"))
        sid = request.headers.get("mcp-session-id")
        if data["method"] == "initialize":
            assert sid is None
            initializations.append(scope)
            return _rpc(data, {}, f"sid-{len(initializations)}")
        assert sid
        if data["method"] == "notifications/initialized":
            notices[sid] += 1
            return httpx.Response(204)
        if data["method"] == "tools/list":
            return _rpc(data, {"tools": [{"name": "echo"}]})
        return _rpc(data, {"content": [{"type": "text", "text": sid}]})

    manager = MCPClientManager(transport=httpx.MockTransport(handle))
    hosts = ["mcp.test"]
    server = _server("echo", "secret-alpha")
    try:
        assert (await manager.discover(MCPClientPolicy(True, [server], hosts), tenant_id=31)).entries
        results = await asyncio.gather(
            *(manager.call_tool(server, "echo", {}, hosts, tenant_id=31) for _ in range(3))
        )
        assert [result.output for result in results] == ["sid-1"] * 3

        for scoped_server, scoped_hosts, tenant_id, expected_sid in (
            (replace(server, api_key="secret-beta"), hosts, 31, "sid-2"),
            (replace(server, url="https://mcp.test/moved"), hosts, 31, "sid-3"),
            (server, hosts, 32, "sid-4"),
            (server, ["elsewhere.test", *hosts], 31, "sid-5"),
            (server, hosts, 31, "sid-1"),
        ):
            result = await manager.call_tool(scoped_server, "echo", {}, scoped_hosts, tenant_id=tenant_id)
            assert result.success and result.output == expected_sid
        assert len(initializations) == 5
        assert notices == {f"sid-{n}": 1 for n in range(1, 6)}
    finally:
        await manager.aclose()


@pytest.mark.parametrize("status", [400, 404])
@pytest.mark.asyncio
async def test_expired_mcp_session_is_reinitialized_once_for_concurrent_calls(status: int) -> None:
    initialize_count = 0
    stale_calls = asyncio.Barrier(2)
    attempted_sessions = []

    async def handle(request: httpx.Request) -> httpx.Response:
        nonlocal initialize_count
        data = json.loads(request.content)
        sid = request.headers.get("mcp-session-id")
        if data["method"] == "initialize":
            initialize_count += 1
            assert sid is None
            return _rpc(data, {}, f"sid-{initialize_count}")
        if data["method"] == "notifications/initialized":
            return httpx.Response(204)
        if data["method"] == "tools/list":
            return _rpc(data, {"tools": [{"name": "echo"}]})
        attempted_sessions.append(sid)
        if sid == "sid-1":
            await asyncio.wait_for(stale_calls.wait(), timeout=1)
            return httpx.Response(status, text="invalid MCP session")
        return _rpc(data, {"content": [{"type": "text", "text": sid}]})

    manager = MCPClientManager(transport=httpx.MockTransport(handle))
    server = _server("echo")
    hosts = ["mcp.test"]
    try:
        assert (await manager.discover(MCPClientPolicy(True, [server], hosts), tenant_id=7)).entries
        results = await asyncio.gather(*(manager.call_tool(server, "echo", {}, hosts, tenant_id=7) for _ in range(2)))
        assert [result.output for result in results] == ["sid-2", "sid-2"]
        assert initialize_count == 2
        assert attempted_sessions == ["sid-1", "sid-1", "sid-2", "sid-2"]
    finally:
        await manager.aclose()


@pytest.mark.parametrize(("response_text", "expected_attempts"), [("invalid argument: session_label", 1), ("session expired", 2)])
@pytest.mark.asyncio
async def test_mcp_retries_only_explicit_session_expiry_and_at_most_once(
    response_text: str, expected_attempts: int
) -> None:
    initialized = 0
    attempts = 0

    async def handle(request: httpx.Request) -> httpx.Response:
        nonlocal initialized, attempts
        data = json.loads(request.content)
        if data["method"] == "initialize":
            initialized += 1
            return _rpc(data, {}, f"sid-{initialized}")
        if data["method"] == "notifications/initialized":
            return httpx.Response(204)
        attempts += 1
        return httpx.Response(400, text=response_text)

    manager = MCPClientManager(transport=httpx.MockTransport(handle))
    try:
        result = await manager.call_tool(_server("retry"), "echo", {}, ["mcp.test"], tenant_id=7)
        assert not result.success
        assert "HTTP 400" in result.error
        assert initialized == attempts == expected_attempts
    finally:
        await manager.aclose()
