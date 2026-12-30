import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlparse

import httpx

DEFAULT_MCP_TIMEOUT_SECONDS = 15.0
MIN_MCP_TIMEOUT_SECONDS = 1.0
MAX_MCP_TIMEOUT_SECONDS = 60.0
DEFAULT_MCP_MAX_OUTPUT_CHARS = 16000
DEFAULT_MCP_MAX_RESPONSE_BYTES = 1024 * 1024
_SERVER_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$")
_EXPIRED_SESSION_RE = re.compile(
    r"\b(?:invalid|expired|unknown|terminated|no valid)\s+(?:mcp[-\s]+)?session\b"
    r"|\b(?:mcp[-\s]+)?session(?:[-\s]+id)?\s+(?:(?:is|was|has)\s+)?"
    r"(?:invalid|expired|terminated|not found|does not exist)\b"
    r"|会话(?:已)?(?:失效|过期|无效)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class MCPServerConfig:
    name: str
    url: str
    enabled: bool = False
    api_key: str = ""
    auth_header: str = "X-API-Key"
    allowed_tools: list[str] = field(default_factory=list)
    timeout_seconds: float = DEFAULT_MCP_TIMEOUT_SECONDS
    requires_approval: bool = True
    approval_tools: list[str] = field(default_factory=list)
    concurrent_safe: bool = False
    max_output_chars: int = DEFAULT_MCP_MAX_OUTPUT_CHARS
    max_response_bytes: int = DEFAULT_MCP_MAX_RESPONSE_BYTES


@dataclass(slots=True)
class RemoteMCPTool:
    server_name: str
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


@dataclass(slots=True)
class MCPCallResult:
    success: bool
    output: str
    is_error: bool = False
    error: str = ""
    raw_content: list[dict[str, Any]] = field(default_factory=list)


def validate_mcp_server_name(name: str) -> str:
    clean = name.strip()
    if not _SERVER_NAME_RE.match(clean):
        raise ValueError("MCP 服务名称仅允许字母、数字、下划线或短横线，且长度不超过 32 字符")
    return clean


def validate_mcp_server_url(url: str, allowed_hosts: Sequence[str] | None = None) -> str:
    clean = url.strip()
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("MCP 服务地址必须为合法的 http 或 https URL")
    if parsed.username or parsed.password:
        raise ValueError("MCP 服务地址禁止内嵌认证凭据")
    # 强制显式主机白名单（Fail-Closed）：空白名单拒绝一切外部 MCP 地址
    host_whitelist = {h.strip().lower().rstrip(".") for h in (allowed_hosts or []) if h.strip()}
    if not host_whitelist:
        raise ValueError("未配置部署级外部 MCP 主机白名单（MCP_CLIENT_ALLOWED_HOSTS），拒绝连接外部服务")
    hostname = parsed.hostname.lower().rstrip(".")
    if hostname not in host_whitelist:
        raise ValueError(f"MCP 服务主机 {parsed.hostname} 不在部署级允许白名单内")
    return clean


def sanitize_mcp_text(text: str, secrets_to_redact: Sequence[str] = ()) -> str:
    cleaned = text
    for sec in secrets_to_redact:
        token = sec.strip()
        if len(token) >= 6 and token in cleaned:
            cleaned = cleaned.replace(token, "[REDACTED]")
    return cleaned


class _MCPSessionExpired(RuntimeError):
    pass


class _BorrowedTransport(httpx.AsyncBaseTransport):
    def __init__(self, transport: httpx.AsyncBaseTransport) -> None:
        self._transport = transport

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._transport.handle_async_request(request)


class StreamableHTTPMCPClient:
    def __init__(
        self,
        config: MCPServerConfig,
        allowed_hosts: Sequence[str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = replace(config)
        self._url = validate_mcp_server_url(config.url, allowed_hosts=allowed_hosts)
        self._timeout = max(MIN_MCP_TIMEOUT_SECONDS, min(float(config.timeout_seconds), MAX_MCP_TIMEOUT_SECONDS))
        self._max_response_bytes = max(1024, int(config.max_response_bytes or DEFAULT_MCP_MAX_RESPONSE_BYTES))
        # 注入的传输层可能被多个客户端共用，由调用方关闭。
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout),
            transport=_BorrowedTransport(transport) if transport is not None else None,
            follow_redirects=False,
        )
        self._session_id: str = ""
        self._session_generation = 0
        self._initialized = False
        self._initialize_result: dict[str, Any] = {}
        self._initialize_lock = asyncio.Lock()
        self._req_seq: int = 0

    async def aclose(self) -> None:
        await self._http.aclose()

    def _build_headers(self, session_id: str) -> dict[str, str]:
        # 仅携带管理员为该 MCP 服务单独配置的凭据，绝不透传当前登录用户的 JWT 或 Cookie
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        api_key = self._config.api_key.strip()
        if api_key:
            auth_header = self._config.auth_header.strip() or "X-API-Key"
            if auth_header.lower() == "authorization":
                headers["Authorization"] = api_key if api_key.lower().startswith("bearer ") else f"Bearer {api_key}"
            else:
                headers[auth_header] = api_key
        return headers

    def _next_id(self) -> int:
        self._req_seq += 1
        return self._req_seq

    async def _rpc(
        self, method: str, params: dict[str, Any], *, session_id: str = "", notify: bool = False
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        req_id: int | None = None
        if not notify:
            req_id = self._next_id()
            payload["id"] = req_id
        payload["params"] = params

        async def _execute_request() -> dict[str, Any]:
            # 禁用自动重定向防止凭据跨主机泄露或绕过主机白名单；流式读取严格受总字节与总耗时约束
            async with self._http.stream("POST", self._url, headers=self._build_headers(session_id), json=payload) as resp:
                if not resp.is_success:
                    if session_id and resp.status_code == 404:
                        raise _MCPSessionExpired("MCP 服务返回 HTTP 404，会话已失效")
                    err_raw = await _read_bounded_bytes(resp, max_bytes=min(4096, self._max_response_bytes))
                    body = err_raw.decode("utf-8", errors="replace")
                    preview = sanitize_mcp_text(body, [self._config.api_key])[:300]
                    msg = f"MCP 服务返回 HTTP {resp.status_code}：{preview}"
                    if session_id and resp.status_code == 400 and _EXPIRED_SESSION_RE.search(body):
                        raise _MCPSessionExpired(msg)
                    raise RuntimeError(msg)

                if method == "initialize":
                    self._session_id = resp.headers.get("Mcp-Session-Id", "").strip()
                if notify:
                    if resp.status_code not in {200, 202, 204}:
                        raise RuntimeError(f"MCP 通知返回非预期状态码 HTTP {resp.status_code}")
                    return {}

                assert req_id is not None
                content_type = resp.headers.get("Content-Type", "").lower()
                if "text/event-stream" in content_type:
                    return await _read_sse_response_for_id(resp, req_id=req_id, max_bytes=self._max_response_bytes)
                raw_bytes = await _read_bounded_bytes(resp, max_bytes=self._max_response_bytes)
                return _parse_json_rpc_for_id(raw_bytes, req_id=req_id)

        # 使用总超时墙钟上限，防止慢速滴流响应绕过单次读超时
        try:
            data = await asyncio.wait_for(_execute_request(), timeout=self._timeout)
        except asyncio.TimeoutError as exc:
            raise httpx.ReadTimeout(f"MCP 请求超过总耗时上限 {self._timeout:g}s") from exc

        if notify:
            return {}
        if "error" in data and data["error"]:
            err = data["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise RuntimeError(sanitize_mcp_text(f"MCP RPC 错误：{msg}", [self._config.api_key]))
        return dict(data.get("result") or {})

    async def initialize(self) -> dict[str, Any]:
        async with self._initialize_lock:
            if not self._initialized:
                await self._initialize()
            return self._initialize_result

    async def _initialize(self) -> None:
        self._initialized = False
        self._session_id = ""
        result = await self._rpc(
            "initialize",
            params={
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "RecallFlow-MCP-Client", "version": "1.0.0"},
            },
        )
        # 严格校验 initialized 握手通知结果，禁止吞错
        await self._rpc("notifications/initialized", params={}, session_id=self._session_id, notify=True)
        self._initialize_result = result
        self._session_generation += 1
        self._initialized = True

    async def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        await self.initialize()
        generation, session_id = self._session_generation, self._session_id
        try:
            return await self._rpc(method, params, session_id=session_id)
        except _MCPSessionExpired:
            # 同一批请求同时发现过期时，仅第一个请求重新握手。
            async with self._initialize_lock:
                if self._session_generation == generation:
                    await self._initialize()
                generation, session_id = self._session_generation, self._session_id
        try:
            return await self._rpc(method, params, session_id=session_id)
        except _MCPSessionExpired:
            async with self._initialize_lock:
                if self._session_generation == generation:
                    self._initialized = False
                    self._session_id = ""
            raise

    async def list_tools(self) -> list[RemoteMCPTool]:
        result = await self._call("tools/list", params={})
        raw_tools = result.get("tools") or []
        discovered: list[RemoteMCPTool] = []
        for item in raw_tools:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            schema = item.get("inputSchema")
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}}
            discovered.append(
                RemoteMCPTool(
                    server_name=self._config.name,
                    name=name,
                    description=str(item.get("description") or "").strip(),
                    input_schema=schema,
                )
            )
        return discovered

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> MCPCallResult:
        result = await self._call("tools/call", params={"name": tool_name, "arguments": arguments})
        is_error = bool(result.get("isError", False))
        raw_content = [c for c in (result.get("content") or []) if isinstance(c, dict)]
        parts: list[str] = []
        for block in raw_content:
            if block.get("type") == "text" and block.get("text") is not None:
                parts.append(str(block["text"]))
            else:
                parts.append(json.dumps(block, ensure_ascii=False))
        text = "\n".join(parts).strip()
        if not text and result:
            text = json.dumps(result, ensure_ascii=False)
        text = sanitize_mcp_text(text, [self._config.api_key])
        if self._config.max_output_chars > 0 and len(text) > self._config.max_output_chars:
            text = text[: self._config.max_output_chars] + "\n...[MCP 输出已截断]"
        if is_error:
            return MCPCallResult(
                success=False,
                output=text or "MCP 工具执行失败",
                is_error=True,
                error=text or "MCP 工具执行失败",
                raw_content=raw_content,
            )
        return MCPCallResult(success=True, output=text, is_error=False, raw_content=raw_content)


async def _read_bounded_bytes(resp: httpx.Response, max_bytes: int) -> bytes:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise RuntimeError(f"MCP 响应体超过 {max_bytes} 字节上限")
        buf.extend(chunk)
    return bytes(buf)


def _match_json_rpc_payload(parsed: Any, req_id: int) -> dict[str, Any] | None:
    if isinstance(parsed, dict):
        if "id" in parsed and parsed.get("id") == req_id:
            return parsed
        return None
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and "id" in item and item.get("id") == req_id:
                return item
    return None


def _parse_json_rpc_for_id(raw_bytes: bytes, req_id: int) -> dict[str, Any]:
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise RuntimeError("MCP 服务返回空响应体")
    parsed = json.loads(text)
    matched = _match_json_rpc_payload(parsed, req_id)
    if matched is not None:
        return matched
    if isinstance(parsed, dict) and "id" not in parsed:
        return parsed
    raise RuntimeError(f"MCP 响应中未找到请求 id={req_id} 对应的结果")


async def _read_sse_response_for_id(resp: httpx.Response, req_id: int, max_bytes: int) -> dict[str, Any]:
    # 按流式分片增量解析 SSE，一旦收到匹配当前 req_id 的 JSON-RPC 帧立即返回并关闭连接，不等待 EOF
    total_bytes = 0
    line_buf = bytearray()
    data_lines: list[str] = []

    def _try_flush_event() -> dict[str, Any] | None:
        if not data_lines:
            return None
        raw = "\n".join(data_lines).strip()
        data_lines.clear()
        if not raw or raw == "[DONE]":
            return None
        parsed = json.loads(raw)
        return _match_json_rpc_payload(parsed, req_id)

    async for chunk in resp.aiter_bytes():
        if not chunk:
            continue
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise RuntimeError(f"MCP SSE 响应超过 {max_bytes} 字节上限")
        line_buf.extend(chunk)
        while True:
            nl_idx = line_buf.find(b"\n")
            if nl_idx < 0:
                break
            raw_line = bytes(line_buf[:nl_idx])
            del line_buf[: nl_idx + 1]
            line = raw_line.rstrip(b"\r").decode("utf-8", errors="replace")
            if line == "":
                matched = _try_flush_event()
                if matched is not None:
                    return matched
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())

    # 流正常结束时处理尾部未以空行结尾的最后一帧
    if line_buf:
        tail = bytes(line_buf).rstrip(b"\r").decode("utf-8", errors="replace")
        if tail.startswith("data:"):
            data_lines.append(tail[5:].lstrip())
    matched = _try_flush_event()
    if matched is not None:
        return matched
    raise RuntimeError(f"MCP SSE 流已结束但未收到请求 id={req_id} 对应的响应")
