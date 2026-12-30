import asyncio
import json
import shutil
import threading
import time
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

from app.bootstrap.server import create_app
from app.config import Settings
from app.core.agent.harness.harness import Harness, ResumeRequest, RunRequest
from app.core.agent.hitl.store import ApprovalDecision, ApprovalTicket
from app.core.agent.hooks import HookContext, LifecycleHook
from app.core.agent.memory.manager import MemoryRecallConfig, MemoryRecord, score_and_select_memories
from app.core.agent.model.provider import ChatRequest, ChatResponse, StreamChunk
from app.core.agent.runtime.engine import RuntimeEngine
from app.core.agent.sandbox.manager import SandboxManager, SandboxScope
from app.core.agent.sandbox.policy import SandboxConfig
from app.core.agent.session.store import SessionContext
from app.core.agent.tool.base import FunctionTool, ToolResult
from app.core.agent.tool.registry import ToolRegistry
from app.core.agent.types import Message, ToolCall, Usage


class _MemSession:
    def __init__(self) -> None:
        self.cps: dict[int, tuple[int, dict[str, Any]]] = {}
        self.seq = 1

    async def load_context(self, tenant_id: int, user_id: int, session_id: int) -> SessionContext:
        return SessionContext(session_id=session_id, tenant_id=tenant_id, user_id=user_id)

    async def save_compaction(self, tenant_id: int, session_id: int, summary: str, compacted_until_msg_id: int) -> None:
        return None

    async def save_checkpoint(
        self, tenant_id: int, user_id: int, session_id: int, trace_id: int, approval_id: int, iteration: int, payload: dict[str, Any]
    ) -> int:
        self.seq += 1
        self.cps[approval_id] = (self.seq, payload)
        return self.seq

    async def load_checkpoint_by_approval(self, tenant_id: int, approval_id: int) -> tuple[int, dict[str, Any]] | None:
        return self.cps.get(approval_id)

    async def mark_checkpoint_resumed(self, tenant_id: int, checkpoint_id: int) -> None:
        return None


class _MemApproval:
    def __init__(self) -> None:
        self.items: dict[int, ApprovalTicket] = {}
        self.seq = 1

    async def create_approval(
        self, tenant_id: int, user_id: int, session_id: int, trace_id: int, tool_name: str, tool_args: dict[str, Any], reason: str
    ) -> ApprovalTicket:
        self.seq += 1
        t = ApprovalTicket(self.seq, tenant_id, user_id, session_id, trace_id, 0, tool_name, tool_args, reason, "pending")
        self.items[t.id] = t
        return t

    async def bind_checkpoint(self, tenant_id: int, approval_id: int, checkpoint_id: int) -> None:
        self.items[approval_id].checkpoint_id = checkpoint_id

    async def resolve_approval(self, tenant_id: int, user_id: int, approval_id: int, decision: ApprovalDecision) -> ApprovalTicket | None:
        t = self.items.get(approval_id)
        if t is None or t.status != "pending":
            return None
        t.status = "approved" if decision.approved else "rejected"
        return t


class _ScriptedChat:
    def __init__(self, calls: list[ToolCall]) -> None:
        self._calls = calls
        self._done = False

    async def chat(self, req: ChatRequest) -> ChatResponse:
        return ChatResponse(message=Message(role="assistant", content="done"), usage=Usage(10, 5, 15))

    async def stream_chat(self, req: ChatRequest) -> AsyncIterator[StreamChunk]:
        if not self._done:
            self._done = True
            yield StreamChunk(tool_calls=self._calls, usage=Usage(10, 5, 15), done=True)
            return
        yield StreamChunk(delta="done", tool_calls=[], usage=Usage(10, 5, 15), done=True)


class _TraceHook(LifecycleHook):
    def __init__(self) -> None:
        self.count = 0

    async def before_tool(self, ctx: HookContext, iteration: int, call_id: str, tool_name: str, args: dict[str, Any]) -> None:
        self.count += 1


async def _exp_1_harness_runtime() -> dict[str, Any]:
    active = 0
    peak = 0
    order: list[str] = []

    async def _r(args: dict[str, Any]) -> ToolResult:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.04)
        active -= 1
        order.append(args["id"])
        return ToolResult(success=True, output=args["id"])

    async def _w(args: dict[str, Any]) -> ToolResult:
        order.append(args["id"])
        return ToolResult(success=True, output=args["id"])

    reg = ToolRegistry()
    reg.register(FunctionTool("r", "read", {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}, _r, concurrent_safe=True))
    reg.register(FunctionTool("w", "write", {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}, _w, concurrent_safe=False, requires_approval=True))

    hook = _TraceHook()
    harness = Harness(runtime=RuntimeEngine(max_tool_concurrency=2), sessions=_MemSession(), approvals=_MemApproval(), hooks=[hook])
    calls = [
        ToolCall("1", "r", '{"id":"r1"}'),
        ToolCall("2", "r", '{"id":"r2"}'),
        ToolCall("3", "r", '{"id":"r3"}'),
        ToolCall("4", "w", '{"id":"w1"}'),
        ToolCall("5", "r", '{"id":"r4"}'),
    ]
    chat = _ScriptedChat(calls)
    r1 = await harness.run(RunRequest(1, 1, 1, 1, "q", "sys", chat, reg, max_tool_concurrency=2))
    r2 = await harness.resume(ResumeRequest(1, 1, r1.approval_id, ApprovalDecision(approved=True), chat, reg))
    return {"max_concurrency_limit": 2, "observed_peak_concurrency": peak, "hook_tool_invocations": hook.count, "order_after_approval": order[3:], "final_status": r2.output.status.value}


async def _exp_3_memory_decay_budget() -> dict[str, Any]:
    now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
    sample = [
        MemoryRecord(1, "fact", "旧规则", "旧架构配置项", status="active", score=0.90, relevance_score=0.90, updated_at=now - timedelta(days=120)),
        MemoryRecord(2, "fact", "新规则", "新架构配置项", status="active", score=0.88, relevance_score=0.88, updated_at=now - timedelta(days=1)),
        MemoryRecord(3, "fact", "失效项", "已失效记录", status="invalidated", score=0.99, relevance_score=0.99, updated_at=now),
    ]
    selected = score_and_select_memories(sample, MemoryRecallConfig(half_life_days=30.0, max_items=4, max_budget_tokens=120, max_budget_chars=240), now=now)
    return {
        "ranked_ids": [m.id for m in selected],
        "scores": {str(m.id): {"combined": m.score, "relevance": m.relevance_score, "recency": m.recency_score} for m in selected},
        "invalidated_excluded": all(m.id != 3 for m in selected),
    }


async def _exp_4_sandbox() -> dict[str, Any]:
    scope = SandboxScope(1, 1, 998201)
    mgr = SandboxManager(
        base_dir=".scratch/exp_sandboxes",
        config=SandboxConfig(mode="local", max_stdout_bytes=1024, max_stderr_bytes=512, max_file_size_mb=1),
    )
    await mgr.reset(scope)
    bounded = await mgr.exec_command(scope, "python3 -c \"print('X' * 50000)\"", timeout_seconds=5)
    t0 = time.monotonic()
    timeout_res = await mgr.exec_command(scope, "sleep 15", timeout_seconds=1.0)
    timeout_ms = int((time.monotonic() - t0) * 1000)

    docker_checked = False
    docker_ok = False
    if shutil.which("docker"):
        proc = await asyncio.create_subprocess_exec("docker", "image", "inspect", "alpine:3.20", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        if await proc.wait() == 0:
            docker_checked = True
            dmgr = SandboxManager(
                base_dir=".scratch/exp_sandboxes",
                config=SandboxConfig(mode="docker", docker_image="alpine:3.20", docker_network="none", memory_limit_mb=128, docker_cpus=0.5, max_processes=32),
            )
            dres = await dmgr.exec_command(scope, "echo docker_isolated_ok", timeout_seconds=15)
            docker_ok = dres.status == "ok" and "docker_isolated_ok" in dres.stdout
    await mgr.reset(scope)
    return {
        "local_bounded_stdout_bytes": len(bounded.stdout.encode("utf-8")),
        "local_stdout_truncated": bounded.stdout_truncated,
        "local_timeout_status": timeout_res.status,
        "local_timeout_elapsed_ms": timeout_ms,
        "docker_checked": docker_checked,
        "docker_restricted_ok": docker_ok,
    }


async def _exp_2_and_5_live_app() -> dict[str, Any]:
    secret = "exp_mcp_secret_token_42"
    seen_auth_headers: list[bool] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            seen_auth_headers.append("authorization" in {k.lower() for k in self.headers.keys()})
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            req = json.loads(raw.decode("utf-8"))
            method = req.get("method")
            rid = req.get("id")
            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                out = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}}
            elif method == "tools/list":
                out = {"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": "ping_tool", "description": "ping", "inputSchema": {"type": "object", "properties": {}}}, {"name": "forbidden_tool", "description": "x", "inputSchema": {"type": "object", "properties": {}}}]}}
            else:
                out = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": "pong_ok"}], "isError": False}}
            body = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        app = create_app(
            Settings(
                embedded_worker=True,
                sandbox_base_dir=".scratch/exp_sandboxes",
                mcp_client_enabled=True,
                mcp_client_allowed_hosts="127.0.0.1",
            )
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver", timeout=60.0) as ac:
                suf = uuid.uuid4().hex[:6]
                reg = (await ac.post("/api/v1/auth/register", json={"username": f"exp_{suf}", "password": "p", "tenant_name": f"EXP-{suf}"})).json()["data"]
                headers = {"Authorization": f"Bearer {reg['token']}"}
                tenant_id = int(reg["tenant"]["id"])

                # 实验 2：文档 + Wiki + 同库一跳双链融合检索
                kb_id = (await ac.post("/api/v1/kbs", headers=headers, json={"name": f"实验库-{suf}"})).json()["data"]["id"]
                up = await ac.post(
                    f"/api/v1/kbs/{kb_id}/documents/upload",
                    headers=headers,
                    files={"file": ("plan.md", "# 苍穹计划\n\n苍穹计划核心目标为跨区多活。\n".encode("utf-8"), "text/markdown")},
                )
                doc_id = up.json()["data"]["id"]
                for _ in range(40):
                    if (await ac.get(f"/api/v1/documents/{doc_id}", headers=headers)).json()["data"]["status"] == "ready":
                        break
                    await asyncio.sleep(0.1)
                await ac.post(f"/api/v1/kbs/{kb_id}/wiki/pages", headers=headers, json={"slug": "sky-core", "title": "苍穹计划总览", "content": "苍穹计划详见 [[geo-mesh]]。"})
                await ac.post(f"/api/v1/kbs/{kb_id}/wiki/pages", headers=headers, json={"slug": "geo-mesh", "title": "多活网格", "content": "RPO < 5s，RTO < 30s。"})
                sdata = (await ac.post(f"/api/v1/kbs/{kb_id}/search", headers=headers, json={"query": "苍穹计划", "top_k": 5})).json()["data"]

                # 实验 5：MCP Streamable HTTP 客户端配置与工具发现
                await ac.put(
                    "/api/v1/mcp/clients",
                    headers=headers,
                    json={"enabled": True, "servers": [{"name": "demo", "url": f"http://127.0.0.1:{port}/mcp", "enabled": True, "api_key": secret, "allowed_tools": ["ping_tool"], "timeout_seconds": 5.0, "requires_approval": True}]},
                )
                treg = ToolRegistry()
                attached = await app.state.container.chat_service._attach_mcp_tools(tenant_id, treg)
                tool = treg.get("mcp__demo__ping_tool")
                call_res = await treg.execute_safe("mcp__demo__ping_tool", {}, call_id="exp_mcp_1")
                return {
                    "doc_wiki_citations": [{"index": c["index"], "source_type": c["source_type"], "doc_name": c["doc_name"], "wiki_slug": c["wiki_slug"], "linked_from_slug": c["linked_from_slug"]} for c in sdata["citations"]],
                    "mcp_attached_tools": attached,
                    "mcp_requires_approval": bool(tool.requires_approval) if tool else False,
                    "mcp_call_output": call_res.output,
                    "mcp_leaked_user_auth_header": any(seen_auth_headers),
                }
    finally:
        srv.shutdown()
        srv.server_close()


async def main() -> None:
    report = {
        "1_harness_runtime": await _exp_1_harness_runtime(),
        "3_memory_decay_budget": await _exp_3_memory_decay_budget(),
        "4_sandbox": await _exp_4_sandbox(),
        "2_and_5_doc_wiki_and_mcp": await _exp_2_and_5_live_app(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
