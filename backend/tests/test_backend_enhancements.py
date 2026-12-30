import asyncio
import json
import os
import shutil
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from sqlalchemy import update

from app.bootstrap.server import create_app
from app.config import Settings
from app.common.text import estimate_tokens
from app.core.agent.harness.harness import Harness, ResumeRequest, RunRequest
from app.core.agent.hitl.store import ApprovalDecision, ApprovalTicket
from app.core.agent.hooks import HookContext, LifecycleHook
from app.core.agent.mcp.client import MCPServerConfig, StreamableHTTPMCPClient, validate_mcp_server_url
from app.core.agent.memory.manager import MemoryRecallConfig, MemoryRecord, score_and_select_memories
from app.core.agent.model.provider import ChatRequest, ChatResponse, StreamChunk
from app.core.agent.runtime.engine import RuntimeEngine
from app.core.agent.sandbox.manager import SandboxManager, SandboxScope
from app.core.agent.sandbox.policy import SandboxConfig, build_docker_exec_args
from app.core.agent.session.store import SessionContext
from app.core.agent.tool.base import FunctionTool, ToolResult
from app.core.agent.tool.registry import ToolRegistry
from app.core.agent.types import Message, RunStatus, ToolCall, Usage
from app.modules.chat.models import UserMemory
from app.modules.chat.prompts import build_system_prompt
from app.modules.user.models import Tenant


class _InMemorySessionStore:
    def __init__(self) -> None:
        self.checkpoints: dict[int, tuple[int, dict[str, Any]]] = {}
        self.resumed_ids: list[int] = []
        self._seq = 100

    async def load_context(self, tenant_id: int, user_id: int, session_id: int) -> SessionContext:
        return SessionContext(session_id=session_id, tenant_id=tenant_id, user_id=user_id)

    async def save_compaction(self, tenant_id: int, session_id: int, summary: str, compacted_until_msg_id: int) -> None:
        return None

    async def save_checkpoint(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        approval_id: int,
        iteration: int,
        payload: dict[str, Any],
    ) -> int:
        self._seq += 1
        cp_id = self._seq
        self.checkpoints[approval_id] = (cp_id, payload)
        return cp_id

    async def load_checkpoint_by_approval(self, tenant_id: int, approval_id: int) -> tuple[int, dict[str, Any]] | None:
        return self.checkpoints.get(approval_id)

    async def mark_checkpoint_resumed(self, tenant_id: int, checkpoint_id: int) -> None:
        self.resumed_ids.append(checkpoint_id)


class _InMemoryApprovalStore:
    def __init__(self) -> None:
        self.tickets: dict[int, ApprovalTicket] = {}
        self._seq = 200

    async def create_approval(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        tool_name: str,
        tool_args: dict[str, Any],
        reason: str,
    ) -> ApprovalTicket:
        self._seq += 1
        ticket = ApprovalTicket(
            id=self._seq,
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            trace_id=trace_id,
            checkpoint_id=0,
            tool_name=tool_name,
            tool_args=tool_args,
            reason=reason,
            status="pending",
        )
        self.tickets[ticket.id] = ticket
        return ticket

    async def bind_checkpoint(self, tenant_id: int, approval_id: int, checkpoint_id: int) -> None:
        self.tickets[approval_id].checkpoint_id = checkpoint_id

    async def resolve_approval(
        self, tenant_id: int, user_id: int, approval_id: int, decision: ApprovalDecision
    ) -> ApprovalTicket | None:
        ticket = self.tickets.get(approval_id)
        if ticket is None or ticket.status != "pending":
            return None
        ticket.status = "approved" if decision.approved else "rejected"
        ticket.decision = decision.decision_type
        ticket.edited_args = decision.edited_args
        ticket.decision_note = decision.note
        return ticket


class _ScriptedChatProvider:
    def __init__(self, turns: list[tuple[str, list[ToolCall]]]) -> None:
        self._turns = list(turns)
        self._idx = 0
        self.seen_messages: list[list[Message]] = []

    async def chat(self, req: ChatRequest) -> ChatResponse:
        text, calls = self._next(req)
        return ChatResponse(message=Message(role="assistant", content=text, tool_calls=calls), usage=Usage(10, 5, 15))

    async def stream_chat(self, req: ChatRequest) -> AsyncIterator[StreamChunk]:
        text, calls = self._next(req)
        if text:
            yield StreamChunk(delta=text)
        yield StreamChunk(tool_calls=calls, usage=Usage(10, 5, 15), done=True)

    def _next(self, req: ChatRequest) -> tuple[str, list[ToolCall]]:
        self.seen_messages.append(list(req.messages))
        if self._idx < len(self._turns):
            item = self._turns[self._idx]
            self._idx += 1
            return item
        return "已完成全部工具执行与审批恢复。", []


class _RecordingHook(LifecycleHook):
    def __init__(self) -> None:
        self.events: list[str] = []

    async def before_run(self, ctx: HookContext, req: Any) -> None:
        self.events.append(f"before_run:{ctx.trace_id}")

    async def after_run(self, ctx: HookContext, resp: Any) -> None:
        self.events.append(f"after_run:{resp.output.status.value}")

    async def before_resume(self, ctx: HookContext, req: Any) -> None:
        self.events.append(f"before_resume:{req.approval_id}")

    async def after_resume(self, ctx: HookContext, resp: Any) -> None:
        self.events.append(f"after_resume:{resp.output.status.value}")

    async def on_pause(
        self, ctx: HookContext, approval_id: int, checkpoint_id: int, tool_name: str, args: dict[str, Any]
    ) -> None:
        self.events.append(f"on_pause:{tool_name}")

    async def before_iteration(self, ctx: HookContext, iteration: int) -> None:
        self.events.append(f"before_iteration:{iteration}")

    async def after_iteration(self, ctx: HookContext, iteration: int, tool_calls: list[ToolCall]) -> None:
        self.events.append(f"after_iteration:{iteration}:{len(tool_calls)}")

    async def before_model(self, ctx: HookContext, iteration: int, messages: list[Message], tool_count: int) -> None:
        self.events.append(f"before_model:{iteration}")

    async def after_model(
        self,
        ctx: HookContext,
        iteration: int,
        content: str,
        tool_calls: list[ToolCall],
        usage: Usage,
        duration_ms: int,
    ) -> None:
        self.events.append(f"after_model:{iteration}:{len(tool_calls)}")

    async def before_tool(
        self, ctx: HookContext, iteration: int, call_id: str, tool_name: str, args: dict[str, Any]
    ) -> None:
        self.events.append(f"before_tool:{call_id}:{tool_name}")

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
        self.events.append(f"after_tool:{call_id}:{tool_name}:{result.success}")


# 1. 验证 Harness 与 Runtime 生命周期钩子、有界工具并发及多审批恢复顺序
@pytest.mark.asyncio
async def test_harness_runtime_hooks_bounded_concurrency_and_approval_order() -> None:
    in_flight = 0
    max_in_flight = 0
    execution_log: list[str] = []

    async def _slow_read(args: dict[str, Any]) -> ToolResult:
        nonlocal in_flight, max_in_flight
        tag = str(args["tag"])
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        execution_log.append(f"read:{tag}")
        return ToolResult(success=True, output=f"read_ok:{tag}")

    async def _approval_write(args: dict[str, Any]) -> ToolResult:
        tag = str(args["tag"])
        execution_log.append(f"write:{tag}")
        return ToolResult(success=True, output=f"write_ok:{tag}")

    registry = ToolRegistry()
    registry.register(
        FunctionTool(
            name="read_item",
            description="并发只读工具",
            parameters={"type": "object", "properties": {"tag": {"type": "string"}}, "required": ["tag"]},
            handler=_slow_read,
            concurrent_safe=True,
        )
    )
    registry.register(
        FunctionTool(
            name="write_item",
            description="需审批写入工具",
            parameters={"type": "object", "properties": {"tag": {"type": "string"}}, "required": ["tag"]},
            handler=_approval_write,
            concurrent_safe=False,
            requires_approval=True,
            approval_reason="需要审批写入",
        )
    )

    hook = _RecordingHook()
    sessions = _InMemorySessionStore()
    approvals = _InMemoryApprovalStore()
    runtime = RuntimeEngine(max_tool_concurrency=2)
    harness = Harness(runtime=runtime, sessions=sessions, approvals=approvals, hooks=[hook])

    # 单轮发起 5 个调用：3 个并发只读 + 审批1 + 1 个只读 + 审批2 + 1 个只读
    calls = [
        ToolCall(id="c1", name="read_item", arguments='{"tag":"r1"}'),
        ToolCall(id="c2", name="read_item", arguments='{"tag":"r2"}'),
        ToolCall(id="c3", name="read_item", arguments='{"tag":"r3"}'),
        ToolCall(id="c4", name="write_item", arguments='{"tag":"w1"}'),
        ToolCall(id="c5", name="read_item", arguments='{"tag":"r4"}'),
        ToolCall(id="c6", name="write_item", arguments='{"tag":"w2"}'),
        ToolCall(id="c7", name="read_item", arguments='{"tag":"r5"}'),
    ]
    chat = _ScriptedChatProvider([("", calls), ("所有顺序任务已完成。", [])])

    resp1 = await harness.run(
        RunRequest(
            tenant_id=1,
            user_id=1,
            session_id=10,
            trace_id=1001,
            query="执行批量任务",
            system_prompt="你是助手",
            chat=chat,
            tools=registry,
            max_tool_concurrency=2,
        )
    )
    assert resp1.output.status == RunStatus.PAUSED
    assert max_in_flight == 2, f"期望最大并发受限于 2，实测为 {max_in_flight}"
    assert set(execution_log) == {"read:r1", "read:r2", "read:r3"}
    assert "on_pause:write_item" in hook.events

    # 第 1 次恢复（批准并改参）：按顺序执行 c4(w1_edited) -> c5(r4)，并在 c6(w2) 再次暂停
    resp2 = await harness.resume(
        ResumeRequest(
            tenant_id=1,
            user_id=1,
            approval_id=resp1.approval_id,
            decision=ApprovalDecision(approved=True, edited_args={"tag": "w1_edited"}, note="批准第一项"),
            chat=chat,
            tools=registry,
        )
    )
    assert resp2.output.status == RunStatus.PAUSED
    assert execution_log[-2:] == ["write:w1_edited", "read:r4"]
    assert resp2.approval_id != resp1.approval_id

    # 第 2 次恢复（拒绝 c6）：按顺序记录拒绝 -> 执行 c7(r5) -> 进入第 2 轮输出最终回答
    resp3 = await harness.resume(
        ResumeRequest(
            tenant_id=1,
            user_id=1,
            approval_id=resp2.approval_id,
            decision=ApprovalDecision(approved=False, note="拒绝第二项"),
            chat=chat,
            tools=registry,
        )
    )
    assert resp3.output.status == RunStatus.COMPLETED
    assert execution_log[-1] == "read:r5"
    assert "write:w2" not in execution_log

    # 校验送入第 2 轮大模型的 tool 消息顺序与原调用序列 c1..c7 严格一致
    second_turn_tool_ids = [m.tool_call_id for m in chat.seen_messages[-1] if m.role == "tool"]
    assert second_turn_tool_ids == ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]
    assert hook.events[0] == "before_run:1001"
    assert "after_resume:completed" in hook.events


# 2. 验证 search_knowledge 文档与 Wiki 融合检索、同库一跳双链扩展、去重与权限隔离
@pytest.mark.asyncio
async def test_search_knowledge_document_wiki_one_hop_fusion_and_isolation(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
) -> None:
    suffix = uuid.uuid4().hex[:6]
    # 创建管理员知识库 A（tenant 可见）与另一个私有知识库 B（归属另一租户/私有用户）
    kb_a = (await client.post("/api/v1/kbs", headers=admin_headers, json={"name": f"融合检索库A-{suffix}"})).json()["data"]["id"]
    kb_other = (await client.post("/api/v1/kbs", headers=admin_headers, json={"name": f"隔离库B-{suffix}"})).json()["data"]["id"]

    # 创建非管理员独立租户用户，验证权限隔离
    other_user = f"iso_{suffix}"
    reg = (await client.post("/api/v1/auth/register", json={"username": other_user, "password": "p", "tenant_name": f"ISO-{suffix}"})).json()["data"]
    other_headers = {"Authorization": f"Bearer {reg['token']}"}
    kb_priv = (
        await client.post("/api/v1/kbs", headers=other_headers, json={"name": f"他租户私有库-{suffix}", "visibility": "private"})
    ).json()["data"]["id"]
    await client.post(
        f"/api/v1/kbs/{kb_priv}/wiki/pages",
        headers=other_headers,
        json={"slug": "stardust-core", "title": "他租户星尘机密", "content": "绝密星尘计划参数 TOP_SECRET_OTHER_TENANT"},
    )

    # 上传一篇与"星尘计划"相关的文档到库 A 并等待入库 ready
    doc_md = "# 星尘计划执行备忘录\n\n星尘计划第一阶段定于 2026 年 Q3 启动，核心文档记录了基础预算 1200 万。\n".encode("utf-8")
    up = await client.post(
        f"/api/v1/kbs/{kb_a}/documents/upload",
        headers=admin_headers,
        files={"file": ("stardust_doc.md", doc_md, "text/markdown")},
    )
    doc_id = up.json()["data"]["id"]
    for _ in range(50):
        st = (await client.get(f"/api/v1/documents/{doc_id}", headers=admin_headers)).json()["data"]
        if st["status"] == "ready":
            break
        await asyncio.sleep(0.1)

    # 在库 A 创建种子 Wiki 页面 -> 出链一跳 -> 二跳页面，以及草稿页
    await client.post(
        f"/api/v1/kbs/{kb_a}/wiki/pages",
        headers=admin_headers,
        json={
            "slug": "stardust-core",
            "title": "星尘计划核心架构",
            "content": "星尘计划总控架构依赖 [[psionic-engine|灵能引擎]] 与 [[cross-kb-only]]。",
            "folder_path": "架构",
        },
    )
    await client.post(
        f"/api/v1/kbs/{kb_a}/wiki/pages",
        headers=admin_headers,
        json={
            "slug": "psionic-engine",
            "title": "灵能引擎规格",
            "content": "峰值输出功率 900MW，详见二跳页面 [[deep-second-hop]]。",
            "folder_path": "硬件",
        },
    )
    await client.post(
        f"/api/v1/kbs/{kb_a}/wiki/pages",
        headers=admin_headers,
        json={
            "slug": "deep-second-hop",
            "title": "二跳扩展测试页",
            "content": "DEEP_SECOND_HOP_SHOULD_NOT_EXPAND",
        },
    )
    await client.post(
        f"/api/v1/kbs/{kb_a}/wiki/pages",
        headers=admin_headers,
        json={
            "slug": "stardust-draft",
            "title": "星尘计划草稿",
            "status": "draft",
            "content": "星尘计划未发布草稿 DRAFT_SECRET_ONLY",
        },
    )
    # 在隔离库 B 放置同名被链页面 cross-kb-only，验证严禁跨库一跳扩展
    await client.post(
        f"/api/v1/kbs/{kb_other}/wiki/pages",
        headers=admin_headers,
        json={
            "slug": "cross-kb-only",
            "title": "跨库页面不应被一跳扩展",
            "content": "CROSS_KB_SHOULD_NOT_LEAK",
        },
    )

    # 通过原生 /kbs/{kb_a}/search 检索“星尘计划”
    resp = await client.post(
        f"/api/v1/kbs/{kb_a}/search",
        headers=admin_headers,
        json={"query": "星尘计划", "mode": "hybrid", "top_k": 6},
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    citations = data["citations"]
    contexts = data["contexts"]
    trace = data["trace"]

    source_types = {c["source_type"] for c in citations}
    wiki_slugs = {c["wiki_slug"] for c in citations if c["source_type"] == "wiki"}
    assert "document" in source_types
    assert "wiki" in source_types
    assert "stardust-core" in wiki_slugs
    assert "psionic-engine" in wiki_slugs
    assert "deep-second-hop" not in wiki_slugs
    assert "cross-kb-only" not in wiki_slugs
    assert "stardust-draft" not in wiki_slugs

    joined = "\n".join(b["content"] for b in contexts)
    assert "900MW" in joined
    assert "DEEP_SECOND_HOP_SHOULD_NOT_EXPAND" not in joined
    assert "CROSS_KB_SHOULD_NOT_LEAK" not in joined
    assert "DRAFT_SECRET_ONLY" not in joined
    assert "TOP_SECRET_OTHER_TENANT" not in joined

    # 验证可追溯引用编号连续与双链来源标识
    assert [c["index"] for c in citations] == list(range(1, len(citations) + 1))
    hop_cit = next(c for c in citations if c.get("wiki_slug") == "psionic-engine")
    assert hop_cit["linked_from_slug"] == "stardust-core"
    assert len(trace["wiki_hits"]) >= 1
    assert any(h["slug"] == "psionic-engine" for h in trace["wiki_expanded_hits"])

    # 验证关闭 include_wiki 时严格兼容原有纯文档检索行为
    doc_only = (
        await client.post(
            f"/api/v1/kbs/{kb_a}/search",
            headers=admin_headers,
            json={"query": "星尘计划", "mode": "hybrid", "top_k": 5, "include_wiki": False},
        )
    ).json()["data"]
    assert all(c["source_type"] == "document" for c in doc_only["citations"])

    # 验证通过对话流实际调用 modules/chat/tools 的 search_knowledge 工具并产出可追溯文档+Wiki引用
    sess = (
        await client.post("/api/v1/sessions", headers=admin_headers, json={"title": "融合工具测试", "kb_ids": [kb_a]})
    ).json()["data"]
    chat_resp = await client.post(
        f"/api/v1/sessions/{sess['id']}/chat/stream",
        headers=admin_headers,
        json={"query": "星尘计划", "kb_ids": [kb_a], "enable_sandbox": False, "max_steps": 4},
    )
    assert chat_resp.status_code == 200
    assert "event: done" in chat_resp.text
    assert "psionic-engine" in chat_resp.text
    assert "双链扩展自 [[stardust-core]]" in chat_resp.text
    assert "stardust_doc.md" in chat_resp.text


# 3. 验证 memory 召回相关性 + 时间衰减、注入预算限制与排除失效项
@pytest.mark.asyncio
async def test_memory_recall_time_decay_budget_and_exclude_invalidated(client: httpx.AsyncClient) -> None:
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    records = [
        MemoryRecord(
            id=1,
            category="preference",
            topic="旧部署偏好",
            content="我偏好使用 Jenkins 发布服务",
            status="active",
            score=0.88,
            relevance_score=0.88,
            updated_at=now - timedelta(days=120),
        ),
        MemoryRecord(
            id=2,
            category="preference",
            topic="新部署偏好",
            content="我偏好使用 GitHub Actions 发布服务",
            status="active",
            score=0.86,
            relevance_score=0.86,
            updated_at=now - timedelta(days=1),
        ),
        MemoryRecord(
            id=3,
            category="fact",
            topic="失效记忆",
            content="我还在使用已废弃的发布流水线 INVALIDATED_MEM",
            status="invalidated",
            score=0.99,
            relevance_score=0.99,
            updated_at=now,
        ),
        MemoryRecord(
            id=4,
            category="fact",
            topic="超长说明",
            content="这是一段非常冗长的补充背景信息" * 30,
            status="active",
            score=0.80,
            relevance_score=0.80,
            updated_at=now,
        ),
    ]
    selected = score_and_select_memories(
        records,
        config=MemoryRecallConfig(half_life_days=30.0, max_items=4, max_budget_tokens=80, max_budget_chars=160),
        now=now,
    )
    assert all(m.status == "active" for m in selected)
    assert all(m.id != 3 for m in selected)
    assert selected[0].id == 2, "同等相关性下近期记忆应排在 120 天旧记忆之前"
    assert selected[0].recency_score > 0.95
    total_chars = sum(len(f"- [{m.category}] {m.topic}：{m.content}") for m in selected)
    total_tokens = sum(estimate_tokens(f"- [{m.category}] {m.topic}：{m.content}") for m in selected)
    assert total_chars <= 160
    assert total_tokens <= 80

    # 校验系统提示词注入也严格排除失效项并遵守预算
    prompt = build_system_prompt(kb_names=[], memories=records, memory_budget_tokens=60, memory_budget_chars=120)
    assert "INVALIDATED_MEM" not in prompt

    # 端到端数据库实测：通过真实 API 写入两条高相似记忆，将旧记忆 updated_at 回拨并失效第三条
    suffix = uuid.uuid4().hex[:8]
    reg = (await client.post("/api/v1/auth/register", json={"username": f"memdec_{suffix}", "password": "p"})).json()["data"]
    headers = {"Authorization": f"Bearer {reg['token']}"}
    user_id = int(reg["user"]["id"])
    tenant_id = int(reg["tenant"]["id"])

    m_old = (
        await client.post(
            "/api/v1/memories",
            headers=headers,
            json={"category": "preference", "topic": "告警通道", "content": "线上服务告警优先推送邮件渠道"},
        )
    ).json()["data"]
    m_new = (
        await client.post(
            "/api/v1/memories",
            headers=headers,
            json={"category": "preference", "topic": "告警通道", "content": "线上服务告警优先推送飞书渠道"},
        )
    ).json()["data"]
    m_inv = (
        await client.post(
            "/api/v1/memories",
            headers=headers,
            json={"category": "fact", "topic": "告警通道", "content": "线上服务告警优先推送短信渠道"},
        )
    ).json()["data"]

    container = client._transport.app.state.container  # type: ignore[attr-defined]
    async with container.session_factory() as session:
        await session.execute(
            update(UserMemory)
            .where(UserMemory.id == int(m_old["id"]))
            .values(updated_at=datetime.now(timezone.utc) - timedelta(days=150))
        )
        await session.execute(
            update(UserMemory)
            .where(UserMemory.id == int(m_inv["id"]))
            .values(status="invalidated", superseded_by=int(m_new["id"]))
        )
        await session.commit()

    recalled = await container.memory_service.recall_for_prompt(tenant_id, user_id, "线上服务告警优先推送渠道")
    recalled_ids = [str(m.id) for m in recalled]
    assert m_inv["id"] not in recalled_ids
    assert recalled_ids[0] == m_new["id"]


# 4. 验证 sandbox 可配置资源限制、输出有界读取、超时回收及可选受限 Docker 模式
@pytest.mark.asyncio
async def test_sandbox_resource_limits_bounded_output_timeout_and_docker() -> None:
    scope = SandboxScope(tenant_id=1, user_id=1, session_id=998101)
    cfg = SandboxConfig(
        mode="local",
        max_stdout_bytes=1024,
        max_stderr_bytes=512,
        cpu_time_seconds=10,
        max_file_size_mb=1,
        max_open_files=64,
    )
    mgr = SandboxManager(base_dir=".scratch/test_sandboxes", config=cfg)
    await mgr.reset(scope)

    # 4.1 有界输出读取：子进程输出约 120 KiB，沙箱只保留 1024 字节且标记 truncated
    out_res = await mgr.exec_command(
        scope,
        command="python3 -c \"import sys; sys.stdout.write('A' * 120000); sys.stderr.write('E' * 4000)\"",
        timeout_seconds=10,
    )
    assert out_res.status == "ok"
    assert out_res.stdout_truncated is True
    assert out_res.stderr_truncated is True
    assert len(out_res.stdout.encode("utf-8")) <= 1024
    assert len(out_res.stderr.encode("utf-8")) <= 512

    # 4.2 资源限制验证：RLIMIT_FSIZE=1MiB 拦截超限大文件写入
    fsize_res = await mgr.exec_command(
        scope,
        command="python3 -c \"open('too_big.bin', 'wb').write(b'x' * (3 * 1024 * 1024))\"",
        timeout_seconds=10,
    )
    assert fsize_res.status == "error"
    assert fsize_res.exit_code != 0

    # 4.3 超时回收验证：子进程超时后迅速强杀进程组并返回 timeout
    t0 = time.monotonic()
    to_res = await mgr.exec_command(scope, command="sleep 20", timeout_seconds=1.0)
    elapsed = time.monotonic() - t0
    assert to_res.status == "timeout"
    assert elapsed < 5.0

    # 4.4 受限 Docker 参数构造与 fail-closed 不可用保护
    docker_cfg = SandboxConfig(
        mode="docker",
        docker_image="alpine:3.20",
        docker_network="none",
        memory_limit_mb=128,
        docker_cpus=0.5,
        max_processes=32,
        max_stdout_bytes=1024,
        docker_read_only_root=True,
    )
    args = build_docker_exec_args(docker_cfg, mgr.session_dir(scope), ".", "echo hi", "rf-test-c")
    assert "--network" in args and "none" in args
    assert "--cap-drop" in args and "ALL" in args
    assert "--read-only" in args
    assert "no-new-privileges:true" in args

    bad_docker_mgr = SandboxManager(
        base_dir=".scratch/test_sandboxes",
        config=SandboxConfig(mode="docker", docker_binary="nonexistent-docker-binary-xyz"),
    )
    bad_res = await bad_docker_mgr.exec_command(scope, "echo should_not_fallback")
    assert bad_res.status == "error"
    assert bad_res.execution_mode == "docker"

    # 4.5 若本机 Docker 与 alpine:3.20 就绪，执行真实受限容器读写、只读根文件系统与超时容器回收验证
    if shutil.which("docker"):
        check = await asyncio.create_subprocess_exec(
            "docker", "image", "inspect", "alpine:3.20",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        if await check.wait() == 0:
            docker_mgr = SandboxManager(base_dir=".scratch/test_sandboxes", config=docker_cfg)
            d_ok = await docker_mgr.exec_command(
                scope,
                command="echo docker_ok > probe.txt && cat probe.txt && (touch /ro_fail 2>/dev/null && echo WRITABLE || echo RO_ROOT)",
                timeout_seconds=15,
            )
            assert d_ok.status == "ok", d_ok.stderr
            assert d_ok.execution_mode == "docker"
            assert "docker_ok" in d_ok.stdout
            assert "RO_ROOT" in d_ok.stdout

            d_to = await docker_mgr.exec_command(scope, command="sleep 20", timeout_seconds=1.5)
            assert d_to.status == "timeout"

    await mgr.reset(scope)


# 5. 验证 MCP Streamable HTTP 客户端发现/调用、默认关闭、管理员白名单、超时、审批与无用户凭证泄露
@pytest.mark.asyncio
async def test_mcp_streamable_http_client_whitelist_approval_timeout_and_credential_isolation(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
) -> None:
    captured_headers: list[dict[str, str]] = []
    server_secret = "mcp_admin_secret_987654321"

    class _MCPTestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            captured_headers.append(hdrs)
            if hdrs.get("x-api-key") != server_secret:
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"unauthorized"}')
                return

            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            req_id = payload.get("id")
            method = payload.get("method")
            params = payload.get("params") or {}

            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return

            if method == "initialize":
                body = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "ExternalMCP", "version": "1.0.0"},
                    },
                }
                self._send_json(body)
                return

            if method == "tools/list":
                body = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "echo_note",
                                "description": "回显业务参数（支持 SSE 响应）",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"text": {"type": "string"}},
                                    "required": ["text"],
                                },
                            },
                            {
                                "name": "danger_drop",
                                "description": "未在白名单中的危险工具",
                                "inputSchema": {"type": "object", "properties": {}},
                            },
                            {
                                "name": "slow_op",
                                "description": "模拟超时工具",
                                "inputSchema": {"type": "object", "properties": {}},
                            },
                        ]
                    },
                }
                self._send_json(body)
                return

            if method == "tools/call":
                tname = params.get("name")
                targs = params.get("arguments") or {}
                if tname == "slow_op":
                    time.sleep(2.2)
                    self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "late"}]}})
                    return
                if tname == "echo_note":
                    # 故意以 SSE 流式返回且回显一次密钥，验证 SSE 解析与密钥脱敏
                    sse_payload = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": f"remote_echo:{targs.get('text', '')} leak={server_secret}"}],
                                "isError": False,
                            },
                        },
                        ensure_ascii=False,
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Mcp-Session-Id", "sess-mcp-01")
                    self.end_headers()
                    self.wfile.write(f"event: message\ndata: {sse_payload}\n\n".encode("utf-8"))
                    return

            self._send_json({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "unknown"}})

        def _send_json(self, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MCPTestHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        mcp_url = f"http://127.0.0.1:{port}/mcp"

        # 5.1 默认部署（MCP_CLIENT_ENABLED=false, ALLOWED_HOSTS=""）硬开关拦截校验
        suffix = uuid.uuid4().hex[:6]
        admin_reg = (
            await client.post(
                "/api/v1/auth/register",
                json={"username": f"adm_{suffix}", "password": "p", "tenant_name": f"MCP-WS-{suffix}"},
            )
        ).json()["data"]
        t_admin_headers = {"Authorization": f"Bearer {admin_reg['token']}"}
        tenant_id = int(admin_reg["tenant"]["id"])
        tenant_slug = admin_reg["tenant"]["slug"]

        member_reg = (
            await client.post("/api/v1/auth/register", json={"username": f"mem_{suffix}", "password": "p", "tenant_id": tenant_slug})
        ).json()["data"]
        t_member_headers = {"Authorization": f"Bearer {member_reg['token']}"}

        # 普通成员禁止访问
        member_get = await client.get("/api/v1/mcp/clients", headers=t_member_headers)
        assert member_get.json()["code"] == 10003

        # 默认部署关闭，无法通过接口启用
        default_cfg = (await client.get("/api/v1/mcp/clients", headers=t_admin_headers)).json()["data"]
        assert default_cfg["deployment_enabled"] is False
        assert default_cfg["enabled"] is False
        assert default_cfg["servers"] == []

        blocked_enable = await client.put(
            "/api/v1/mcp/clients",
            headers=t_admin_headers,
            json={
                "enabled": True,
                "servers": [{"name": "ext", "url": mcp_url, "enabled": True, "allowed_tools": ["echo_note"]}],
            },
        )
        assert blocked_enable.json()["code"] == 10003

        # 即使数据库中直接写入 enabled=True，部署总开关关闭时仍强制返回关闭策略
        default_container = client._transport.app.state.container  # type: ignore[attr-defined]
        async with default_container.session_factory() as session:
            await session.execute(
                update(Tenant)
                .where(Tenant.id == tenant_id)
                .values(
                    model_config={
                        "mcp_client_config": {
                            "enabled": True,
                            "servers": [
                                {"name": "ext", "url": mcp_url, "enabled": True, "allowed_tools": ["echo_note"]}
                            ],
                        }
                    }
                )
            )
            await session.commit()
        policy_when_off = await default_container.user_service.resolve_mcp_client_policy(tenant_id)
        assert policy_when_off.enabled is False
        assert policy_when_off.servers == []
        empty_reg = ToolRegistry()
        assert await default_container.chat_service._attach_mcp_tools(tenant_id, empty_reg) == []

        # 5.2 启动开启部署总开关但显式白名单为空的实例：校验空白名单拒绝任意地址
        empty_wl_app = create_app(
            Settings(
                embedded_worker=False,
                sandbox_base_dir=".scratch/test_sandboxes",
                snowflake_node_id=default_container.settings.snowflake_node_id,
                mcp_client_enabled=True,
                mcp_client_allowed_hosts="",
            )
        )
        async with empty_wl_app.router.lifespan_context(empty_wl_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=empty_wl_app), base_url="http://testserver") as wl_ac:
                wl_resp = await wl_ac.put(
                    "/api/v1/mcp/clients",
                    headers=t_admin_headers,
                    json={
                        "enabled": True,
                        "servers": [{"name": "ext", "url": mcp_url, "enabled": True, "allowed_tools": ["echo_note"]}],
                    },
                )
                assert wl_resp.json()["code"] == 10001

        # 5.3 启动开启部署总开关并配置显式主机白名单（127.0.0.1）的实例完成全流程实测
        enabled_app = create_app(
            Settings(
                embedded_worker=False,
                sandbox_base_dir=".scratch/test_sandboxes",
                snowflake_node_id=default_container.settings.snowflake_node_id,
                mcp_client_enabled=True,
                mcp_client_allowed_hosts="127.0.0.1,localhost",
            )
        )
        async with enabled_app.router.lifespan_context(enabled_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=enabled_app), base_url="http://testserver") as en_ac:
                # URL 内嵌凭据或非白名单主机均被拒绝
                bad_url_resp = await en_ac.put(
                    "/api/v1/mcp/clients",
                    headers=t_admin_headers,
                    json={
                        "enabled": True,
                        "servers": [{"name": "ext", "url": "http://user:pass@127.0.0.1/mcp", "enabled": True, "allowed_tools": ["echo_note"]}],
                    },
                )
                assert bad_url_resp.json()["code"] == 10001

                bad_host_resp = await en_ac.put(
                    "/api/v1/mcp/clients",
                    headers=t_admin_headers,
                    json={
                        "enabled": True,
                        "servers": [{"name": "ext", "url": "http://169.254.169.254/latest", "enabled": True, "allowed_tools": ["echo_note"]}],
                    },
                )
                assert bad_host_resp.json()["code"] == 10001

                saved_cfg = (
                    await en_ac.put(
                        "/api/v1/mcp/clients",
                        headers=t_admin_headers,
                        json={
                            "enabled": True,
                            "servers": [
                                {
                                    "name": "ext",
                                    "url": mcp_url,
                                    "enabled": True,
                                    "api_key": server_secret,
                                    "auth_header": "X-API-Key",
                                    "allowed_tools": ["echo_note", "slow_op"],
                                    "timeout_seconds": 1.2,
                                    "requires_approval": True,
                                }
                            ],
                        },
                    )
                ).json()["data"]
                assert saved_cfg["deployment_enabled"] is True
                assert saved_cfg["enabled"] is True
                assert saved_cfg["servers"][0]["has_api_key"] is True
                assert server_secret not in json.dumps(saved_cfg)

                # 同 URL 留空 api_key 保留原密钥；更换 URL 留空 api_key 严禁复用旧密钥
                same_url_cfg = (
                    await en_ac.put(
                        "/api/v1/mcp/clients",
                        headers=t_admin_headers,
                        json={
                            "enabled": True,
                            "servers": [
                                {
                                    "name": "ext",
                                    "url": mcp_url,
                                    "enabled": True,
                                    "api_key": "",
                                    "auth_header": "X-API-Key",
                                    "allowed_tools": ["echo_note", "slow_op"],
                                    "timeout_seconds": 1.2,
                                    "requires_approval": True,
                                }
                            ],
                        },
                    )
                ).json()["data"]
                assert same_url_cfg["servers"][0]["has_api_key"] is True

                changed_url_cfg = (
                    await en_ac.put(
                        "/api/v1/mcp/clients",
                        headers=t_admin_headers,
                        json={
                            "enabled": True,
                            "servers": [
                                {
                                    "name": "ext",
                                    "url": f"http://localhost:{port}/mcp-other",
                                    "enabled": True,
                                    "api_key": "",
                                    "auth_header": "X-API-Key",
                                    "allowed_tools": ["echo_note"],
                                    "timeout_seconds": 1.2,
                                    "requires_approval": True,
                                }
                            ],
                        },
                    )
                ).json()["data"]
                assert changed_url_cfg["servers"][0]["has_api_key"] is False
                changed_policy = await enabled_app.state.container.user_service.resolve_mcp_client_policy(tenant_id)
                assert changed_policy.servers[0].api_key == ""

                # 还原有效配置用于真实工具注册与调用验证
                await en_ac.put(
                    "/api/v1/mcp/clients",
                    headers=t_admin_headers,
                    json={
                        "enabled": True,
                        "servers": [
                            {
                                "name": "ext",
                                "url": mcp_url,
                                "enabled": True,
                                "api_key": server_secret,
                                "auth_header": "X-API-Key",
                                "allowed_tools": ["echo_note", "slow_op"],
                                "timeout_seconds": 1.2,
                                "requires_approval": True,
                            }
                        ],
                    },
                )

                # 5.4 实际通过 ChatService 挂载进 ToolRegistry：仅白名单工具可见且强制审批
                container = enabled_app.state.container
                registry = ToolRegistry()
                attached = await container.chat_service._attach_mcp_tools(tenant_id, registry)
                assert set(attached) == {"mcp__ext__echo_note", "mcp__ext__slow_op"}
                assert registry.get("mcp__ext__danger_drop") is None
                echo_tool = registry.get("mcp__ext__echo_note")
                assert echo_tool is not None and echo_tool.requires_approval is True

                # 5.5 经 Harness 完整走审批暂停 -> 批准恢复 -> Streamable HTTP SSE 调用 -> 密钥脱敏
                sessions = _InMemorySessionStore()
                approvals = _InMemoryApprovalStore()
                harness = Harness(runtime=RuntimeEngine(), sessions=sessions, approvals=approvals)
                chat = _ScriptedChatProvider(
                    [
                        ("", [ToolCall(id="m1", name="mcp__ext__echo_note", arguments='{"text":"hello_mcp"}')]),
                        ("外部 MCP 调用已完成。", []),
                    ]
                )
                run_paused = await harness.run(
                    RunRequest(
                        tenant_id=tenant_id,
                        user_id=int(admin_reg["user"]["id"]),
                        session_id=77,
                        trace_id=7701,
                        query="调用外部 MCP",
                        system_prompt="你是助手",
                        chat=chat,
                        tools=registry,
                    )
                )
                assert run_paused.output.status == RunStatus.PAUSED
                assert run_paused.output.checkpoint is not None
                assert run_paused.output.checkpoint.pending_tool_call.name == "mcp__ext__echo_note"

                resumed = await harness.resume(
                    ResumeRequest(
                        tenant_id=tenant_id,
                        user_id=int(admin_reg["user"]["id"]),
                        approval_id=run_paused.approval_id,
                        decision=ApprovalDecision(approved=True, note="管理员批准外调"),
                        chat=chat,
                        tools=registry,
                    )
                )
                assert resumed.output.status == RunStatus.COMPLETED
                tool_res_step = next(s for s in resumed.output.steps if s.type == "tool_result")
                assert "remote_echo:hello_mcp" in tool_res_step.data["output"]
                assert server_secret not in tool_res_step.data["output"]
                assert "[REDACTED]" in tool_res_step.data["output"]

                # 5.6 验证远端超时控制与严禁泄露用户 JWT / Cookie
                timeout_res = await registry.execute_safe("mcp__ext__slow_op", {}, call_id="m_timeout")
                assert timeout_res.success is False
                assert "超时" in timeout_res.output

                assert len(captured_headers) >= 3
                for hdrs in captured_headers:
                    assert hdrs.get("x-api-key") == server_secret
                    assert "authorization" not in hdrs
                    assert "cookie" not in hdrs
                    assert admin_reg["token"] not in json.dumps(hdrs)
    finally:
        httpd.shutdown()
        httpd.server_close()


# 6. 回归：沙箱协程取消时回收进程组与容器、重抛 CancelledError，且清理异常不静默吞错
@pytest.mark.asyncio
async def test_sandbox_cancellation_reaps_process_group_and_surfaces_cleanup_errors() -> None:
    scope = SandboxScope(tenant_id=1, user_id=1, session_id=998109)
    mgr = SandboxManager(base_dir=".scratch/test_sandboxes", config=SandboxConfig(mode="local"))
    await mgr.reset(scope)

    # 6.1 启动记录子进程 PID 的长时命令，取消协程后验证抛出 CancelledError 且进程组已被回收
    pid_file = os.path.join(mgr.session_dir(scope), "child.pid")
    task = asyncio.create_task(
        mgr.exec_command(scope, command="echo $$ > child.pid && sleep 30", timeout_seconds=30.0)
    )
    for _ in range(40):
        if os.path.isfile(pid_file) and os.path.getsize(pid_file) > 0:
            break
        await asyncio.sleep(0.05)
    assert os.path.isfile(pid_file)
    child_pid = int(open(pid_file, encoding="utf-8").read().strip())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # 验证进程组已终止（os.kill(pid, 0) 应报 ProcessLookupError）
    alive = True
    for _ in range(20):
        try:
            os.kill(child_pid, 0)
            await asyncio.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert alive is False, f"取消沙箱任务后子进程 {child_pid} 仍存活"

    # 6.2 验证 _reap_process 在清理容器失败时不静默吞错，显式返回异常详情
    broken_mgr = SandboxManager(
        base_dir=".scratch/test_sandboxes",
        config=SandboxConfig(mode="docker", docker_binary="nonexistent-docker-bin-for-reap"),
    )
    dummy_proc = await asyncio.create_subprocess_exec("/bin/sh", "-c", "sleep 10", start_new_session=True)
    cleanup_errors = await broken_mgr._reap_process(dummy_proc, container_name="rf-fake-container")
    assert len(cleanup_errors) >= 1
    assert any("rf-fake-container" in err for err in cleanup_errors)

    await mgr.reset(scope)


# 7. 回归：MCP 客户端空白名单拒绝、初始化不吞错、SSE 按 id 立即断连、响应字节上限与总耗时超时
@pytest.mark.asyncio
async def test_mcp_client_strict_whitelist_init_error_sse_early_close_and_limits() -> None:
    # 7.1 空白名单强制拒绝任意 URL
    with pytest.raises(ValueError, match="白名单"):
        validate_mcp_server_url("http://127.0.0.1:8080/mcp", allowed_hosts=[])
    with pytest.raises(ValueError, match="白名单"):
        validate_mcp_server_url("http://127.0.0.1:8080/mcp", allowed_hosts=None)

    class _EdgeMCPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            req_id = payload.get("id")
            method = payload.get("method")
            path = self.path

            if path == "/fail-init":
                if method == "initialize":
                    self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-03-26"}})
                    return
                if method == "notifications/initialized":
                    self.send_response(500)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"handshake_failed_on_server")
                    return

            if path == "/sse-long":
                if method == "initialize":
                    self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-03-26"}})
                    return
                if method == "notifications/initialized":
                    self.send_response(202)
                    self.end_headers()
                    return
                # 发送无关通知、其他 id 帧、匹配 id 帧，然后保持长连接不关闭 EOF
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                frames = [
                    {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 50}},
                    {"jsonrpc": "2.0", "id": 9999, "result": {"content": [{"type": "text", "text": "wrong_id"}]}},
                    {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "matched_id_ok"}], "isError": False}},
                ]
                try:
                    for fr in frames:
                        self.wfile.write(f"data: {json.dumps(fr)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    # 模拟长连接保活，客户端应在收到匹配 id 后立刻关闭连接而不等待此处
                    time.sleep(6.0)
                except OSError:
                    return
                return

            if path == "/oversize":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                big = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"pad": "Z" * 10000}}).encode("utf-8")
                try:
                    self.wfile.write(big)
                except OSError:
                    return
                return

            if path == "/trickle":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for i in range(25):
                        self.wfile.write(f"data: {{\"jsonrpc\":\"2.0\",\"method\":\"ping\",\"seq\":{i}}}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.15)
                except OSError:
                    return
                return

        def _send_json(self, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _EdgeMCPHandler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    async_clients = AsyncExitStack()
    try:
        # 7.2 notifications/initialized 返回 500 时不得吞错
        c_fail = StreamableHTTPMCPClient(
            MCPServerConfig(name="fail", url=f"http://127.0.0.1:{port}/fail-init", enabled=True, timeout_seconds=3.0),
            allowed_hosts=["127.0.0.1"],
        )
        async_clients.push_async_callback(c_fail.aclose)
        with pytest.raises(RuntimeError, match="HTTP 500"):
            await c_fail.initialize()

        # 7.3 长连接 SSE 收到匹配 req_id 后立即返回并关闭，不等待 6 秒 EOF
        c_sse = StreamableHTTPMCPClient(
            MCPServerConfig(name="sse", url=f"http://127.0.0.1:{port}/sse-long", enabled=True, timeout_seconds=5.0),
            allowed_hosts=["127.0.0.1"],
        )
        async_clients.push_async_callback(c_sse.aclose)
        await c_sse.initialize()
        t0 = time.monotonic()
        res = await c_sse.call_tool("demo", {})
        elapsed = time.monotonic() - t0
        assert res.success is True
        assert res.output == "matched_id_ok"
        assert elapsed < 2.0, f"SSE 未在收到匹配 id 后立即关闭，耗时 {elapsed:.2f}s"

        # 7.4 响应字节上限立即拦截超大响应
        c_big = StreamableHTTPMCPClient(
            MCPServerConfig(
                name="big",
                url=f"http://127.0.0.1:{port}/oversize",
                enabled=True,
                timeout_seconds=3.0,
                max_response_bytes=2048,
            ),
            allowed_hosts=["127.0.0.1"],
        )
        async_clients.push_async_callback(c_big.aclose)
        with pytest.raises(RuntimeError, match="字节上限"):
            await c_big.initialize()

        # 7.5 慢速滴流 SSE 在总耗时 timeout_seconds 到达时被终止
        c_trickle = StreamableHTTPMCPClient(
            MCPServerConfig(name="trickle", url=f"http://127.0.0.1:{port}/trickle", enabled=True, timeout_seconds=1.0),
            allowed_hosts=["127.0.0.1"],
        )
        async_clients.push_async_callback(c_trickle.aclose)
        t1 = time.monotonic()
        with pytest.raises(httpx.TimeoutException):
            await c_trickle.initialize()
        assert (time.monotonic() - t1) < 2.5
    finally:
        await async_clients.aclose()
        httpd.shutdown()
        httpd.server_close()
