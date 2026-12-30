from collections.abc import AsyncIterator

import httpx
import pytest
from sqlalchemy import delete, select

from app.common.snowflake import next_id
from app.core.agent.harness.harness import Harness, ResumeRequest, RunRequest
from app.core.agent.hitl.store import ApprovalDecision
from app.core.agent.model.provider import ChatRequest, StreamChunk
from app.core.agent.runtime.engine import ExecInput, RuntimeEngine, _RunBudget
from app.core.agent.tool.base import FunctionTool, ToolResult
from app.core.agent.tool.registry import ToolRegistry
from app.core.agent.types import Message, RunStatus, ToolCall, Usage
from app.modules.chat.models import AgentApproval, AgentCheckpoint
from app.modules.chat.repository import SQLRepository
from app.modules.chat.service import _ApprovalStoreAdapter, _SessionStoreAdapter


class _ScriptedChat:
    def __init__(self, names: list[str], tokens: int = 12) -> None:
        self.names = names
        self.tokens = tokens
        self.requests: list[ChatRequest] = []

    async def stream_chat(self, req: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(ChatRequest(messages=list(req.messages), tools=list(req.tools)))
        if req.tools:
            yield StreamChunk(
                tool_calls=[ToolCall(id=f"call-{i}", name=name, arguments="{}") for i, name in enumerate(self.names)],
                usage=Usage(prompt_tokens=self.tokens - 1, completion_tokens=1, total_tokens=self.tokens),
            )
        else:
            yield StreamChunk(delta="基于已有证据完成汇总")


@pytest.mark.asyncio
async def test_token_budget_blocks_model_requested_tools_and_finalizes() -> None:
    async def should_not_run(args: dict) -> ToolResult:
        pytest.fail("用完 Token 预算后不得执行工具")

    chat = _ScriptedChat(["read"], tokens=12)
    tools = ToolRegistry()
    tools.register(FunctionTool("read", "读取证据", {"type": "object"}, should_not_run))
    output = await RuntimeEngine().execute(
        ExecInput("读取证据", [Message(role="user", content="读取证据")], chat, tools, max_total_tokens=12)
    )
    assert output.status == RunStatus.COMPLETED
    assert output.answer == "基于已有证据完成汇总"
    assert [len(req.tools) for req in chat.requests] == [1, 0]
    [budget] = [span for span in output.spans if span.name == "budget_exceeded"]
    assert (budget.span_type, budget.status, budget.output_data["reason"]) == ("budget", "blocked", "max_total_tokens")
    assert budget.output_data["total_tokens"] == 12


@pytest.mark.asyncio
async def test_wall_budget_stops_queued_tools_but_keeps_completed_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    elapsed = 0.0
    calls = []
    monkeypatch.setattr(_RunBudget, "elapsed", lambda self: elapsed)

    async def read(args: dict) -> ToolResult:
        nonlocal elapsed
        calls.append("read")
        elapsed = 1.01
        return ToolResult(output="第一条证据")

    async def should_not_run(args: dict) -> ToolResult:
        pytest.fail("超过墙钟预算后不得启动队列中的工具")

    chat = _ScriptedChat(["read", "queued", "write"])
    tools = ToolRegistry()
    tools.register(FunctionTool("read", "读取证据", {"type": "object"}, read))
    tools.register(FunctionTool("queued", "读取后续证据", {"type": "object"}, should_not_run))
    tools.register(FunctionTool("write", "修改记录", {"type": "object"}, should_not_run, concurrent_safe=False))
    output = await RuntimeEngine().execute(
        ExecInput("检索", [Message(role="user", content="检索")], chat, tools, max_tool_concurrency=1, max_wall_seconds=1)
    )
    assert calls == ["read"]
    assert output.status == RunStatus.COMPLETED
    assert output.answer == "基于已有证据完成汇总"
    assert not chat.requests[-1].tools
    tool_messages = [m for m in chat.requests[-1].messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["call-0", "call-1", "call-2"]
    assert tool_messages[0].content == "第一条证据"
    assert [step.data["tool_name"] for step in output.steps if step.type == "tool_call"] == ["read"]
    [budget] = [span for span in output.spans if span.name == "budget_exceeded"]
    assert budget.status == "blocked" and budget.output_data["reason"] == "max_wall_seconds"
    assert budget.output_data["elapsed_seconds"] == 1.01


@pytest.mark.asyncio
async def test_resume_checks_accumulated_token_budget_before_approved_tool() -> None:
    async def should_not_run(args: dict) -> ToolResult:
        pytest.fail("已有用量到达预算后不得执行批准工具")

    tools = ToolRegistry()
    tools.register(FunctionTool("save", "保存记录", {"type": "object"}, should_not_run, requires_approval=True))
    chat = _ScriptedChat(["save"])
    runtime = RuntimeEngine()
    paused = await runtime.execute(ExecInput("保存", [Message(role="user", content="保存")], chat, tools))
    assert paused.checkpoint is not None
    resumed = await runtime.resume(paused.checkpoint, ApprovalDecision(True), chat, tools, max_total_tokens=12)
    assert resumed.answer == "基于已有证据完成汇总"
    assert [span.name for span in resumed.spans][-2:] == ["budget_exceeded", "finalize_answer"]


@pytest.mark.asyncio
async def test_hitl_pause_rolls_back_both_rows_and_resume_failure_records_status(client: httpx.AsyncClient) -> None:
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    session_factory = container.session_factory
    tenant_id, user_id, session_id, trace_id = (next_id() for _ in range(4))

    class FailingBindRepository(SQLRepository):
        async def bind_approval_checkpoint(self, session, tenant_id, approval_id, checkpoint_id) -> None:
            await super().bind_approval_checkpoint(session, tenant_id, approval_id, checkpoint_id)
            raise RuntimeError("绑定后事务失败")

    class FailingResumeChat(_ScriptedChat):
        async def stream_chat(self, req: ChatRequest) -> AsyncIterator[StreamChunk]:
            if req.tools:
                async with session_factory() as session:
                    status = await session.scalar(select(AgentCheckpoint.status).where(AgentCheckpoint.tenant_id == tenant_id))
                assert status == "resuming"
                raise RuntimeError("恢复中的模型调用失败")
            async for chunk in super().stream_chat(req):
                yield chunk

    async def save(args: dict) -> ToolResult:
        return ToolResult(output="已保存")

    tools = ToolRegistry()
    tools.register(FunctionTool("save", "保存记录", {"type": "object"}, save, requires_approval=True))
    req = RunRequest(tenant_id, user_id, session_id, trace_id, "保存", "系统指令", _ScriptedChat(["save"]), tools)
    repo = SQLRepository()
    sessions = _SessionStoreAdapter(session_factory, repo)
    try:
        failing = Harness(RuntimeEngine(), sessions, approvals=_ApprovalStoreAdapter(session_factory, FailingBindRepository()))
        with pytest.raises(RuntimeError, match="绑定后事务失败"):
            await failing.run(req)
        async with session_factory() as session:
            assert await session.scalar(select(AgentApproval.id).where(AgentApproval.tenant_id == tenant_id)) is None
            assert await session.scalar(select(AgentCheckpoint.id).where(AgentCheckpoint.tenant_id == tenant_id)) is None

        harness = Harness(RuntimeEngine(), sessions, approvals=_ApprovalStoreAdapter(session_factory, repo))
        paused = await harness.run(req)
        assert paused.output.status == RunStatus.PAUSED
        async with session_factory() as session:
            approval = await session.get(AgentApproval, paused.approval_id)
            checkpoint = await session.get(AgentCheckpoint, paused.checkpoint_id)
            assert approval is not None and checkpoint is not None
            assert (approval.checkpoint_id, checkpoint.approval_id) == (checkpoint.id, approval.id)
            assert checkpoint.status == "paused"
            assert checkpoint.payload["steps"][-1]["data"]["approval_id"] == str(approval.id)

        with pytest.raises(RuntimeError, match="恢复中的模型调用失败"):
            await harness.resume(
                ResumeRequest(tenant_id, user_id, paused.approval_id, ApprovalDecision(True), FailingResumeChat([]), tools)
            )
        async with session_factory() as session:
            checkpoint = await session.get(AgentCheckpoint, paused.checkpoint_id)
            assert checkpoint is not None and checkpoint.status == "failed"
    finally:
        async with session_factory.begin() as session:
            await session.execute(delete(AgentCheckpoint).where(AgentCheckpoint.tenant_id == tenant_id))
            await session.execute(delete(AgentApproval).where(AgentApproval.tenant_id == tenant_id))
