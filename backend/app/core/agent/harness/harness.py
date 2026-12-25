from dataclasses import dataclass, field
from typing import Any

from app.core.agent.context.builder import ContextBuildInput, ContextBuilder
from app.core.agent.context.compactor import CompactionSettings, ContextCompactor
from app.core.agent.events import EVENT_HITL_REQUEST, EVENT_HITL_RESOLVED, EVENT_PAUSED, EventSink, NullEventSink
from app.core.agent.harness.policy import AllowAllPolicy, Policy
from app.core.agent.hitl.store import ApprovalDecision, ApprovalStore
from app.core.agent.model.provider import ChatProvider
from app.core.agent.runtime.engine import DEFAULT_MAX_STEPS, ExecInput, Executor
from app.core.agent.runtime.state import Checkpoint, ExecOutput
from app.core.agent.session.store import SessionStore
from app.core.agent.tool.base import OffloadSink
from app.core.agent.tool.registry import ToolRegistry
from app.core.agent.types import RunStatus, StepRecord


@dataclass(slots=True)
class RunRequest:
    tenant_id: int
    user_id: int
    session_id: int
    trace_id: int
    query: str
    system_prompt: str
    chat: ChatProvider
    tools: ToolRegistry
    chat_configured: bool = False
    max_steps: int = DEFAULT_MAX_STEPS
    sink: EventSink = field(default_factory=NullEventSink)
    offload_sink: OffloadSink | None = None
    scope_options: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ResumeRequest:
    tenant_id: int
    user_id: int
    approval_id: int
    decision: ApprovalDecision
    chat: ChatProvider
    tools: ToolRegistry
    chat_configured: bool = False
    sink: EventSink = field(default_factory=NullEventSink)
    offload_sink: OffloadSink | None = None


@dataclass(slots=True)
class RunResponse:
    output: ExecOutput
    approval_id: int = 0
    checkpoint_id: int = 0


class Harness:
    def __init__(
        self,
        runtime: Executor,
        sessions: SessionStore,
        context_builder: ContextBuilder | None = None,
        approvals: ApprovalStore | None = None,
        policy: Policy | None = None,
        compaction_settings: CompactionSettings | None = None,
    ) -> None:
        self._runtime = runtime
        self._sessions = sessions
        self._context_builder = context_builder or ContextBuilder()
        self._approvals = approvals
        self._policy = policy or AllowAllPolicy()
        self._compaction_settings = compaction_settings or CompactionSettings()

    async def run(self, req: RunRequest) -> RunResponse:
        # 1. 加载会话近期未压缩历史消息与摘要
        session_ctx = await self._sessions.load_context(req.tenant_id, req.user_id, req.session_id)

        # 2. 经策略过滤本轮可用工具集合并组装初始消息序列
        allowed_tools = self._policy.filter_tools(req.scope_options, req.tools)
        messages = self._context_builder.build(
            ContextBuildInput(
                system_prompt=req.system_prompt,
                compaction_summary=session_ctx.compaction_summary,
                history=session_ctx.history,
                query=req.query,
            )
        )
        compactor = ContextCompactor(self._compaction_settings, req.chat if req.chat_configured else None)

        # 3. 交给 Runtime 执行推理与工具循环
        output = await self._runtime.execute(
            ExecInput(
                query=req.query,
                messages=messages,
                chat=req.chat,
                tools=allowed_tools,
                max_steps=req.max_steps,
                compactor=compactor,
                compaction_summary=session_ctx.compaction_summary,
                sink=req.sink,
                offload_sink=req.offload_sink,
                scope_options=req.scope_options,
            )
        )

        # 4. 持久化上下文压缩更新
        if output.compacted_until_msg_id > 0:
            await self._sessions.save_compaction(
                req.tenant_id, req.session_id, output.compaction_summary, output.compacted_until_msg_id
            )

        # 5. 若命中高风险审批工具，持久化审批单与检查点，推送 paused 事件并结束当前 HTTP 流
        if output.status == RunStatus.PAUSED and output.checkpoint is not None and self._approvals is not None:
            pending = output.checkpoint.pending_tool_call
            ticket = await self._approvals.create_approval(
                tenant_id=req.tenant_id,
                user_id=req.user_id,
                session_id=req.session_id,
                trace_id=req.trace_id,
                tool_name=pending.name,
                tool_args=pending.arguments,
                reason=pending.reason,
            )
            hitl_ev = {
                "approval_id": str(ticket.id),
                "session_id": str(req.session_id),
                "tool_name": pending.name,
                "args": pending.arguments,
                "reason": pending.reason,
            }
            output.steps.append(StepRecord(type=EVENT_HITL_REQUEST, data=hitl_ev))
            output.checkpoint.steps = list(output.steps)

            cp_id = await self._sessions.save_checkpoint(
                tenant_id=req.tenant_id,
                user_id=req.user_id,
                session_id=req.session_id,
                trace_id=req.trace_id,
                approval_id=ticket.id,
                iteration=output.checkpoint.iteration,
                payload=output.checkpoint.to_payload(),
            )
            await self._approvals.bind_checkpoint(req.tenant_id, ticket.id, cp_id)
            await req.sink.emit(EVENT_HITL_REQUEST, hitl_ev)
            await req.sink.emit(
                EVENT_PAUSED,
                {"approval_id": str(ticket.id), "checkpoint_id": str(cp_id), "trace_id": str(req.trace_id), "status": "paused"},
            )
            return RunResponse(output=output, approval_id=ticket.id, checkpoint_id=cp_id)

        return RunResponse(output=output)

    async def resume(self, req: ResumeRequest) -> RunResponse:
        if self._approvals is None:
            raise RuntimeError("未配置 ApprovalStore，无法恢复审批检查点")

        # 1. 原子更新 pending 审批单状态，防止并发重复恢复
        ticket = await self._approvals.resolve_approval(req.tenant_id, req.user_id, req.approval_id, req.decision)
        if ticket is None:
            raise LookupError("审批单不存在或已被处理")

        # 2. 加载持久化检查点并还原运行时上下文
        loaded = await self._sessions.load_checkpoint_by_approval(req.tenant_id, ticket.id)
        if loaded is None:
            raise LookupError("未找到对应的运行检查点")
        cp_id, payload = loaded
        checkpoint = Checkpoint.from_payload(payload)

        resolved_ev = {
            "approval_id": str(ticket.id),
            "approved": req.decision.approved,
            "decision": req.decision.decision_type,
            "edited_args": req.decision.edited_args,
            "note": req.decision.note,
        }
        checkpoint.steps.append(StepRecord(type=EVENT_HITL_RESOLVED, data=resolved_ev))
        await req.sink.emit(EVENT_HITL_RESOLVED, resolved_ev)

        # 3. 标记旧检查点已消费，调用 Runtime 从断点无损续跑
        await self._sessions.mark_checkpoint_resumed(req.tenant_id, cp_id)
        allowed_tools = self._policy.filter_tools(checkpoint.scope_options, req.tools)
        compactor = ContextCompactor(self._compaction_settings, req.chat if req.chat_configured else None)
        output = await self._runtime.resume(
            checkpoint=checkpoint,
            decision=req.decision,
            chat=req.chat,
            tools=allowed_tools,
            compactor=compactor,
            sink=req.sink,
            offload_sink=req.offload_sink,
        )

        # 4. 若同一轮后续工具再次触发人工审批，则保存新检查点再次暂停
        if output.status == RunStatus.PAUSED and output.checkpoint is not None:
            pending = output.checkpoint.pending_tool_call
            next_ticket = await self._approvals.create_approval(
                tenant_id=req.tenant_id,
                user_id=req.user_id,
                session_id=ticket.session_id,
                trace_id=ticket.trace_id,
                tool_name=pending.name,
                tool_args=pending.arguments,
                reason=pending.reason,
            )
            hitl_ev = {
                "approval_id": str(next_ticket.id),
                "session_id": str(ticket.session_id),
                "tool_name": pending.name,
                "args": pending.arguments,
                "reason": pending.reason,
            }
            output.steps.append(StepRecord(type=EVENT_HITL_REQUEST, data=hitl_ev))
            output.checkpoint.steps = list(output.steps)
            next_cp_id = await self._sessions.save_checkpoint(
                tenant_id=req.tenant_id,
                user_id=req.user_id,
                session_id=ticket.session_id,
                trace_id=ticket.trace_id,
                approval_id=next_ticket.id,
                iteration=output.checkpoint.iteration,
                payload=output.checkpoint.to_payload(),
            )
            await self._approvals.bind_checkpoint(req.tenant_id, next_ticket.id, next_cp_id)
            await req.sink.emit(EVENT_HITL_REQUEST, hitl_ev)
            await req.sink.emit(
                EVENT_PAUSED,
                {"approval_id": str(next_ticket.id), "checkpoint_id": str(next_cp_id), "trace_id": str(ticket.trace_id), "status": "paused"},
            )
            return RunResponse(output=output, approval_id=next_ticket.id, checkpoint_id=next_cp_id)

        return RunResponse(output=output, approval_id=ticket.id, checkpoint_id=cp_id)
