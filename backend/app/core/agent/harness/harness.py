import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.core.agent.context.builder import ContextBuildInput, ContextBuilder
from app.core.agent.context.compactor import CompactionSettings, ContextCompactor
from app.core.agent.events import EVENT_HITL_REQUEST, EVENT_HITL_RESOLVED, EVENT_PAUSED, EventSink, NullEventSink
from app.core.agent.harness.policy import AllowAllPolicy, Policy
from app.core.agent.hitl.store import ApprovalDecision, ApprovalStore, AtomicPauseStore
from app.core.agent.hooks import HookContext, HookDispatcher, LifecycleHook, merge_hooks
from app.core.agent.model.provider import ChatProvider
from app.core.agent.runtime.engine import DEFAULT_MAX_STEPS, ExecInput, Executor
from app.core.agent.runtime.state import Checkpoint, ExecOutput
from app.core.agent.session.store import CheckpointStateStore, SessionStore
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
    max_tool_concurrency: int = 0
    sink: EventSink = field(default_factory=NullEventSink)
    offload_sink: OffloadSink | None = None
    scope_options: dict[str, Any] = field(default_factory=dict)
    hooks: list[LifecycleHook] = field(default_factory=list)
    max_total_tokens: int = 0
    max_wall_seconds: float = 0.0


@dataclass(slots=True)
class ResumeRequest:
    tenant_id: int
    user_id: int
    approval_id: int
    decision: ApprovalDecision
    chat: ChatProvider
    tools: ToolRegistry
    chat_configured: bool = False
    max_tool_concurrency: int = 0
    sink: EventSink = field(default_factory=NullEventSink)
    offload_sink: OffloadSink | None = None
    hooks: list[LifecycleHook] = field(default_factory=list)
    max_total_tokens: int = 0
    max_wall_seconds: float = 0.0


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
        hooks: Sequence[LifecycleHook] | None = None,
    ) -> None:
        self._runtime = runtime
        self._sessions = sessions
        self._context_builder = context_builder or ContextBuilder()
        self._approvals = approvals
        self._policy = policy or AllowAllPolicy()
        self._compaction_settings = compaction_settings or CompactionSettings()
        self._hooks = list(hooks or [])

    async def run(self, req: RunRequest) -> RunResponse:
        merged_hooks = merge_hooks(self._hooks, req.hooks)
        dispatcher = HookDispatcher(merged_hooks)
        hook_ctx = HookContext(
            tenant_id=req.tenant_id,
            user_id=req.user_id,
            session_id=req.session_id,
            trace_id=req.trace_id,
            query=req.query,
            is_resume=False,
        )

        try:
            await dispatcher.before_run(hook_ctx, req)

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
                    max_tool_concurrency=req.max_tool_concurrency,
                    compactor=compactor,
                    compaction_summary=session_ctx.compaction_summary,
                    sink=req.sink,
                    offload_sink=req.offload_sink,
                    scope_options=req.scope_options,
                    hooks=merged_hooks,
                    hook_ctx=hook_ctx,
                    max_total_tokens=req.max_total_tokens,
                    max_wall_seconds=req.max_wall_seconds,
                )
            )

            # 4. 持久化上下文压缩更新
            if output.compacted_until_msg_id > 0:
                await self._sessions.save_compaction(
                    req.tenant_id, req.session_id, output.compaction_summary, output.compacted_until_msg_id
                )

            # 5. 若命中高风险审批工具，持久化审批单与检查点，推送 paused 事件并结束当前 HTTP 流
            if output.status == RunStatus.PAUSED and output.checkpoint is not None and self._approvals is not None:
                resp, hitl_ev = await self._save_pause(output, req.tenant_id, req.user_id, req.session_id, req.trace_id)
                await self._emit_pause(resp, hitl_ev, req.trace_id, req.sink, dispatcher, hook_ctx)
            else:
                resp = RunResponse(output=output)
            await dispatcher.after_run(hook_ctx, resp)
            return resp
        except Exception as exc:
            await dispatcher.on_error(hook_ctx, "harness.run", exc)
            raise

    async def resume(self, req: ResumeRequest) -> RunResponse:
        if self._approvals is None:
            raise RuntimeError("未配置 ApprovalStore，无法恢复审批检查点")

        merged_hooks = merge_hooks(self._hooks, req.hooks)
        dispatcher = HookDispatcher(merged_hooks)
        hook_ctx = HookContext(
            tenant_id=req.tenant_id,
            user_id=req.user_id,
            is_resume=True,
        )
        state_store = self._sessions if isinstance(self._sessions, CheckpointStateStore) else None
        resuming_id = None

        try:
            await dispatcher.before_resume(hook_ctx, req)

            # 1. 原子更新 pending 审批单状态，防止并发重复恢复
            ticket = await self._approvals.resolve_approval(req.tenant_id, req.user_id, req.approval_id, req.decision)
            if ticket is None:
                raise LookupError("审批单不存在或已被处理")

            # 2. 加载持久化检查点并还原运行时上下文
            loaded = await self._sessions.load_checkpoint_by_approval(req.tenant_id, ticket.id)
            if loaded is None:
                raise LookupError("未找到对应的运行检查点")
            cp_id, payload = loaded
            if state_store is not None:
                await state_store.transition_checkpoint(req.tenant_id, cp_id, "paused", "resuming")
                resuming_id = cp_id
            checkpoint = Checkpoint.from_payload(payload)
            hook_ctx.session_id = ticket.session_id
            hook_ctx.trace_id = ticket.trace_id
            hook_ctx.query = checkpoint.query

            resolved_ev = {
                "approval_id": str(ticket.id),
                "approved": req.decision.approved,
                "decision": req.decision.decision_type,
                "edited_args": req.decision.edited_args,
                "note": req.decision.note,
            }
            checkpoint.steps.append(StepRecord(type=EVENT_HITL_RESOLVED, data=resolved_ev))
            await req.sink.emit(EVENT_HITL_RESOLVED, resolved_ev)

            # 3. 调用 Runtime 按断点顺序续跑。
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
                hooks=merged_hooks,
                hook_ctx=hook_ctx,
                max_tool_concurrency=req.max_tool_concurrency,
                max_total_tokens=req.max_total_tokens,
                max_wall_seconds=req.max_wall_seconds,
            )

            if output.compacted_until_msg_id > 0:
                await self._sessions.save_compaction(
                    req.tenant_id, ticket.session_id, output.compaction_summary, output.compacted_until_msg_id
                )

            # 4. 若同一轮后续工具再次触发人工审批，则保存新检查点再次暂停
            hitl_ev = None
            if output.status == RunStatus.PAUSED and output.checkpoint is not None:
                resp, hitl_ev = await self._save_pause(output, req.tenant_id, req.user_id, ticket.session_id, ticket.trace_id)
            else:
                resp = RunResponse(output=output, approval_id=ticket.id, checkpoint_id=cp_id)

            # 5. 完成运行或持久化新断点后，才将旧检查点标记为已恢复。
            status = "resumed" if output.status == RunStatus.COMPLETED or hitl_ev is not None else "failed"
            if state_store is not None:
                await state_store.transition_checkpoint(req.tenant_id, cp_id, "resuming", status)
                resuming_id = None
            elif status == "resumed":
                await self._sessions.mark_checkpoint_resumed(req.tenant_id, cp_id)
            if hitl_ev is not None:
                await self._emit_pause(resp, hitl_ev, ticket.trace_id, req.sink, dispatcher, hook_ctx)
            await dispatcher.after_resume(hook_ctx, resp)
            return resp
        except (Exception, asyncio.CancelledError) as exc:
            if state_store is not None and resuming_id is not None:
                try:
                    await state_store.transition_checkpoint(req.tenant_id, resuming_id, "resuming", "failed")
                except Exception as transition_error:
                    exc.add_note(f"检查点失败状态写入失败：{transition_error}")
            if isinstance(exc, Exception):
                await dispatcher.on_error(hook_ctx, "harness.resume", exc)
            raise

    async def _save_pause(
        self, output: ExecOutput, tenant_id: int, user_id: int, session_id: int, trace_id: int
    ) -> tuple[RunResponse, dict[str, Any]]:
        approval_store = self._approvals
        checkpoint = output.checkpoint
        assert approval_store is not None and checkpoint is not None
        pending = checkpoint.pending_tool_call
        hitl_ev = {
            "session_id": str(session_id),
            "tool_name": pending.name,
            "args": pending.arguments,
            "reason": pending.reason,
        }

        def build_payload(approval_id: int) -> dict[str, Any]:
            hitl_ev["approval_id"] = str(approval_id)
            output.steps.append(StepRecord(type=EVENT_HITL_REQUEST, data=hitl_ev))
            checkpoint.steps = list(output.steps)
            return checkpoint.to_payload()

        if isinstance(approval_store, AtomicPauseStore):
            approval_id, checkpoint_id = await approval_store.save_pause(
                tenant_id, user_id, session_id, trace_id, pending, checkpoint.iteration, build_payload
            )
        else:
            ticket = await approval_store.create_approval(
                tenant_id=tenant_id, user_id=user_id, session_id=session_id, trace_id=trace_id,
                tool_name=pending.name, tool_args=pending.arguments, reason=pending.reason,
            )
            approval_id = ticket.id
            checkpoint_id = await self._sessions.save_checkpoint(
                tenant_id=tenant_id, user_id=user_id, session_id=session_id, trace_id=trace_id,
                approval_id=approval_id, iteration=checkpoint.iteration, payload=build_payload(approval_id),
            )
            await approval_store.bind_checkpoint(tenant_id, approval_id, checkpoint_id)
        return RunResponse(output=output, approval_id=approval_id, checkpoint_id=checkpoint_id), hitl_ev

    async def _emit_pause(
        self,
        response: RunResponse,
        hitl_ev: dict[str, Any],
        trace_id: int,
        sink: EventSink,
        dispatcher: HookDispatcher,
        hook_ctx: HookContext,
    ) -> None:
        await sink.emit(EVENT_HITL_REQUEST, hitl_ev)
        await sink.emit(
            EVENT_PAUSED,
            {
                "approval_id": str(response.approval_id),
                "checkpoint_id": str(response.checkpoint_id),
                "trace_id": str(trace_id),
                "status": "paused",
            },
        )
        await dispatcher.on_pause(
            hook_ctx, response.approval_id, response.checkpoint_id, hitl_ev["tool_name"], hitl_ev["args"]
        )
