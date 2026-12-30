import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.agent.context.compactor import ContextCompactor
from app.core.agent.events import (
    EVENT_ANSWER_DELTA,
    EVENT_CITATION,
    EVENT_COMPACTION,
    EVENT_THINKING,
    EVENT_TOOL_CALL,
    EVENT_TOOL_RESULT,
    EventSink,
    NullEventSink,
)
from app.core.agent.hitl.store import ApprovalDecision
from app.core.agent.hooks import HookContext, HookDispatcher, LifecycleHook, merge_hooks
from app.core.agent.model.provider import ChatProvider, ChatRequest
from app.core.agent.runtime.state import Checkpoint, ExecOutput, PendingToolCall
from app.core.agent.tool.base import OffloadSink, ToolResult
from app.core.agent.tool.registry import ToolRegistry
from app.core.agent.types import Citation, Message, RunStatus, SpanRecord, StepRecord, ToolCall, Usage

DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_TOOL_CONCURRENCY = 4


@dataclass(slots=True)
class ExecInput:
    query: str
    messages: list[Message]
    chat: ChatProvider
    tools: ToolRegistry
    max_steps: int = DEFAULT_MAX_STEPS
    max_tool_concurrency: int = 0
    compactor: ContextCompactor | None = None
    compaction_summary: str = ""
    sink: EventSink = field(default_factory=NullEventSink)
    offload_sink: OffloadSink | None = None
    scope_options: dict[str, Any] = field(default_factory=dict)
    hooks: list[LifecycleHook] = field(default_factory=list)
    hook_ctx: HookContext | None = None
    start_iteration: int = 1
    initial_steps: list[StepRecord] = field(default_factory=list)
    initial_spans: list[SpanRecord] = field(default_factory=list)
    initial_citations: list[Citation] = field(default_factory=list)
    initial_usage: Usage = field(default_factory=Usage)
    max_total_tokens: int = 0
    max_wall_seconds: float = 0.0


@dataclass(slots=True)
class _RunBudget:
    max_total_tokens: int
    max_wall_seconds: float
    started_at: float

    def elapsed(self) -> float:
        return time.monotonic() - self.started_at

    def exceeded(self, usage: Usage) -> str:
        if self.max_total_tokens > 0 and usage.total_tokens >= self.max_total_tokens:
            return "max_total_tokens"
        if self.max_wall_seconds > 0 and self.elapsed() >= self.max_wall_seconds:
            return "max_wall_seconds"
        return ""


class Executor(Protocol):
    # 驱动模型与工具循环，直至输出最终回答、触发检查点暂停或达到最大步数
    async def execute(self, input_data: ExecInput) -> ExecOutput: ...

    # 从持久化检查点无损恢复执行，应用人工审批决定并继续剩余循环
    async def resume(
        self,
        checkpoint: Checkpoint,
        decision: ApprovalDecision,
        chat: ChatProvider,
        tools: ToolRegistry,
        compactor: ContextCompactor | None = None,
        sink: EventSink | None = None,
        offload_sink: OffloadSink | None = None,
        hooks: Sequence[LifecycleHook] | None = None,
        hook_ctx: HookContext | None = None,
        max_tool_concurrency: int = 0,
        max_total_tokens: int = 0,
        max_wall_seconds: float = 0.0,
    ) -> ExecOutput: ...


class RuntimeEngine:
    def __init__(
        self,
        max_tool_concurrency: int = DEFAULT_MAX_TOOL_CONCURRENCY,
        hooks: Sequence[LifecycleHook] | None = None,
    ) -> None:
        self._max_tool_concurrency = max(1, int(max_tool_concurrency))
        self._hooks = list(hooks or [])

    async def execute(self, input_data: ExecInput) -> ExecOutput:
        budget = _RunBudget(input_data.max_total_tokens, input_data.max_wall_seconds, time.monotonic())
        return await self._execute(input_data, budget)

    async def _execute(self, input_data: ExecInput, budget: _RunBudget) -> ExecOutput:
        max_steps = input_data.max_steps if input_data.max_steps > 0 else DEFAULT_MAX_STEPS
        concurrency = (
            max(1, int(input_data.max_tool_concurrency))
            if input_data.max_tool_concurrency > 0
            else self._max_tool_concurrency
        )
        dispatcher = HookDispatcher(merge_hooks(self._hooks, input_data.hooks))
        hook_ctx = input_data.hook_ctx or HookContext(query=input_data.query)

        messages = list(input_data.messages)
        steps = list(input_data.initial_steps)
        spans = list(input_data.initial_spans)
        citations = list(input_data.initial_citations)
        usage = Usage(
            prompt_tokens=input_data.initial_usage.prompt_tokens,
            completion_tokens=input_data.initial_usage.completion_tokens,
            total_tokens=input_data.initial_usage.total_tokens,
        )
        compaction_summary = input_data.compaction_summary
        compacted_until_msg_id = 0
        previous_call_sig = ""
        repeat_count = 0
        answer_parts: list[str] = []
        compaction_round = 0
        iteration = input_data.start_iteration - 1

        try:
            for iteration in range(input_data.start_iteration, max_steps + 1):
                if budget.exceeded(usage):
                    break
                await dispatcher.before_iteration(hook_ctx, iteration)

                # 1. 上下文窗口预算评估与按需滚动压缩
                if input_data.compactor is not None:
                    c_start = time.monotonic()
                    outcome = await input_data.compactor.maybe_compact(messages, compaction_summary)
                    if outcome.compacted:
                        compaction_round += 1
                        messages = outcome.messages
                        compaction_summary = outcome.summary
                        if outcome.compacted_until_msg_id:
                            compacted_until_msg_id = outcome.compacted_until_msg_id
                        ev_data = {
                            "round": compaction_round,
                            "tokens_before": outcome.tokens_before,
                            "tokens_after": outcome.tokens_after,
                            "messages_before": outcome.messages_before,
                            "messages_after": outcome.messages_after,
                            "summary": outcome.summary,
                        }
                        steps.append(StepRecord(type=EVENT_COMPACTION, data=ev_data))
                        spans.append(
                            SpanRecord(
                                seq=len(spans),
                                iteration=iteration,
                                span_type="compaction",
                                name="context_compaction",
                                output_data=ev_data,
                                duration_ms=int((time.monotonic() - c_start) * 1000),
                            )
                        )
                        await input_data.sink.emit(EVENT_COMPACTION, ev_data)

                # 2. Think：流式调用大语言模型，实时推送正文增量与思考内容
                think_started = time.monotonic()
                tool_defs = input_data.tools.definitions()
                await dispatcher.before_model(hook_ctx, iteration, messages, len(tool_defs))
                if budget.exceeded(usage):
                    break
                text_buf: list[str] = []
                reasoning_buf: list[str] = []
                tool_calls: list[ToolCall] = []
                step_usage = Usage()

                async for chunk in input_data.chat.stream_chat(ChatRequest(messages=messages, tools=tool_defs)):
                    if chunk.reasoning_delta:
                        reasoning_buf.append(chunk.reasoning_delta)
                    if chunk.delta:
                        text_buf.append(chunk.delta)
                        answer_parts.append(chunk.delta)
                        await input_data.sink.emit(EVENT_ANSWER_DELTA, {"delta": chunk.delta})
                    if chunk.tool_calls:
                        tool_calls = chunk.tool_calls
                    if chunk.usage is not None:
                        step_usage = chunk.usage

                usage.add(step_usage)
                think_ms = int((time.monotonic() - think_started) * 1000)
                assistant_text = "".join(text_buf)
                reasoning_text = "".join(reasoning_buf).strip()
                if reasoning_text:
                    await input_data.sink.emit(EVENT_THINKING, {"iteration": iteration, "content": reasoning_text})

                await dispatcher.after_model(hook_ctx, iteration, assistant_text, tool_calls, step_usage, think_ms)
                spans.append(
                    SpanRecord(
                        seq=len(spans),
                        iteration=iteration,
                        span_type="llm_think",
                        name="chat_completion",
                        input_data={"message_count": len(messages), "tool_count": len(tool_defs)},
                        output_data={
                            "tool_calls": [tc.name for tc in tool_calls],
                            "content_preview": assistant_text[:300],
                        },
                        prompt_tokens=step_usage.prompt_tokens,
                        completion_tokens=step_usage.completion_tokens,
                        duration_ms=think_ms,
                    )
                )

                # 模型请求返回的用量可能正好用完预算，此时不再调度工具。
                if budget.exceeded(usage):
                    if assistant_text:
                        messages.append(Message(role="assistant", content=assistant_text))
                    break

                # 3. 模型未发起工具调用时直接收尾输出最终答案
                if not tool_calls:
                    await dispatcher.after_iteration(hook_ctx, iteration, [])
                    if assistant_text.strip():
                        if citations:
                            await input_data.sink.emit(EVENT_CITATION, {"citations": [c.to_dict() for c in citations]})
                        return ExecOutput(
                            status=RunStatus.COMPLETED,
                            answer="".join(answer_parts),
                            steps=steps,
                            spans=spans,
                            citations=citations,
                            usage=usage,
                            iterations=iteration,
                            compaction_summary=compaction_summary,
                            compacted_until_msg_id=compacted_until_msg_id,
                        )
                    break

                # 4. Act：将本轮 assistant(tool_calls) 写入消息序列并按有界并发/串行及审批策略执行
                messages.append(Message(role="assistant", content=assistant_text, tool_calls=tool_calls))
                pause_cp, previous_call_sig, repeat_count = await self._execute_tool_calls(
                    iteration=iteration,
                    max_steps=max_steps,
                    query=input_data.query,
                    tool_calls=tool_calls,
                    messages=messages,
                    tools=input_data.tools,
                    steps=steps,
                    spans=spans,
                    citations=citations,
                    usage=usage,
                    compaction_summary=compaction_summary,
                    scope_options=input_data.scope_options,
                    sink=input_data.sink,
                    offload_sink=input_data.offload_sink,
                    previous_call_sig=previous_call_sig,
                    repeat_count=repeat_count,
                    concurrency=concurrency,
                    dispatcher=dispatcher,
                    hook_ctx=hook_ctx,
                    budget=budget,
                )
                await dispatcher.after_iteration(hook_ctx, iteration, tool_calls)
                if budget.exceeded(usage):
                    if pause_cp is not None:
                        _skip_budget_checkpoint(messages, pause_cp)
                    break
                if pause_cp is not None:
                    return ExecOutput(
                        status=RunStatus.PAUSED,
                        steps=steps,
                        spans=spans,
                        citations=citations,
                        usage=usage,
                        iterations=iteration,
                        checkpoint=pause_cp,
                        compaction_summary=compaction_summary,
                        compacted_until_msg_id=compacted_until_msg_id,
                    )

            # 5. Finalize：工具循环结束后，基于已有证据合成最终带引用回答。
            if reason := budget.exceeded(usage):
                spans.append(
                    SpanRecord(
                        seq=len(spans),
                        iteration=iteration,
                        span_type="budget",
                        name="budget_exceeded",
                        status="blocked",
                        output_data={
                            "reason": reason,
                            "total_tokens": usage.total_tokens,
                            "max_total_tokens": budget.max_total_tokens,
                            "elapsed_seconds": round(budget.elapsed(), 3),
                            "max_wall_seconds": budget.max_wall_seconds,
                        },
                    )
                )
            final_text, final_usage = await self._finalize(messages, input_data.chat, input_data.sink, spans, iteration)
            usage.add(final_usage)
            if final_text:
                answer_parts.append(final_text)
            if citations:
                await input_data.sink.emit(EVENT_CITATION, {"citations": [c.to_dict() for c in citations]})
            return ExecOutput(
                status=RunStatus.COMPLETED,
                answer="".join(answer_parts),
                steps=steps,
                spans=spans,
                citations=citations,
                usage=usage,
                iterations=iteration,
                compaction_summary=compaction_summary,
                compacted_until_msg_id=compacted_until_msg_id,
            )
        except Exception as exc:
            await dispatcher.on_error(hook_ctx, "runtime.execute", exc)
            raise

    async def resume(
        self,
        checkpoint: Checkpoint,
        decision: ApprovalDecision,
        chat: ChatProvider,
        tools: ToolRegistry,
        compactor: ContextCompactor | None = None,
        sink: EventSink | None = None,
        offload_sink: OffloadSink | None = None,
        hooks: Sequence[LifecycleHook] | None = None,
        hook_ctx: HookContext | None = None,
        max_tool_concurrency: int = 0,
        max_total_tokens: int = 0,
        max_wall_seconds: float = 0.0,
    ) -> ExecOutput:
        budget = _RunBudget(max_total_tokens, max_wall_seconds, time.monotonic())
        active_sink = sink or NullEventSink()
        concurrency = (
            max(1, int(max_tool_concurrency))
            if max_tool_concurrency > 0
            else (checkpoint.max_tool_concurrency if checkpoint.max_tool_concurrency > 0 else self._max_tool_concurrency)
        )
        merged_hooks = merge_hooks(self._hooks, hooks)
        dispatcher = HookDispatcher(merged_hooks)
        active_ctx = hook_ctx or HookContext(query=checkpoint.query, is_resume=True)

        messages = list(checkpoint.messages)
        steps = list(checkpoint.steps)
        spans = list(checkpoint.spans)
        citations = list(checkpoint.citations)
        usage = Usage(
            prompt_tokens=checkpoint.usage.prompt_tokens,
            completion_tokens=checkpoint.usage.completion_tokens,
            total_tokens=checkpoint.usage.total_tokens,
        )
        pending = checkpoint.pending_tool_call

        try:
            # 1. 按原审批断点顺序应用人工审批结论（批准 / 修改参数后批准 / 拒绝）
            if budget.exceeded(usage):
                _skip_budget_tool(messages, pending.call_id, pending.name)
            elif decision.approved:
                effective_args = decision.edited_args if decision.edited_args is not None else pending.arguments
                await dispatcher.before_tool(active_ctx, checkpoint.iteration, pending.call_id, pending.name, effective_args)
                if budget.exceeded(usage):
                    _skip_budget_tool(messages, pending.call_id, pending.name)
                else:
                    started = time.monotonic()
                    res = await tools.execute_safe(
                        pending.name,
                        effective_args,
                        call_id=pending.call_id,
                        offload_sink=offload_sink,
                    )
                    dur = int((time.monotonic() - started) * 1000)
                    await dispatcher.after_tool(
                        active_ctx, checkpoint.iteration, pending.call_id, pending.name, effective_args, res, dur
                    )
                    await self._record_tool_result(
                        iteration=checkpoint.iteration,
                        call_id=pending.call_id,
                        tool_name=pending.name,
                        args=effective_args,
                        result=res,
                        duration_ms=dur,
                        messages=messages,
                        steps=steps,
                        spans=spans,
                        citations=citations,
                        sink=active_sink,
                    )
            else:
                reject_msg = f"用户拒绝执行工具 {pending.name}。" + (f"审批说明：{decision.note}" if decision.note else "")
                res = ToolResult(success=False, output=reject_msg, error="审批被拒绝")
                await dispatcher.after_tool(
                    active_ctx, checkpoint.iteration, pending.call_id, pending.name, pending.arguments, res, 0
                )
                await self._record_tool_result(
                    iteration=checkpoint.iteration,
                    call_id=pending.call_id,
                    tool_name=pending.name,
                    args=pending.arguments,
                    result=res,
                    duration_ms=0,
                    messages=messages,
                    steps=steps,
                    spans=spans,
                    citations=citations,
                    sink=active_sink,
                )

            # 2. 按原调用序列继续执行同一轮中尚未执行的后续工具调用
            if checkpoint.remaining_tool_calls:
                pause_cp, _, _ = await self._execute_tool_calls(
                    iteration=checkpoint.iteration,
                    max_steps=checkpoint.max_steps,
                    query=checkpoint.query,
                    tool_calls=checkpoint.remaining_tool_calls,
                    messages=messages,
                    tools=tools,
                    steps=steps,
                    spans=spans,
                    citations=citations,
                    usage=usage,
                    compaction_summary=checkpoint.compaction_summary,
                    scope_options=checkpoint.scope_options,
                    sink=active_sink,
                    offload_sink=offload_sink,
                    previous_call_sig="",
                    repeat_count=0,
                    concurrency=concurrency,
                    dispatcher=dispatcher,
                    hook_ctx=active_ctx,
                    budget=budget,
                )
                if pause_cp is not None:
                    if budget.exceeded(usage):
                        _skip_budget_checkpoint(messages, pause_cp)
                    else:
                        return ExecOutput(
                            status=RunStatus.PAUSED,
                            steps=steps,
                            spans=spans,
                            citations=citations,
                            usage=usage,
                            iterations=checkpoint.iteration,
                            checkpoint=pause_cp,
                            compaction_summary=checkpoint.compaction_summary,
                        )

            # 3. 从下一轮继续驱动 ReAct 主循环直至完成
            return await self._execute(
                ExecInput(
                    query=checkpoint.query,
                    messages=messages,
                    chat=chat,
                    tools=tools,
                    max_steps=checkpoint.max_steps,
                    max_tool_concurrency=concurrency,
                    compactor=compactor,
                    compaction_summary=checkpoint.compaction_summary,
                    sink=active_sink,
                    offload_sink=offload_sink,
                    scope_options=checkpoint.scope_options,
                    hooks=merged_hooks,
                    hook_ctx=active_ctx,
                    start_iteration=checkpoint.iteration + 1,
                    initial_steps=steps,
                    initial_spans=spans,
                    initial_citations=citations,
                    initial_usage=usage,
                ),
                budget,
            )
        except Exception as exc:
            await dispatcher.on_error(active_ctx, "runtime.resume", exc)
            raise

    async def _execute_tool_calls(
        self,
        iteration: int,
        max_steps: int,
        query: str,
        tool_calls: list[ToolCall],
        messages: list[Message],
        tools: ToolRegistry,
        steps: list[StepRecord],
        spans: list[SpanRecord],
        citations: list[Citation],
        usage: Usage,
        compaction_summary: str,
        scope_options: dict[str, Any],
        sink: EventSink,
        offload_sink: OffloadSink | None,
        previous_call_sig: str,
        repeat_count: int,
        concurrency: int,
        dispatcher: HookDispatcher,
        hook_ctx: HookContext,
        budget: _RunBudget,
    ) -> tuple[Checkpoint | None, str, int]:
        # 将连续只读工具合并为有界并发批次，遇到修改类或需审批工具时保持顺序屏障执行
        idx = 0
        while idx < len(tool_calls):
            if budget.exceeded(usage):
                for call in tool_calls[idx:]:
                    _skip_budget_tool(messages, call.id, call.name)
                break
            tc = tool_calls[idx]
            tool_obj = tools.get(tc.name)

            # 命中需人工审批工具：立即构造 Checkpoint 暂停并保留后续剩余调用顺序
            if tool_obj is not None and tool_obj.requires_approval:
                try:
                    parsed_args = tools.parse_and_validate(tc.name, tc.arguments)
                except ValueError as exc:
                    err_res = ToolResult(success=False, output=str(exc), error=str(exc))
                    await dispatcher.after_tool(hook_ctx, iteration, tc.id, tc.name, {}, err_res, 0)
                    await self._record_tool_result(
                        iteration, tc.id, tc.name, {}, err_res, 0, messages, steps, spans, citations, sink
                    )
                    idx += 1
                    continue

                call_ev = {"iteration": iteration, "call_id": tc.id, "tool_name": tc.name, "args": parsed_args}
                steps.append(StepRecord(type=EVENT_TOOL_CALL, data=call_ev))
                await sink.emit(EVENT_TOOL_CALL, call_ev)

                reason = tool_obj.approval_reason or f"工具 {tc.name} 涉及修改持久化数据，请确认后执行。"
                cp = Checkpoint(
                    iteration=iteration,
                    max_steps=max_steps,
                    query=query,
                    messages=list(messages),
                    pending_tool_call=PendingToolCall(call_id=tc.id, name=tc.name, arguments=parsed_args, reason=reason),
                    remaining_tool_calls=list(tool_calls[idx + 1 :]),
                    steps=list(steps),
                    spans=list(spans),
                    citations=list(citations),
                    usage=usage,
                    compaction_summary=compaction_summary,
                    scope_options=dict(scope_options),
                    max_tool_concurrency=concurrency,
                )
                return cp, previous_call_sig, repeat_count

            # 收集连续的并发安全只读工具在并发上限内一起并发执行
            if tool_obj is not None and tool_obj.concurrent_safe:
                batch: list[ToolCall] = []
                while idx < len(tool_calls):
                    cand = tool_calls[idx]
                    cand_tool = tools.get(cand.name)
                    if cand_tool is not None and cand_tool.concurrent_safe and not cand_tool.requires_approval:
                        batch.append(cand)
                        idx += 1
                    else:
                        break
                previous_call_sig, repeat_count = await self._run_batch(
                    iteration,
                    batch,
                    messages,
                    tools,
                    steps,
                    spans,
                    citations,
                    sink,
                    offload_sink,
                    previous_call_sig,
                    repeat_count,
                    concurrent=True,
                    concurrency=concurrency,
                    dispatcher=dispatcher,
                    hook_ctx=hook_ctx,
                    budget=budget,
                    usage=usage,
                )
            else:
                previous_call_sig, repeat_count = await self._run_batch(
                    iteration,
                    [tc],
                    messages,
                    tools,
                    steps,
                    spans,
                    citations,
                    sink,
                    offload_sink,
                    previous_call_sig,
                    repeat_count,
                    concurrent=False,
                    concurrency=1,
                    dispatcher=dispatcher,
                    hook_ctx=hook_ctx,
                    budget=budget,
                    usage=usage,
                )
                idx += 1

        return None, previous_call_sig, repeat_count

    async def _run_batch(
        self,
        iteration: int,
        batch: list[ToolCall],
        messages: list[Message],
        tools: ToolRegistry,
        steps: list[StepRecord],
        spans: list[SpanRecord],
        citations: list[Citation],
        sink: EventSink,
        offload_sink: OffloadSink | None,
        previous_call_sig: str,
        repeat_count: int,
        concurrent: bool,
        concurrency: int,
        dispatcher: HookDispatcher,
        hook_ctx: HookContext,
        budget: _RunBudget,
        usage: Usage,
    ) -> tuple[str, int]:
        prepared: list[tuple[ToolCall, dict[str, Any] | None, str | None]] = []
        for tc in batch:
            try:
                parsed = tools.parse_and_validate(tc.name, tc.arguments)
            except Exception as exc:
                prepared.append((tc, None, str(exc)))
                continue

            sig = f"{tc.name}:{json.dumps(parsed, sort_keys=True, ensure_ascii=False)}"
            if sig == previous_call_sig:
                repeat_count += 1
            else:
                previous_call_sig = sig
                repeat_count = 1

            if repeat_count >= 3:
                prepared.append((tc, parsed, "检测到连续重复调用相同参数，请调整查询策略或基于已有证据直接作答。"))
            else:
                prepared.append((tc, parsed, None))

        async def _exec_one(
            item: tuple[ToolCall, dict[str, Any] | None, str | None],
        ) -> tuple[ToolCall, dict[str, Any], ToolResult | None, int]:
            tc, parsed, pre_err = item
            if budget.exceeded(usage):
                return tc, parsed or {}, None, 0
            if parsed is not None:
                call_ev = {"iteration": iteration, "call_id": tc.id, "tool_name": tc.name, "args": parsed}
                steps.append(StepRecord(type=EVENT_TOOL_CALL, data=call_ev))
                await sink.emit(EVENT_TOOL_CALL, call_ev)
            if pre_err is not None or parsed is None:
                err_res = ToolResult(success=False, output=pre_err or "参数无效", error=pre_err or "参数无效")
                await dispatcher.after_tool(hook_ctx, iteration, tc.id, tc.name, parsed or {}, err_res, 0)
                return tc, parsed or {}, err_res, 0
            await dispatcher.before_tool(hook_ctx, iteration, tc.id, tc.name, parsed)
            if budget.exceeded(usage):
                return tc, parsed, None, 0
            started = time.monotonic()
            res = await tools.execute_safe(tc.name, parsed, call_id=tc.id, offload_sink=offload_sink)
            dur = int((time.monotonic() - started) * 1000)
            await dispatcher.after_tool(hook_ctx, iteration, tc.id, tc.name, parsed, res, dur)
            return tc, parsed, res, dur

        # 使用信号量限制单批最大工具并发数，并按原始调用顺序回填结果
        if concurrent and len(prepared) > 1 and concurrency > 1:
            sem = asyncio.Semaphore(concurrency)

            async def _exec_bounded(
                item: tuple[ToolCall, dict[str, Any] | None, str | None],
            ) -> tuple[ToolCall, dict[str, Any], ToolResult | None, int]:
                async with sem:
                    return await _exec_one(item)

            results = list(await asyncio.gather(*[_exec_bounded(item) for item in prepared]))
        else:
            results = [await _exec_one(item) for item in prepared]

        for tc, parsed, res, dur in results:
            if res is None:
                _skip_budget_tool(messages, tc.id, tc.name)
            else:
                await self._record_tool_result(
                    iteration, tc.id, tc.name, parsed, res, dur, messages, steps, spans, citations, sink
                )
        return previous_call_sig, repeat_count

    async def _record_tool_result(
        self,
        iteration: int,
        call_id: str,
        tool_name: str,
        args: dict[str, Any],
        result: ToolResult,
        duration_ms: int,
        messages: list[Message],
        steps: list[StepRecord],
        spans: list[SpanRecord],
        citations: list[Citation],
        sink: EventSink,
    ) -> None:
        # 汇总检索或表格工具返回的引用来源并重排连续编号
        new_cits = result.data.get("citations")
        if isinstance(new_cits, list) and new_cits:
            for item in new_cits:
                if isinstance(item, Citation):
                    cit = item
                elif isinstance(item, dict):
                    cit = Citation(
                        index=len(citations) + 1,
                        kb_id=int(item.get("kb_id", 0)),
                        kb_name=str(item.get("kb_name", "")),
                        doc_id=int(item.get("doc_id", 0)),
                        doc_name=str(item.get("doc_name", "")),
                        chunk_id=int(item["chunk_id"]) if item.get("chunk_id") else 0,
                        page_num=int(item.get("page_num", 1)),
                        heading_path=str(item.get("heading_path", "")),
                        start_offset=int(item.get("start_offset", 0)),
                        end_offset=int(item.get("end_offset", 0)),
                        snippet=str(item.get("snippet", "")),
                        score=float(item.get("score", 0.0)),
                        source_type=str(item.get("source_type", "document")),
                        wiki_slug=str(item.get("wiki_slug", "")),
                        linked_from_slug=str(item.get("linked_from_slug", "")),
                        link_direction=str(item.get("link_direction", "")),
                        wiki_version=int(item.get("wiki_version", 0) or 0),
                        source_doc_ids=[str(x) for x in (item.get("source_doc_ids") or [])],
                    )
                else:
                    continue
                cit.index = len(citations) + 1
                citations.append(cit)
            await sink.emit(EVENT_CITATION, {"citations": [c.to_dict() for c in citations]})

        res_ev = {
            "iteration": iteration,
            "call_id": call_id,
            "tool_name": tool_name,
            "success": result.success,
            "duration_ms": duration_ms,
            "output": result.output,
            "data": {k: v for k, v in result.data.items() if k != "citations"},
        }
        steps.append(StepRecord(type=EVENT_TOOL_RESULT, data=res_ev))
        await sink.emit(EVENT_TOOL_RESULT, res_ev)

        span_type = "retrieval" if tool_name == "search_knowledge" else "tool_call"
        span_output = result.data.get("retrieval_trace") if span_type == "retrieval" else {"output": result.output[:1200], "success": result.success}
        spans.append(
            SpanRecord(
                seq=len(spans),
                iteration=iteration,
                span_type=span_type,
                name=tool_name,
                input_data=args,
                output_data=span_output if isinstance(span_output, dict) else {"output": str(span_output)},
                duration_ms=duration_ms,
                status="ok" if result.success else "error",
                error_message=result.error,
            )
        )
        messages.append(Message(role="tool", content=result.output or result.error, tool_call_id=call_id, name=tool_name))

    async def _finalize(
        self,
        messages: list[Message],
        chat: ChatProvider,
        sink: EventSink,
        spans: list[SpanRecord],
        iteration: int,
    ) -> tuple[str, Usage]:
        started = time.monotonic()
        final_msgs = list(messages) + [
            Message(role="user", content="请基于以上已收集的全部工具证据给出最终完整回答，并使用 [1]、[2] 等角标准确标注出处。")
        ]
        buf: list[str] = []
        usage = Usage()
        async for chunk in chat.stream_chat(ChatRequest(messages=final_msgs, tools=[])):
            if chunk.delta:
                buf.append(chunk.delta)
                await sink.emit(EVENT_ANSWER_DELTA, {"delta": chunk.delta})
            if chunk.usage is not None:
                usage = chunk.usage
        text = "".join(buf)
        spans.append(
            SpanRecord(
                seq=len(spans),
                iteration=iteration,
                span_type="finalize",
                name="finalize_answer",
                output_data={"content_preview": text[:300]},
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                duration_ms=int((time.monotonic() - started) * 1000),
            )
        )
        return text, usage


def _skip_budget_tool(messages: list[Message], call_id: str, name: str) -> None:
    # 为未执行的工具补齐协议要求的响应，避免 Finalize 拒绝不完整的工具消息。
    messages.append(Message(role="tool", content="本轮执行预算已用尽，未执行该工具。", tool_call_id=call_id, name=name))


def _skip_budget_checkpoint(messages: list[Message], checkpoint: Checkpoint) -> None:
    pending = checkpoint.pending_tool_call
    _skip_budget_tool(messages, pending.call_id, pending.name)
    for call in checkpoint.remaining_tool_calls:
        _skip_budget_tool(messages, call.id, call.name)
