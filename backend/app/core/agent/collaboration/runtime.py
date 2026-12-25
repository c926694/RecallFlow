import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.common.snowflake import next_id
from app.core.agent.collaboration.store import CollabMessageRecord, CollabRunRecord, CollabStore
from app.core.agent.events import (
    EVENT_AGENT_COMPLETED,
    EVENT_AGENT_MESSAGE,
    EVENT_AGENT_SPAWNED,
    EVENT_AGENT_STATUS,
    EventSink,
)

MAX_CONCURRENT = 3
MAX_MEMBERS = 16
MAX_FOLLOWUPS = 8
ROOT_MEMBER = "/root"
_TASK_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")


@dataclass(slots=True)
class CollabScope:
    tenant_id: int
    user_id: int
    parent_session_id: int
    parent_trace_id: int
    group_id: str
    kb_ids: list[int] = field(default_factory=list)
    sink: EventSink | None = None


@dataclass(slots=True)
class ChildTask:
    run_id: int
    group_id: str
    task_name: str
    role: str
    prompt: str
    history: list[str]
    scope: CollabScope


@dataclass(slots=True)
class ChildResult:
    summary: str
    iterations: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


ChildExecutor = Callable[[ChildTask], Awaitable[ChildResult]]


def _run_event_payload(run: CollabRunRecord) -> dict[str, Any]:
    return {
        "run_id": str(run.id),
        "group_id": run.group_id,
        "task_name": run.task_name,
        "role": run.role,
        "prompt": run.prompt,
        "status": run.status,
        "result_summary": run.result_summary,
        "error_message": run.error_message,
        "iterations": run.iterations,
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "duration_ms": run.duration_ms,
    }


class _GroupState:
    def __init__(self) -> None:
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT)
        self.active: dict[int, asyncio.Task[None]] = {}
        self.changed = asyncio.Event()


class CollaborationRuntime:
    def __init__(self, store: CollabStore) -> None:
        self._store = store
        self._groups: dict[tuple[int, str], _GroupState] = {}

    def _group(self, tenant_id: int, group_id: str) -> _GroupState:
        key = (tenant_id, group_id)
        if key not in self._groups:
            self._groups[key] = _GroupState()
        return self._groups[key]

    async def _emit(self, scope: CollabScope, event_name: str, data: dict[str, Any]) -> None:
        if scope.sink is not None:
            await scope.sink.emit(event_name, data)

    async def spawn(
        self, scope: CollabScope, executor: ChildExecutor, task_name: str, role: str, prompt: str
    ) -> CollabRunRecord:
        if not _TASK_NAME_RE.match(task_name) or not prompt.strip() or len(prompt) > 16000:
            raise ValueError("任务名称须为小写字母开头的合法标识，任务指令长度须在 1 到 16000 字符之间")
        existing = await self._store.list_runs_by_group(scope.tenant_id, scope.group_id)
        if len(existing) >= MAX_MEMBERS:
            raise ValueError(f"单次协作组最多允许派生 {MAX_MEMBERS} 个子任务")
        if any(r.task_name == task_name for r in existing):
            raise ValueError(f"任务名称已存在：{task_name}")

        run = await self._store.create_run(
            CollabRunRecord(
                id=next_id(),
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                parent_session_id=scope.parent_session_id,
                parent_trace_id=scope.parent_trace_id,
                group_id=scope.group_id,
                task_name=task_name,
                role=role,
                prompt=prompt,
                kb_ids=list(scope.kb_ids),
                status="queued",
            )
        )
        await self._emit(scope, EVENT_AGENT_SPAWNED, _run_event_payload(run))
        self._launch(scope, executor, run, prompt, [])
        return run

    def _launch(
        self, scope: CollabScope, executor: ChildExecutor, run: CollabRunRecord, prompt: str, history: list[str]
    ) -> None:
        group = self._group(scope.tenant_id, scope.group_id)

        async def _runner() -> None:
            started = time.monotonic()
            try:
                async with group.semaphore:
                    run.status = "running"
                    await self._store.update_run(run)
                    await self._emit(scope, EVENT_AGENT_STATUS, _run_event_payload(run))
                    inbox = await self._store.consume_messages(scope.tenant_id, scope.group_id, run.task_name)
                    task_history = list(history) + [f"{m.from_member}: {m.content}" for m in inbox]
                    res = await executor(
                        ChildTask(
                            run_id=run.id,
                            group_id=scope.group_id,
                            task_name=run.task_name,
                            role=run.role,
                            prompt=prompt,
                            history=task_history,
                            scope=scope,
                        )
                    )
                    run.status = "succeeded"
                    run.result_summary = res.summary
                    run.iterations += res.iterations
                    run.prompt_tokens += res.prompt_tokens
                    run.completion_tokens += res.completion_tokens
            except asyncio.CancelledError:
                run.status = "interrupted"
                run.error_message = "任务已被中止"
            except Exception as exc:
                run.status = "failed"
                run.error_message = str(exc) or exc.__class__.__name__
            finally:
                run.duration_ms += int((time.monotonic() - started) * 1000)
                group.active.pop(run.id, None)
                await self._store.update_run(run)
                await self._emit(scope, EVENT_AGENT_COMPLETED, _run_event_payload(run))
                group.changed.set()
                group.changed = asyncio.Event()

        group.active[run.id] = asyncio.create_task(_runner())

    async def list_group(self, scope: CollabScope) -> list[CollabRunRecord]:
        return await self._store.list_runs_by_group(scope.tenant_id, scope.group_id)

    async def send_message(self, scope: CollabScope, from_member: str, to_member: str, content: str) -> CollabMessageRecord:
        if not content.strip() or from_member == to_member:
            raise ValueError("消息内容与收发成员不合法")
        runs = await self._store.list_runs_by_group(scope.tenant_id, scope.group_id)
        members = {ROOT_MEMBER} | {r.task_name for r in runs}
        if from_member not in members or to_member not in members:
            raise ValueError("协作消息收发成员不存在")
        msg = await self._store.create_message(
            CollabMessageRecord(
                id=next_id(),
                tenant_id=scope.tenant_id,
                parent_session_id=scope.parent_session_id,
                group_id=scope.group_id,
                from_member=from_member,
                to_member=to_member,
                content=content.strip(),
            )
        )
        await self._emit(
            scope,
            EVENT_AGENT_MESSAGE,
            {
                "id": str(msg.id),
                "group_id": msg.group_id,
                "from_member": msg.from_member,
                "to_member": msg.to_member,
                "content": msg.content,
            },
        )
        if to_member == ROOT_MEMBER:
            group = self._group(scope.tenant_id, scope.group_id)
            group.changed.set()
            group.changed = asyncio.Event()
        return msg

    async def followup(self, scope: CollabScope, executor: ChildExecutor, target: str, message: str) -> CollabRunRecord:
        runs = await self._store.list_runs_by_group(scope.tenant_id, scope.group_id)
        matched = next((r for r in runs if r.task_name == target or str(r.id) == target), None)
        if matched is None:
            raise ValueError(f"未找到子任务：{target}")
        if matched.status in {"queued", "running"}:
            await self.send_message(scope, ROOT_MEMBER, matched.task_name, message)
            return matched

        all_msgs = await self._store.list_messages_by_group(scope.tenant_id, scope.group_id)
        related = [m for m in all_msgs if m.from_member == matched.task_name or m.to_member == matched.task_name]
        followups = sum(1 for m in related if m.is_followup)
        if followups >= MAX_FOLLOWUPS:
            raise ValueError(f"单个子任务最多追问 {MAX_FOLLOWUPS} 轮")

        history = [matched.prompt] + [f"{m.from_member}: {m.content}" for m in related]
        if matched.result_summary:
            history.append(matched.result_summary)

        msg = await self._store.create_message(
            CollabMessageRecord(
                id=next_id(),
                tenant_id=scope.tenant_id,
                parent_session_id=scope.parent_session_id,
                group_id=scope.group_id,
                from_member=ROOT_MEMBER,
                to_member=matched.task_name,
                content=message.strip(),
                is_followup=True,
                consumed=True,
            )
        )
        matched.status = "queued"
        matched.error_message = ""
        await self._store.update_run(matched)
        await self._emit(
            scope,
            EVENT_AGENT_MESSAGE,
            {"id": str(msg.id), "group_id": msg.group_id, "from_member": msg.from_member, "to_member": msg.to_member, "content": msg.content},
        )
        await self._emit(scope, EVENT_AGENT_STATUS, _run_event_payload(matched))
        self._launch(scope, executor, matched, message.strip(), history)
        return matched

    async def wait(self, scope: CollabScope, timeout_seconds: float = 30.0) -> tuple[list[CollabRunRecord], list[CollabMessageRecord]]:
        timeout = max(1.0, min(timeout_seconds, 60.0))
        runs = await self._store.list_runs_by_group(scope.tenant_id, scope.group_id)
        inbox = await self._store.consume_messages(scope.tenant_id, scope.group_id, ROOT_MEMBER)
        if inbox or not any(r.status in {"queued", "running"} for r in runs):
            return runs, inbox

        group = self._group(scope.tenant_id, scope.group_id)
        try:
            await asyncio.wait_for(group.changed.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        runs = await self._store.list_runs_by_group(scope.tenant_id, scope.group_id)
        inbox = await self._store.consume_messages(scope.tenant_id, scope.group_id, ROOT_MEMBER)
        return runs, inbox

    async def interrupt(self, tenant_id: int, user_id: int, session_id: int, target: str) -> CollabRunRecord:
        runs = await self._store.list_runs_by_session(tenant_id, session_id)
        matched = next((r for r in runs if r.user_id == user_id and (str(r.id) == target or r.task_name == target)), None)
        if matched is None:
            raise KeyError("子任务不存在")
        group = self._group(tenant_id, matched.group_id)
        task = group.active.get(matched.id)
        if task is None:
            raise RuntimeError("当前子任务未在运行")
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        updated = await self._store.list_runs_by_group(tenant_id, matched.group_id)
        return next((r for r in updated if r.id == matched.id), matched)
