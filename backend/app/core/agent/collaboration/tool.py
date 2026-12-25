from typing import Any

from app.core.agent.collaboration.runtime import ChildExecutor, CollabScope, CollaborationRuntime, ROOT_MEMBER
from app.core.agent.tool.base import FunctionTool, ToolResult
from app.core.agent.tool.registry import ToolRegistry


def register_collaboration_tools(
    registry: ToolRegistry,
    runtime: CollaborationRuntime,
    scope: CollabScope,
    executor: ChildExecutor | None,
    is_child: bool = False,
    child_name: str = "",
) -> None:
    if is_child:
        # 子 Agent 仅允许向主 Agent 发送协作消息，禁止嵌套派生
        async def _send_to_root(args: dict[str, Any]) -> ToolResult:
            await runtime.send_message(scope, from_member=child_name, to_member=ROOT_MEMBER, content=str(args["content"]))
            return ToolResult(success=True, output="已向主 Agent 发送汇报消息。")

        registry.register(
            FunctionTool(
                name="send_message",
                description="向主 Agent (/root) 发送调研进展或中间结论",
                parameters={"type": "object", "properties": {"content": {"type": "string", "minLength": 1}}, "required": ["content"]},
                handler=_send_to_root,
                concurrent_safe=False,
            )
        )
        return

    if executor is None:
        return

    async def _spawn(args: dict[str, Any]) -> ToolResult:
        run = await runtime.spawn(scope, executor, str(args["task_name"]), str(args.get("role") or ""), str(args["prompt"]))
        return ToolResult(
            success=True,
            output=f"已派生子 Agent {run.task_name} (run_id={run.id})，当前状态：{run.status}",
            data={"run_id": str(run.id), "task_name": run.task_name, "status": run.status},
        )

    async def _list(_args: dict[str, Any]) -> ToolResult:
        runs = await runtime.list_group(scope)
        if not runs:
            return ToolResult(success=True, output="当前协作组暂无子 Agent。")
        lines = [f"{r.task_name} | status={r.status} | iterations={r.iterations} | summary={r.result_summary[:180]}" for r in runs]
        return ToolResult(success=True, output="\n".join(lines))

    async def _send(args: dict[str, Any]) -> ToolResult:
        await runtime.send_message(scope, ROOT_MEMBER, str(args["to_member"]), str(args["content"]))
        return ToolResult(success=True, output=f"已向 {args['to_member']} 发送消息。")

    async def _followup(args: dict[str, Any]) -> ToolResult:
        run = await runtime.followup(scope, executor, str(args["target"]), str(args["message"]))
        return ToolResult(success=True, output=f"已向 {run.task_name} 发起追问，当前状态：{run.status}")

    async def _wait(args: dict[str, Any]) -> ToolResult:
        runs, inbox = await runtime.wait(scope, float(args.get("timeout_seconds") or 30))
        lines = [f"[任务] {r.task_name}: status={r.status}, summary={r.result_summary[:300]}" for r in runs]
        for m in inbox:
            lines.append(f"[消息] {m.from_member} -> {m.to_member}: {m.content}")
        return ToolResult(success=True, output="\n".join(lines) if lines else "暂无子任务进展。")

    async def _interrupt(args: dict[str, Any]) -> ToolResult:
        run = await runtime.interrupt(scope.tenant_id, scope.user_id, scope.parent_session_id, str(args["target"]))
        return ToolResult(success=True, output=f"已中止子任务 {run.task_name}，状态：{run.status}")

    registry.register(
        FunctionTool(
            name="spawn_agent",
            description="派生一个隔离上下文的子 Agent 并行执行子调研任务（单组上限 16、并发上限 3）",
            parameters={
                "type": "object",
                "properties": {
                    "task_name": {"type": "string", "minLength": 1},
                    "role": {"type": "string"},
                    "prompt": {"type": "string", "minLength": 1},
                },
                "required": ["task_name", "prompt"],
            },
            handler=_spawn,
            concurrent_safe=False,
        )
    )
    registry.register(FunctionTool(name="list_agents", description="查看当前协作组内全部子 Agent 状态与结果摘要", parameters={"type": "object", "properties": {}}, handler=_list))
    registry.register(
        FunctionTool(
            name="send_message",
            description="向指定子 Agent 发送补充指导消息",
            parameters={"type": "object", "properties": {"to_member": {"type": "string", "minLength": 1}, "content": {"type": "string", "minLength": 1}}, "required": ["to_member", "content"]},
            handler=_send,
            concurrent_safe=False,
        )
    )
    registry.register(
        FunctionTool(
            name="followup_task",
            description="向已完成或运行中的子 Agent 发起多轮追问",
            parameters={"type": "object", "properties": {"target": {"type": "string", "minLength": 1}, "message": {"type": "string", "minLength": 1}}, "required": ["target", "message"]},
            handler=_followup,
            concurrent_safe=False,
        )
    )
    registry.register(
        FunctionTool(
            name="wait_agent",
            description="等待子 Agent 完成或接收子 Agent 汇报消息",
            parameters={"type": "object", "properties": {"timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 60}}},
            handler=_wait,
            concurrent_safe=False,
        )
    )
    registry.register(
        FunctionTool(
            name="interrupt_agent",
            description="中止正在运行或排队中的子 Agent",
            parameters={"type": "object", "properties": {"target": {"type": "string", "minLength": 1}}, "required": ["target"]},
            handler=_interrupt,
            concurrent_safe=False,
        )
    )
