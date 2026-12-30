from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from app.core.agent.types import Message


@dataclass(slots=True)
class SessionContext:
    session_id: int
    tenant_id: int
    user_id: int
    compaction_summary: str = ""
    compacted_until_msg_id: int = 0
    history: list[Message] = field(default_factory=list)


class SessionStore(Protocol):
    # 加载会话近期未压缩历史消息与摘要
    async def load_context(self, tenant_id: int, user_id: int, session_id: int) -> SessionContext: ...

    # 更新会话的上下文压缩摘要与截止消息标识
    async def save_compaction(
        self, tenant_id: int, session_id: int, summary: str, compacted_until_msg_id: int
    ) -> None: ...

    # 持久化暂停检查点（供 HITL 无状态暂停与跨实例恢复）
    async def save_checkpoint(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        approval_id: int,
        iteration: int,
        payload: dict[str, Any],
    ) -> int: ...

    # 按审批单标识读取已暂停的检查点数据
    async def load_checkpoint_by_approval(
        self, tenant_id: int, approval_id: int
    ) -> tuple[int, dict[str, Any]] | None: ...

    # 标记检查点已恢复完成
    async def mark_checkpoint_resumed(self, tenant_id: int, checkpoint_id: int) -> None: ...


@runtime_checkable
class CheckpointStateStore(Protocol):
    # 仅当检查点处于预期状态时推进恢复状态
    async def transition_checkpoint(
        self, tenant_id: int, checkpoint_id: int, expected_status: str, status: str
    ) -> None: ...
