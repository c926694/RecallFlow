from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from app.core.agent.runtime.state import PendingToolCall


@dataclass(slots=True)
class ApprovalTicket:
    id: int
    tenant_id: int
    user_id: int
    session_id: int
    trace_id: int
    checkpoint_id: int
    tool_name: str
    tool_args: dict[str, Any]
    reason: str
    status: str = "pending"
    decision: str = ""
    edited_args: dict[str, Any] | None = None
    decision_note: str = ""


@dataclass(slots=True)
class ApprovalDecision:
    approved: bool
    note: str = ""
    edited_args: dict[str, Any] | None = None
    resolver_user_id: int = 0

    @property
    def decision_type(self) -> str:
        if not self.approved:
            return "reject"
        return "edit_args" if self.edited_args is not None else "approve"


class ApprovalStore(Protocol):
    # 创建待审批记录并返回审批单
    async def create_approval(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        tool_name: str,
        tool_args: dict[str, Any],
        reason: str,
    ) -> ApprovalTicket: ...

    # 关联检查点标识到审批单
    async def bind_checkpoint(self, tenant_id: int, approval_id: int, checkpoint_id: int) -> None: ...

    # 按条件原子更新 pending 审批单状态，防止并发重复恢复
    async def resolve_approval(
        self, tenant_id: int, user_id: int, approval_id: int, decision: ApprovalDecision
    ) -> ApprovalTicket | None: ...


@runtime_checkable
class AtomicPauseStore(Protocol):
    # 在同一事务保存审批单、检查点和双向关联
    async def save_pause(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        trace_id: int,
        pending: PendingToolCall,
        iteration: int,
        build_payload: Callable[[int], dict[str, Any]],
    ) -> tuple[int, int]: ...
