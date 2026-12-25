from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol


@dataclass(slots=True)
class CollabRunRecord:
    id: int
    tenant_id: int
    user_id: int
    parent_session_id: int
    parent_trace_id: int
    group_id: str
    task_name: str
    role: str
    prompt: str
    kb_ids: list[int] = field(default_factory=list)
    status: str = "queued"
    result_summary: str = ""
    error_message: str = ""
    iterations: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(slots=True)
class CollabMessageRecord:
    id: int
    tenant_id: int
    parent_session_id: int
    group_id: str
    from_member: str
    to_member: str
    content: str
    is_followup: bool = False
    consumed: bool = False
    created_at: datetime | None = None


class CollabStore(Protocol):
    # 创建子 Agent 运行记录
    async def create_run(self, run: CollabRunRecord) -> CollabRunRecord: ...

    # 更新子 Agent 运行状态与统计信息
    async def update_run(self, run: CollabRunRecord) -> CollabRunRecord: ...

    # 查询协作组内全部子 Agent 运行记录
    async def list_runs_by_group(self, tenant_id: int, group_id: str) -> list[CollabRunRecord]: ...

    # 查询会话下全部子 Agent 运行记录
    async def list_runs_by_session(self, tenant_id: int, session_id: int) -> list[CollabRunRecord]: ...

    # 写入协作信箱消息
    async def create_message(self, msg: CollabMessageRecord) -> CollabMessageRecord: ...

    # 查询协作组全部消息
    async def list_messages_by_group(self, tenant_id: int, group_id: str) -> list[CollabMessageRecord]: ...

    # 查询会话下全部协作消息
    async def list_messages_by_session(self, tenant_id: int, session_id: int) -> list[CollabMessageRecord]: ...

    # 领取并标记指定成员尚未消费的信箱消息
    async def consume_messages(self, tenant_id: int, group_id: str, to_member: str) -> list[CollabMessageRecord]: ...
