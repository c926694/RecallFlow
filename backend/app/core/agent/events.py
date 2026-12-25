from typing import Any, Protocol

EVENT_THINKING = "thinking"
EVENT_TOOL_CALL = "tool_call"
EVENT_TOOL_RESULT = "tool_result"
EVENT_CITATION = "citation"
EVENT_COMPACTION = "compaction"
EVENT_HITL_REQUEST = "hitl_request"
EVENT_HITL_RESOLVED = "hitl_resolved"
EVENT_PAUSED = "paused"
EVENT_AGENT_SPAWNED = "agent_spawned"
EVENT_AGENT_STATUS = "agent_status"
EVENT_AGENT_MESSAGE = "agent_message"
EVENT_AGENT_COMPLETED = "agent_completed"
EVENT_ANSWER_DELTA = "answer_delta"
EVENT_DONE = "done"
EVENT_ERROR = "error"


class EventSink(Protocol):
    # 推送单条流式事件到外部监听通道
    async def emit(self, event_name: str, data: Any) -> None: ...


class NullEventSink:
    # 丢弃所有事件的空实现，适用于离线评测或同步恢复场景
    async def emit(self, event_name: str, data: Any) -> None:
        return None
