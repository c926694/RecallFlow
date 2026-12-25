from dataclasses import dataclass

from app.core.agent.types import Message


@dataclass(slots=True)
class ContextBuildInput:
    system_prompt: str
    compaction_summary: str
    history: list[Message]
    query: str


class ContextBuilder:
    # 组装初始消息序列：系统提示词 + 可选历史摘要 + 近期对话历史 + 当轮用户问题
    def build(self, data: ContextBuildInput) -> list[Message]:
        messages: list[Message] = [Message(role="system", content=data.system_prompt)]
        if data.compaction_summary.strip():
            messages.append(Message(role="system", content=f"早期对话滚动摘要：\n{data.compaction_summary.strip()}"))
        messages.extend(data.history)
        messages.append(Message(role="user", content=data.query))
        return messages
