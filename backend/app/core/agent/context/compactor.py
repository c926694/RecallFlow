import logging
from dataclasses import dataclass

from app.common.text import estimate_tokens, truncate_chars
from app.core.agent.context.cutpoint import find_cut_point
from app.core.agent.model.provider import ChatProvider, ChatRequest
from app.core.agent.types import Message

_logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CompactionSettings:
    enabled: bool = True
    max_context_tokens: int = 32768
    reserve_tokens: int = 4096
    keep_recent_tokens: int = 8192


@dataclass(slots=True)
class CompactionOutcome:
    compacted: bool
    messages: list[Message]
    summary: str
    tokens_before: int
    tokens_after: int
    messages_before: int
    messages_after: int
    compacted_until_msg_id: int = 0


def estimate_messages_tokens(messages: list[Message]) -> int:
    total = 0
    for msg in messages:
        total += estimate_tokens(msg.content) + 12
        for tc in msg.tool_calls:
            total += estimate_tokens(tc.name) + estimate_tokens(tc.arguments) + 8
    return total


class ContextCompactor:
    def __init__(self, settings: CompactionSettings, chat: ChatProvider | None = None) -> None:
        self._settings = settings
        self._chat = chat

    async def maybe_compact(self, messages: list[Message], existing_summary: str) -> CompactionOutcome:
        tokens_before = estimate_messages_tokens(messages)
        threshold = max(2048, self._settings.max_context_tokens - self._settings.reserve_tokens)
        if not self._settings.enabled or tokens_before <= threshold or len(messages) <= 4:
            return CompactionOutcome(
                compacted=False,
                messages=messages,
                summary=existing_summary,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                messages_before=len(messages),
                messages_after=len(messages),
            )

        cut = find_cut_point(messages, self._settings.keep_recent_tokens)
        if cut <= 1:
            return CompactionOutcome(
                compacted=False,
                messages=messages,
                summary=existing_summary,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                messages_before=len(messages),
                messages_after=len(messages),
            )

        early = messages[1:cut]
        recent = messages[cut:]
        new_summary = await self._summarize(existing_summary, early)

        compacted_until_id = 0
        for m in reversed(early):
            if m.persisted_id > 0:
                compacted_until_id = m.persisted_id
                break

        summary_msg = Message(role="system", content=f"早期对话滚动摘要：\n{new_summary}")
        new_messages = [messages[0], summary_msg, *recent]
        tokens_after = estimate_messages_tokens(new_messages)
        return CompactionOutcome(
            compacted=True,
            messages=new_messages,
            summary=new_summary,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            messages_before=len(messages),
            messages_after=len(new_messages),
            compacted_until_msg_id=compacted_until_id,
        )

    async def _summarize(self, prev_summary: str, early_messages: list[Message]) -> str:
        transcript = "\n".join(
            f"[{m.role}] {truncate_chars(m.content, 500)}"
            for m in early_messages
            if m.content.strip()
        )
        if self._chat is not None:
            prompt = (
                "请将以下早期对话压缩为简明结构化摘要，保留：1) 用户目标；2) 已确认事实与结论；"
                "3) 关键实体/文档标识；4) 未完成事项。不超过 500 字。\n"
                f"已有摘要：{prev_summary or '无'}\n\n新增早期对话：\n{transcript}"
            )
            try:
                resp = await self._chat.chat(
                    ChatRequest(
                        messages=[
                            Message(role="system", content="你是对话上下文压缩助手，仅输出摘要正文。"),
                            Message(role="user", content=prompt),
                        ],
                        temperature=0.0,
                        max_tokens=600,
                    )
                )
            except Exception as exc:
                _logger.warning("上下文摘要调用失败，使用截断摘要（%s）", type(exc).__name__)
            else:
                if resp.message.content.strip():
                    return resp.message.content.strip()

        parts = [p for p in (prev_summary.strip(), truncate_chars(transcript, 900)) if p]
        return "\n".join(parts)
