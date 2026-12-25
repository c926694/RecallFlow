import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from app.core.agent.model.provider import ChatProvider, ChatRequest
from app.core.agent.types import Message

VALID_MEMORY_CATEGORIES = {"preference", "fact", "profile", "habit"}


class MemoryAction(StrEnum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    INVALIDATE = "INVALIDATE"
    NOOP = "NOOP"


@dataclass(slots=True)
class MemoryRecord:
    id: int
    category: str
    topic: str
    content: str
    status: str = "active"
    superseded_by: int = 0
    version: int = 1
    score: float = 0.0


@dataclass(slots=True)
class CandidateMemory:
    category: str
    topic: str
    content: str


@dataclass(slots=True)
class EvolutionDecision:
    action: MemoryAction
    target_id: int = 0
    merged_content: str = ""
    merged_topic: str = ""
    reason: str = ""


class MemoryStore(Protocol):
    # 混合检索当前用户最相似的 Top-K 有效历史记忆
    async def search_active(
        self, tenant_id: int, user_id: int, query: str, top_k: int = 5
    ) -> list[MemoryRecord]: ...

    # 检查是否存在完全相同的有效记忆正文
    async def has_exact_active(self, tenant_id: int, user_id: int, content: str) -> bool: ...

    # 新增一条有效记忆并返回新记录标识
    async def add_memory(
        self, tenant_id: int, user_id: int, session_id: int, candidate: CandidateMemory
    ) -> int: ...

    # 合并改写旧记忆正文并递增版本号
    async def update_memory(
        self, tenant_id: int, user_id: int, memory_id: int, topic: str, content: str
    ) -> None: ...

    # 将冲突旧记忆标记失效并记录替代关系，同时插入新有效记忆
    async def invalidate_and_replace(
        self, tenant_id: int, user_id: int, session_id: int, old_memory_id: int, candidate: CandidateMemory
    ) -> int: ...


_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+|\.\s+")
_MEMORY_RULES = [
    ("preference", re.compile(r"(?i)^(我(?:更喜欢|喜欢|不喜欢|更倾向|希望以后)|i (?:prefer|like|dislike|love)\b)")),
    ("habit", re.compile(r"(?i)^(我(?:每天|通常|习惯|总是|经常|每周)|i (?:usually|always|often)\b)")),
    ("profile", re.compile(r"(?i)^(我(?:住在|来自|的名字是|目前在|现在负责|转做|是)|i (?:live in|am|work as)\b|my name is\b)")),
    ("fact", re.compile(r"(?i)^(我(?:的|正在做|使用|改用|确认|已经确认)|my\b|i confirm\b)")),
]
_CONFLICT_HINTS = ("改为", "改用", "换成", "不再", "已经转", "转做", "现在负责", "搬到", "切换到", "不再使用")


class MemoryEvolutionManager:
    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def extract_candidates(
        self, conversation: list[Message], chat: ChatProvider | None = None, chat_configured: bool = False
    ) -> list[CandidateMemory]:
        if chat_configured and chat is not None:
            payload = json.dumps([{"role": m.role, "content": m.content} for m in conversation], ensure_ascii=False)
            resp = await chat.chat(
                ChatRequest(
                    messages=[
                        Message(
                            role="system",
                            content=(
                                "提炼用户明确陈述或确认的长期信息。跳过疑问、假设、临时请求、密钥与助手自行陈述的内容。"
                                '只返回 JSON 对象 {"memories":[{"category":"preference|fact|profile|habit","topic":"简短主题","content":"忠实表述"}]}，'
                                "无信息返回空数组。"
                            ),
                        ),
                        Message(role="user", content=payload),
                    ],
                    temperature=0.0,
                    max_tokens=512,
                )
            )
            raw = resp.message.content.strip()
            s, e = raw.find("{"), raw.rfind("}")
            if s >= 0 and e > s:
                parsed = json.loads(raw[s : e + 1])
                result: list[CandidateMemory] = []
                for item in parsed.get("memories") or []:
                    cat = str(item.get("category", "fact")).strip().lower()
                    content = " ".join(str(item.get("content", "")).split())
                    topic = str(item.get("topic", "")).strip() or content[:20]
                    if content and cat in VALID_MEMORY_CATEGORIES:
                        result.append(CandidateMemory(category=cat, topic=topic, content=content))
                return result
            return []

        # 离线确定性规则提炼
        extracted: list[CandidateMemory] = []
        for msg in conversation:
            if msg.role != "user":
                continue
            text = msg.content.strip()
            if "?" in text or "？" in text:
                continue
            for sentence in _SENTENCE_SPLIT_RE.split(text):
                clean = sentence.strip(" .。")
                for prefix in ("是的，", "对，", "确认，", "是的,", "对,", "Yes, ", "yes, "):
                    if clean.startswith(prefix):
                        clean = clean[len(prefix) :].strip()
                if not clean or "吗" in clean or "么" in clean:
                    continue
                for cat, pattern in _MEMORY_RULES:
                    if pattern.match(clean):
                        extracted.append(CandidateMemory(category=cat, topic=clean[:20], content=clean))
                        break
        return extracted

    async def decide_evolution(
        self,
        candidate: CandidateMemory,
        similar: list[MemoryRecord],
        chat: ChatProvider | None = None,
        chat_configured: bool = False,
    ) -> EvolutionDecision:
        if not similar:
            return EvolutionDecision(action=MemoryAction.ADD, reason="无相似历史记忆")

        if chat_configured and chat is not None:
            existing_json = json.dumps(
                [
                    {"id": str(m.id), "category": m.category, "topic": m.topic, "content": m.content}
                    for m in similar
                ],
                ensure_ascii=False,
            )
            prompt = (
                "对比候选新记忆与已有 Top-5 相似记忆，决定执行且仅执行以下四类动作之一：\n"
                "- NOOP：语义重复，无需写入\n"
                "- ADD：全新不冲突信息，直接新增\n"
                "- UPDATE：对某条旧记忆的补充或细节细化，提供 target_id 与合并后的 merged_content\n"
                "- INVALIDATE：与某条旧记忆存在事实/职责/技术选型/习惯冲突（旧信息已过时），提供 target_id 将旧记忆标记失效并写入新记忆\n"
                '严格返回 JSON：{"action":"ADD|UPDATE|INVALIDATE|NOOP","target_id":"数字ID或空","merged_topic":"","merged_content":"","reason":""}\n\n'
                f"候选新记忆：{json.dumps({'category': candidate.category, 'topic': candidate.topic, 'content': candidate.content}, ensure_ascii=False)}\n"
                f"已有相似记忆：{existing_json}"
            )
            resp = await chat.chat(
                ChatRequest(
                    messages=[
                        Message(role="system", content="你是长期记忆冲突检测与演化裁判，只输出合法 JSON。"),
                        Message(role="user", content=prompt),
                    ],
                    temperature=0.0,
                    max_tokens=300,
                )
            )
            raw = resp.message.content.strip()
            s, e = raw.find("{"), raw.rfind("}")
            if s >= 0 and e > s:
                parsed = json.loads(raw[s : e + 1])
                act_str = str(parsed.get("action", "ADD")).upper()
                if act_str in {a.value for a in MemoryAction}:
                    tid_raw = str(parsed.get("target_id") or "").strip()
                    target_id = int(tid_raw) if tid_raw.isdigit() else 0
                    return EvolutionDecision(
                        action=MemoryAction(act_str),
                        target_id=target_id,
                        merged_topic=str(parsed.get("merged_topic") or candidate.topic).strip(),
                        merged_content=str(parsed.get("merged_content") or candidate.content).strip(),
                        reason=str(parsed.get("reason") or ""),
                    )

        # 离线确定性冲突检测与去重判定
        top = similar[0]
        c_chars = set(candidate.content.lower())
        t_chars = set(top.content.lower())
        overlap = len(c_chars & t_chars) / max(1, len(c_chars | t_chars))
        if overlap >= 0.85:
            return EvolutionDecision(action=MemoryAction.NOOP, target_id=top.id, reason="文本高度相似")
        if top.category == candidate.category and (
            any(h in candidate.content for h in _CONFLICT_HINTS) or overlap >= 0.45
        ):
            if any(h in candidate.content for h in _CONFLICT_HINTS):
                return EvolutionDecision(action=MemoryAction.INVALIDATE, target_id=top.id, reason="检测到状态变更替代旧记忆")
            merged = f"{top.content}；{candidate.content}" if candidate.content not in top.content else top.content
            return EvolutionDecision(
                action=MemoryAction.UPDATE,
                target_id=top.id,
                merged_topic=top.topic or candidate.topic,
                merged_content=merged,
                reason="同类别补充合并",
            )
        return EvolutionDecision(action=MemoryAction.ADD, reason="无冲突新增")

    async def evolve(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        candidates: list[CandidateMemory],
        chat: ChatProvider | None = None,
        chat_configured: bool = False,
    ) -> list[dict[str, object]]:
        outcomes: list[dict[str, object]] = []
        for cand in candidates:
            content = " ".join(cand.content.split())
            if not content or cand.category not in VALID_MEMORY_CATEGORIES:
                continue
            cand.content = content
            # 1. 原文精确匹配快速跳过
            if await self._store.has_exact_active(tenant_id, user_id, content):
                outcomes.append({"action": MemoryAction.NOOP.value, "content": content})
                continue

            # 2. 混合检索该用户 Top-5 相似有效记忆
            similar = await self._store.search_active(tenant_id, user_id, content, top_k=5)
            decision = await self.decide_evolution(cand, similar, chat=chat, chat_configured=chat_configured)

            # 3. 执行四类演化动作之一
            valid_ids = {m.id for m in similar}
            if decision.action == MemoryAction.NOOP:
                outcomes.append({"action": MemoryAction.NOOP.value, "target_id": decision.target_id, "content": content})
            elif decision.action == MemoryAction.UPDATE and decision.target_id in valid_ids:
                await self._store.update_memory(
                    tenant_id,
                    user_id,
                    decision.target_id,
                    decision.merged_topic or cand.topic,
                    decision.merged_content or content,
                )
                outcomes.append({"action": MemoryAction.UPDATE.value, "target_id": decision.target_id, "content": decision.merged_content or content})
            elif decision.action == MemoryAction.INVALIDATE and decision.target_id in valid_ids:
                new_id = await self._store.invalidate_and_replace(tenant_id, user_id, session_id, decision.target_id, cand)
                outcomes.append({"action": MemoryAction.INVALIDATE.value, "target_id": decision.target_id, "new_id": new_id, "content": content})
            else:
                new_id = await self._store.add_memory(tenant_id, user_id, session_id, cand)
                outcomes.append({"action": MemoryAction.ADD.value, "new_id": new_id, "content": content})
        return outcomes
