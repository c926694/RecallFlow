import json
import re

from app.core.agent.model.provider import ChatProvider, ChatRequest
from app.core.agent.types import Message

_COREF_WORDS = ("它", "它们", "这个", "那个", "该", "上述", "前者", "后者", "第一种", "第二种", "这几个", "其", "they", "it ", "this ", "that ")
_COMPOUND_WORDS = ("对比", "区别", "分别是", "以及", "同时", "各自", "比较", " vs ", " and ")


def needs_rewrite(query: str, history: list[str], force: bool = False) -> bool:
    if force:
        return True
    cleaned = query.strip()
    lowered = cleaned.lower()
    if history and (len(cleaned) <= 10 or any(w in lowered for w in _COREF_WORDS)):
        return True
    if any(w in lowered for w in _COMPOUND_WORDS) and len(cleaned) >= 18:
        return True
    return False


def _heuristic_split(query: str, history: list[str]) -> list[str]:
    parts = [p.strip() for p in re.split(r"[？?；;。]|以及|并且|同时", query) if len(p.strip()) >= 4]
    queries = [query.strip()]
    if history and any(w in query.lower() for w in _COREF_WORDS):
        context_tail = history[-1].strip()[:80]
        queries = [f"{context_tail} {query.strip()}".strip()]
    for part in parts:
        if part not in queries and len(queries) < 3:
            queries.append(part)
    return queries[:3]


class QueryRewriter:
    def __init__(self, chat: ChatProvider | None = None, enabled: bool = False) -> None:
        self._chat = chat
        self._enabled = enabled

    async def rewrite(self, query: str, history: list[str], force: bool = False) -> list[str]:
        base = query.strip()
        if not base:
            return []
        if not needs_rewrite(base, history, force=force):
            return [base]
        if not self._enabled or self._chat is None:
            return _heuristic_split(base, history)

        recent = "\n".join(history[-4:])
        prompt = (
            "你是检索查询改写器。根据近期对话上下文消除用户当前问题中的指代词（如“它”“第二种方案”“上述”），"
            "如果问题包含多个独立子意图则分解为最多 3 条简洁独立的检索查询。\n"
            '严格输出 JSON：{"queries": ["查询1", "查询2"]}。\n\n'
            f"近期对话：\n{recent}\n\n当前问题：{base}"
        )
        try:
            resp = await self._chat.chat(
                ChatRequest(
                    messages=[
                        Message(role="system", content="只返回合法 JSON 对象，不输出额外解释。"),
                        Message(role="user", content=prompt),
                    ],
                    temperature=0.0,
                    max_tokens=256,
                )
            )
            text = resp.message.content.strip()
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                parsed = json.loads(text[start : end + 1])
                raw_queries = [str(q).strip() for q in parsed.get("queries") or [] if str(q).strip()]
                if raw_queries:
                    deduped: list[str] = []
                    for q in raw_queries:
                        if q not in deduped:
                            deduped.append(q)
                    return deduped[:3]
        except Exception:
            return _heuristic_split(base, history)
        return [base]
