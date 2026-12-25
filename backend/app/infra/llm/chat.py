import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.common.text import estimate_tokens
from app.core.agent.model.provider import ChatRequest, ChatResponse, StreamChunk
from app.core.agent.types import Message, ToolCall, Usage


def _serialize_messages(messages: list[Message]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for msg in messages:
        entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in msg.tool_calls
            ]
        if msg.role == "tool":
            entry["tool_call_id"] = msg.tool_call_id
            if msg.name:
                entry["name"] = msg.name
        payload.append(entry)
    return payload


class OpenAIChatProvider:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 120.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _body(self, req: ChatRequest, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": _serialize_messages(req.messages),
            "temperature": req.temperature,
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        if req.tools:
            body["tools"] = [tool.to_openai_dict() for tool in req.tools]
            body["tool_choice"] = "auto"
        if req.max_tokens is not None:
            body["max_tokens"] = req.max_tokens
        return body

    async def chat(self, req: ChatRequest) -> ChatResponse:
        url = f"{self._base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(url, headers=self._headers(), json=self._body(req, stream=False))
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]["message"]
        tool_calls: list[ToolCall] = []
        for item in choice.get("tool_calls") or []:
            fn = item.get("function") or {}
            tool_calls.append(
                ToolCall(
                    id=str(item.get("id", "")),
                    name=str(fn.get("name", "")),
                    arguments=str(fn.get("arguments", "{}")),
                )
            )
        raw_usage = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
            total_tokens=int(raw_usage.get("total_tokens", 0)),
        )
        return ChatResponse(
            message=Message(
                role=str(choice.get("role", "assistant")),
                content=str(choice.get("content") or ""),
                tool_calls=tool_calls,
            ),
            usage=usage,
        )

    async def stream_chat(self, req: ChatRequest) -> AsyncIterator[StreamChunk]:
        url = f"{self._base_url}/chat/completions"
        pending_calls: dict[int, dict[str, str]] = {}
        final_usage: Usage | None = None

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream("POST", url, headers=self._headers(), json=self._body(req, stream=True)) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    event = json.loads(raw)
                    if event.get("usage"):
                        u = event["usage"]
                        final_usage = Usage(
                            prompt_tokens=int(u.get("prompt_tokens", 0)),
                            completion_tokens=int(u.get("completion_tokens", 0)),
                            total_tokens=int(u.get("total_tokens", 0)),
                        )
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text_delta = str(delta.get("content") or "")
                    reasoning_delta = str(delta.get("reasoning_content") or "")
                    for tc_delta in delta.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        slot = pending_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc_delta.get("id"):
                            slot["id"] = str(tc_delta["id"])
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["arguments"] += str(fn["arguments"])
                    if text_delta or reasoning_delta:
                        yield StreamChunk(delta=text_delta, reasoning_delta=reasoning_delta)

        assembled = [
            ToolCall(id=slot["id"] or f"call_{idx}", name=slot["name"], arguments=slot["arguments"] or "{}")
            for idx, slot in sorted(pending_calls.items())
            if slot["name"]
        ]
        yield StreamChunk(tool_calls=assembled, usage=final_usage, done=True)


_SAVE_MEMORY_PHRASES = ("请记住", "帮我记住", "保存记忆", "save_memory", "remember that", "save this memory")
_LIST_DOC_PHRASES = ("有哪些文档", "列出文档", "文档目录", "所有文档", "list documents")
_CHUNK_ID_RE = re.compile(r"chunk[_\s-]*id[:：\s=]+(\d+)", re.IGNORECASE)


class LocalDeterministicPlanner:
    async def chat(self, req: ChatRequest) -> ChatResponse:
        msg, usage = self._plan(req)
        return ChatResponse(message=msg, usage=usage)

    async def stream_chat(self, req: ChatRequest) -> AsyncIterator[StreamChunk]:
        msg, usage = self._plan(req)
        if msg.content:
            yield StreamChunk(delta=msg.content)
        yield StreamChunk(tool_calls=msg.tool_calls, usage=usage, done=True)

    def _plan(self, req: ChatRequest) -> tuple[Message, Usage]:
        prompt_tokens = sum(estimate_tokens(m.content) for m in req.messages)
        tool_names = {t.name for t in req.tools}
        user_query = ""
        for m in reversed(req.messages):
            if m.role == "user":
                user_query = m.content.strip()
                break

        tool_results = [m for m in req.messages if m.role == "tool"]
        if not tool_results and req.tools:
            lowered = user_query.lower()
            for phrase in _SAVE_MEMORY_PHRASES:
                if phrase in lowered and "save_memory" in tool_names:
                    idx = lowered.index(phrase)
                    content = user_query[idx + len(phrase) :].lstrip(" ：:，,").strip() or user_query
                    call = ToolCall(
                        id="local_call_1",
                        name="save_memory",
                        arguments=json.dumps({"category": "preference", "topic": "用户要求记住的信息", "content": content}, ensure_ascii=False),
                    )
                    return Message(role="assistant", tool_calls=[call]), Usage(prompt_tokens, 24, prompt_tokens + 24)

            if "update_chunk_content" in tool_names and _CHUNK_ID_RE.search(user_query):
                chunk_id = _CHUNK_ID_RE.search(user_query).group(1)
                call = ToolCall(
                    id="local_call_1",
                    name="update_chunk_content",
                    arguments=json.dumps({"chunk_id": chunk_id, "content": user_query}, ensure_ascii=False),
                )
                return Message(role="assistant", tool_calls=[call]), Usage(prompt_tokens, 24, prompt_tokens + 24)

            if any(p in lowered for p in _LIST_DOC_PHRASES) and "list_documents" in tool_names:
                call = ToolCall(id="local_call_1", name="list_documents", arguments="{}")
                return Message(role="assistant", tool_calls=[call]), Usage(prompt_tokens, 16, prompt_tokens + 16)

            if "search_knowledge" in tool_names:
                call = ToolCall(
                    id="local_call_1",
                    name="search_knowledge",
                    arguments=json.dumps({"query": user_query, "mode": "hybrid"}, ensure_ascii=False),
                )
                return Message(role="assistant", tool_calls=[call]), Usage(prompt_tokens, 20, prompt_tokens + 20)

        if tool_results:
            latest = tool_results[-1].content.strip()
            answer = f"根据检索与工具执行结果整理如下：\n\n{latest[:1600]}"
        else:
            answer = f"已收到问题：{user_query}。当前处于内置确定性模式，请在设置页配置外部大语言模型以启用完整推理生成。"
        comp_tokens = estimate_tokens(answer)
        return Message(role="assistant", content=answer), Usage(prompt_tokens, comp_tokens, prompt_tokens + comp_tokens)
