import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import Request
from fastapi.responses import StreamingResponse


def format_sse_frame(event_name: str, data: Any) -> str:
    serialized = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event_name}\ndata: {serialized}\n\n"


class SSEEventBus:
    def __init__(self, maxsize: int = 256) -> None:
        self._queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue(maxsize=maxsize)
        self._closed = False

    async def emit(self, event_name: str, data: Any) -> None:
        if self._closed:
            return
        await self._queue.put((event_name, data))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._queue.put(None)

    async def stream(self, request: Request, heartbeat_seconds: float = 15.0) -> AsyncIterator[str]:
        while True:
            if await request.is_disconnected():
                break
            try:
                item = await asyncio.wait_for(self._queue.get(), timeout=heartbeat_seconds)
            except asyncio.TimeoutError:
                yield ": ping\n\n"
                continue
            if item is None:
                break
            event_name, data = item
            yield format_sse_frame(event_name, data)


def sse_response(bus: SSEEventBus, request: Request) -> StreamingResponse:
    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(bus.stream(request), media_type="text/event-stream", headers=headers)
