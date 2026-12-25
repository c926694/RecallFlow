import asyncio

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.bootstrap.dependencies import CurrentAuth, get_chat_service, get_current_auth
from app.modules.chat.schemas import (
    ChatStreamReq,
    CreateSessionReq,
    SessionDetailSchema,
    SessionSchema,
    UpdateSessionReq,
)
from app.modules.chat.service import ChatService
from app.transport.http.response import Response, ok
from app.transport.http.sse import SSEEventBus, sse_response

router = APIRouter(prefix="/sessions", tags=["chat"], dependencies=[Depends(get_current_auth)])


# 创建新的对话会话接口
@router.post("")
async def create_session(
    req: CreateSessionReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[SessionSchema]:
    return ok(await svc.create_session(auth.tenant_id, auth.user_id, req))


# 列出当前用户的全部对话会话接口
@router.get("")
async def list_sessions(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[list[SessionSchema]]:
    return ok(await svc.list_sessions(auth.tenant_id, auth.user_id))


# 获取会话详情、历史消息及当前挂起审批状态接口
@router.get("/{session_id}")
async def get_session(
    session_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[SessionDetailSchema]:
    return ok(await svc.get_session_detail(auth.tenant_id, auth.user_id, session_id))


# 更新会话标题或绑定的知识库范围接口
@router.put("/{session_id}")
async def update_session(
    session_id: int,
    req: UpdateSessionReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[SessionSchema]:
    return ok(await svc.update_session(auth.tenant_id, auth.user_id, session_id, req))


# 删除指定对话会话及下属消息接口
@router.delete("/{session_id}")
async def delete_session(
    session_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[None]:
    await svc.delete_session(auth.tenant_id, auth.user_id, session_id)
    return ok(None)


# 发起 Agentic RAG 流式对话接口（SSE 推送推理步骤、引用来源、检查点暂停与正文增量）
@router.post("/{session_id}/chat/stream")
async def stream_chat(
    session_id: int,
    req: ChatStreamReq,
    request: Request,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> StreamingResponse:
    bus = SSEEventBus()

    async def _run() -> None:
        try:
            await svc.run_chat_turn(auth.tenant_id, auth.user_id, session_id, req, bus)
        finally:
            await bus.close()

    asyncio.create_task(_run())
    return sse_response(bus, request)


# 手动触发指定会话的长期记忆异步提炼与语义演化任务接口
@router.post("/{session_id}/extract-memories")
async def extract_memories(
    session_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[dict[str, bool]]:
    await svc.enqueue_memory_extract(auth.tenant_id, auth.user_id, session_id)
    return ok({"queued": True})
