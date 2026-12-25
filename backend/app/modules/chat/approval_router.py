import asyncio

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.bootstrap.dependencies import CurrentAuth, get_chat_service, get_current_auth
from app.core.agent.events import EVENT_ERROR, NullEventSink
from app.modules.chat.schemas import ApprovalSchema, ResolveApprovalReq
from app.modules.chat.service import ChatService
from app.transport.http.response import Response, ok
from app.transport.http.sse import SSEEventBus, sse_response

router = APIRouter(tags=["approval"], dependencies=[Depends(get_current_auth)])


# 列出当前用户的待处理与历史人工审批单接口
@router.get("/agent/approvals")
async def list_approvals(
    status: str = Query(default=""),
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[list[ApprovalSchema]]:
    return ok(await svc.list_approvals(auth.tenant_id, auth.user_id, status=status))


# 非流式处理人工审批单并从持久化检查点恢复执行接口
@router.post("/agent/approvals/{approval_id}/resolve")
async def resolve_approval(
    approval_id: int,
    req: ResolveApprovalReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[ApprovalSchema]:
    dto = await svc.resume_approval_turn(auth.tenant_id, auth.user_id, approval_id, req, NullEventSink())
    return ok(dto)


# 流式处理人工审批单（支持批准、修改参数后批准、拒绝）并经 SSE 从断点无损续跑接口
@router.post("/sessions/{session_id}/approvals/{approval_id}/resume")
async def resume_approval_stream(
    session_id: int,
    approval_id: int,
    req: ResolveApprovalReq,
    request: Request,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> StreamingResponse:
    bus = SSEEventBus()

    async def _run() -> None:
        try:
            await svc.resume_approval_turn(auth.tenant_id, auth.user_id, approval_id, req, bus)
        except Exception as exc:
            await bus.emit(EVENT_ERROR, {"message": str(exc) or "恢复审批执行失败"})
        finally:
            await bus.close()

    asyncio.create_task(_run())
    return sse_response(bus, request)
