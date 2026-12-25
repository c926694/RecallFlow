from typing import Any

from fastapi import APIRouter, Depends, Query

from app.bootstrap.dependencies import CurrentAuth, get_chat_service, get_current_auth
from app.modules.chat.schemas import (
    CollabSnapshotSchema,
    SandboxExecReq,
    SandboxExecutionSchema,
    TraceDetailSchema,
    TraceSchema,
)
from app.modules.chat.service import ChatService
from app.transport.http.response import Response, ok

router = APIRouter(tags=["extensions"], dependencies=[Depends(get_current_auth)])


# 查询全链路追踪列表接口（支持按会话 ID 筛选）
@router.get("/traces")
async def list_traces(
    session_id: str = Query(default=""),
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[list[TraceSchema]]:
    return ok(await svc.list_traces(auth.tenant_id, auth.user_id, session_id_str=session_id))


# 获取单次全链路追踪详情与有序执行步骤接口
@router.get("/traces/{trace_id}")
async def get_trace(
    trace_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[TraceDetailSchema]:
    return ok(await svc.get_trace_detail(auth.tenant_id, auth.user_id, trace_id))


# 列出指定会话沙箱工作区内的文件与目录接口
@router.get("/sessions/{session_id}/sandbox/files")
async def list_sandbox_files(
    session_id: int,
    path: str = Query(default="."),
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[list[dict[str, Any]]]:
    return ok(await svc.list_sandbox_files(auth.tenant_id, auth.user_id, session_id, rel_path=path))


# 读取指定会话沙箱工作区内文件内容接口
@router.get("/sessions/{session_id}/sandbox/files/content")
async def read_sandbox_file(
    session_id: int,
    path: str = Query(...),
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[dict[str, str]]:
    return ok(await svc.read_sandbox_file(auth.tenant_id, auth.user_id, session_id, rel_path=path))


# 在指定会话沙箱内执行 Shell 命令接口
@router.post("/sessions/{session_id}/sandbox/exec")
async def exec_sandbox(
    session_id: int,
    req: SandboxExecReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[dict[str, Any]]:
    return ok(await svc.exec_sandbox(auth.tenant_id, auth.user_id, session_id, req))


# 列出指定会话的沙箱执行审计记录接口
@router.get("/sessions/{session_id}/sandbox/executions")
async def list_sandbox_executions(
    session_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[list[SandboxExecutionSchema]]:
    return ok(await svc.list_sandbox_executions(auth.tenant_id, auth.user_id, session_id))


# 清空并重置指定会话的沙箱工作区与审计记录接口
@router.delete("/sessions/{session_id}/sandbox")
async def reset_sandbox(
    session_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[None]:
    await svc.reset_sandbox(auth.tenant_id, auth.user_id, session_id)
    return ok(None)


# 查询指定会话的多 Agent 协作子任务与信箱消息快照接口
@router.get("/sessions/{session_id}/agents")
async def get_collab_snapshot(
    session_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[CollabSnapshotSchema]:
    return ok(await svc.get_collab_snapshot(auth.tenant_id, auth.user_id, session_id))


# 中止指定会话下正在运行的协作子 Agent 接口
@router.post("/sessions/{session_id}/agents/{run_id}/interrupt")
async def interrupt_collab_run(
    session_id: int,
    run_id: str,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: ChatService = Depends(get_chat_service),
) -> Response[None]:
    await svc.interrupt_collab_run(auth.tenant_id, auth.user_id, session_id, run_id)
    return ok(None)
