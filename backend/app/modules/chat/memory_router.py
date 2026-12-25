from fastapi import APIRouter, Depends, Query

from app.bootstrap.dependencies import CurrentAuth, get_current_auth, get_memory_service
from app.modules.chat.memory_service import MemoryService
from app.modules.chat.schemas import MemoryReq, MemorySchema
from app.transport.http.response import Response, ok

router = APIRouter(prefix="/memories", tags=["memory"], dependencies=[Depends(get_current_auth)])


# 列出当前用户的跨会话长期记忆接口（支持按分类、状态与关键词筛选）
@router.get("")
async def list_memories(
    category: str = Query(default=""),
    query: str = Query(default=""),
    status: str = Query(default="active"),
    auth: CurrentAuth = Depends(get_current_auth),
    svc: MemoryService = Depends(get_memory_service),
) -> Response[list[MemorySchema]]:
    return ok(await svc.list_memories(auth.tenant_id, auth.user_id, category=category, query=query, status=status))


# 手动新增长期记忆条目并生成检索向量接口
@router.post("")
async def create_memory(
    req: MemoryReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: MemoryService = Depends(get_memory_service),
) -> Response[MemorySchema]:
    return ok(await svc.create_memory(auth.tenant_id, auth.user_id, req))


# 编辑长期记忆正文与分类并重算向量接口
@router.put("/{memory_id}")
async def update_memory(
    memory_id: int,
    req: MemoryReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: MemoryService = Depends(get_memory_service),
) -> Response[MemorySchema]:
    return ok(await svc.update_memory(auth.tenant_id, auth.user_id, memory_id, req))


# 恢复因冲突演化被标记失效的历史记忆接口
@router.post("/{memory_id}/restore")
async def restore_memory(
    memory_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: MemoryService = Depends(get_memory_service),
) -> Response[MemorySchema]:
    return ok(await svc.restore_memory(auth.tenant_id, auth.user_id, memory_id))


# 删除指定长期记忆条目接口
@router.delete("/{memory_id}")
async def delete_memory(
    memory_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: MemoryService = Depends(get_memory_service),
) -> Response[None]:
    await svc.delete_memory(auth.tenant_id, auth.user_id, memory_id)
    return ok(None)
