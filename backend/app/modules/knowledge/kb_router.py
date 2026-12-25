from typing import Any

from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.bootstrap.dependencies import CurrentAuth, get_current_auth, get_knowledge_service
from app.modules.knowledge.schemas import (
    ChunkSchema,
    DocumentSchema,
    KnowledgeBaseReq,
    KnowledgeBaseSchema,
    SearchKBReq,
    UpdateChunkReq,
)
from app.modules.knowledge.service import KnowledgeService
from app.transport.http.response import Response, ok

router = APIRouter(tags=["knowledge"], dependencies=[Depends(get_current_auth)])


# 创建知识库接口：配置可见范围、父子分块大小与混合检索权重
@router.post("/kbs")
async def create_kb(
    req: KnowledgeBaseReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[KnowledgeBaseSchema]:
    return ok(await svc.create_kb(auth.tenant_id, auth.user_id, req))


# 列出当前用户有权访问的知识库列表接口
@router.get("/kbs")
async def list_kbs(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[list[KnowledgeBaseSchema]]:
    return ok(await svc.list_kbs(auth.tenant_id, auth.user_id))


# 获取单个知识库详情接口
@router.get("/kbs/{kb_id}")
async def get_kb(
    kb_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[KnowledgeBaseSchema]:
    return ok(await svc.get_kb(auth.tenant_id, auth.user_id, kb_id))


# 更新知识库配置并同步可见范围接口
@router.put("/kbs/{kb_id}")
async def update_kb(
    kb_id: int,
    req: KnowledgeBaseReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[KnowledgeBaseSchema]:
    return ok(await svc.update_kb(auth.tenant_id, auth.user_id, auth.role, kb_id, req))


# 删除知识库及下属文档和分片接口
@router.delete("/kbs/{kb_id}")
async def delete_kb(
    kb_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[None]:
    await svc.delete_kb(auth.tenant_id, auth.user_id, auth.role, kb_id)
    return ok(None)


# 上传文档到知识库并投递异步入库流水线接口
@router.post("/kbs/{kb_id}/documents/upload")
async def upload_document(
    kb_id: int,
    file: UploadFile = File(...),
    overwrite: bool = Query(default=False),
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[DocumentSchema]:
    content = await file.read()
    dto = await svc.upload_document(
        tenant_id=auth.tenant_id,
        user_id=auth.user_id,
        kb_id=kb_id,
        filename=file.filename or "untitled.txt",
        mime_type=file.content_type or "",
        content=content,
        overwrite=overwrite,
    )
    return ok(dto)


# 列出指定知识库下全部文档及异步处理状态接口
@router.get("/kbs/{kb_id}/documents")
async def list_documents(
    kb_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[list[DocumentSchema]]:
    return ok(await svc.list_documents(auth.tenant_id, auth.user_id, kb_id))


# 获取单个文档元信息、L0摘要与L1章节目录大纲接口
@router.get("/documents/{doc_id}")
async def get_document(
    doc_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[DocumentSchema]:
    return ok(await svc.get_document(auth.tenant_id, auth.user_id, doc_id))


# 重试失败文档入库任务接口
@router.post("/documents/{doc_id}/retry")
async def retry_document(
    doc_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[DocumentSchema]:
    return ok(await svc.retry_document(auth.tenant_id, auth.user_id, doc_id))


# 删除文档及关联父子分片接口
@router.delete("/documents/{doc_id}")
async def delete_document(
    doc_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[None]:
    await svc.delete_document(auth.tenant_id, auth.user_id, doc_id)
    return ok(None)


# 查看文档 L2 父子分片列表接口
@router.get("/documents/{doc_id}/chunks")
async def list_chunks(
    doc_id: int,
    chunk_type: str = Query(default="all"),
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[list[ChunkSchema]]:
    return ok(await svc.list_chunks(auth.tenant_id, auth.user_id, doc_id, chunk_type=chunk_type))


# 在线修正分片内容并触发增量向量与全文索引重算接口
@router.put("/chunks/{chunk_id}")
async def update_chunk(
    chunk_id: int,
    req: UpdateChunkReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[ChunkSchema]:
    return ok(await svc.update_chunk(auth.tenant_id, auth.user_id, chunk_id, req.content))


# 在线调试知识库多路混合检索与重排对比接口
@router.post("/kbs/{kb_id}/search")
async def search_kb(
    kb_id: int,
    req: SearchKBReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: KnowledgeService = Depends(get_knowledge_service),
) -> Response[dict[str, Any]]:
    return ok(await svc.search_kb_endpoint(auth.tenant_id, auth.user_id, kb_id, req))
