from typing import Any

from fastapi import APIRouter, Depends, Query

from app.bootstrap.dependencies import CurrentAuth, get_current_auth, get_wiki_service
from app.modules.knowledge.schemas import (
    WikiIssueCreateReq,
    WikiIssueResolveReq,
    WikiIssueSchema,
    WikiPageCreateReq,
    WikiPageSchema,
    WikiPageUpdateReq,
    WikiRevisionSchema,
    WikiRollbackReq,
)
from app.modules.knowledge.wiki_service import WikiService
from app.transport.http.response import Response, ok

router = APIRouter(prefix="/kbs/{kb_id}/wiki", tags=["wiki"], dependencies=[Depends(get_current_auth)])


# 列出知识库下 Wiki 页面目录接口
@router.get("/pages")
async def list_wiki_pages(
    kb_id: int,
    query: str = Query(default=""),
    page_type: str = Query(default=""),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[list[WikiPageSchema]]:
    return ok(await svc.list_pages(auth.tenant_id, auth.user_id, kb_id, query=query, page_type=page_type, page=page, page_size=page_size))


# 新建 Wiki 页面并保存初始版本快照接口
@router.post("/pages")
async def create_wiki_page(
    kb_id: int,
    req: WikiPageCreateReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[WikiPageSchema]:
    return ok(await svc.create_page(auth.tenant_id, auth.user_id, kb_id, req))


# 获取 Wiki 页面详情、反向链接与关联来源文档接口
@router.get("/pages/{slug}")
async def get_wiki_page(
    kb_id: int,
    slug: str,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[dict[str, Any]]:
    return ok(await svc.get_page_detail(auth.tenant_id, auth.user_id, kb_id, slug))


# 乐观锁更新 Wiki 页面并生成新版本快照接口
@router.put("/pages/{slug}")
async def update_wiki_page(
    kb_id: int,
    slug: str,
    req: WikiPageUpdateReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[WikiPageSchema]:
    return ok(await svc.update_page(auth.tenant_id, auth.user_id, kb_id, slug, req))


# 删除指定 Wiki 页面接口
@router.delete("/pages/{slug}")
async def delete_wiki_page(
    kb_id: int,
    slug: str,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[None]:
    await svc.delete_page(auth.tenant_id, auth.user_id, kb_id, slug)
    return ok(None)


# 获取 Wiki 页面历史版本快照列表接口
@router.get("/pages/{slug}/revisions")
async def list_wiki_revisions(
    kb_id: int,
    slug: str,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[list[WikiRevisionSchema]]:
    return ok(await svc.list_revisions(auth.tenant_id, auth.user_id, kb_id, slug))


# 将 Wiki 页面回滚到指定历史版本接口
@router.post("/pages/{slug}/rollback")
async def rollback_wiki_page(
    kb_id: int,
    slug: str,
    req: WikiRollbackReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[WikiPageSchema]:
    return ok(await svc.rollback_page(auth.tenant_id, auth.user_id, kb_id, slug, req.version, req.expected_version))


# 获取知识库 Wiki 双向链接关系图谱接口
@router.get("/graph")
async def get_wiki_graph(
    kb_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[dict[str, Any]]:
    return ok(await svc.get_graph(auth.tenant_id, auth.user_id, kb_id))


# 执行 Wiki 断链、缺来源与内容完整性自动巡检接口
@router.post("/lint")
async def lint_wiki(
    kb_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[dict[str, Any]]:
    return ok(await svc.lint(auth.tenant_id, auth.user_id, kb_id))


# 列出 Wiki 协同问题单接口
@router.get("/issues")
async def list_wiki_issues(
    kb_id: int,
    status: str = Query(default=""),
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[list[WikiIssueSchema]]:
    return ok(await svc.list_issues(auth.tenant_id, auth.user_id, kb_id, status=status))


# 新建 Wiki 协同问题单接口
@router.post("/issues")
async def create_wiki_issue(
    kb_id: int,
    req: WikiIssueCreateReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[WikiIssueSchema]:
    return ok(await svc.create_issue(auth.tenant_id, auth.user_id, kb_id, req))


# 解决并关闭指定 Wiki 协同问题单接口
@router.put("/issues/{issue_id}")
async def resolve_wiki_issue(
    kb_id: int,
    issue_id: int,
    req: WikiIssueResolveReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: WikiService = Depends(get_wiki_service),
) -> Response[None]:
    await svc.resolve_issue(auth.tenant_id, auth.user_id, kb_id, issue_id, req.resolution_note)
    return ok(None)
