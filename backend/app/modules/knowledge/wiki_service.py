import re
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.common.snowflake import next_id
from app.common.tx import within_transaction
from app.core.rag.retrieval.wiki import WikiIndexCache
from app.modules.knowledge.models import WikiIssue, WikiPage, WikiRevision
from app.modules.knowledge.repository import Repository
from app.modules.knowledge.schemas import (
    WikiIssueCreateReq,
    WikiIssueSchema,
    WikiPageCreateReq,
    WikiPageSchema,
    WikiPageUpdateReq,
    WikiRevisionSchema,
    to_wiki_issue_schema,
    to_wiki_page_schema,
    to_wiki_revision_schema,
)
from app.transport.http.response import (
    CODE_FORBIDDEN,
    CODE_INVALID_PARAMS,
    CODE_KB_NOT_FOUND,
    CODE_NOT_FOUND,
    CODE_WIKI_SLUG_CONFLICT,
    CODE_WIKI_VERSION_CONFLICT,
    BizError,
)

_WIKI_LINK_RE = re.compile(r"\[\[([^\[\]|\r\n]+)(?:\|[^\[\]\r\n]+)?\]\]")
_SLUG_SAFE_RE = re.compile(r"[^a-z0-9\-_]+")


class UserLookupProtocol(Protocol):
    async def find_user(self, tenant_id: int, user_id: int) -> Any: ...


def normalize_slug(raw: str) -> str:
    cleaned = raw.strip().lower().replace(" ", "-")
    return _SLUG_SAFE_RE.sub("", cleaned).strip("-_")


def normalize_folder_path(raw: str) -> str:
    parts = [p.strip() for p in raw.replace("\\", "/").split("/") if p.strip() and p.strip() not in {".", ".."}]
    return "/".join(parts)


def extract_wiki_links(content: str) -> list[str]:
    seen: set[str] = set()
    links: list[str] = []
    for match in _WIKI_LINK_RE.finditer(content or ""):
        slug = normalize_slug(match.group(1))
        if slug and slug not in seen:
            seen.add(slug)
            links.append(slug)
    return links


class WikiService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repo: Repository,
        users: UserLookupProtocol,
        wiki_cache: WikiIndexCache | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._repo = repo
        self._users = users
        self._wiki_cache = wiki_cache

    async def list_pages(
        self, tenant_id: int, user_id: int, kb_id: int, query: str = "", page_type: str = "", page: int = 1, page_size: int = 50
    ) -> list[WikiPageSchema]:
        async with self._session_factory() as session:
            await self._require_visible_kb(session, tenant_id, user_id, kb_id)
            pages = await self._repo.list_wiki_pages(
                session, tenant_id, kb_id, query=query, page_type=page_type, offset=(page - 1) * page_size, limit=page_size
            )
        return [to_wiki_page_schema(p) for p in pages]

    async def get_page_detail(self, tenant_id: int, user_id: int, kb_id: int, slug: str) -> dict[str, Any]:
        # 1. 查询当前页面与同知识库全部页面计算反向链接
        norm_slug = normalize_slug(slug)
        async with self._session_factory() as session:
            await self._require_visible_kb(session, tenant_id, user_id, kb_id)
            page = await self._repo.find_wiki_page_by_slug(session, tenant_id, kb_id, norm_slug)
            if page is None:
                raise BizError(CODE_NOT_FOUND)
            all_pages = await self._repo.list_wiki_pages(session, tenant_id, kb_id, limit=500)
            source_ids = [int(x) for x in (page.source_doc_ids or []) if str(x).isdigit()]
            docs = await self._repo.find_docs_by_ids(session, tenant_id, source_ids) if source_ids else []

        backlinks = [
            {"id": str(p.id), "slug": p.slug, "title": p.title, "page_type": p.page_type}
            for p in all_pages
            if p.slug != page.slug and page.slug in (p.outbound_links or [])
        ]
        source_docs = [{"id": str(d.id), "filename": d.filename, "status": d.status} for d in docs if d.kb_id == kb_id]
        return {
            "page": to_wiki_page_schema(page).model_dump(mode="json"),
            "backlinks": backlinks,
            "source_docs": source_docs,
        }

    async def create_page(self, tenant_id: int, user_id: int, kb_id: int, req: WikiPageCreateReq) -> WikiPageSchema:
        # 1. 校验编辑权限与 slug 唯一性
        slug = normalize_slug(req.slug)
        if not slug:
            raise BizError(CODE_INVALID_PARAMS, "页面标识 slug 格式无效")
        editor_name = await self._require_editor(tenant_id, user_id, kb_id)

        async with within_transaction(self._session_factory) as session:
            existing = await self._repo.find_wiki_page_by_slug(session, tenant_id, kb_id, slug)
            if existing is not None:
                raise BizError(CODE_WIKI_SLUG_CONFLICT)

            page = await self._repo.create_wiki_page(
                session,
                WikiPage(
                    id=next_id(),
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    slug=slug,
                    title=req.title.strip(),
                    page_type=req.page_type,
                    folder_path=normalize_folder_path(req.folder_path),
                    status=req.status,
                    summary=req.summary,
                    content=req.content,
                    source_doc_ids=list(req.source_doc_ids),
                    outbound_links=extract_wiki_links(req.content),
                    version=1,
                    created_by=user_id,
                    updated_by=user_id,
                ),
            )
            # 2. 同事务写入初始版本快照
            await self._repo.create_wiki_revision(
                session,
                WikiRevision(
                    id=next_id(),
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    page_id=page.id,
                    version=1,
                    title=page.title,
                    content=page.content,
                    change_summary=req.change_summary or "创建页面",
                    editor_id=user_id,
                    editor_name=editor_name,
                ),
            )
        if self._wiki_cache is not None:
            self._wiki_cache.invalidate(tenant_id, kb_id)
        return to_wiki_page_schema(page)

    async def update_page(
        self, tenant_id: int, user_id: int, kb_id: int, slug: str, req: WikiPageUpdateReq
    ) -> WikiPageSchema:
        editor_name = await self._require_editor(tenant_id, user_id, kb_id)
        norm_slug = normalize_slug(slug)

        async with within_transaction(self._session_factory) as session:
            page = await self._repo.find_wiki_page_by_slug(session, tenant_id, kb_id, norm_slug)
            if page is None:
                raise BizError(CODE_NOT_FOUND)
            if page.version != req.expected_version:
                raise BizError(CODE_WIKI_VERSION_CONFLICT)

            if req.title is not None:
                page.title = req.title.strip()
            if req.content is not None:
                page.content = req.content
            if req.page_type is not None:
                page.page_type = req.page_type
            if req.folder_path is not None:
                page.folder_path = normalize_folder_path(req.folder_path)
            if req.status is not None:
                page.status = req.status
            if req.summary is not None:
                page.summary = req.summary
            if req.source_doc_ids is not None:
                page.source_doc_ids = list(req.source_doc_ids)
            page.outbound_links = extract_wiki_links(page.content)
            page.updated_by = user_id
            page_id = page.id
            rev_title = page.title
            rev_content = page.content

            affected = await self._repo.update_wiki_page_with_version(session, page, req.expected_version)
            if affected == 0:
                raise BizError(CODE_WIKI_VERSION_CONFLICT)
            new_version = req.expected_version + 1
            await self._repo.create_wiki_revision(
                session,
                WikiRevision(
                    id=next_id(),
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    page_id=page_id,
                    version=new_version,
                    title=rev_title,
                    content=rev_content,
                    change_summary=req.change_summary or "更新页面",
                    editor_id=user_id,
                    editor_name=editor_name,
                ),
            )
            session.expire_all()
            saved = await self._repo.find_wiki_page_by_slug(session, tenant_id, kb_id, norm_slug)
        if self._wiki_cache is not None:
            self._wiki_cache.invalidate(tenant_id, kb_id)
        return to_wiki_page_schema(saved)

    async def write_page_upsert(
        self, tenant_id: int, user_id: int, kb_id: int, slug: str, title: str, content: str, change_summary: str = ""
    ) -> WikiPageSchema:
        norm_slug = normalize_slug(slug)
        async with self._session_factory() as session:
            existing = await self._repo.find_wiki_page_by_slug(session, tenant_id, kb_id, norm_slug)
        if existing is None:
            return await self.create_page(
                tenant_id,
                user_id,
                kb_id,
                WikiPageCreateReq(slug=norm_slug, title=title, content=content, change_summary=change_summary),
            )
        return await self.update_page(
            tenant_id,
            user_id,
            kb_id,
            norm_slug,
            WikiPageUpdateReq(title=title, content=content, change_summary=change_summary, expected_version=existing.version),
        )

    async def replace_text(
        self, tenant_id: int, user_id: int, kb_id: int, slug: str, old_text: str, new_text: str, expected_version: int
    ) -> WikiPageSchema:
        norm_slug = normalize_slug(slug)
        async with self._session_factory() as session:
            page = await self._repo.find_wiki_page_by_slug(session, tenant_id, kb_id, norm_slug)
            if page is None:
                raise BizError(CODE_NOT_FOUND)
        if not old_text or page.content.count(old_text) != 1:
            raise BizError(CODE_INVALID_PARAMS, "old_text 必须在页面正文中恰好出现一次")
        updated_content = page.content.replace(old_text, new_text, 1)
        return await self.update_page(
            tenant_id,
            user_id,
            kb_id,
            norm_slug,
            WikiPageUpdateReq(content=updated_content, change_summary="替换正文片段", expected_version=expected_version),
        )

    async def delete_page(self, tenant_id: int, user_id: int, kb_id: int, slug: str) -> None:
        await self._require_editor(tenant_id, user_id, kb_id)
        async with within_transaction(self._session_factory) as session:
            deleted = await self._repo.delete_wiki_page(session, tenant_id, kb_id, normalize_slug(slug))
            if deleted == 0:
                raise BizError(CODE_NOT_FOUND)
        if self._wiki_cache is not None:
            self._wiki_cache.invalidate(tenant_id, kb_id)

    async def list_revisions(self, tenant_id: int, user_id: int, kb_id: int, slug: str) -> list[WikiRevisionSchema]:
        async with self._session_factory() as session:
            await self._require_visible_kb(session, tenant_id, user_id, kb_id)
            page = await self._repo.find_wiki_page_by_slug(session, tenant_id, kb_id, normalize_slug(slug))
            if page is None:
                raise BizError(CODE_NOT_FOUND)
            revs = await self._repo.list_wiki_revisions(session, tenant_id, kb_id, page.id)
        return [to_wiki_revision_schema(r) for r in revs]

    async def rollback_page(
        self, tenant_id: int, user_id: int, kb_id: int, slug: str, target_version: int, expected_version: int = 0
    ) -> WikiPageSchema:
        norm_slug = normalize_slug(slug)
        async with self._session_factory() as session:
            page = await self._repo.find_wiki_page_by_slug(session, tenant_id, kb_id, norm_slug)
            if page is None:
                raise BizError(CODE_NOT_FOUND)
            if expected_version and expected_version != page.version:
                raise BizError(CODE_WIKI_VERSION_CONFLICT)
            rev = await self._repo.find_wiki_revision(session, tenant_id, kb_id, page.id, target_version)
            if rev is None:
                raise BizError(CODE_NOT_FOUND)
        return await self.update_page(
            tenant_id,
            user_id,
            kb_id,
            norm_slug,
            WikiPageUpdateReq(
                title=rev.title,
                content=rev.content,
                change_summary=f"回滚至版本 v{target_version}",
                expected_version=page.version,
            ),
        )

    async def get_graph(self, tenant_id: int, user_id: int, kb_id: int) -> dict[str, Any]:
        async with self._session_factory() as session:
            await self._require_visible_kb(session, tenant_id, user_id, kb_id)
            pages = await self._repo.list_wiki_pages(session, tenant_id, kb_id, limit=500)
        slugs = {p.slug for p in pages}
        nodes = [
            {
                "id": str(p.id),
                "slug": p.slug,
                "title": p.title,
                "page_type": p.page_type,
                "folder_path": p.folder_path,
                "status": p.status,
            }
            for p in pages
        ]
        edges = [
            {"source_slug": p.slug, "target_slug": target, "broken": target not in slugs}
            for p in pages
            for target in (p.outbound_links or [])
        ]
        return {"nodes": nodes, "edges": edges}

    async def lint(self, tenant_id: int, user_id: int, kb_id: int) -> dict[str, Any]:
        # 1. 扫描全部页面与引用来源文档，识别断链、空正文与失效文档引用
        await self._require_editor(tenant_id, user_id, kb_id)
        async with self._session_factory() as session:
            pages = await self._repo.list_wiki_pages(session, tenant_id, kb_id, limit=500)
            all_doc_ids = list({int(d) for p in pages for d in (p.source_doc_ids or []) if str(d).isdigit()})
            existing_docs = await self._repo.find_docs_by_ids(session, tenant_id, all_doc_ids) if all_doc_ids else []

        existing_doc_set = {str(d.id) for d in existing_docs if d.kb_id == kb_id}
        slug_set = {p.slug for p in pages}
        counts = {"broken_link": 0, "todo": 0, "missing_source": 0}
        new_issues: list[WikiIssue] = []

        for p in pages:
            for target in p.outbound_links or []:
                if target not in slug_set:
                    counts["broken_link"] += 1
                    new_issues.append(
                        WikiIssue(
                            id=next_id(),
                            tenant_id=tenant_id,
                            kb_id=kb_id,
                            page_id=p.id,
                            page_slug=p.slug,
                            issue_type="broken_link",
                            severity="medium",
                            title=f"链接目标不存在：{target}",
                            description=f"页面 {p.slug} 引用了不存在的双向链接 [[{target}]]",
                            status="open",
                            is_auto=True,
                            created_by=user_id,
                        )
                    )
            if p.status == "published" and len(p.content.strip()) < 10:
                counts["todo"] += 1
                new_issues.append(
                    WikiIssue(
                        id=next_id(),
                        tenant_id=tenant_id,
                        kb_id=kb_id,
                        page_id=p.id,
                        page_slug=p.slug,
                        issue_type="todo",
                        severity="low",
                        title="已发布页面正文过短",
                        description="正文少于 10 个字符，建议补充详细说明",
                        status="open",
                        is_auto=True,
                        created_by=user_id,
                    )
                )
            for doc_id in p.source_doc_ids or []:
                if str(doc_id) not in existing_doc_set:
                    counts["missing_source"] += 1
                    new_issues.append(
                        WikiIssue(
                            id=next_id(),
                            tenant_id=tenant_id,
                            kb_id=kb_id,
                            page_id=p.id,
                            page_slug=p.slug,
                            issue_type="missing_source",
                            severity="medium",
                            title=f"来源文档不存在：{doc_id}",
                            description=f"引用的来源文档 {doc_id} 已被删除",
                            status="open",
                            is_auto=True,
                            created_by=user_id,
                        )
                    )

        # 2. 事务内替换未关闭的自动巡检问题单并返回最新列表
        async with within_transaction(self._session_factory) as session:
            await self._repo.delete_open_auto_issues(session, tenant_id, kb_id)
            for item in new_issues:
                await self._repo.create_wiki_issue(session, item)
            open_issues = await self._repo.list_wiki_issues(session, tenant_id, kb_id, status="open")

        return {
            "scanned": len(pages),
            "counts": counts,
            "issues": [to_wiki_issue_schema(i).model_dump(mode="json") for i in open_issues],
        }

    async def list_issues(self, tenant_id: int, user_id: int, kb_id: int, status: str = "") -> list[WikiIssueSchema]:
        async with self._session_factory() as session:
            await self._require_visible_kb(session, tenant_id, user_id, kb_id)
            items = await self._repo.list_wiki_issues(session, tenant_id, kb_id, status=status)
        return [to_wiki_issue_schema(i) for i in items]

    async def create_issue(self, tenant_id: int, user_id: int, kb_id: int, req: WikiIssueCreateReq) -> WikiIssueSchema:
        await self._require_editor(tenant_id, user_id, kb_id)
        async with within_transaction(self._session_factory) as session:
            page_id = 0
            page_slug = ""
            if req.page_slug.strip():
                page = await self._repo.find_wiki_page_by_slug(session, tenant_id, kb_id, normalize_slug(req.page_slug))
                if page is None:
                    raise BizError(CODE_NOT_FOUND)
                page_id, page_slug = page.id, page.slug
            issue = await self._repo.create_wiki_issue(
                session,
                WikiIssue(
                    id=next_id(),
                    tenant_id=tenant_id,
                    kb_id=kb_id,
                    page_id=page_id,
                    page_slug=page_slug,
                    issue_type=req.issue_type,
                    severity=req.severity,
                    title=req.title.strip(),
                    description=req.description,
                    status="open",
                    is_auto=False,
                    created_by=user_id,
                ),
            )
        return to_wiki_issue_schema(issue)

    async def resolve_issue(self, tenant_id: int, user_id: int, kb_id: int, issue_id: int, note: str) -> None:
        await self._require_editor(tenant_id, user_id, kb_id)
        async with within_transaction(self._session_factory) as session:
            affected = await self._repo.resolve_wiki_issue(session, tenant_id, kb_id, issue_id, note)
            if affected == 0:
                raise BizError(CODE_NOT_FOUND)

    async def _require_visible_kb(self, session: AsyncSession, tenant_id: int, user_id: int, kb_id: int) -> Any:
        kb = await self._repo.find_visible_kb(session, tenant_id, user_id, kb_id)
        if kb is None:
            raise BizError(CODE_KB_NOT_FOUND)
        return kb

    async def _require_editor(self, tenant_id: int, user_id: int, kb_id: int) -> str:
        async with self._session_factory() as session:
            kb = await self._require_visible_kb(session, tenant_id, user_id, kb_id)
        user = await self._users.find_user(tenant_id, user_id)
        if user is None or (kb.owner_user_id != user.id and user.role != "admin"):
            raise BizError(CODE_FORBIDDEN)
        return str(user.username)
