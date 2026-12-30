from datetime import datetime, timezone
from typing import Any, Protocol

from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.common.tenant import DEFAULT_TENANT_ID
from app.common.text import extract_keyword_query_terms
from app.core.rag.types import ChunkHit, ParentChunkRecord
from app.modules.knowledge.models import Document, DocumentChunk, KnowledgeBase, WikiIssue, WikiPage, WikiRevision


class Repository(Protocol):
    # 插入知识库记录
    async def create_kb(self, session: AsyncSession, kb: KnowledgeBase) -> KnowledgeBase: ...

    # 查询租户下用户可见的全部知识库
    async def list_visible_kbs(self, session: AsyncSession, tenant_id: int, user_id: int) -> list[KnowledgeBase]: ...

    # 按 ID 列表批量查询用户可见的知识库
    async def list_visible_kbs_by_ids(
        self, session: AsyncSession, tenant_id: int, user_id: int, kb_ids: list[int]
    ) -> list[KnowledgeBase]: ...

    # 查询单个可见知识库
    async def find_visible_kb(self, session: AsyncSession, tenant_id: int, user_id: int, kb_id: int) -> KnowledgeBase | None: ...

    # 按主键查询知识库（供后台入库消费者使用）
    async def find_kb_by_id(self, session: AsyncSession, tenant_id: int, kb_id: int) -> KnowledgeBase | None: ...

    # 更新知识库配置
    async def update_kb(self, session: AsyncSession, kb: KnowledgeBase) -> None: ...

    # 删除知识库记录
    async def delete_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> int: ...

    # 统计各知识库的文档数量
    async def count_docs_by_kb_ids(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> dict[int, int]: ...

    # 统计各知识库的分片数量
    async def count_chunks_by_kb_ids(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> dict[int, int]: ...

    # 按分片类型（parent/child）统计指定知识库集合内的总分片规模
    async def count_chunk_types_by_kb_ids(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> dict[str, int]: ...

    # 同步知识库可见范围到该库下全部文档分片
    async def sync_chunk_visibility(self, session: AsyncSession, tenant_id: int, kb_id: int, visibility: str) -> None: ...

    # 按哈希查询同知识库下已有文档
    async def find_doc_by_hash(self, session: AsyncSession, tenant_id: int, kb_id: int, file_hash: str) -> Document | None: ...

    # 插入文档记录
    async def create_doc(self, session: AsyncSession, doc: Document) -> Document: ...

    # 查询知识库下全部文档
    async def list_docs_by_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> list[Document]: ...

    # 批量查询多知识库内已就绪文档（支持文件名关键词筛选）
    async def list_ready_docs(self, session: AsyncSession, tenant_id: int, kb_ids: list[int], keyword: str = "") -> list[Document]: ...

    # 按主键查询单个文档
    async def find_doc_by_id(self, session: AsyncSession, tenant_id: int, doc_id: int) -> Document | None: ...

    # 按主键列表批量查询文档
    async def find_docs_by_ids(self, session: AsyncSession, tenant_id: int, doc_ids: list[int]) -> list[Document]: ...

    # 更新文档状态与统计信息
    async def update_doc_fields(self, session: AsyncSession, tenant_id: int, doc_id: int, values: dict[str, Any]) -> int: ...

    # 删除文档记录
    async def delete_doc(self, session: AsyncSession, tenant_id: int, doc_id: int) -> int: ...

    # 删除知识库下全部文档记录
    async def delete_docs_by_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> None: ...

    # 幂等创建租户文档分片分区及其本地索引
    async def ensure_tenant_chunk_partition(self, session: AsyncSession, tenant_id: int) -> None: ...

    # 删除非默认租户的分片分区及本地索引
    async def drop_tenant_chunk_partition(self, session: AsyncSession, tenant_id: int) -> None: ...

    # 批量插入分片（含 tsvector 计算）
    async def insert_chunks(self, session: AsyncSession, chunks: list[tuple[DocumentChunk, str]]) -> None: ...

    # 删除指定文档的全部旧分片
    async def delete_chunks_by_doc(self, session: AsyncSession, tenant_id: int, doc_id: int) -> int: ...

    # 删除指定父分片下的全部子分片
    async def delete_children_by_parent(self, session: AsyncSession, tenant_id: int, parent_id: int) -> int: ...

    # 删除知识库下全部分片
    async def delete_chunks_by_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> None: ...

    # 按文档与类型列出分片
    async def list_chunks_by_doc(self, session: AsyncSession, tenant_id: int, doc_id: int, chunk_type: str = "all") -> list[DocumentChunk]: ...

    # 按文档与页码范围或章节路径读取父分片
    async def list_parent_chunks(
        self, session: AsyncSession, tenant_id: int, doc_id: int, start_page: int = 1, end_page: int = 0, heading_filter: str = ""
    ) -> list[DocumentChunk]: ...

    # 查询单个可见分片
    async def find_visible_chunk(self, session: AsyncSession, tenant_id: int, user_id: int, chunk_id: int) -> DocumentChunk | None: ...

    # 更新分片正文、全文向量与语义向量
    async def update_chunk_content(
        self, session: AsyncSession, tenant_id: int, chunk_id: int, content: str, tsv_text: str, embedding: list[float] | None, token_count: int
    ) -> None: ...

    # pgvector 语义向量相似度检索子分片
    async def vector_search(
        self, session: AsyncSession, tenant_id: int, user_id: int, kb_ids: list[int], vector: list[float], limit: int
    ) -> list[ChunkHit]: ...

    # PostgreSQL 全文关键词检索子分片
    async def keyword_search(
        self, session: AsyncSession, tenant_id: int, user_id: int, kb_ids: list[int], query_text: str, limit: int
    ) -> list[ChunkHit]: ...

    # 优先刷新指定租户的分片统计信息，分区不存在时刷新父表
    async def analyze_document_chunks(self, session: AsyncSession, tenant_id: int | None = None) -> None: ...

    # 按父分片 ID 列表批量查询可见父分片
    async def find_parents_by_ids(
        self, session: AsyncSession, tenant_id: int, user_id: int, kb_ids: list[int], parent_ids: list[int]
    ) -> list[ParentChunkRecord]: ...

    # 创建 Wiki 页面
    async def create_wiki_page(self, session: AsyncSession, page: WikiPage) -> WikiPage: ...

    # 按乐观锁版本号更新 Wiki 页面，返回受影响行数
    async def update_wiki_page_with_version(self, session: AsyncSession, page: WikiPage, expected_version: int) -> int: ...

    # 按 slug 查询 Wiki 页面
    async def find_wiki_page_by_slug(self, session: AsyncSession, tenant_id: int, kb_id: int, slug: str) -> WikiPage | None: ...

    # 列出知识库下全部 Wiki 页面
    async def list_wiki_pages(
        self, session: AsyncSession, tenant_id: int, kb_id: int, query: str = "", page_type: str = "", folder_path: str = "", offset: int = 0, limit: int = 50
    ) -> list[WikiPage]: ...

    # 批量查询多知识库下的已发布 Wiki 页面（单表检索，供文档与 Wiki 融合召回使用）
    async def list_published_wiki_pages_by_kbs(
        self, session: AsyncSession, tenant_id: int, kb_ids: list[int], limit: int = 2000
    ) -> list[WikiPage]: ...

    # 批量查询多知识库下已发布 Wiki 页面的版本聚合签名（供有界索引缓存一致性校验）
    async def get_published_wiki_signatures(
        self, session: AsyncSession, tenant_id: int, kb_ids: list[int]
    ) -> dict[int, tuple[int, int, int, str]]: ...

    # 删除知识库下全部 Wiki 页面、历史快照与协同问题单
    async def delete_wiki_by_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> None: ...

    # 删除 Wiki 页面
    async def delete_wiki_page(self, session: AsyncSession, tenant_id: int, kb_id: int, slug: str) -> int: ...

    # 插入 Wiki 版本快照
    async def create_wiki_revision(self, session: AsyncSession, rev: WikiRevision) -> WikiRevision: ...

    # 列出指定页面的版本快照历史
    async def list_wiki_revisions(self, session: AsyncSession, tenant_id: int, kb_id: int, page_id: int) -> list[WikiRevision]: ...

    # 查询指定版本的 Wiki 快照
    async def find_wiki_revision(self, session: AsyncSession, tenant_id: int, kb_id: int, page_id: int, version: int) -> WikiRevision | None: ...

    # 创建 Wiki 协同问题单
    async def create_wiki_issue(self, session: AsyncSession, issue: WikiIssue) -> WikiIssue: ...

    # 列出知识库下的 Wiki 问题单
    async def list_wiki_issues(self, session: AsyncSession, tenant_id: int, kb_id: int, status: str = "") -> list[WikiIssue]: ...

    # 关闭并记录 Wiki 问题单处理结论
    async def resolve_wiki_issue(self, session: AsyncSession, tenant_id: int, kb_id: int, issue_id: int, note: str) -> int: ...

    # 清理知识库下未关闭的自动巡检问题单
    async def delete_open_auto_issues(self, session: AsyncSession, tenant_id: int, kb_id: int) -> None: ...


class SQLRepository:
    # 插入知识库记录
    async def create_kb(self, session: AsyncSession, kb: KnowledgeBase) -> KnowledgeBase:
        session.add(kb)
        await session.flush()
        return kb

    # 查询租户下用户可见的全部知识库
    async def list_visible_kbs(self, session: AsyncSession, tenant_id: int, user_id: int) -> list[KnowledgeBase]:
        stmt = (
            select(KnowledgeBase)
            .where(
                KnowledgeBase.tenant_id == tenant_id,
                or_(KnowledgeBase.visibility == "tenant", KnowledgeBase.owner_user_id == user_id),
            )
            .order_by(KnowledgeBase.updated_at.desc(), KnowledgeBase.id.desc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 按 ID 列表批量查询用户可见的知识库
    async def list_visible_kbs_by_ids(
        self, session: AsyncSession, tenant_id: int, user_id: int, kb_ids: list[int]
    ) -> list[KnowledgeBase]:
        if not kb_ids:
            return []
        stmt = select(KnowledgeBase).where(
            KnowledgeBase.tenant_id == tenant_id,
            KnowledgeBase.id.in_(kb_ids),
            or_(KnowledgeBase.visibility == "tenant", KnowledgeBase.owner_user_id == user_id),
        )
        return list((await session.execute(stmt)).scalars().all())

    # 查询单个可见知识库
    async def find_visible_kb(self, session: AsyncSession, tenant_id: int, user_id: int, kb_id: int) -> KnowledgeBase | None:
        stmt = select(KnowledgeBase).where(
            KnowledgeBase.tenant_id == tenant_id,
            KnowledgeBase.id == kb_id,
            or_(KnowledgeBase.visibility == "tenant", KnowledgeBase.owner_user_id == user_id),
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 按主键查询知识库（供后台入库消费者使用）
    async def find_kb_by_id(self, session: AsyncSession, tenant_id: int, kb_id: int) -> KnowledgeBase | None:
        stmt = select(KnowledgeBase).where(KnowledgeBase.tenant_id == tenant_id, KnowledgeBase.id == kb_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    # 更新知识库配置
    async def update_kb(self, session: AsyncSession, kb: KnowledgeBase) -> None:
        kb.updated_at = datetime.now(timezone.utc)
        await session.flush()

    # 删除知识库记录
    async def delete_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> int:
        stmt = delete(KnowledgeBase).where(KnowledgeBase.tenant_id == tenant_id, KnowledgeBase.id == kb_id)
        res = await session.execute(stmt.execution_options(synchronize_session=False))
        return int(res.rowcount or 0)

    # 统计各知识库的文档数量
    async def count_docs_by_kb_ids(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> dict[int, int]:
        if not kb_ids:
            return {}
        stmt = (
            select(Document.kb_id, func.count(Document.id))
            .where(Document.tenant_id == tenant_id, Document.kb_id.in_(kb_ids))
            .group_by(Document.kb_id)
        )
        return {int(row[0]): int(row[1]) for row in (await session.execute(stmt)).all()}

    # 统计各知识库的分片数量
    async def count_chunks_by_kb_ids(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> dict[int, int]:
        if not kb_ids:
            return {}
        stmt = (
            select(DocumentChunk.kb_id, func.count(DocumentChunk.id))
            .where(DocumentChunk.tenant_id == tenant_id, DocumentChunk.kb_id.in_(kb_ids))
            .group_by(DocumentChunk.kb_id)
        )
        return {int(row[0]): int(row[1]) for row in (await session.execute(stmt)).all()}

    # 按分片类型（parent/child）统计指定知识库集合内的总分片规模
    async def count_chunk_types_by_kb_ids(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> dict[str, int]:
        if not kb_ids:
            return {}
        stmt = (
            select(DocumentChunk.chunk_type, func.count(DocumentChunk.id))
            .where(DocumentChunk.tenant_id == tenant_id, DocumentChunk.kb_id.in_(kb_ids))
            .group_by(DocumentChunk.chunk_type)
        )
        return {str(row[0]): int(row[1]) for row in (await session.execute(stmt)).all()}

    # 同步知识库可见范围到该库下全部文档分片
    async def sync_chunk_visibility(self, session: AsyncSession, tenant_id: int, kb_id: int, visibility: str) -> None:
        stmt = (
            update(DocumentChunk)
            .where(DocumentChunk.tenant_id == tenant_id, DocumentChunk.kb_id == kb_id)
            .values(visibility=visibility)
        )
        await session.execute(stmt)

    # 按哈希查询同知识库下已有文档
    async def find_doc_by_hash(self, session: AsyncSession, tenant_id: int, kb_id: int, file_hash: str) -> Document | None:
        stmt = select(Document).where(
            Document.tenant_id == tenant_id, Document.kb_id == kb_id, Document.file_hash == file_hash
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 插入文档记录
    async def create_doc(self, session: AsyncSession, doc: Document) -> Document:
        session.add(doc)
        await session.flush()
        return doc

    # 查询知识库下全部文档
    async def list_docs_by_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> list[Document]:
        stmt = (
            select(Document)
            .where(Document.tenant_id == tenant_id, Document.kb_id == kb_id)
            .order_by(Document.created_at.desc(), Document.id.desc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 批量查询多知识库内已就绪文档（支持文件名关键词筛选）
    async def list_ready_docs(
        self, session: AsyncSession, tenant_id: int, kb_ids: list[int], keyword: str = ""
    ) -> list[Document]:
        if not kb_ids:
            return []
        stmt = select(Document).where(
            Document.tenant_id == tenant_id, Document.kb_id.in_(kb_ids), Document.status == "ready"
        )
        if keyword.strip():
            stmt = stmt.where(Document.filename.ilike(f"%{keyword.strip()}%"))
        stmt = stmt.order_by(Document.created_at.desc())
        return list((await session.execute(stmt)).scalars().all())

    # 按主键查询单个文档
    async def find_doc_by_id(self, session: AsyncSession, tenant_id: int, doc_id: int) -> Document | None:
        stmt = select(Document).where(Document.tenant_id == tenant_id, Document.id == doc_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    # 按主键列表批量查询文档
    async def find_docs_by_ids(self, session: AsyncSession, tenant_id: int, doc_ids: list[int]) -> list[Document]:
        if not doc_ids:
            return []
        stmt = select(Document).where(Document.tenant_id == tenant_id, Document.id.in_(doc_ids))
        return list((await session.execute(stmt)).scalars().all())

    # 更新文档状态与统计信息
    async def update_doc_fields(self, session: AsyncSession, tenant_id: int, doc_id: int, values: dict[str, Any]) -> int:
        values = dict(values)
        values["updated_at"] = datetime.now(timezone.utc)
        stmt = update(Document).where(Document.tenant_id == tenant_id, Document.id == doc_id).values(**values)
        res = await session.execute(stmt.execution_options(synchronize_session=False))
        return int(res.rowcount or 0)

    # 删除文档记录
    async def delete_doc(self, session: AsyncSession, tenant_id: int, doc_id: int) -> int:
        stmt = delete(Document).where(Document.tenant_id == tenant_id, Document.id == doc_id)
        res = await session.execute(stmt.execution_options(synchronize_session=False))
        return int(res.rowcount or 0)

    # 删除知识库下全部文档记录
    async def delete_docs_by_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> None:
        await session.execute(delete(Document).where(Document.tenant_id == tenant_id, Document.kb_id == kb_id))

    # 幂等创建租户文档分片分区及其本地索引
    async def ensure_tenant_chunk_partition(self, session: AsyncSession, tenant_id: int) -> None:
        part_name = _chunk_partition_name(tenant_id)
        qualified_name, exists = await _get_chunk_partition(session, part_name)
        if exists:
            return
        await session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:part_name))"), {"part_name": part_name})
        # 另一个事务可能已在等待锁期间提交分区，避免再次锁定父表。
        if await session.scalar(text("SELECT to_regclass(:qualified_name) IS NOT NULL"), {"qualified_name": qualified_name}):
            return
        await session.execute(
            text(
                f"CREATE TABLE IF NOT EXISTS {qualified_name} "
                f"PARTITION OF document_chunks FOR VALUES IN ({int(tenant_id)})"
            )
        )

    # 删除非默认租户的分片分区及本地索引
    async def drop_tenant_chunk_partition(self, session: AsyncSession, tenant_id: int) -> None:
        part_name = _chunk_partition_name(tenant_id)
        if tenant_id == DEFAULT_TENANT_ID:
            raise ValueError("不能删除默认租户的文档分片分区")
        qualified_name, _ = await _get_chunk_partition(session, part_name)
        await session.execute(text(f"DROP TABLE IF EXISTS {qualified_name}"))

    # 批量插入分片（含 tsvector 计算）
    async def insert_chunks(self, session: AsyncSession, chunks: list[tuple[DocumentChunk, str]]) -> None:
        for chunk, tsv_text in chunks:
            chunk.tsv = func.to_tsvector("simple", tsv_text)
            session.add(chunk)
        await session.flush()

    # 删除指定文档的全部旧分片
    async def delete_chunks_by_doc(self, session: AsyncSession, tenant_id: int, doc_id: int) -> int:
        stmt = delete(DocumentChunk).where(DocumentChunk.tenant_id == tenant_id, DocumentChunk.doc_id == doc_id)
        res = await session.execute(stmt.execution_options(synchronize_session=False))
        return int(res.rowcount or 0)

    # 删除指定父分片下的全部子分片
    async def delete_children_by_parent(self, session: AsyncSession, tenant_id: int, parent_id: int) -> int:
        stmt = delete(DocumentChunk).where(
            DocumentChunk.tenant_id == tenant_id, DocumentChunk.parent_chunk_id == parent_id
        )
        res = await session.execute(stmt.execution_options(synchronize_session=False))
        return int(res.rowcount or 0)

    # 删除知识库下全部分片
    async def delete_chunks_by_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> None:
        await session.execute(delete(DocumentChunk).where(DocumentChunk.tenant_id == tenant_id, DocumentChunk.kb_id == kb_id))

    # 按文档与类型列出分片
    async def list_chunks_by_doc(
        self, session: AsyncSession, tenant_id: int, doc_id: int, chunk_type: str = "all"
    ) -> list[DocumentChunk]:
        stmt = select(DocumentChunk).where(DocumentChunk.tenant_id == tenant_id, DocumentChunk.doc_id == doc_id)
        if chunk_type in {"parent", "child"}:
            stmt = stmt.where(DocumentChunk.chunk_type == chunk_type)
        stmt = stmt.order_by(DocumentChunk.start_offset.asc(), DocumentChunk.chunk_type.desc(), DocumentChunk.chunk_index.asc())
        return list((await session.execute(stmt)).scalars().all())

    # 按文档与页码范围或章节路径读取父分片
    async def list_parent_chunks(
        self,
        session: AsyncSession,
        tenant_id: int,
        doc_id: int,
        start_page: int = 1,
        end_page: int = 0,
        heading_filter: str = "",
    ) -> list[DocumentChunk]:
        stmt = select(DocumentChunk).where(
            DocumentChunk.tenant_id == tenant_id,
            DocumentChunk.doc_id == doc_id,
            DocumentChunk.chunk_type == "parent",
            DocumentChunk.page_num >= max(1, start_page),
        )
        if end_page > 0:
            stmt = stmt.where(DocumentChunk.page_num <= end_page)
        if heading_filter.strip():
            stmt = stmt.where(DocumentChunk.heading_path.ilike(f"%{heading_filter.strip()}%"))
        stmt = stmt.order_by(DocumentChunk.start_offset.asc(), DocumentChunk.chunk_index.asc())
        return list((await session.execute(stmt)).scalars().all())

    # 查询单个可见分片
    async def find_visible_chunk(
        self, session: AsyncSession, tenant_id: int, user_id: int, chunk_id: int
    ) -> DocumentChunk | None:
        stmt = select(DocumentChunk).where(
            DocumentChunk.tenant_id == tenant_id,
            DocumentChunk.id == chunk_id,
            or_(DocumentChunk.visibility == "tenant", DocumentChunk.owner_user_id == user_id),
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 更新分片正文、全文向量与语义向量
    async def update_chunk_content(
        self,
        session: AsyncSession,
        tenant_id: int,
        chunk_id: int,
        content: str,
        tsv_text: str,
        embedding: list[float] | None,
        token_count: int,
    ) -> None:
        values: dict[str, Any] = {
            "content": content,
            "tsv": func.to_tsvector("simple", tsv_text),
            "token_count": token_count,
            "updated_at": datetime.now(timezone.utc),
        }
        if embedding is not None:
            values["embedding"] = embedding
        stmt = (
            update(DocumentChunk)
            .where(DocumentChunk.tenant_id == tenant_id, DocumentChunk.id == chunk_id)
            .values(**values)
        )
        await session.execute(stmt)

    # pgvector 语义向量相似度检索子分片
    async def vector_search(
        self, session: AsyncSession, tenant_id: int, user_id: int, kb_ids: list[int], vector: list[float], limit: int
    ) -> list[ChunkHit]:
        if not kb_ids:
            return []
        # 1. 在当前事务扩大近邻候选并开启迭代扫描，补足权限过滤后的有效结果
        await session.execute(
            text(
                "SELECT set_config('hnsw.ef_search', :ef_search, true), "
                "set_config('hnsw.iterative_scan', 'strict_order', true)"
            ),
            {"ef_search": str(max(120, min(256, limit * 4)))},
        )

        # 2. SQL 仅按距离排序以匹配 HNSW 索引，读取结果后以分片 ID 打破同分
        vec_literal = "[" + ",".join(f"{v:.6f}" for v in vector) + "]"
        sql = text(
            """
            SELECT id, kb_id, doc_id, parent_chunk_id, content, heading_path, page_num,
                   start_offset, end_offset, COALESCE(metadata->>'doc_name', '') AS doc_name,
                   (1.0 - (embedding <=> CAST(:vec AS vector))) AS score
            FROM document_chunks
            WHERE tenant_id = :tenant_id
              AND kb_id = ANY(:kb_ids)
              AND chunk_type = 'child'
              AND (visibility = 'tenant' OR owner_user_id = :user_id)
              AND embedding IS NOT NULL
            ORDER BY embedding <=> CAST(:vec AS vector)
            LIMIT :limit
            """
        )
        rows = (
            await session.execute(
                sql, {"tenant_id": tenant_id, "kb_ids": kb_ids, "user_id": user_id, "vec": vec_literal, "limit": limit}
            )
        ).mappings().all()
        hits = [
            ChunkHit(
                chunk_id=int(r["id"]),
                kb_id=int(r["kb_id"]),
                doc_id=int(r["doc_id"]),
                parent_chunk_id=int(r["parent_chunk_id"]),
                content=str(r["content"]),
                heading_path=str(r["heading_path"]),
                page_num=int(r["page_num"]),
                start_offset=int(r["start_offset"]),
                end_offset=int(r["end_offset"]),
                score=float(r["score"] or 0.0),
                doc_name=str(r["doc_name"]),
            )
            for r in rows
        ]
        hits.sort(key=lambda h: (-round(h.score, 6), h.chunk_id))
        return hits

    # PostgreSQL 全文关键词检索子分片
    async def keyword_search(
        self, session: AsyncSession, tenant_id: int, user_id: int, kb_ids: list[int], query_text: str, limit: int
    ) -> list[ChunkHit]:
        tsq = _build_or_tsquery(query_text)
        if not kb_ids or not tsq:
            return []
        sql = text(
            """
            SELECT id, kb_id, doc_id, parent_chunk_id, content, heading_path, page_num,
                   start_offset, end_offset, COALESCE(metadata->>'doc_name', '') AS doc_name,
                   ts_rank_cd(tsv, to_tsquery('simple', :tsq), 1)::float8 AS score
            FROM document_chunks
            WHERE tenant_id = :tenant_id
              AND kb_id = ANY(:kb_ids)
              AND chunk_type = 'child'
              AND (visibility = 'tenant' OR owner_user_id = :user_id)
              AND tsv @@ to_tsquery('simple', :tsq)
            ORDER BY score DESC, id ASC
            LIMIT :limit
            """
        )
        rows = (
            await session.execute(
                sql, {"tenant_id": tenant_id, "kb_ids": kb_ids, "user_id": user_id, "tsq": tsq, "limit": limit}
            )
        ).mappings().all()
        return [
            ChunkHit(
                chunk_id=int(r["id"]),
                kb_id=int(r["kb_id"]),
                doc_id=int(r["doc_id"]),
                parent_chunk_id=int(r["parent_chunk_id"]),
                content=str(r["content"]),
                heading_path=str(r["heading_path"]),
                page_num=int(r["page_num"]),
                start_offset=int(r["start_offset"]),
                end_offset=int(r["end_offset"]),
                score=float(r["score"] or 0.0),
                doc_name=str(r["doc_name"]),
            )
            for r in rows
        ]

    # 优先刷新指定租户的分片统计信息，分区不存在时刷新父表
    async def analyze_document_chunks(self, session: AsyncSession, tenant_id: int | None = None) -> None:
        table_name = "document_chunks"
        if tenant_id is not None:
            qualified_name, exists = await _get_chunk_partition(session, _chunk_partition_name(tenant_id))
            if exists:
                table_name = qualified_name
        await session.execute(text(f"ANALYZE {table_name}"))

    # 按父分片 ID 列表批量查询可见父分片
    async def find_parents_by_ids(
        self, session: AsyncSession, tenant_id: int, user_id: int, kb_ids: list[int], parent_ids: list[int]
    ) -> list[ParentChunkRecord]:
        if not parent_ids or not kb_ids:
            return []
        stmt = select(DocumentChunk).where(
            DocumentChunk.tenant_id == tenant_id,
            DocumentChunk.kb_id.in_(kb_ids),
            DocumentChunk.id.in_(parent_ids),
            DocumentChunk.chunk_type == "parent",
            or_(DocumentChunk.visibility == "tenant", DocumentChunk.owner_user_id == user_id),
        )
        rows = list((await session.execute(stmt)).scalars().all())
        return [
            ParentChunkRecord(
                chunk_id=r.id,
                kb_id=r.kb_id,
                doc_id=r.doc_id,
                content=r.content,
                heading_path=r.heading_path,
                page_num=r.page_num,
                start_offset=r.start_offset,
                end_offset=r.end_offset,
            )
            for r in rows
        ]

    # 创建 Wiki 页面
    async def create_wiki_page(self, session: AsyncSession, page: WikiPage) -> WikiPage:
        session.add(page)
        await session.flush()
        return page

    # 按乐观锁版本号更新 Wiki 页面，返回受影响行数
    async def update_wiki_page_with_version(self, session: AsyncSession, page: WikiPage, expected_version: int) -> int:
        stmt = (
            update(WikiPage)
            .where(
                WikiPage.tenant_id == page.tenant_id,
                WikiPage.kb_id == page.kb_id,
                WikiPage.id == page.id,
                WikiPage.version == expected_version,
            )
            .values(
                title=page.title,
                page_type=page.page_type,
                folder_path=page.folder_path,
                status=page.status,
                summary=page.summary,
                content=page.content,
                source_doc_ids=page.source_doc_ids,
                outbound_links=page.outbound_links,
                version=expected_version + 1,
                updated_by=page.updated_by,
                updated_at=datetime.now(timezone.utc),
            )
        )
        res = await session.execute(stmt.execution_options(synchronize_session=False))
        return int(res.rowcount or 0)

    # 按 slug 查询 Wiki 页面
    async def find_wiki_page_by_slug(
        self, session: AsyncSession, tenant_id: int, kb_id: int, slug: str
    ) -> WikiPage | None:
        stmt = select(WikiPage).where(WikiPage.tenant_id == tenant_id, WikiPage.kb_id == kb_id, WikiPage.slug == slug)
        return (await session.execute(stmt)).scalar_one_or_none()

    # 列出知识库下全部 Wiki 页面
    async def list_wiki_pages(
        self,
        session: AsyncSession,
        tenant_id: int,
        kb_id: int,
        query: str = "",
        page_type: str = "",
        folder_path: str = "",
        offset: int = 0,
        limit: int = 50,
    ) -> list[WikiPage]:
        stmt = select(WikiPage).where(WikiPage.tenant_id == tenant_id, WikiPage.kb_id == kb_id)
        if page_type:
            stmt = stmt.where(WikiPage.page_type == page_type)
        if folder_path:
            stmt = stmt.where(WikiPage.folder_path == folder_path)
        if query.strip():
            like = f"%{query.strip()}%"
            stmt = stmt.where(or_(WikiPage.title.ilike(like), WikiPage.content.ilike(like), WikiPage.slug.ilike(like)))
        stmt = stmt.order_by(WikiPage.folder_path.asc(), WikiPage.updated_at.desc()).offset(offset).limit(limit)
        return list((await session.execute(stmt)).scalars().all())

    # 批量查询多知识库下的已发布 Wiki 页面（单表检索，供文档与 Wiki 融合召回使用）
    async def list_published_wiki_pages_by_kbs(
        self, session: AsyncSession, tenant_id: int, kb_ids: list[int], limit: int = 2000
    ) -> list[WikiPage]:
        if not kb_ids:
            return []
        stmt = (
            select(WikiPage)
            .where(
                WikiPage.tenant_id == tenant_id,
                WikiPage.kb_id.in_(kb_ids),
                WikiPage.status == "published",
            )
            .order_by(WikiPage.updated_at.desc(), WikiPage.id.desc())
            .limit(limit)
        )
        return list((await session.execute(stmt)).scalars().all())

    # 批量查询多知识库下已发布 Wiki 页面的版本聚合签名（供有界索引缓存一致性校验）
    async def get_published_wiki_signatures(
        self, session: AsyncSession, tenant_id: int, kb_ids: list[int]
    ) -> dict[int, tuple[int, int, int, str]]:
        if not kb_ids:
            return {}
        stmt = (
            select(
                WikiPage.kb_id,
                func.count(WikiPage.id),
                func.coalesce(func.sum(WikiPage.version), 0),
                func.coalesce(func.max(WikiPage.id), 0),
                func.max(WikiPage.updated_at),
            )
            .where(
                WikiPage.tenant_id == tenant_id,
                WikiPage.kb_id.in_(kb_ids),
                WikiPage.status == "published",
            )
            .group_by(WikiPage.kb_id)
        )
        rows = (await session.execute(stmt)).all()
        return {
            int(row[0]): (
                int(row[1]),
                int(row[2]),
                int(row[3]),
                row[4].isoformat() if row[4] is not None else "",
            )
            for row in rows
        }

    # 删除知识库下全部 Wiki 页面、历史快照与协同问题单
    async def delete_wiki_by_kb(self, session: AsyncSession, tenant_id: int, kb_id: int) -> None:
        await session.execute(delete(WikiIssue).where(WikiIssue.tenant_id == tenant_id, WikiIssue.kb_id == kb_id))
        await session.execute(delete(WikiRevision).where(WikiRevision.tenant_id == tenant_id, WikiRevision.kb_id == kb_id))
        await session.execute(delete(WikiPage).where(WikiPage.tenant_id == tenant_id, WikiPage.kb_id == kb_id))

    # 删除 Wiki 页面
    async def delete_wiki_page(self, session: AsyncSession, tenant_id: int, kb_id: int, slug: str) -> int:
        stmt = delete(WikiPage).where(WikiPage.tenant_id == tenant_id, WikiPage.kb_id == kb_id, WikiPage.slug == slug)
        res = await session.execute(stmt.execution_options(synchronize_session=False))
        return int(res.rowcount or 0)

    # 插入 Wiki 版本快照
    async def create_wiki_revision(self, session: AsyncSession, rev: WikiRevision) -> WikiRevision:
        session.add(rev)
        await session.flush()
        return rev

    # 列出指定页面的版本快照历史
    async def list_wiki_revisions(
        self, session: AsyncSession, tenant_id: int, kb_id: int, page_id: int
    ) -> list[WikiRevision]:
        stmt = (
            select(WikiRevision)
            .where(WikiRevision.tenant_id == tenant_id, WikiRevision.kb_id == kb_id, WikiRevision.page_id == page_id)
            .order_by(WikiRevision.version.desc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 查询指定版本的 Wiki 快照
    async def find_wiki_revision(
        self, session: AsyncSession, tenant_id: int, kb_id: int, page_id: int, version: int
    ) -> WikiRevision | None:
        stmt = select(WikiRevision).where(
            WikiRevision.tenant_id == tenant_id,
            WikiRevision.kb_id == kb_id,
            WikiRevision.page_id == page_id,
            WikiRevision.version == version,
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    # 创建 Wiki 协同问题单
    async def create_wiki_issue(self, session: AsyncSession, issue: WikiIssue) -> WikiIssue:
        session.add(issue)
        await session.flush()
        return issue

    # 列出知识库下的 Wiki 问题单
    async def list_wiki_issues(
        self, session: AsyncSession, tenant_id: int, kb_id: int, status: str = ""
    ) -> list[WikiIssue]:
        stmt = select(WikiIssue).where(WikiIssue.tenant_id == tenant_id, WikiIssue.kb_id == kb_id)
        if status:
            stmt = stmt.where(WikiIssue.status == status)
        stmt = stmt.order_by(WikiIssue.updated_at.desc())
        return list((await session.execute(stmt)).scalars().all())

    # 关闭并记录 Wiki 问题单处理结论
    async def resolve_wiki_issue(
        self, session: AsyncSession, tenant_id: int, kb_id: int, issue_id: int, note: str
    ) -> int:
        stmt = (
            update(WikiIssue)
            .where(WikiIssue.tenant_id == tenant_id, WikiIssue.kb_id == kb_id, WikiIssue.id == issue_id)
            .values(status="resolved", resolution_note=note, updated_at=datetime.now(timezone.utc))
        )
        res = await session.execute(stmt.execution_options(synchronize_session=False))
        return int(res.rowcount or 0)

    # 清理知识库下未关闭的自动巡检问题单
    async def delete_open_auto_issues(self, session: AsyncSession, tenant_id: int, kb_id: int) -> None:
        stmt = delete(WikiIssue).where(
            WikiIssue.tenant_id == tenant_id,
            WikiIssue.kb_id == kb_id,
            WikiIssue.status == "open",
            WikiIssue.is_auto.is_(True),
        )
        await session.execute(stmt)


def _chunk_partition_name(tenant_id: int) -> str:
    if not isinstance(tenant_id, int) or isinstance(tenant_id, bool) or tenant_id <= 0:
        raise ValueError("租户 ID 必须为正整数")
    return f"document_chunks_t_{int(tenant_id)}"


async def _get_chunk_partition(session: AsyncSession, part_name: str) -> tuple[str, bool]:
    # PostgreSQL 按当前 schema 引用并安全转义分区表名。
    row = (
        await session.execute(
            text(
                """
                SELECT qualified_name, to_regclass(qualified_name) IS NOT NULL
                FROM (SELECT format('%I.%I', current_schema(), CAST(:part_name AS text)) AS qualified_name) AS partition
                """
            ),
            {"part_name": part_name},
        )
    ).one()
    return row[0], row[1]


def _build_or_tsquery(query_text: str, max_terms: int = 14) -> str:
    return " | ".join(extract_keyword_query_terms(query_text, max_terms))
