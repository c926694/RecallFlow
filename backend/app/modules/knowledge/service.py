import asyncio
from functools import partial
import hashlib
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.common.snowflake import next_id
from app.common.text import estimate_tokens, search_text
from app.common.tx import within_transaction
from app.core.rag.chunker.parent_child import build_parent_child_chunks, rebuild_children_for_parent
from app.core.rag.parser.base import file_extension
from app.core.rag.parser.registry import ParserRegistry
from app.core.rag.retrieval.engine import RetrievalEngine
from app.core.rag.retrieval.fusion import KBWeightConfig
from app.core.rag.retrieval.rewriter import QueryRewriter
from app.core.rag.retrieval.wiki import (
    KBWikiIndex,
    WikiIndexCache,
    build_kb_wiki_index,
    fuse_document_and_wiki_contexts,
    search_and_expand_wiki,
)
from app.core.rag.types import ChunkHit, ParentChunkRecord, SearchMode, SearchRequest, SearchResult, WikiPageRecord
from app.infra.llm.resolver import ResolvedProviders
from app.infra.logger import logger
from app.infra.mq.events import TOPIC_DOC_INGEST, DocIngestEvent
from app.infra.mq.producer import MQProducer
from app.infra.storage.minio import ObjectStorage
from app.modules.knowledge.models import Document, DocumentChunk, KnowledgeBase
from app.modules.knowledge.repository import Repository
from app.modules.knowledge.schemas import (
    ChunkSchema,
    DocumentSchema,
    KnowledgeBaseReq,
    KnowledgeBaseSchema,
    SearchKBReq,
    to_chunk_schema,
    to_document_schema,
    to_kb_schema,
)
from app.transport.http.response import (
    CODE_DOC_CONFLICT,
    CODE_DOC_NOT_FOUND,
    CODE_DOC_TOO_LARGE,
    CODE_DOC_UNSUPPORTED,
    CODE_FORBIDDEN,
    CODE_KB_NOT_FOUND,
    CODE_NOT_FOUND,
    BizError,
)

MAX_UPLOAD_BYTES = 32 * 1024 * 1024


class TenantProviderReader(Protocol):
    # 按租户解析当前生效的模型服务提供方
    async def resolve_providers(self, tenant_id: int, override_embedding_model: str = "") -> ResolvedProviders: ...


class ChunkPartitionManager:
    def __init__(self, repo: Repository) -> None:
        self._repo = repo

    # 在调用方事务内建立租户分区，使租户记录与分区原子提交
    async def ensure_tenant_chunk_partition(self, session: AsyncSession, tenant_id: int) -> None:
        await self._repo.ensure_tenant_chunk_partition(session, tenant_id)

    # 在调用方事务内删除租户分区
    async def drop_tenant_chunk_partition(self, session: AsyncSession, tenant_id: int) -> None:
        await self._repo.drop_tenant_chunk_partition(session, tenant_id)


class _RetrievalStoreAdapter:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], repo: Repository) -> None:
        self._sf = session_factory
        self._repo = repo

    async def vector_search(
        self, tenant_id: int, user_id: int, kb_ids: list[int], vector: list[float], limit: int
    ) -> list[ChunkHit]:
        async with self._sf() as session:
            return await self._repo.vector_search(session, tenant_id, user_id, kb_ids, vector, limit)

    async def keyword_search(
        self, tenant_id: int, user_id: int, kb_ids: list[int], query_text: str, limit: int
    ) -> list[ChunkHit]:
        async with self._sf() as session:
            return await self._repo.keyword_search(session, tenant_id, user_id, kb_ids, query_text, limit)

    async def find_parents_by_ids(
        self, tenant_id: int, user_id: int, kb_ids: list[int], parent_ids: list[int]
    ) -> list[ParentChunkRecord]:
        async with self._sf() as session:
            return await self._repo.find_parents_by_ids(session, tenant_id, user_id, kb_ids, parent_ids)

    async def find_doc_names_by_ids(self, tenant_id: int, doc_ids: list[int]) -> dict[int, str]:
        async with self._sf() as session:
            docs = await self._repo.find_docs_by_ids(session, tenant_id, doc_ids)
        return {d.id: d.filename for d in docs}


class KnowledgeService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repo: Repository,
        storage: ObjectStorage,
        mq: MQProducer,
        providers: TenantProviderReader,
        wiki_cache: WikiIndexCache | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._repo = repo
        self._storage = storage
        self._mq = mq
        self._providers = providers
        self._retrieval = RetrievalEngine(_RetrievalStoreAdapter(session_factory, repo))
        self._wiki_cache = wiki_cache if wiki_cache is not None else WikiIndexCache()

    async def create_kb(self, tenant_id: int, user_id: int, req: KnowledgeBaseReq) -> KnowledgeBaseSchema:
        # 1. 确保租户分区就绪，再写入知识库记录
        emb_model = req.embedding_model.strip() or "local-hash-384"
        async with within_transaction(self._session_factory) as session:
            await self._repo.ensure_tenant_chunk_partition(session, tenant_id)
            kb = await self._repo.create_kb(
                session,
                KnowledgeBase(
                    id=next_id(),
                    tenant_id=tenant_id,
                    owner_user_id=user_id,
                    name=req.name.strip(),
                    description=req.description,
                    visibility=req.visibility,
                    parent_chunk_size=req.parent_chunk_size,
                    chunk_size=req.chunk_size,
                    chunk_overlap=req.chunk_overlap,
                    embedding_model=emb_model,
                    vector_weight=req.vector_weight,
                    keyword_weight=req.keyword_weight,
                    rerank_enabled=req.rerank_enabled,
                    rerank_top_k=req.rerank_top_k,
                    score_threshold=req.score_threshold,
                ),
            )
        return to_kb_schema(kb)

    async def list_kbs(self, tenant_id: int, user_id: int) -> list[KnowledgeBaseSchema]:
        # 1. 查询当前用户可见的知识库列表
        async with self._session_factory() as session:
            kbs = await self._repo.list_visible_kbs(session, tenant_id, user_id)
            kb_ids = [kb.id for kb in kbs]
            # 2. 按 ID 批量统计文档数与分片数并在内存中组装
            doc_counts = await self._repo.count_docs_by_kb_ids(session, tenant_id, kb_ids)
            chunk_counts = await self._repo.count_chunks_by_kb_ids(session, tenant_id, kb_ids)
        return [to_kb_schema(kb, doc_counts.get(kb.id, 0), chunk_counts.get(kb.id, 0)) for kb in kbs]

    async def get_kb(self, tenant_id: int, user_id: int, kb_id: int) -> KnowledgeBaseSchema:
        async with self._session_factory() as session:
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, kb_id)
            if kb is None:
                raise BizError(CODE_KB_NOT_FOUND)
            doc_counts = await self._repo.count_docs_by_kb_ids(session, tenant_id, [kb.id])
            chunk_counts = await self._repo.count_chunks_by_kb_ids(session, tenant_id, [kb.id])
        return to_kb_schema(kb, doc_counts.get(kb.id, 0), chunk_counts.get(kb.id, 0))

    async def update_kb(self, tenant_id: int, user_id: int, user_role: str, kb_id: int, req: KnowledgeBaseReq) -> KnowledgeBaseSchema:
        # 1. 校验知识库所有权与管理员权限
        async with within_transaction(self._session_factory) as session:
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, kb_id)
            if kb is None:
                raise BizError(CODE_KB_NOT_FOUND)
            if kb.owner_user_id != user_id and user_role != "admin":
                raise BizError(CODE_FORBIDDEN)
            visibility_changed = kb.visibility != req.visibility
            kb.name = req.name.strip()
            kb.description = req.description
            kb.visibility = req.visibility
            kb.parent_chunk_size = req.parent_chunk_size
            kb.chunk_size = req.chunk_size
            kb.chunk_overlap = req.chunk_overlap
            kb.embedding_model = req.embedding_model.strip() or "local-hash-384"
            kb.vector_weight = req.vector_weight
            kb.keyword_weight = req.keyword_weight
            kb.rerank_enabled = req.rerank_enabled
            kb.rerank_top_k = req.rerank_top_k
            kb.score_threshold = req.score_threshold
            await self._repo.update_kb(session, kb)
            # 2. 若可见范围变更则同步更新全部分片的权限字段
            if visibility_changed:
                await self._repo.sync_chunk_visibility(session, tenant_id, kb.id, kb.visibility)
        # 3. 主动失效该知识库 Wiki 索引缓存，防止权限或元数据变更残留
        self._wiki_cache.invalidate(tenant_id, kb_id)
        return await self.get_kb(tenant_id, user_id, kb_id)

    async def delete_kb(self, tenant_id: int, user_id: int, user_role: str, kb_id: int) -> None:
        # 1. 校验权限并收集待清理对象键
        async with self._session_factory() as session:
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, kb_id)
            if kb is None:
                raise BizError(CODE_KB_NOT_FOUND)
            if kb.owner_user_id != user_id and user_role != "admin":
                raise BizError(CODE_FORBIDDEN)
            docs = await self._repo.list_docs_by_kb(session, tenant_id, kb_id)

        # 2. 在事务内删除分片、文档、Wiki 页面与知识库主记录
        async with within_transaction(self._session_factory) as session:
            await self._repo.delete_wiki_by_kb(session, tenant_id, kb_id)
            await self._repo.delete_chunks_by_kb(session, tenant_id, kb_id)
            await self._repo.delete_docs_by_kb(session, tenant_id, kb_id)
            await self._repo.delete_kb(session, tenant_id, kb_id)

        # 3. 失效知识库 Wiki 索引缓存并在事务提交后清理对象存储文件
        self._wiki_cache.invalidate(tenant_id, kb_id)
        for doc in docs:
            try:
                await self._storage.delete(doc.storage_key)
            except Exception:
                logger.warning("清理对象存储文件失败: %s", doc.storage_key)

    async def upload_document(
        self,
        tenant_id: int,
        user_id: int,
        kb_id: int,
        filename: str,
        mime_type: str,
        content: bytes,
        overwrite: bool = False,
        publish_event: bool = True,
    ) -> DocumentSchema:
        # 1. 校验文件体积、支持格式与目标知识库可见性
        if len(content) > MAX_UPLOAD_BYTES:
            raise BizError(CODE_DOC_TOO_LARGE)
        if not ParserRegistry().supports(filename):
            raise BizError(CODE_DOC_UNSUPPORTED)
        async with self._session_factory() as session:
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, kb_id)
            if kb is None:
                raise BizError(CODE_KB_NOT_FOUND)
            file_hash = hashlib.sha256(content).hexdigest()
            existing = await self._repo.find_doc_by_hash(session, tenant_id, kb_id, file_hash)

        # 2. 命中同哈希文档且未启用覆盖重传时直接幂等返回
        if existing is not None and not overwrite:
            return to_document_schema(existing, deduplicated=True)

        # 3. 先将原始文件上传至对象存储，再写入或更新文档元信息
        doc_id = existing.id if existing is not None else next_id()
        next_version = (existing.version + 1) if existing is not None else 1
        ext = file_extension(filename)
        storage_key = f"{tenant_id}/{kb_id}/{doc_id}/v{next_version}{ext}"
        await self._storage.upload(storage_key, content, content_type=mime_type)

        async with within_transaction(self._session_factory) as session:
            if existing is not None:
                await self._repo.delete_chunks_by_doc(session, tenant_id, doc_id)
                await self._repo.update_doc_fields(
                    session,
                    tenant_id,
                    doc_id,
                    {
                        "filename": filename,
                        "file_ext": ext,
                        "mime_type": mime_type,
                        "file_size": len(content),
                        "storage_key": storage_key,
                        "status": "pending",
                        "error_message": "",
                        "version": next_version,
                    },
                )
                doc = await self._repo.find_doc_by_id(session, tenant_id, doc_id)
            else:
                doc = await self._repo.create_doc(
                    session,
                    Document(
                        id=doc_id,
                        tenant_id=tenant_id,
                        kb_id=kb_id,
                        uploader_user_id=user_id,
                        filename=filename,
                        file_ext=ext,
                        mime_type=mime_type,
                        file_size=len(content),
                        file_hash=file_hash,
                        storage_key=storage_key,
                        status="pending",
                        version=next_version,
                    ),
                )

        # 4. 按需投递异步文档入库事件到消息队列（同步入库场景可跳过避免重复解析）
        if publish_event:
            await self._mq.publish(
                TOPIC_DOC_INGEST,
                DocIngestEvent(tenant_id=tenant_id, kb_id=kb_id, doc_id=doc_id, version=next_version),
            )
        return to_document_schema(doc, deduplicated=False)

    async def ingest_document(self, tenant_id: int, kb_id: int, doc_id: int, expected_version: int) -> None:
        # 1. 读取文档与知识库配置，校验版本号防止过期任务覆盖新上传版本
        async with self._session_factory() as session:
            doc = await self._repo.find_doc_by_id(session, tenant_id, doc_id)
            kb = await self._repo.find_kb_by_id(session, tenant_id, kb_id)
        if doc is None or kb is None or doc.version != expected_version:
            return

        try:
            # 2. 状态推进至 parsing，从对象存储下载并执行原生多格式解析
            await self._set_doc_status(tenant_id, doc_id, "parsing")
            raw_bytes = await self._storage.download(doc.storage_key)
            providers = await self._providers.resolve_providers(tenant_id, override_embedding_model=kb.embedding_model)
            parsed = await ParserRegistry(vlm=providers.vlm).parse(doc.filename, raw_bytes)

            # 3. 状态推进至 chunking，生成 L0 摘要、L1 章节目录大纲与 L2 父子分片
            await self._set_doc_status(tenant_id, doc_id, "chunking")
            chunking = build_parent_child_chunks(
                parsed,
                parent_chunk_size=kb.parent_chunk_size,
                child_chunk_size=kb.chunk_size,
                chunk_overlap=kb.chunk_overlap,
            )

            # 4. 状态推进至 embedding，融合章节标题路径与正文批量计算子分片语义向量
            await self._set_doc_status(tenant_id, doc_id, "embedding")
            child_texts = [
                f"{c.heading_path}\n{c.content}" if c.heading_path else c.content
                for c in chunking.children
            ]
            embeddings = await providers.embedding.embed(child_texts, is_query=False) if child_texts else []

            # 5. 构造父子分片 ORM 对象并在单事务内替换旧分片并发布为 ready
            parent_ids = [next_id() for _ in chunking.parents]
            rows: list[tuple[DocumentChunk, str]] = []
            for p_idx, p_node in enumerate(chunking.parents):
                rows.append(
                    (
                        DocumentChunk(
                            id=parent_ids[p_idx],
                            tenant_id=tenant_id,
                            kb_id=kb_id,
                            doc_id=doc_id,
                            parent_chunk_id=0,
                            chunk_type="parent",
                            chunk_index=p_node.chunk_index,
                            content=p_node.content,
                            heading_path=p_node.heading_path,
                            page_num=p_node.page_num,
                            start_offset=p_node.start_offset,
                            end_offset=p_node.end_offset,
                            visibility=kb.visibility,
                            owner_user_id=kb.owner_user_id,
                            metadata_={"doc_name": doc.filename, "visibility": kb.visibility},
                            embedding=None,
                            token_count=p_node.token_count,
                        ),
                        search_text(p_node.content),
                    )
                )

            for c_idx, c_node in enumerate(chunking.children):
                p_id = parent_ids[c_node.parent_index] if 0 <= c_node.parent_index < len(parent_ids) else 0
                rows.append(
                    (
                        DocumentChunk(
                            id=next_id(),
                            tenant_id=tenant_id,
                            kb_id=kb_id,
                            doc_id=doc_id,
                            parent_chunk_id=p_id,
                            chunk_type="child",
                            chunk_index=c_node.chunk_index,
                            content=c_node.content,
                            heading_path=c_node.heading_path,
                            page_num=c_node.page_num,
                            start_offset=c_node.start_offset,
                            end_offset=c_node.end_offset,
                            visibility=kb.visibility,
                            owner_user_id=kb.owner_user_id,
                            metadata_={"doc_name": doc.filename, "visibility": kb.visibility},
                            embedding=embeddings[c_idx],
                            token_count=c_node.token_count,
                        ),
                        search_text(child_texts[c_idx]),
                    )
                )

            async with within_transaction(self._session_factory) as session:
                await self._repo.ensure_tenant_chunk_partition(session, tenant_id)
                await self._repo.delete_chunks_by_doc(session, tenant_id, doc_id)
                await self._repo.insert_chunks(session, rows)
                await self._repo.update_doc_fields(
                    session,
                    tenant_id,
                    doc_id,
                    {
                        "status": "ready",
                        "error_message": "",
                        "page_count": parsed.page_count,
                        "parent_chunk_count": len(chunking.parents),
                        "child_chunk_count": len(chunking.children),
                        "summary": chunking.summary,
                        "outline": [n.to_dict() for n in chunking.outline],
                    },
                )
        except Exception as exc:
            logger.exception("文档入库失败: doc_id=%s", doc_id)
            await self._set_doc_status(tenant_id, doc_id, "failed", str(exc) or exc.__class__.__name__)

    async def list_documents(self, tenant_id: int, user_id: int, kb_id: int) -> list[DocumentSchema]:
        async with self._session_factory() as session:
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, kb_id)
            if kb is None:
                raise BizError(CODE_KB_NOT_FOUND)
            docs = await self._repo.list_docs_by_kb(session, tenant_id, kb_id)
        return [to_document_schema(d) for d in docs]

    async def get_document(self, tenant_id: int, user_id: int, doc_id: int) -> DocumentSchema:
        async with self._session_factory() as session:
            doc = await self._repo.find_doc_by_id(session, tenant_id, doc_id)
            if doc is None:
                raise BizError(CODE_DOC_NOT_FOUND)
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, doc.kb_id)
            if kb is None:
                raise BizError(CODE_DOC_NOT_FOUND)
        return to_document_schema(doc)

    async def retry_document(self, tenant_id: int, user_id: int, doc_id: int) -> DocumentSchema:
        async with within_transaction(self._session_factory) as session:
            doc = await self._repo.find_doc_by_id(session, tenant_id, doc_id)
            if doc is None:
                raise BizError(CODE_DOC_NOT_FOUND)
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, doc.kb_id)
            if kb is None:
                raise BizError(CODE_DOC_NOT_FOUND)
            next_version = doc.version + 1
            await self._repo.update_doc_fields(
                session, tenant_id, doc_id, {"status": "pending", "error_message": "", "version": next_version}
            )
            updated = await self._repo.find_doc_by_id(session, tenant_id, doc_id)

        await self._mq.publish(
            TOPIC_DOC_INGEST,
            DocIngestEvent(tenant_id=tenant_id, kb_id=doc.kb_id, doc_id=doc.id, version=next_version),
        )
        return to_document_schema(updated)

    async def delete_document(self, tenant_id: int, user_id: int, doc_id: int) -> None:
        async with self._session_factory() as session:
            doc = await self._repo.find_doc_by_id(session, tenant_id, doc_id)
            if doc is None:
                raise BizError(CODE_DOC_NOT_FOUND)
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, doc.kb_id)
            if kb is None:
                raise BizError(CODE_DOC_NOT_FOUND)

        async with within_transaction(self._session_factory) as session:
            await self._repo.delete_chunks_by_doc(session, tenant_id, doc_id)
            await self._repo.delete_doc(session, tenant_id, doc_id)

        try:
            await self._storage.delete(doc.storage_key)
        except Exception:
            logger.warning("删除文档对象失败: %s", doc.storage_key)

    async def list_chunks(self, tenant_id: int, user_id: int, doc_id: int, chunk_type: str = "all") -> list[ChunkSchema]:
        async with self._session_factory() as session:
            doc = await self._repo.find_doc_by_id(session, tenant_id, doc_id)
            if doc is None:
                raise BizError(CODE_DOC_NOT_FOUND)
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, doc.kb_id)
            if kb is None:
                raise BizError(CODE_DOC_NOT_FOUND)
            chunks = await self._repo.list_chunks_by_doc(session, tenant_id, doc_id, chunk_type=chunk_type)
        return [to_chunk_schema(c) for c in chunks]

    async def update_chunk(self, tenant_id: int, user_id: int, chunk_id: int, content: str) -> ChunkSchema:
        # 1. 查询目标分片与所属知识库
        async with self._session_factory() as session:
            chunk = await self._repo.find_visible_chunk(session, tenant_id, user_id, chunk_id)
            if chunk is None:
                raise BizError(CODE_NOT_FOUND)
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, chunk.kb_id)
            if kb is None:
                raise BizError(CODE_KB_NOT_FOUND)

        providers = await self._providers.resolve_providers(tenant_id, override_embedding_model=kb.embedding_model)
        cleaned = content.strip()
        tokens = estimate_tokens(cleaned)

        # 2. 更新子分片直接重算向量与全文索引；更新父分片时同步重建下属子分片
        if chunk.chunk_type == "child":
            vec = (await providers.embedding.embed([cleaned], is_query=False))[0]
            async with within_transaction(self._session_factory) as session:
                await self._repo.update_chunk_content(session, tenant_id, chunk_id, cleaned, search_text(cleaned), vec, tokens)
                updated = await self._repo.find_visible_chunk(session, tenant_id, user_id, chunk_id)
            return to_chunk_schema(updated)

        new_children = rebuild_children_for_parent(
            cleaned, chunk.heading_path, chunk.page_num, chunk.start_offset, kb.chunk_size, kb.chunk_overlap
        )
        vecs = await providers.embedding.embed([c.content for c in new_children], is_query=False) if new_children else []
        rows = [
            (
                DocumentChunk(
                    id=next_id(),
                    tenant_id=tenant_id,
                    kb_id=kb.id,
                    doc_id=chunk.doc_id,
                    parent_chunk_id=chunk.id,
                    chunk_type="child",
                    chunk_index=c.chunk_index,
                    content=c.content,
                    heading_path=c.heading_path,
                    page_num=c.page_num,
                    start_offset=c.start_offset,
                    end_offset=c.end_offset,
                    visibility=kb.visibility,
                    owner_user_id=kb.owner_user_id,
                    metadata_=dict(chunk.metadata_ or {}),
                    embedding=vecs[i],
                    token_count=c.token_count,
                ),
                search_text(c.content),
            )
            for i, c in enumerate(new_children)
        ]
        async with within_transaction(self._session_factory) as session:
            await self._repo.update_chunk_content(session, tenant_id, chunk_id, cleaned, search_text(cleaned), None, tokens)
            await self._repo.delete_children_by_parent(session, tenant_id, chunk.id)
            await self._repo.insert_chunks(session, rows)
            updated = await self._repo.find_visible_chunk(session, tenant_id, user_id, chunk_id)
        return to_chunk_schema(updated)

    async def search_knowledge_bases(
        self,
        tenant_id: int,
        user_id: int,
        kb_ids: list[int] | None,
        req: SearchRequest,
    ) -> SearchResult:
        # 1. 并发读取授权知识库与租户默认模型（显式空范围直接返回）
        if kb_ids is not None and len(kb_ids) == 0:
            return SearchResult()
        kbs, base_providers = await asyncio.gather(
            self.list_visible_kbs_raw(tenant_id, user_id, kb_ids),
            self._providers.resolve_providers(tenant_id),
        )
        if not kbs:
            return SearchResult()

        kb_configs = {
            kb.id: KBWeightConfig(
                kb_id=kb.id,
                vector_weight=kb.vector_weight,
                keyword_weight=kb.keyword_weight,
                rerank_enabled=kb.rerank_enabled,
                rerank_top_k=kb.rerank_top_k,
                score_threshold=kb.score_threshold,
                embedding_model=kb.embedding_model,
                name=kb.name,
            )
            for kb in kbs
        }

        # 2. 按各知识库模型解析 Embedding、Rerank 与可选查询改写器（复用默认模型实例避免重复查库）
        embedder_by_model: dict[str, Any] = {base_providers.embedding_model: base_providers.embedding}
        for kb in kbs:
            if kb.embedding_model not in embedder_by_model:
                p = await self._providers.resolve_providers(tenant_id, override_embedding_model=kb.embedding_model)
                embedder_by_model[kb.embedding_model] = p.embedding
        rewriter = QueryRewriter(chat=base_providers.chat, enabled=base_providers.chat_configured)

        # 3. 并发执行文档混合重排检索与授权知识库 Wiki 特征/双链索引加载（均受租户与权限边界约束）
        authorized_kb_ids = [kb.id for kb in kbs]
        retrieval_coro = self._retrieval.search(
            tenant_id=tenant_id,
            user_id=user_id,
            kb_configs=kb_configs,
            req=req,
            embedder_by_model=embedder_by_model,
            reranker=base_providers.rerank,
            rewriter=rewriter,
        )
        if req.include_wiki:
            result, wiki_indexes = await asyncio.gather(
                retrieval_coro,
                self._load_authorized_wiki_indexes(tenant_id, authorized_kb_ids),
            )
        else:
            result = await retrieval_coro
            wiki_indexes = {}

        # 4. 在已授权知识库内基于预建索引执行 Wiki 检索与同库一跳双向链接扩展，并与文档结果去重融合
        if req.include_wiki and wiki_indexes:
            effective_top_k = req.top_k if req.top_k > 0 else max(cfg.rerank_top_k for cfg in kb_configs.values())
            wiki_queries = result.trace.rewritten_queries or [req.query.strip()]
            kb_names = {kb.id: kb.name for kb in kbs}
            wiki_search = partial(
                search_and_expand_wiki,
                queries=wiki_queries,
                pages=(),
                kb_names=kb_names,
                top_k=effective_top_k,
                expand_links=req.expand_wiki_links,
                max_neighbors=req.max_wiki_neighbors,
                kb_indexes=wiki_indexes,
            )
            if sum(index.page_count for index in wiki_indexes.values()) >= 20:
                wiki_blocks, direct_trace, expanded_trace = await asyncio.to_thread(wiki_search)
            else:
                wiki_blocks, direct_trace, expanded_trace = wiki_search()
            result.trace.wiki_hits = direct_trace
            result.trace.wiki_expanded_hits = expanded_trace
            if wiki_blocks:
                result.contexts = fuse_document_and_wiki_contexts(result.contexts, wiki_blocks, effective_top_k)
                result.citations = [b.citation for b in result.contexts]

        return result

    async def _load_authorized_wiki_indexes(
        self, tenant_id: int, authorized_kb_ids: list[int]
    ) -> dict[int, KBWikiIndex]:
        # 1. 先查单表聚合签名验证缓存新鲜度（覆盖编辑、取消发布、删除与多实例并发修改）
        if not authorized_kb_ids:
            return {}
        async with self._session_factory() as session:
            signatures = await self._repo.get_published_wiki_signatures(session, tenant_id, authorized_kb_ids)

        indexes: dict[int, KBWikiIndex] = {}
        missing_kb_ids: list[int] = []
        for kb_id in authorized_kb_ids:
            sig = signatures.get(kb_id)
            if sig is None or sig[0] <= 0:
                self._wiki_cache.invalidate(tenant_id, kb_id)
                continue
            cached = self._wiki_cache.get(tenant_id, kb_id, expected_signature=sig)
            if cached is not None:
                indexes[kb_id] = cached
            else:
                missing_kb_ids.append(kb_id)

        if not missing_kb_ids:
            return indexes

        # 2. 仅回源加载未命中或已过期的知识库已发布 Wiki 页面并构建单库特征与双链索引
        async with self._session_factory() as session:
            wiki_rows = await self._repo.list_published_wiki_pages_by_kbs(session, tenant_id, missing_kb_ids)

        grouped: dict[int, list[WikiPageRecord]] = {}
        for p in wiki_rows:
            grouped.setdefault(p.kb_id, []).append(
                WikiPageRecord(
                    id=p.id,
                    kb_id=p.kb_id,
                    slug=p.slug,
                    title=p.title,
                    folder_path=p.folder_path,
                    summary=p.summary,
                    content=p.content,
                    outbound_links=list(p.outbound_links or []),
                    source_doc_ids=[str(x) for x in (p.source_doc_ids or [])],
                    status=p.status,
                    version=p.version,
                )
            )

        for kb_id in missing_kb_ids:
            records = grouped.get(kb_id, [])
            if not records:
                self._wiki_cache.invalidate(tenant_id, kb_id)
                continue
            sig = signatures.get(kb_id, ())
            idx = build_kb_wiki_index(tenant_id=tenant_id, kb_id=kb_id, pages=records, signature=sig)
            self._wiki_cache.put(tenant_id, kb_id, idx)
            indexes[kb_id] = idx
        return indexes

    async def search_kb_endpoint(self, tenant_id: int, user_id: int, kb_id: int, req: SearchKBReq) -> dict[str, Any]:
        async with self._session_factory() as session:
            kb = await self._repo.find_visible_kb(session, tenant_id, user_id, kb_id)
            if kb is None:
                raise BizError(CODE_KB_NOT_FOUND)
        res = await self.search_knowledge_bases(
            tenant_id=tenant_id,
            user_id=user_id,
            kb_ids=[kb_id],
            req=SearchRequest(
                query=req.query,
                mode=SearchMode(req.mode),
                top_k=req.top_k,
                rerank=req.rerank,
                history=req.history,
                enable_rewrite=req.enable_rewrite,
                include_wiki=req.include_wiki,
                expand_wiki_links=req.expand_wiki_links,
            ),
        )
        return {
            "contexts": [b.to_dict() for b in res.contexts],
            "citations": [c.to_dict() for c in res.citations],
            "trace": res.trace.to_dict(),
        }

    async def list_visible_kbs_raw(self, tenant_id: int, user_id: int, kb_ids: list[int] | None = None) -> list[KnowledgeBase]:
        async with self._session_factory() as session:
            if kb_ids:
                return await self._repo.list_visible_kbs_by_ids(session, tenant_id, user_id, kb_ids)
            return await self._repo.list_visible_kbs(session, tenant_id, user_id)

    # 为直接调用知识库服务的场景预建租户分区
    async def ensure_tenant_chunk_partition(self, tenant_id: int) -> None:
        async with within_transaction(self._session_factory) as session:
            await self._repo.ensure_tenant_chunk_partition(session, tenant_id)

    # 删除指定租户的文档分片分区
    async def drop_tenant_chunk_partition(self, tenant_id: int) -> None:
        async with within_transaction(self._session_factory) as session:
            await self._repo.drop_tenant_chunk_partition(session, tenant_id)

    # 批量入库后刷新分片统计信息，供压测各档位复用
    async def analyze_document_chunks(self, tenant_id: int | None = None) -> None:
        async with within_transaction(self._session_factory) as session:
            await self._repo.analyze_document_chunks(session, tenant_id)

    async def get_visible_pool_stats(self, tenant_id: int, user_id: int) -> dict[str, int]:
        # 统计当前用户实际可见的检索候选池真实数据库规模（文档、父块、子块与已发布 Wiki 页）
        async with self._session_factory() as session:
            kbs = await self._repo.list_visible_kbs(session, tenant_id, user_id)
            kb_ids = [kb.id for kb in kbs]
            if not kb_ids:
                return {
                    "visible_kb_count": 0,
                    "visible_doc_count": 0,
                    "visible_parent_chunk_count": 0,
                    "visible_child_chunk_count": 0,
                    "visible_published_wiki_count": 0,
                }
            doc_counts = await self._repo.count_docs_by_kb_ids(session, tenant_id, kb_ids)
            chunk_types = await self._repo.count_chunk_types_by_kb_ids(session, tenant_id, kb_ids)
            wiki_sigs = await self._repo.get_published_wiki_signatures(session, tenant_id, kb_ids)
        return {
            "visible_kb_count": len(kb_ids),
            "visible_doc_count": sum(doc_counts.values()),
            "visible_parent_chunk_count": chunk_types.get("parent", 0),
            "visible_child_chunk_count": chunk_types.get("child", 0),
            "visible_published_wiki_count": sum(sig[0] for sig in wiki_sigs.values()),
        }

    async def list_ready_documents(self, tenant_id: int, kb_ids: list[int], keyword: str = "") -> list[Document]:
        async with self._session_factory() as session:
            return await self._repo.list_ready_docs(session, tenant_id, kb_ids, keyword=keyword)

    async def read_document_sections(
        self, tenant_id: int, doc_id: int, start_page: int = 1, end_page: int = 0, heading_filter: str = ""
    ) -> tuple[Document | None, list[DocumentChunk]]:
        async with self._session_factory() as session:
            doc = await self._repo.find_doc_by_id(session, tenant_id, doc_id)
            if doc is None:
                return None, []
            chunks = await self._repo.list_parent_chunks(
                session, tenant_id, doc_id, start_page=start_page, end_page=end_page, heading_filter=heading_filter
            )
            return doc, chunks

    async def download_document_bytes(self, tenant_id: int, doc_id: int) -> tuple[Document | None, bytes]:
        async with self._session_factory() as session:
            doc = await self._repo.find_doc_by_id(session, tenant_id, doc_id)
        if doc is None:
            return None, b""
        data = await self._storage.download(doc.storage_key)
        return doc, data

    async def _set_doc_status(self, tenant_id: int, doc_id: int, status: str, error_message: str = "") -> None:
        async with within_transaction(self._session_factory) as session:
            await self._repo.update_doc_fields(
                session, tenant_id, doc_id, {"status": status, "error_message": error_message}
            )
