import asyncio
from typing import Protocol

from app.common.text import search_text
from app.core.rag.retrieval.context import expand_and_merge_parents
from app.core.rag.retrieval.fusion import FusedCandidate, KBWeightConfig, rrf_fuse
from app.core.rag.retrieval.rewriter import QueryRewriter
from app.core.rag.types import (
    ChunkHit,
    ParentChunkRecord,
    RankedHit,
    RerankChange,
    RetrievalTrace,
    SearchMode,
    SearchRequest,
    SearchResult,
)


class RetrievalStore(Protocol):
    # 向量余弦相似度召回子分片
    async def vector_search(
        self, tenant_id: int, user_id: int, kb_ids: list[int], vector: list[float], limit: int
    ) -> list[ChunkHit]: ...

    # 全文关键词召回子分片
    async def keyword_search(
        self, tenant_id: int, user_id: int, kb_ids: list[int], query_text: str, limit: int
    ) -> list[ChunkHit]: ...

    # 按父分片 ID 列表批量查询父分片记录
    async def find_parents_by_ids(
        self, tenant_id: int, user_id: int, kb_ids: list[int], parent_ids: list[int]
    ) -> list[ParentChunkRecord]: ...

    # 按文档 ID 列表批量查询文档名称映射
    async def find_doc_names_by_ids(self, tenant_id: int, doc_ids: list[int]) -> dict[int, str]: ...


class EmbedderFunc(Protocol):
    async def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]: ...


class RerankerFunc(Protocol):
    async def rerank(self, query: str, docs: list[str]) -> list[object]: ...


class RetrievalEngine:
    def __init__(self, store: RetrievalStore) -> None:
        self._store = store

    async def search(
        self,
        tenant_id: int,
        user_id: int,
        kb_configs: dict[int, KBWeightConfig],
        req: SearchRequest,
        embedder_by_model: dict[str, EmbedderFunc],
        reranker: RerankerFunc,
        rewriter: QueryRewriter | None = None,
    ) -> SearchResult:
        result = SearchResult()
        if not kb_configs or not req.query.strip():
            return result

        # 1. 多轮指代消解与复合查询分解
        if req.sub_queries:
            queries = [q.strip() for q in req.sub_queries if q.strip()][:3]
        elif rewriter is not None:
            queries = await rewriter.rewrite(req.query, req.history, force=req.enable_rewrite)
        else:
            queries = [req.query.strip()]
        result.trace.rewritten_queries = queries

        top_k = req.top_k if req.top_k > 0 else max(cfg.rerank_top_k for cfg in kb_configs.values())
        recall_limit = max(30, top_k * 4)
        kb_ids = list(kb_configs.keys())

        # 按知识库使用的向量模型分组，避免不同模型混用向量空间
        model_groups: dict[str, list[int]] = {}
        for kb_id, cfg in kb_configs.items():
            model_groups.setdefault(cfg.embedding_model, []).append(kb_id)

        # 2. 并发执行所有子查询的向量召回与关键词召回
        vector_tasks: list[asyncio.Task[list[ChunkHit]]] = []
        keyword_tasks: list[asyncio.Task[list[ChunkHit]]] = []

        async def _vec_recall(query_str: str) -> list[ChunkHit]:
            hits: list[ChunkHit] = []
            for model_name, group_kb_ids in model_groups.items():
                embedder = embedder_by_model[model_name]
                vecs = await embedder.embed([query_str], is_query=True)
                if vecs:
                    group_hits = await self._store.vector_search(tenant_id, user_id, group_kb_ids, vecs[0], recall_limit)
                    hits.extend(group_hits)
            hits.sort(key=lambda h: (-h.score, h.chunk_id))
            return hits[:recall_limit]

        async def _kw_recall(query_str: str) -> list[ChunkHit]:
            return await self._store.keyword_search(tenant_id, user_id, kb_ids, search_text(query_str), recall_limit)

        for q in queries:
            if req.mode != SearchMode.KEYWORD:
                vector_tasks.append(asyncio.create_task(_vec_recall(q)))
            if req.mode != SearchMode.SEMANTIC:
                keyword_tasks.append(asyncio.create_task(_kw_recall(q)))

        vector_lists = list(await asyncio.gather(*vector_tasks)) if vector_tasks else []
        keyword_lists = list(await asyncio.gather(*keyword_tasks)) if keyword_tasks else []

        if vector_lists:
            result.trace.vector_hits = [
                RankedHit(chunk_id=h.chunk_id, kb_id=h.kb_id, doc_id=h.doc_id, rank=i + 1, score=h.score)
                for i, h in enumerate(vector_lists[0])
            ]
        if keyword_lists:
            result.trace.keyword_hits = [
                RankedHit(chunk_id=h.chunk_id, kb_id=h.kb_id, doc_id=h.doc_id, rank=i + 1, score=h.score)
                for i, h in enumerate(keyword_lists[0])
            ]

        # 3. 执行多路 RRF 融合
        candidates = rrf_fuse(vector_lists, keyword_lists, kb_configs, req.mode)
        result.trace.rrf_hits = [
            RankedHit(chunk_id=c.hit.chunk_id, kb_id=c.hit.kb_id, doc_id=c.hit.doc_id, rank=i + 1, score=c.fused_score)
            for i, c in enumerate(candidates)
        ]

        # 4. 按配置执行相关性重排并记录名次变化
        rerank_indices: list[int] = []
        rerank_docs: list[str] = []
        prior_rank: dict[int, int] = {}
        for idx, cand in enumerate(candidates):
            prior_rank[cand.hit.chunk_id] = idx + 1
            enabled = kb_configs[cand.hit.kb_id].rerank_enabled if req.rerank is None else req.rerank
            if enabled:
                rerank_indices.append(idx)
                rerank_text = (
                    f"{cand.hit.heading_path}\n{cand.hit.content}" if cand.hit.heading_path else cand.hit.content
                )
                rerank_docs.append(rerank_text)

        if rerank_docs:
            rerank_query = queries[0]
            scores = await reranker.rerank(rerank_query, rerank_docs)
            for item in scores:
                candidates[rerank_indices[int(item.index)]].final_score = float(item.score)
            candidates.sort(key=lambda c: -c.final_score)
            result.trace.rerank_changes = [
                RerankChange(
                    chunk_id=c.hit.chunk_id,
                    previous_rank=prior_rank[c.hit.chunk_id],
                    rank=i + 1,
                    score=c.final_score,
                )
                for i, c in enumerate(candidates)
            ]

        # 5. 按阈值与 Top-K 筛选后批量回溯父分片并合并引用
        selected: list[FusedCandidate] = []
        for cand in candidates:
            if cand.final_score < kb_configs[cand.hit.kb_id].score_threshold:
                continue
            selected.append(cand)
            if len(selected) >= top_k:
                break

        if not selected:
            return result

        parent_ids = list({c.hit.parent_chunk_id or c.hit.chunk_id for c in selected})
        doc_ids = list({c.hit.doc_id for c in selected})
        parents, doc_names = await asyncio.gather(
            self._store.find_parents_by_ids(tenant_id, user_id, kb_ids, parent_ids),
            self._store.find_doc_names_by_ids(tenant_id, doc_ids),
        )
        parents_by_id = {p.chunk_id: p for p in parents}
        result.contexts = expand_and_merge_parents(selected, parents_by_id, doc_names, kb_configs)
        result.citations = [b.citation for b in result.contexts]
        return result
