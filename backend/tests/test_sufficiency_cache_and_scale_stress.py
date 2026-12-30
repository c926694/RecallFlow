import asyncio
import hashlib
import time
from types import SimpleNamespace
import uuid

import httpx
import pytest

from app.cli.eval import _resolve_eval_snowflake_node_id
from app.cli.stress_eval import parse_concurrency_levels, resolve_stress_snowflake_node_id
from app.common.snowflake import MAX_NODE_ID, NODE_SHIFT, configure_default_node, current_node_id, next_id
from app.config import Settings
from app.core.agent.types import Citation
from app.core.eval.scale_stress import (
    ScaleExpectedSource,
    ScaleStressCase,
    build_scale_stress_cases,
    generate_scale_wiki_pages,
    generate_synthetic_distractor_docs,
    generate_versioned_synthetic_docs,
    score_scale_stress_case,
)
from app.core.rag.retrieval.engine import RetrievalEngine
from app.core.rag.retrieval.fusion import KBWeightConfig
from app.core.rag.retrieval.sufficiency import assess_candidate_sufficiency, prepare_sufficiency_query
from app.core.rag.retrieval.wiki import (
    WikiIndexCache,
    build_kb_wiki_index,
    search_and_expand_wiki,
)
from app.core.rag.types import ChunkHit, ContextBlock, ParentChunkRecord, SearchMode, SearchRequest, SearchResult, WikiPageRecord
from app.infra.llm.embedding import LocalHashEmbedder
from app.infra.llm.rerank import LocalFeatureReranker
from app.modules.eval.service import EvalService, _assert_scale_ingest_complete


class _InMemoryRetrievalStore:
    def __init__(self, chunks: list[ChunkHit], doc_names: dict[int, str]) -> None:
        self._chunks = chunks
        self._doc_names = doc_names
        self.keyword_queries: list[str] = []
        self.doc_name_requests: list[list[int]] = []

    async def vector_search(
        self, tenant_id: int, user_id: int, kb_ids: list[int], vector: list[float], limit: int
    ) -> list[ChunkHit]:
        return [c for c in self._chunks if c.kb_id in kb_ids][:limit]

    async def keyword_search(
        self, tenant_id: int, user_id: int, kb_ids: list[int], query_text: str, limit: int
    ) -> list[ChunkHit]:
        self.keyword_queries.append(query_text)
        return [c for c in self._chunks if c.kb_id in kb_ids][:limit]

    async def find_parents_by_ids(
        self, tenant_id: int, user_id: int, kb_ids: list[int], parent_ids: list[int]
    ) -> list[ParentChunkRecord]:
        wanted = set(parent_ids)
        return [
            ParentChunkRecord(
                chunk_id=c.parent_chunk_id or c.chunk_id,
                kb_id=c.kb_id,
                doc_id=c.doc_id,
                content=c.content,
                heading_path=c.heading_path,
                page_num=c.page_num,
                start_offset=c.start_offset,
                end_offset=c.end_offset,
            )
            for c in self._chunks
            if (c.parent_chunk_id or c.chunk_id) in wanted and c.kb_id in kb_ids
        ]

    async def find_doc_names_by_ids(self, tenant_id: int, doc_ids: list[int]) -> dict[int, str]:
        self.doc_name_requests.append(doc_ids)
        return {d: self._doc_names.get(d, str(d)) for d in doc_ids}


@pytest.mark.asyncio
async def test_document_name_metadata_supplies_citations_and_requires_body_evidence() -> None:
    chunks = [
        ChunkHit(1, 1, 11, 0, "The sensor logs ambient temperature.", "Temperature", 1, 0, 40, 0.9, "Orbit_rotation.md"),
        ChunkHit(2, 1, 22, 0, "Orbit rotation is measured every hour.", "Telemetry", 1, 0, 40, 0.9, "Telemetry-Guide.pdf"),
        ChunkHit(3, 1, 33, 0, "Orbit rotation needs daily calibration.", "Calibration", 1, 0, 40, 0.9),
    ]
    store = _InMemoryRetrievalStore(chunks, {33: "Calibration.txt"})
    engine = RetrievalEngine(store)
    query = "Orbit rotation"
    result = await engine.search(
        tenant_id=1,
        user_id=1,
        kb_configs={1: KBWeightConfig(1, 0.6, 0.4, True, 5, 0.05, "local", "Lab")},
        req=SearchRequest(query=query, mode=SearchMode.KEYWORD, top_k=5),
        embedder_by_model={},
        reranker=LocalFeatureReranker(),
    )
    assert store.keyword_queries == [query]
    assert store.doc_name_requests == [[33]]
    assert {citation.doc_name for citation in result.citations} == {"Telemetry-Guide.pdf", "Calibration.txt"}


@pytest.mark.asyncio
async def test_unseen_corpus_evidence_sufficiency_positive_and_negative_cases() -> None:
    # 1. 构造与任何基准语料完全无关的独立未见领域（医疗影像 MedCore + 航电总线 Avionics）
    chunks = [
        ChunkHit(
            chunk_id=101,
            kb_id=1,
            doc_id=1001,
            parent_chunk_id=201,
            content="MedCore 1.0 医疗影像归档系统默认采用无损 JPEG-LS 压缩，在线热存保留 30 天，冷归档留存 5 年。",
            heading_path="# MedCore 1.0 影像归档规范 > ## 存储与压缩",
            page_num=1,
            start_offset=0,
            end_offset=80,
            score=0.82,
        ),
        ChunkHit(
            chunk_id=102,
            kb_id=1,
            doc_id=1002,
            parent_chunk_id=202,
            content="MedCore 2.0 医疗影像归档系统全面切换至 HTJ2K 渐进无损压缩，在线热存保留 180 天，冷归档遵循 ISO-13485 留存 10 年。",
            heading_path="# MedCore 2.0 影像归档规范 > ## 存储与压缩",
            page_num=1,
            start_offset=0,
            end_offset=90,
            score=0.85,
        ),
        ChunkHit(
            chunk_id=103,
            kb_id=1,
            doc_id=1003,
            parent_chunk_id=203,
            content="ARINC 429 航空电子总线采用 32 位定长数据字，高速模式传输速率为 100 kbps，低速模式为 12.5 kbps。3. 窗口同步校验与 0 漂移基线。",
            heading_path="# 航电总线工程规范 > ## ARINC 429 电气与帧结构",
            page_num=2,
            start_offset=100,
            end_offset=200,
            score=0.78,
        ),
        ChunkHit(
            chunk_id=104,
            kb_id=1,
            doc_id=1004,
            parent_chunk_id=204,
            content="CAN-FD frames support a maximum payload size of 64 bytes per frame and dual bit-rate switching up to 8 Mbps.",
            heading_path="# Vehicle Bus Handbook > ## CAN-FD Frame Format",
            page_num=4,
            start_offset=300,
            end_offset=420,
            score=0.80,
        ),
    ]
    doc_names = {
        1001: "medcore-v1.md",
        1002: "medcore-v2.md",
        1003: "arinc-429-spec.md",
        1004: "can-fd-handbook.md",
    }
    engine = RetrievalEngine(_InMemoryRetrievalStore(chunks, doc_names))
    kb_cfg = {
        1: KBWeightConfig(
            kb_id=1,
            vector_weight=0.65,
            keyword_weight=0.35,
            rerank_enabled=True,
            rerank_top_k=5,
            score_threshold=0.05,
            embedding_model="local-hash-384",
            name="未见领域测试库",
        )
    }
    embedders = {"local-hash-384": LocalHashEmbedder()}
    reranker = LocalFeatureReranker()

    # 2. 正例：版本精准匹配（MedCore 2.0 必须命中 v2 并排除 v1）
    res_v2 = await engine.search(
        1, 1, kb_cfg, SearchRequest(query="MedCore 2.0 医疗影像归档系统采用什么压缩算法和在线热存天数？", top_k=5), embedders, reranker
    )
    assert len(res_v2.citations) >= 1
    assert res_v2.citations[0].doc_name == "medcore-v2.md"
    assert all(c.doc_name != "medcore-v1.md" for c in res_v2.citations)

    # 3. 正例：中文专有规约与英文规约均可正常召回
    res_arinc = await engine.search(
        1, 1, kb_cfg, SearchRequest(query="ARINC 429 航空电子总线高速模式传输速率是多少？", top_k=5), embedders, reranker
    )
    assert any(c.doc_name == "arinc-429-spec.md" for c in res_arinc.citations)

    res_en = await engine.search(
        1, 1, kb_cfg, SearchRequest(query="What is the maximum payload size in CAN-FD frames?", top_k=5), embedders, reranker
    )
    assert any(c.doc_name == "can-fd-handbook.md" for c in res_en.citations)

    # 4. 负例：同名异版不存在版本（MedCore 3.0）必须被版本冲突拦截，返回空
    res_v3_missing = await engine.search(
        1, 1, kb_cfg, SearchRequest(query="MedCore 3.0 医疗影像归档系统的在线热存保留天数是多少？", top_k=5), embedders, reranker
    )
    assert res_v3_missing.citations == []

    # 5. 负例：共享领域词但专有实体不匹配（NeuroScan 2.0 / ISO-99999）必须返回空
    res_entity_mismatch = await engine.search(
        1, 1, kb_cfg, SearchRequest(query="NeuroScan 2.0 医疗影像归档系统在线热存保留多少天？", top_k=5), embedders, reranker
    )
    assert res_entity_mismatch.citations == []

    res_code_mismatch = await engine.search(
        1, 1, kb_cfg, SearchRequest(query="遵循 ISO-99999 标准的医疗影像归档压缩规范要求是什么？", top_k=5), embedders, reranker
    )
    assert res_code_mismatch.citations == []

    # 6. 负例：版本号单数字拆分陷阱（3.0 中的 3/0 + 窗口）严禁误召航电文档
    res_digit_trap = await engine.search(
        1, 1, kb_cfg, SearchRequest(query="星穹协议 3.0 无主 PaxosX 草案的 Epoch 窗口同步裁决耗时是多少？", top_k=5), embedders, reranker
    )
    assert res_digit_trap.citations == []

    # 7. 验证 Wiki 侧同样区分未见语料正负例且保留跨子句复合问题召回
    wiki_pages = [
        WikiPageRecord(
            id=501,
            kb_id=1,
            slug="medcore-v2-ops",
            title="MedCore 2.0 影像归档运维协同手册",
            folder_path="医疗",
            summary="MedCore 2.0 归档巡检与双活切换",
            content="MedCore 2.0 影像归档节点每日凌晨 02:00 执行校验和巡检，异常恢复参见 [[medcore-dr-runbook]]。",
            outbound_links=["medcore-dr-runbook"],
            status="published",
            version=1,
        ),
        WikiPageRecord(
            id=502,
            kb_id=1,
            slug="medcore-dr-runbook",
            title="影像归档异地容灾切换预案",
            folder_path="医疗",
            summary="双活切换 RTO 目标",
            content="异地容灾切换必须在 12 分钟内完成只读接管并核对 DICOM 索引完整性。",
            status="published",
            version=1,
        ),
    ]
    pos_wiki, _, _ = search_and_expand_wiki(
        queries=["MedCore 2.0 影像归档节点每日巡检时间以及异地容灾切换预案的接管时间是多少？"],
        pages=wiki_pages,
        kb_names={1: "未见领域测试库"},
        top_k=5,
        expand_links=True,
    )
    assert {b.citation.wiki_slug for b in pos_wiki} >= {"medcore-v2-ops", "medcore-dr-runbook"}

    neg_wiki_ver, _, _ = search_and_expand_wiki(
        queries=["MedCore 3.0 影像归档节点每日校验和巡检时间是多少？"],
        pages=wiki_pages,
        kb_names={1: "未见领域测试库"},
        top_k=5,
        expand_links=True,
    )
    assert neg_wiki_ver == []

    # 8. 复合跨源查询下子句独立充分性校验放行有效半句文档
    comp_q = prepare_sufficiency_query(
        ["MedCore 2.0 影像归档采用什么压缩算法，同时 CAN-FD 帧的最大负载字节数是多少？"]
    )
    a1 = assess_candidate_sufficiency(comp_q, chunks[1].content, score=0.40, header_text=chunks[1].heading_path)
    a2 = assess_candidate_sufficiency(comp_q, chunks[3].content, score=0.40, header_text=chunks[3].heading_path)
    assert a1.sufficient is True
    assert a2.sufficient is True


def test_wiki_index_cache_bounds_eviction_ttl_and_tenant_isolation() -> None:
    # 1. 验证条目上限与总页数上限的 LRU 驱逐有界性
    cache = WikiIndexCache(max_entries=2, max_total_pages=3, ttl_seconds=60.0)

    def _make_idx(tenant_id: int, kb_id: int, n_pages: int, sig_ver: int = 1) -> object:
        pages = [
            WikiPageRecord(
                id=kb_id * 100 + i,
                kb_id=kb_id,
                slug=f"p-{i}",
                title=f"租户{tenant_id}页面{i}",
                folder_path="",
                summary="",
                content=f"内容 {tenant_id}-{kb_id}-{i}",
                status="published",
                version=sig_ver,
            )
            for i in range(n_pages)
        ]
        return build_kb_wiki_index(tenant_id=tenant_id, kb_id=kb_id, pages=pages, signature=(n_pages, sig_ver))

    idx_t1_k1 = _make_idx(1, 10, 2, sig_ver=1)
    idx_t2_k1 = _make_idx(2, 10, 1, sig_ver=1)
    idx_t1_k2 = _make_idx(1, 20, 2, sig_ver=1)

    cache.put(1, 10, idx_t1_k1)
    cache.put(2, 10, idx_t2_k1)
    assert cache.get(1, 10, expected_signature=(2, 1)) is idx_t1_k1
    assert cache.get(2, 10, expected_signature=(1, 1)) is idx_t2_k1
    assert cache.stats()["entries"] == 2
    assert cache.stats()["total_pages"] == 3

    # 插入第 3 个知识库同时触发 max_entries 与 max_total_pages LRU 驱逐
    cache.put(1, 20, idx_t1_k2)
    stats = cache.stats()
    assert stats["entries"] <= 2
    assert stats["total_pages"] <= 3
    assert stats["evictions"] >= 1
    assert cache.get(1, 10, expected_signature=(2, 1)) is None

    # 2. 验证签名不一致自动失效与按租户精准清理（不伤及异租户）
    assert cache.get(2, 10, expected_signature=(1, 999)) is None
    cache.put(2, 10, idx_t2_k1)
    cache.invalidate_tenant(1)
    assert cache.get(1, 20, expected_signature=(2, 1)) is None
    assert cache.get(2, 10, expected_signature=(1, 1)) is idx_t2_k1

    # 3. 验证单库超限不撑爆缓存且 TTL 过期自动失效
    oversized = _make_idx(3, 30, 5, sig_ver=1)
    cache.put(3, 30, oversized)
    assert cache.get(3, 30) is None

    short_cache = WikiIndexCache(max_entries=4, max_total_pages=10, ttl_seconds=1.0)
    short_cache.put(1, 10, idx_t1_k1)
    assert short_cache.get(1, 10) is idx_t1_k1
    short_cache._entries[(1, 10)].cached_at = time.monotonic() - 5.0
    assert short_cache.get(1, 10) is None


@pytest.mark.asyncio
async def test_wiki_cache_e2e_edit_unpublish_permission_change_and_tenant_isolation(
    client: httpx.AsyncClient,
) -> None:
    # 1. 创建租户 A（含管理员与同租户普通成员）及独立租户 B
    suf = uuid.uuid4().hex[:6]
    owner_reg = (
        await client.post(
            "/api/v1/auth/register",
            json={"username": f"wcache_owner_{suf}", "password": "p", "tenant_name": f"WCacheA-{suf}"},
        )
    ).json()["data"]
    owner_hdrs = {"Authorization": f"Bearer {owner_reg['token']}"}
    tenant_a_id = int(owner_reg["tenant"]["id"])
    owner_id = int(owner_reg["user"]["id"])

    peer_reg = (
        await client.post(
            "/api/v1/auth/register",
            json={"username": f"wcache_peer_{suf}", "password": "p", "tenant_id": str(tenant_a_id)},
        )
    ).json()["data"]
    peer_hdrs = {"Authorization": f"Bearer {peer_reg['token']}"}
    peer_id = int(peer_reg["user"]["id"])

    other_reg = (
        await client.post(
            "/api/v1/auth/register",
            json={"username": f"wcache_other_{suf}", "password": "p", "tenant_name": f"WCacheB-{suf}"},
        )
    ).json()["data"]
    other_hdrs = {"Authorization": f"Bearer {other_reg['token']}"}

    # 2. 租户 A 创建共享知识库并写入互链 Wiki 页面；租户 B 写入同名 slug 页面验证隔离
    kb_a = int(
        (await client.post("/api/v1/kbs", headers=owner_hdrs, json={"name": f"共享Wiki库-{suf}", "visibility": "tenant"})).json()["data"]["id"]
    )
    kb_b = int(
        (await client.post("/api/v1/kbs", headers=other_hdrs, json={"name": f"租户B库-{suf}", "visibility": "tenant"})).json()["data"]["id"]
    )

    await client.post(
        f"/api/v1/kbs/{kb_a}/wiki/pages",
        headers=owner_hdrs,
        json={
            "slug": "nebula-cache-hub",
            "title": "星云缓存热更新演练枢纽",
            "status": "published",
            "content": "初始版本规定星云缓存刷新周期为 600 秒，关联细则详见 [[nebula-cache-leaf]]。",
        },
    )
    await client.post(
        f"/api/v1/kbs/{kb_a}/wiki/pages",
        headers=owner_hdrs,
        json={
            "slug": "nebula-cache-leaf",
            "title": "星云缓存双链子页细则",
            "status": "published",
            "content": "双链子页规定应急清理令牌有效期为 90 秒。",
        },
    )
    await client.post(
        f"/api/v1/kbs/{kb_b}/wiki/pages",
        headers=other_hdrs,
        json={
            "slug": "nebula-cache-hub",
            "title": "租户B同名星云缓存页",
            "status": "published",
            "content": "TENANT_B_SECRET_ISOLATION_TOKEN_8848",
        },
    )

    container = client._transport.app.state.container  # type: ignore[attr-defined]
    wiki_cache = container.knowledge_service._wiki_cache

    # 3. 首次搜索回源构建缓存，二次搜索命中缓存且绝不泄露租户 B 内容
    res1 = await container.knowledge_service.search_knowledge_bases(
        tenant_id=tenant_a_id,
        user_id=peer_id,
        kb_ids=[kb_a],
        req=SearchRequest(query="星云缓存热更新演练枢纽的刷新周期是多少秒？", mode=SearchMode.HYBRID, top_k=5),
    )
    assert any("600 秒" in b.content for b in res1.contexts)
    assert all("TENANT_B_SECRET_ISOLATION_TOKEN_8848" not in b.content for b in res1.contexts)
    hits_before = wiki_cache.stats()["hits"]

    res2 = await container.knowledge_service.search_knowledge_bases(
        tenant_id=tenant_a_id,
        user_id=peer_id,
        kb_ids=[kb_a],
        req=SearchRequest(query="星云缓存热更新演练枢纽的刷新周期是多少秒？", mode=SearchMode.HYBRID, top_k=5),
    )
    assert wiki_cache.stats()["hits"] > hits_before
    assert any("600 秒" in b.content for b in res2.contexts)

    # 4. 在同一索引快照上并发重复查询，校验返回正文、引用、排名与分数均一致
    repeated = await asyncio.gather(*(
        container.knowledge_service.search_knowledge_bases(
            tenant_id=tenant_a_id,
            user_id=peer_id,
            kb_ids=[kb_a],
            req=SearchRequest(query="星云缓存热更新演练枢纽的刷新周期是多少秒？", mode=SearchMode.HYBRID, top_k=5),
        )
        for _ in range(4)
    ))
    assert all(result == res2 for result in repeated)

    # 5. 编辑 Wiki 页面：缓存立即失效，下一次检索立即看到新版本内容（45 秒，v2）
    upd = await client.put(
        f"/api/v1/kbs/{kb_a}/wiki/pages/nebula-cache-hub",
        headers=owner_hdrs,
        json={
            "content": "修订后规定星云缓存刷新周期缩短为 45 秒，关联细则详见 [[nebula-cache-leaf]]。",
            "expected_version": 1,
            "change_summary": "缩短刷新周期",
        },
    )
    assert upd.json()["code"] == 0
    res_edited = await container.knowledge_service.search_knowledge_bases(
        tenant_id=tenant_a_id,
        user_id=peer_id,
        kb_ids=[kb_a],
        req=SearchRequest(query="星云缓存热更新演练枢纽的刷新周期是多少秒？", mode=SearchMode.HYBRID, top_k=5),
    )
    hub_blocks = [b for b in res_edited.contexts if b.citation.wiki_slug == "nebula-cache-hub"]
    assert len(hub_blocks) == 1
    assert "45 秒" in hub_blocks[0].content
    assert "600 秒" not in hub_blocks[0].content
    assert hub_blocks[0].citation.wiki_version == 2

    # 6. 取消发布（published -> draft）：主检索与双链一跳扩展均立刻不可见
    unpub = await client.put(
        f"/api/v1/kbs/{kb_a}/wiki/pages/nebula-cache-leaf",
        headers=owner_hdrs,
        json={"status": "draft", "expected_version": 1, "change_summary": "临时下线"},
    )
    assert unpub.json()["code"] == 0
    res_unpub = await container.knowledge_service.search_knowledge_bases(
        tenant_id=tenant_a_id,
        user_id=peer_id,
        kb_ids=[kb_a],
        req=SearchRequest(query="星云缓存热更新演练枢纽的应急清理令牌有效期是多少？", mode=SearchMode.HYBRID, top_k=5),
    )
    assert all(b.citation.wiki_slug != "nebula-cache-leaf" for b in res_unpub.contexts)

    # 7. 权限收紧（visibility: tenant -> private）：同租户非所有者立即失去访问权，所有者仍可检索
    priv_resp = await client.put(
        f"/api/v1/kbs/{kb_a}",
        headers=owner_hdrs,
        json={"name": f"共享Wiki库-{suf}", "visibility": "private"},
    )
    assert priv_resp.json()["code"] == 0
    res_peer_after_priv = await container.knowledge_service.search_knowledge_bases(
        tenant_id=tenant_a_id,
        user_id=peer_id,
        kb_ids=[kb_a],
        req=SearchRequest(query="星云缓存热更新演练枢纽的刷新周期是多少秒？", mode=SearchMode.HYBRID, top_k=5),
    )
    assert res_peer_after_priv.contexts == []
    assert res_peer_after_priv.citations == []

    res_owner_after_priv = await container.knowledge_service.search_knowledge_bases(
        tenant_id=tenant_a_id,
        user_id=owner_id,
        kb_ids=[kb_a],
        req=SearchRequest(query="星云缓存热更新演练枢纽的刷新周期是多少秒？", mode=SearchMode.HYBRID, top_k=5),
    )
    assert any(b.citation.wiki_slug == "nebula-cache-hub" for b in res_owner_after_priv.contexts)


def test_scale_stress_synthetic_corpus_diversity_and_case_coverage() -> None:
    docs = generate_synthetic_distractor_docs(count=120, sections_per_doc=8, seed=20261229)
    assert len(docs) == 120
    hashes = {hashlib.sha256(d.content.encode("utf-8")).hexdigest() for d in docs}
    assert len(hashes) == 120
    assert all("[合成近似干扰语料" in d.content for d in docs)

    versioned = generate_versioned_synthetic_docs()
    assert len(versioned) == 5

    wikis = generate_scale_wiki_pages(synthetic_distractor_count=20)
    assert any(w.status == "draft" for w in wikis)
    assert len({w.slug for w in wikis}) == len(wikis)

    cases = build_scale_stress_cases()
    assert len(cases) >= 20
    categories = {c.category for c in cases}
    assert {"deep_pdf_real", "real_long_md", "same_name_diff_version", "wiki_multi_hop", "cross_source", "unanswerable"} <= categories


def test_snowflake_node_isolation_between_prod_eval_pytest_and_stress(monkeypatch: pytest.MonkeyPatch) -> None:
    prev_node = current_node_id()
    try:
        # 1. 默认生产配置保持 node_id=1 不受影响；无环境变量时三类非生产进程落入互不重叠节点分段
        monkeypatch.delenv("SNOWFLAKE_NODE_ID", raising=False)
        assert Settings().snowflake_node_id == 1

        eval_node = _resolve_eval_snowflake_node_id(-1)
        stress_node = resolve_stress_snowflake_node_id(-1)
        assert 256 <= eval_node <= 511
        assert 768 <= stress_node <= 1023
        assert eval_node != stress_node
        assert prev_node != stress_node

        # 2. 支持通过命令行参数或环境变量显式指定雪花节点，并确保生成的 ID 携带正确节点位
        assert resolve_stress_snowflake_node_id(900) == 900
        monkeypatch.setenv("SNOWFLAKE_NODE_ID", "812")
        assert resolve_stress_snowflake_node_id(-1) == 812

        configure_default_node(900)
        id_a = next_id()
        assert ((id_a >> NODE_SHIFT) & MAX_NODE_ID) == 900

        configure_default_node(612)
        id_b = next_id()
        assert ((id_b >> NODE_SHIFT) & MAX_NODE_ID) == 612
        assert id_a != id_b

        with pytest.raises(ValueError):
            resolve_stress_snowflake_node_id(MAX_NODE_ID + 1)
    finally:
        configure_default_node(prev_node)


def test_scale_stress_evidence_completion_rank_and_page_range_fields() -> None:
    case = ScaleStressCase(
        id="rank-check-01",
        category="deep_pdf_real",
        query="测试证据集完成时的 rank 与页码范围字段",
        expected_sources=[
            ScaleExpectedSource(
                source_type="document",
                doc_name="target.pdf",
                evidence_quotes=["QUOTE_PART_1", "QUOTE_PART_2"],
                min_page=150,
                max_page=160,
            )
        ],
    )
    blocks = [
        ContextBlock(
            citation=Citation(index=1, kb_id=1, kb_name="k", doc_id=10, doc_name="target.pdf", page_num=154, score=0.9),
            content="第一段只包含 QUOTE_PART_1",
        ),
        ContextBlock(
            citation=Citation(index=2, kb_id=1, kb_name="k", doc_id=20, doc_name="other.pdf", page_num=10, score=0.8),
            content="无关干扰段落",
        ),
        ContextBlock(
            citation=Citation(index=3, kb_id=1, kb_name="k", doc_id=10, doc_name="target.pdf", page_num=156, score=0.7),
            content="第三段补齐 QUOTE_PART_2",
        ),
    ]
    res = score_scale_stress_case(case, blocks, [b.citation for b in blocks], top_k=5, latency_ms=12.0)
    assert res["source_recall_at_k"] == 1.0
    assert res["evidence_recall_at_k"] == 1.0
    assert res["page_range_accuracy_at_k"] == 1.0
    assert res["returned"][0]["page_range_matched"] is True
    # 证据集直到 rank=3 才完整集齐，MRR 必须为 1/3 而非首块 rank=1
    assert res["mrr"] == round(1.0 / 3.0, 4)


def test_scale_ingest_assertion_rejects_failed_or_missing_docs() -> None:
    good_docs = [SimpleNamespace(filename=f"d{i}.md", status="ready", error_message="", parent_chunk_count=2, child_chunk_count=5) for i in range(3)]
    good_shadow = [SimpleNamespace(filename="shadow.md", status="ready", error_message="")]
    good_stats = {"visible_doc_count": 3, "visible_published_wiki_count": 5}
    _assert_scale_ingest_complete(good_docs, good_shadow, 3, 5, good_stats)

    # 1. 存在 failed 文档必须中止跑分
    bad_docs = list(good_docs[:2]) + [
        SimpleNamespace(filename="broken.md", status="failed", error_message="UniqueViolationError", parent_chunk_count=0, child_chunk_count=0)
    ]
    with pytest.raises(RuntimeError, match="未就绪/失败文档"):
        _assert_scale_ingest_complete(bad_docs, good_shadow, 3, 5, good_stats)

    # 2. 文档数量或可见池数量不足必须中止跑分
    with pytest.raises(RuntimeError, match="文档数量不符"):
        _assert_scale_ingest_complete(good_docs[:2], good_shadow, 3, 5, {"visible_doc_count": 2, "visible_published_wiki_count": 5})

    # 3. 零分片文档必须中止跑分
    zero_chunk_docs = list(good_docs[:2]) + [
        SimpleNamespace(filename="empty.md", status="ready", error_message="", parent_chunk_count=1, child_chunk_count=0)
    ]
    with pytest.raises(RuntimeError, match="零分片文档"):
        _assert_scale_ingest_complete(zero_chunk_docs, good_shadow, 3, 5, good_stats)


@pytest.mark.asyncio
async def test_scale_concurrency_tier_records_errors_and_preserves_full_denominator() -> None:
    assert parse_concurrency_levels("1,4,8", 8) == [1, 4, 8]
    assert parse_concurrency_levels("", 4) == [4]
    with pytest.raises(ValueError):
        parse_concurrency_levels("1,0,4", 4)

    cases = [
        ScaleStressCase(
            id="c-ans-ok",
            category="real_long_md",
            query="Q1",
            expected_sources=[ScaleExpectedSource(source_type="document", doc_name="ok.md", evidence_quotes=["E1"])],
        ),
        ScaleStressCase(
            id="c-ans-fail",
            category="real_long_md",
            query="Q2_BOOM",
            expected_sources=[ScaleExpectedSource(source_type="document", doc_name="ok.md", evidence_quotes=["E2"])],
        ),
        ScaleStressCase(
            id="c-unans-fail",
            category="unanswerable",
            query="Q3_BOOM",
            unanswerable=True,
        ),
    ]

    class _StubKnowledge:
        async def search_knowledge_bases(self, tenant_id: int, user_id: int, kb_ids: list[int] | None, req: SearchRequest) -> SearchResult:
            if "BOOM" in req.query:
                raise RuntimeError(f"simulated failure for {req.query}")
            block = ContextBlock(
                citation=Citation(index=1, kb_id=1, kb_name="k", doc_id=1, doc_name="ok.md", page_num=1, score=0.9),
                content="E1 内容",
            )
            return SearchResult(contexts=[block], citations=[block.citation])

    svc = EvalService(None, None, _StubKnowledge(), None, None)  # type: ignore[arg-type]
    summary, rows = await svc._run_scale_concurrency_tier(
        tenant_id=1,
        user_id=1,
        cases=cases,
        concurrency=2,
        total_rounds=1,
        top_k=5,
    )
    # 不得静默吞错，不得漏计分母，失败的无答案题不得误计为拒答成功
    assert summary["completed_cleanly"] is False
    assert summary["total_cases"] == 3
    assert summary["answerable_cases"] == 2
    assert summary["unanswerable_cases"] == 1
    assert summary["failure_count"] == 2
    assert summary["success_count"] == 1
    assert summary["failure_rate"] == round(2 / 3, 6)
    assert len(summary["error_samples"]) == 2
    assert set(summary["failed_case_ids"]) == {"c-ans-fail", "c-unans-fail"}
    assert summary["source_recall_at_k"] == 0.5
    assert summary["evidence_recall_at_k"] == 0.5
    assert summary["unanswerable_false_recall_rate"] == 1.0
    assert len(rows) == 3


@pytest.mark.asyncio
async def test_scale_stress_single_ingest_multi_concurrency_tiers_e2e(
    client: httpx.AsyncClient,
) -> None:
    # 端到端验证：一次入库后按 [1, 4] 两档并发分别输出指标与明细，且全部文档 ready、无报错、清理干净
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    report = await container.eval_service.run_scale_stress_benchmark(
        synthetic_docs=4,
        sections_per_doc=4,
        synthetic_wiki_pages=4,
        concurrency_levels=[1, 4],
        rounds=1,
        top_k=5,
        ingest_concurrency=2,
        keep_tenant=False,
    )
    assert report["config"]["concurrency_levels"] == [1, 4]
    assert report["corpus_integrity"]["failed_pool_docs"] == 0
    assert report["corpus_integrity"]["ready_pool_docs_verified"] == 11 + 5 + 4
    assert report["candidate_pool_verified"]["visible_doc_count"] == 20
    assert set(report["concurrency_summary"].keys()) == {"1", "4"}
    assert len(report["concurrency_runs"]) == 2
    for run in report["concurrency_runs"]:
        m = run["metrics"]
        assert m["completed_cleanly"] is True
        assert m["failure_count"] == 0
        assert m["total_cases"] == 24
        assert m["unanswerable_false_recall_rate"] == 0.0
        assert m["canary_leak_count"] == 0
        assert m["deep_pdf_page_range_accuracy_at_k"] == 1.0
        assert m["evidence_recall_at_k"] >= 0.90
    serial_run, parallel_run = report["concurrency_runs"]
    assert [row["returned"] for row in serial_run["case_results"]] == [
        row["returned"] for row in parallel_run["case_results"]
    ]

