import asyncio
from pathlib import Path
import re

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.common.snowflake import next_id
from app.common.text import (
    canonicalize_ascii_token,
    expand_stem_tokens,
    extract_content_features,
    extract_keyword_query_terms,
    extract_latin_word_bigrams,
    search_terms,
    search_text,
)
from app.core.eval.scale_stress import build_scale_stress_cases
from app.core.rag.retrieval import wiki
from app.core.rag.retrieval.engine import RetrievalEngine
from app.core.rag.retrieval.fusion import KBWeightConfig
from app.core.rag.retrieval.sufficiency import assess_candidate_sufficiency, prepare_sufficiency_query
from app.core.rag.types import ChunkHit, ParentChunkRecord, SearchRequest, WikiPageRecord
from app.infra.llm.embedding import LocalHashEmbedder
from app.infra.llm.rerank import LocalFeatureReranker
from app.modules.knowledge.models import DocumentChunk
from app.modules.knowledge.repository import SQLRepository


def test_ascii_stems_count_each_word_once_and_keep_versions() -> None:
    words = "CLs practices guidelines characterizes analyzes classes policies buzzes echoes status analysis"
    stems = {
        "cl", "practice", "guideline", "characterize", "analyze", "class",
        "policy", "buzz", "echo", "status", "analysis",
    }
    assert {canonicalize_ascii_token(word) for word in words.split()} == stems
    assert expand_stem_tokens(words.lower().split()) == set(words.lower().split()) | stems
    content, specific, _ = extract_content_features(f"{words} {' '.join(stems)} was V3.1")
    assert content == stems | {"v3", "1", "3.1"}
    assert specific == content - {"1"}


def test_keyword_query_uses_indexed_raw_terms_without_noise() -> None:
    query = "请问 HorizonStream、RateLimit 和 SEC99-BP09 的默认检查点、背压水位分别是什么？ CLs guidelines"
    terms = extract_keyword_query_terms(query)
    words, bigrams = search_terms(query)
    assert terms[:4] == ["horizonstream", "ratelimit", "sec99", "bp09"]
    assert {"检查点", "背压", "水位", "cls", "guidelines"} <= set(terms)
    assert not set(terms) & {"请问", "分别", "是什么", "什么", "的默", "位分", "cl", "guideline"}
    assert set(terms) <= set(words + bigrams)
    assert len(terms) <= 14
    assert all(re.fullmatch(r"[0-9a-z\u4e00-\u9fff]+", token) for token in terms)
    assert extract_keyword_query_terms(query, max_terms=2) == terms[:2]
    assert extract_keyword_query_terms("锂") == ["锂"]
    assert extract_keyword_query_terms("?!") == []


@pytest.mark.asyncio
async def test_english_phrase_rerank_remains_stable_under_concurrency() -> None:
    assert extract_latin_word_bigrams("Small CLs, code review in practice.\nStatus") == {"small cl", "code review"}
    reranker = LocalFeatureReranker()
    docs = ["Small CLs follow review policy.", "CLs follow the small review policy."] * 4
    query = "What review policy applies to small CLs?"
    results = await asyncio.gather(*(reranker.rerank(query, docs) for _ in range(4)))
    assert results[0][0].score > results[0][1].score
    assert all(result == results[0] for result in results)
    [single] = await reranker.rerank("queues", ["queue management"])
    assert single.score == pytest.approx(0.86)


@pytest.mark.asyncio
async def test_small_cl_evidence_passes_rerank_threshold() -> None:
    fixture = Path(__file__).resolve().parents[1] / "testdata/enterprise_large/11-google-engineering-code-review-practices.md"
    _, _, remainder = fixture.read_text(encoding="utf-8").partition("## What is Small?")
    section = remainder.partition("\n## ")[0]
    assert "self-contained" in section
    query = next(case.query for case in build_scale_stress_cases() if case.id == "ss-md-04")
    docs = [f"# Small CLs > ## What is Small?\n{section}", "# Review Policy\nAll reviews are routed for sign-off."]
    evidence, unrelated = await LocalFeatureReranker().rerank(query, docs)
    assert evidence.score >= 0.05 > unrelated.score


@pytest.mark.asyncio
async def test_rerank_keeps_evidence_from_the_keyword_tail() -> None:
    # 1. 构造仅在关键词通道末尾返回的正文证据，使其 RRF 排名低于原截断位置
    def make_hit(chunk_id: int, content: str, score: float) -> ChunkHit:
        return ChunkHit(
            chunk_id=chunk_id, kb_id=1, doc_id=chunk_id, parent_chunk_id=0,
            content=content, heading_path="", page_num=1, start_offset=0, end_offset=len(content), score=score,
        )

    vector_hits = [make_hit(i, "Facility opening hours and parking policies.", 0.9) for i in range(1, 31)]
    keyword_hits = [make_hit(i, "Calibration records are archived quarterly.", 0.7) for i in range(31, 38)]
    evidence = make_hit(38, "The synchrotron calibration interval is 28 days.", 0.3)
    keyword_hits.append(evidence)

    class InMemoryStore:
        async def vector_search(
            self, tenant_id: int, user_id: int, kb_ids: list[int], vector: list[float], limit: int
        ) -> list[ChunkHit]:
            return vector_hits[:limit]

        async def keyword_search(
            self, tenant_id: int, user_id: int, kb_ids: list[int], query_text: str, limit: int
        ) -> list[ChunkHit]:
            return keyword_hits[:limit]

        async def find_parents_by_ids(
            self, tenant_id: int, user_id: int, kb_ids: list[int], parent_ids: list[int]
        ) -> list[ParentChunkRecord]:
            return []

        async def find_doc_names_by_ids(self, tenant_id: int, doc_ids: list[int]) -> dict[int, str]:
            return {}

    # 2. 使用真实融合、重排与充分性校验确认正文证据能从 RRF 后位进入首个引用
    result = await RetrievalEngine(InMemoryStore()).search(
        tenant_id=1,
        user_id=1,
        kb_configs={1: KBWeightConfig(1, 0.65, 0.35, True, 5, 0.05, "local", "Lab")},
        req=SearchRequest(query="What is the synchrotron calibration interval?", top_k=5),
        embedder_by_model={"local": LocalHashEmbedder()},
        reranker=LocalFeatureReranker(),
    )
    assert result.trace.rrf_hits[37].chunk_id == evidence.chunk_id
    assert result.trace.rerank_changes[0].chunk_id == evidence.chunk_id
    assert result.citations[0].chunk_id == evidence.chunk_id


def test_single_term_clause_cannot_bypass_explicit_entity_check() -> None:
    prepared = prepare_sufficiency_query(["For CAL41-BP07 shutter recovery, what is the mandatory refresh cadence?"])

    unrelated = assess_candidate_sufficiency(prepared, "The facility uses mandatory controls for staff access.", 0.21)
    assert not unrelated.sufficient

    evidence = assess_candidate_sufficiency(prepared, "The refresh cadence is every seven days.", 0.21)
    assert evidence.sufficient


def test_wiki_single_kb_idf_is_precomputed_and_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    shared = {"kb_id": 1, "folder_path": "", "summary": ""}
    pages = [
        WikiPageRecord(id=1, slug="reactor", title="Photonic reactor", content="Photonic reactor warmup takes 20 seconds.", **shared),
        WikiPageRecord(id=2, slug="thermal", title="Thermal sensor", content="Thermal sensor uses photonic calibration.", **shared),
        WikiPageRecord(id=3, slug="draft", title="Draft calibration", content="Photonic draft canary.", status="draft", **shared),
    ]
    index = wiki.build_kb_wiki_index(tenant_id=9, kb_id=1, pages=pages)
    assert index.page_count == 2
    assert index.single_kb_idf["reactor"] > index.single_kb_idf["photonic"]
    assert "canary" not in index.single_kb_idf
    args = {"queries": ["Photonic reactor warmup"], "pages": pages, "kb_names": {1: "Lab"}, "top_k": 3}
    expected = wiki.search_and_expand_wiki(**args)

    def unexpected_idf_merge(*args: object) -> None:
        pytest.fail("单库检索应直接复用预计算 IDF")

    monkeypatch.setattr(wiki, "_merge_idf_from_indexes", unexpected_idf_merge)
    actual = wiki.search_and_expand_wiki(**args, kb_indexes={1: index})
    assert actual == expected
    assert actual[1][0]["slug"] == "reactor"


@pytest.mark.asyncio
async def test_pgvector_local_settings_tie_sort_and_scope(client: httpx.AsyncClient) -> None:
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    repo = SQLRepository()
    tenant_id, other_tenant_id, kb_id, user_id = next_id(), next_id(), next_id(), next_id()
    first_id, second_id = next_id(), next_id()
    vector = [1.0] + [0.0] * 383
    common = dict(kb_id=kb_id, chunk_type="child", content="Reactor calibration", chunk_index=0, embedding=vector)
    chunks = [
        DocumentChunk(id=second_id, tenant_id=tenant_id, doc_id=next_id(), **common),
        DocumentChunk(id=first_id, tenant_id=tenant_id, doc_id=next_id(), metadata_={"doc_name": "Reactor.pdf"}, **common),
        DocumentChunk(id=next_id(), tenant_id=other_tenant_id, doc_id=next_id(), **common),
        DocumentChunk(id=next_id(), tenant_id=tenant_id, doc_id=next_id(), visibility="private", owner_user_id=next_id(), **common),
    ]
    hnsw_settings = text("SELECT current_setting('hnsw.ef_search'), current_setting('hnsw.iterative_scan')")
    async with container.engine.connect() as connection, AsyncSession(bind=connection) as session:
        # 1. 记录同一物理连接的参数基线，并用真实仓储写入可见与不可见的同分向量
        await session.execute(text("SELECT '[1,0]'::vector <=> '[1,0]'::vector"))
        default_settings = (await session.execute(hnsw_settings)).one()
        await repo.ensure_tenant_chunk_partition(session, tenant_id)
        await repo.ensure_tenant_chunk_partition(session, other_tenant_id)
        await repo.insert_chunks(session, [(chunk, search_text(chunk.content)) for chunk in chunks])
        assert await repo.vector_search(session, tenant_id, user_id, [], vector, 30) == []
        assert (await session.execute(hnsw_settings)).one() == default_settings

        # 2. 检查每档 ef_search，结果按 ID 打破同分且始终遵守权限过滤
        for limit, expected_ef in [(30, "120"), (40, "160"), (100, "256")]:
            hits = await repo.vector_search(session, tenant_id, user_id, [kb_id], vector, limit)
            assert [(hit.chunk_id, hit.doc_name) for hit in hits] == [(first_id, "Reactor.pdf"), (second_id, "")]
            assert (await session.execute(hnsw_settings)).one() == (expected_ef, "strict_order")
        keyword_hits = await repo.keyword_search(session, tenant_id, user_id, [kb_id], "What is reactor calibration?", 30)
        assert [(hit.chunk_id, hit.doc_name) for hit in keyword_hits] == [(first_id, "Reactor.pdf"), (second_id, "")]

        # 3. 回滚测试数据后复查事务局部参数已恢复
        await session.rollback()
        assert (await session.execute(hnsw_settings)).one() == default_settings


@pytest.mark.asyncio
async def test_keyword_rank_normalizes_document_length(client: httpx.AsyncClient) -> None:
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    repo = SQLRepository()
    tenant_id, kb_id, user_id = next_id(), next_id(), next_id()
    common = dict(tenant_id=tenant_id, kb_id=kb_id, chunk_type="child", chunk_index=0)
    noisy = DocumentChunk(
        id=next_id(), doc_id=next_id(), content="Reactor calibration. " * 2 + "unrelated " * 80, **common,
    )
    relevant = DocumentChunk(id=next_id(), doc_id=next_id(), content="Reactor calibration.", **common)
    async with container.session_factory() as session:
        await repo.ensure_tenant_chunk_partition(session, tenant_id)
        await repo.insert_chunks(session, [(chunk, search_text(chunk.content)) for chunk in (noisy, relevant)])
        hits = await repo.keyword_search(session, tenant_id, user_id, [kb_id], "Reactor calibration", 2)
        assert [hit.chunk_id for hit in hits] == [relevant.id, noisy.id]
        assert hits[0].score > hits[1].score
