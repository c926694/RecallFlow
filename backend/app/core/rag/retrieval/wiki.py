from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import math
import re
import threading
import time
from typing import Any

from app.common.text import (
    GENERIC_DOMAIN_TERMS,
    extract_content_features,
    extract_distinctive_identifiers,
    extract_version_tokens,
    normalize_whitespace,
    truncate_chars,
)
from app.core.agent.types import Citation
from app.core.rag.retrieval.sufficiency import (
    PreparedSufficiencyClause,
    PreparedSufficiencyQuery,
    assess_candidate_sufficiency,
    prepare_sufficiency_query,
)
from app.core.rag.types import ContextBlock, WikiPageRecord

_LINK_TAG_RE = re.compile(r"\[\[([^\[\]|\r\n]+)(?:\|([^\[\]\r\n]+))?\]\]")
_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9\-_]+")
_SENTENCE_BREAK_RE = re.compile(r"[\n。！？!?；;]+")


@dataclass(slots=True)
class PreparedWikiQuery:
    sufficiency: PreparedSufficiencyQuery
    raw_features: tuple[tuple[frozenset[str], frozenset[str], frozenset[str]], ...]
    snippet_terms: tuple[str, ...]


@dataclass(slots=True)
class IndexedWikiPage:
    page: WikiPageRecord
    title_norm: str
    summary_norm: str
    body_norm: str
    title_terms: frozenset[str]
    title_bi: frozenset[str]
    summary_terms: frozenset[str]
    body_terms: frozenset[str]
    body_bi: frozenset[str]
    corpus_terms: frozenset[str]
    version_tokens: frozenset[str]
    header_version_tokens: frozenset[str]
    distinctive_ids: frozenset[str]
    slug_clean: str
    slug_parts: tuple[str, ...]
    slug_pattern: re.Pattern[str] | None
    link_contexts: dict[str, tuple[frozenset[str], frozenset[str]]]


@dataclass(slots=True)
class KBWikiIndex:
    tenant_id: int
    kb_id: int
    signature: tuple[Any, ...]
    pages: tuple[IndexedWikiPage, ...]
    pages_by_slug: dict[str, IndexedWikiPage]
    backlinks_by_slug: dict[str, tuple[IndexedWikiPage, ...]]
    doc_freq: dict[str, int]
    page_count: int
    single_kb_idf: dict[str, float]
    single_kb_default_idf: float


@dataclass(slots=True)
class _WikiCacheEntry:
    index: KBWikiIndex
    cached_at: float


class WikiIndexCache:
    # 有界 LRU 缓存：严格按 (tenant_id, kb_id) 隔离，按条目数、总页面数与 TTL 三重上限控制内存
    def __init__(
        self,
        max_entries: int = 128,
        max_total_pages: int = 8000,
        ttl_seconds: float = 300.0,
    ) -> None:
        self._max_entries = max(1, max_entries)
        self._max_total_pages = max(1, max_total_pages)
        self._ttl_seconds = max(1.0, ttl_seconds)
        self._entries: OrderedDict[tuple[int, int], _WikiCacheEntry] = OrderedDict()
        self._total_pages = 0
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._invalidations = 0

    def get(
        self,
        tenant_id: int,
        kb_id: int,
        expected_signature: tuple[Any, ...] | None = None,
    ) -> KBWikiIndex | None:
        key = (tenant_id, kb_id)
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            if (now - entry.cached_at) > self._ttl_seconds:
                self._remove_locked(key)
                self._misses += 1
                return None
            if expected_signature is not None and entry.index.signature != expected_signature:
                self._remove_locked(key)
                self._invalidations += 1
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return entry.index

    def put(self, tenant_id: int, kb_id: int, index: KBWikiIndex) -> None:
        if index.tenant_id != tenant_id or index.kb_id != kb_id:
            raise ValueError("KBWikiIndex 的租户或知识库标识与缓存键不一致")
        if index.page_count > self._max_total_pages:
            return
        key = (tenant_id, kb_id)
        now = time.monotonic()
        with self._lock:
            if key in self._entries:
                self._remove_locked(key)
            self._entries[key] = _WikiCacheEntry(index=index, cached_at=now)
            self._total_pages += index.page_count
            self._entries.move_to_end(key)
            while (
                len(self._entries) > self._max_entries or self._total_pages > self._max_total_pages
            ) and self._entries:
                old_key, old_entry = self._entries.popitem(last=False)
                self._total_pages -= old_entry.index.page_count
                self._evictions += 1

    def invalidate(self, tenant_id: int, kb_id: int) -> None:
        key = (tenant_id, kb_id)
        with self._lock:
            if key in self._entries:
                self._remove_locked(key)
                self._invalidations += 1

    def invalidate_tenant(self, tenant_id: int) -> None:
        with self._lock:
            keys = [k for k in self._entries if k[0] == tenant_id]
            for key in keys:
                self._remove_locked(key)
                self._invalidations += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_pages = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "total_pages": self._total_pages,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "invalidations": self._invalidations,
            }

    def _remove_locked(self, key: tuple[int, int]) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self._total_pages = max(0, self._total_pages - old.index.page_count)


def _extract_page_link_contexts(content: str) -> dict[str, tuple[frozenset[str], frozenset[str]]]:
    if not content or "[[" not in content:
        return {}
    segments_by_target: dict[str, list[str]] = {}
    for seg in _SENTENCE_BREAK_RE.split(content):
        if "[[" not in seg:
            continue
        for match in _LINK_TAG_RE.finditer(seg):
            raw_slug = match.group(1).strip().lower().replace(" ", "-")
            raw_slug = _SLUG_CLEAN_RE.sub("", raw_slug).strip("-_")
            if not raw_slug:
                continue
            alias = (match.group(2) or "").strip()
            segments_by_target.setdefault(raw_slug, []).append(f"{seg} {alias}" if alias else seg)

    result: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
    for target_slug, segments in segments_by_target.items():
        ctx_terms, _, ctx_bi = extract_content_features(" ".join(segments))
        result[target_slug] = (frozenset(ctx_terms), frozenset(ctx_bi))
    return result


def index_wiki_page(page: WikiPageRecord) -> IndexedWikiPage:
    header_raw = f"{page.title} {page.folder_path}"
    full_raw = f"{page.title} {page.folder_path} {page.summary} {page.content}"
    slug_spaced = page.slug.replace("-", " ")

    title_norm = normalize_whitespace(header_raw).lower()
    summary_norm = normalize_whitespace(page.summary).lower()
    body_norm = normalize_whitespace(full_raw).lower()

    title_terms, _, title_bi = extract_content_features(f"{page.title} {slug_spaced}")
    summary_terms, _, _ = extract_content_features(page.summary) if page.summary.strip() else (set(), set(), set())
    body_terms, _, body_bi = extract_content_features(f"{full_raw} {slug_spaced}")
    corpus_terms = body_terms | title_terms

    version_tokens = frozenset(extract_version_tokens(full_raw))
    header_version_tokens = frozenset(extract_version_tokens(f"{page.title} {page.slug}"))
    all_ids, _ = extract_distinctive_identifiers(f"{full_raw} {page.slug}")
    distinctive_ids = frozenset(all_ids | body_terms)

    slug_clean = page.slug.strip().lower()
    slug_parts = tuple(p for p in re.split(r"[-_]+", slug_clean) if len(p) >= 3)
    slug_pattern = (
        re.compile(rf"(?<![a-z0-9]){re.escape(slug_clean)}(?![a-z0-9])")
        if len(slug_clean) >= 4
        else None
    )

    return IndexedWikiPage(
        page=page,
        title_norm=title_norm,
        summary_norm=summary_norm,
        body_norm=body_norm,
        title_terms=frozenset(title_terms),
        title_bi=frozenset(title_bi),
        summary_terms=frozenset(summary_terms),
        body_terms=frozenset(body_terms),
        body_bi=frozenset(body_bi),
        corpus_terms=frozenset(corpus_terms),
        version_tokens=version_tokens,
        header_version_tokens=header_version_tokens,
        distinctive_ids=distinctive_ids,
        slug_clean=slug_clean,
        slug_parts=slug_parts,
        slug_pattern=slug_pattern,
        link_contexts=_extract_page_link_contexts(page.content),
    )


def build_kb_wiki_index(
    tenant_id: int,
    kb_id: int,
    pages: Sequence[WikiPageRecord],
    signature: tuple[Any, ...] = (),
) -> KBWikiIndex:
    # 1. 严格限定仅索引指定知识库的已发布页面，构建单库特征、词频与双向链接反查表
    indexed_pages: list[IndexedWikiPage] = []
    pages_by_slug: dict[str, IndexedWikiPage] = {}
    doc_freq: dict[str, int] = {}

    for page in pages:
        if page.status != "published" or page.kb_id != kb_id:
            continue
        item = index_wiki_page(page)
        indexed_pages.append(item)
        pages_by_slug[page.slug] = item
        for term in item.corpus_terms:
            doc_freq[term] = doc_freq.get(term, 0) + 1

    # 2. 预计算同库反向链接索引（仅限同知识库已发布页面之间）
    backlinks_mut: dict[str, list[IndexedWikiPage]] = {}
    for item in indexed_pages:
        for target_slug in item.page.outbound_links:
            if target_slug and target_slug != item.page.slug and target_slug in pages_by_slug:
                backlinks_mut.setdefault(target_slug, []).append(item)
    backlinks_by_slug = {slug: tuple(srcs) for slug, srcs in backlinks_mut.items()}

    # 3. 预计算单库 IDF，查询只覆盖一个知识库时可直接复用
    page_count = len(indexed_pages)
    idf_map, default_idf = _build_idf(doc_freq, page_count)
    return KBWikiIndex(
        tenant_id=tenant_id,
        kb_id=kb_id,
        signature=signature,
        pages=tuple(indexed_pages),
        pages_by_slug=pages_by_slug,
        backlinks_by_slug=backlinks_by_slug,
        doc_freq=doc_freq,
        page_count=page_count,
        single_kb_idf=idf_map,
        single_kb_default_idf=default_idf,
    )


def prepare_wiki_query(queries: Sequence[str]) -> PreparedWikiQuery:
    sufficiency = prepare_sufficiency_query(queries)
    raw_features: list[tuple[frozenset[str], frozenset[str], frozenset[str]]] = []
    snippet_terms: set[str] = set()
    for raw_q in sufficiency.raw_queries:
        qt, qs, qbi = extract_content_features(raw_q)
        qt_f = frozenset(qt)
        qs_f = frozenset(qs)
        qbi_f = frozenset(qbi)
        raw_features.append((qt_f, qs_f, qbi_f))
        snippet_terms.update(qs_f or qt_f)
    return PreparedWikiQuery(
        sufficiency=sufficiency,
        raw_features=tuple(raw_features),
        snippet_terms=tuple(sorted(snippet_terms)),
    )


def _build_idf(doc_freq: dict[str, int], page_count: int) -> tuple[dict[str, float], float]:
    n_docs = max(1, page_count)
    idf_map = {
        term: math.log(1.0 + (n_docs + 1.0) / (count + 0.5))
        for term, count in doc_freq.items()
    }
    return idf_map, math.log(2.0 + max(1, len(idf_map)))


def _merge_idf_from_indexes(indexes: Sequence[KBWikiIndex]) -> tuple[dict[str, float], float]:
    merged_df: dict[str, int] = {}
    for idx in indexes:
        for term, cnt in idx.doc_freq.items():
            merged_df[term] = merged_df.get(term, 0) + cnt
    return _build_idf(merged_df, sum(idx.page_count for idx in indexes))


def _weighted_coverage(
    query_terms: frozenset[str],
    target_terms: frozenset[str],
    idf_map: dict[str, float],
    default_idf: float,
) -> float:
    if not query_terms:
        return 0.0
    total_w = 0.0
    hit_w = 0.0
    for term in query_terms:
        base_idf = idf_map.get(term, default_idf)
        len_boost = 1.25 if len(term) >= 3 else 1.0
        gen_factor = 0.55 if term in GENERIC_DOMAIN_TERMS else 1.0
        w = base_idf * len_boost * gen_factor
        total_w += w
        if term in target_terms:
            hit_w += w
    return (hit_w / total_w) if total_w > 0 else 0.0


def _set_coverage(query_feats: frozenset[str], target_feats: frozenset[str]) -> float:
    if not query_feats:
        return 0.0
    hits = sum(1 for item in query_feats if item in target_feats)
    return hits / len(query_feats)


def _slug_matches_query(indexed: IndexedWikiPage, q_norm: str) -> bool:
    if indexed.slug_pattern is None:
        return False
    if indexed.slug_pattern.search(q_norm) is not None:
        return True
    return len(indexed.slug_parts) >= 2 and all(p in q_norm for p in indexed.slug_parts)


def _score_indexed_wiki_page(
    prepared: PreparedWikiQuery,
    indexed: IndexedWikiPage,
    idf_map: dict[str, float],
    default_idf: float,
) -> float:
    best_score = 0.0
    for clause in prepared.sufficiency.clauses:
        score = _score_clause_on_indexed_page(clause, indexed, idf_map, default_idf)
        if score > best_score:
            best_score = score

    if best_score <= 0.0:
        return 0.0

    # 对直达 Wiki 种子执行通用证据充分性校验，区分实体/版本不匹配与正常跨源问题
    assessment = assess_candidate_sufficiency(
        prepared=prepared.sufficiency,
        candidate_text="",
        score=best_score,
        precomputed_norm=indexed.body_norm,
        precomputed_terms=indexed.body_terms,
        precomputed_bigrams=indexed.body_bi,
        precomputed_versions=indexed.version_tokens,
        precomputed_header_versions=indexed.header_version_tokens,
        precomputed_ids=indexed.distinctive_ids,
    )
    if not assessment.sufficient:
        best_score *= assessment.score_factor
    return round(min(1.0, best_score), 4)


def _score_clause_on_indexed_page(
    clause: PreparedSufficiencyClause,
    indexed: IndexedWikiPage,
    idf_map: dict[str, float],
    default_idf: float,
) -> float:
    if not clause.content_terms and not clause.char_bigrams:
        return 0.0

    body_cov = _weighted_coverage(clause.content_terms, indexed.body_terms, idf_map, default_idf)
    bi_cov = _set_coverage(clause.char_bigrams, indexed.body_bi)
    title_cov = _weighted_coverage(clause.content_terms, indexed.title_terms, idf_map, default_idf)
    title_bi_cov = _set_coverage(clause.char_bigrams, indexed.title_bi)
    summary_cov = (
        _weighted_coverage(clause.content_terms, indexed.summary_terms, idf_map, default_idf)
        if indexed.summary_terms
        else 0.0
    )

    score = (
        0.44 * body_cov
        + 0.18 * bi_cov
        + 0.24 * title_cov
        + 0.08 * title_bi_cov
        + 0.06 * summary_cov
    )
    q_norm = clause.q_norm
    if (len(q_norm) >= 2 and q_norm in indexed.title_norm) or _slug_matches_query(indexed, q_norm):
        score += 0.24
    elif len(q_norm) >= 3 and (q_norm in indexed.summary_norm or q_norm in indexed.body_norm):
        score += 0.14

    if len(clause.substantive_terms) >= 2:
        specific_hits = len(clause.substantive_terms & indexed.body_terms)
        specific_cov = _weighted_coverage(clause.substantive_terms, indexed.body_terms, idf_map, default_idf)
        specific_bi_cov = (
            _set_coverage(clause.specific_bigrams, indexed.body_bi) if clause.specific_bigrams else specific_cov
        )
        if specific_hits == 0 and specific_bi_cov < 0.20:
            score *= 0.12
        elif specific_hits == 1 and len(clause.substantive_terms) >= 4 and specific_cov < 0.24 and title_cov < 0.25:
            score *= 0.42

    return min(1.0, score * clause.scale)


def _score_link_context_affinity(
    prepared: PreparedWikiQuery,
    source_indexed: IndexedWikiPage,
    target_slug: str,
    idf_map: dict[str, float],
    default_idf: float,
) -> float:
    ctx = source_indexed.link_contexts.get(target_slug.strip().lower())
    if ctx is None:
        return 0.0
    ctx_terms, ctx_bi = ctx
    best = 0.0
    for q_terms, q_specific, q_bi in prepared.raw_features:
        active_q = q_specific or q_terms
        term_aff = _weighted_coverage(active_q, ctx_terms, idf_map, default_idf)
        bi_aff = _set_coverage(q_bi, ctx_bi)
        cand = 0.7 * term_aff + 0.3 * bi_aff
        if cand > best:
            best = cand
    return min(1.0, best)


def _extract_best_wiki_snippet(
    snippet_terms: tuple[str, ...],
    page: WikiPageRecord,
    full_content: str,
    max_chars: int = 320,
) -> tuple[str, int, int]:
    body = page.content or ""
    if not body.strip():
        return truncate_chars(full_content, max_chars), 0, 0
    if len(body) <= max_chars:
        return truncate_chars(full_content, max_chars), 0, len(body)

    body_low = body.lower()
    best_pos = 0
    best_hits = -1
    step = max(40, max_chars // 3)
    for start in range(0, max(1, len(body) - max_chars // 2), step):
        window = body_low[start : start + max_chars]
        hits = sum(1 for t in snippet_terms if t in window)
        if hits > best_hits:
            best_hits = hits
            best_pos = start

    if best_hits <= 0:
        return truncate_chars(full_content, max_chars), 0, min(len(body), max_chars)

    end_pos = min(len(body), best_pos + max_chars)
    excerpt = normalize_whitespace(body[best_pos:end_pos])
    prefix = f"{page.title} ({page.slug}): "
    return truncate_chars(prefix + excerpt, max_chars), best_pos, end_pos


def _build_wiki_block(
    page: WikiPageRecord,
    kb_name: str,
    score: float,
    snippet_terms: tuple[str, ...] = (),
    linked_from_slug: str = "",
    link_direction: str = "",
) -> ContextBlock:
    heading = f"wiki/{page.folder_path}/{page.slug}" if page.folder_path else f"wiki/{page.slug}"
    header = f"# {page.title} (slug={page.slug}, v{page.version})"
    if linked_from_slug:
        dir_label = "反向链接" if link_direction == "inbound" else "出站链接"
        header += f" [同库双链扩展自 [[{linked_from_slug}]] · {dir_label}]"
    parts = [header]
    if page.summary.strip():
        parts.append(f"摘要：{page.summary.strip()}")
    if page.content.strip():
        parts.append(page.content.strip())
    full_content = "\n".join(parts)
    snippet, start_off, end_off = _extract_best_wiki_snippet(snippet_terms, page, full_content, max_chars=320)

    cit = Citation(
        index=0,
        kb_id=page.kb_id,
        kb_name=kb_name,
        doc_id=page.id,
        doc_name=f"Wiki: {page.title}",
        chunk_id=0,
        page_num=1,
        heading_path=heading,
        start_offset=start_off,
        end_offset=end_off,
        snippet=snippet,
        score=round(score, 4),
        source_type="wiki",
        wiki_slug=page.slug,
        linked_from_slug=linked_from_slug,
        link_direction=link_direction,
        wiki_version=page.version,
        source_doc_ids=list(page.source_doc_ids),
    )
    return ContextBlock(citation=cit, content=full_content)


def search_and_expand_wiki(
    queries: Sequence[str],
    pages: Sequence[WikiPageRecord],
    kb_names: dict[int, str],
    top_k: int,
    expand_links: bool = True,
    max_neighbors: int = 3,
    score_threshold: float = 0.25,
    min_expand_seed_score: float = 0.35,
    kb_indexes: dict[int, KBWikiIndex] | None = None,
) -> tuple[list[ContextBlock], list[dict[str, Any]], list[dict[str, Any]]]:
    # 1. 预计算查询分句与特征，并复用或构建单库级已发布页面特征与双链索引
    clean_queries = [q.strip() for q in queries if q and q.strip()]
    if not clean_queries or not kb_names:
        return [], [], []

    active_indexes: dict[int, KBWikiIndex] = {}
    if kb_indexes is not None:
        for kb_id, idx in kb_indexes.items():
            if kb_id in kb_names and idx.kb_id == kb_id and idx.page_count > 0:
                active_indexes[kb_id] = idx
    else:
        grouped_pages: dict[int, list[WikiPageRecord]] = {}
        for page in pages:
            if page.status == "published" and page.kb_id in kb_names:
                grouped_pages.setdefault(page.kb_id, []).append(page)
        for kb_id, kb_pages in grouped_pages.items():
            idx = build_kb_wiki_index(tenant_id=0, kb_id=kb_id, pages=kb_pages)
            if idx.page_count > 0:
                active_indexes[kb_id] = idx

    if not active_indexes:
        return [], [], []

    prepared = prepare_wiki_query(clean_queries)
    if len(active_indexes) == 1:
        index = next(iter(active_indexes.values()))
        idf_map, default_idf = index.single_kb_idf, index.single_kb_default_idf
    else:
        idf_map, default_idf = _merge_idf_from_indexes(tuple(active_indexes.values()))

    # 2. 仅在已授权知识库的已发布页面内执行相关性评分，严禁跨库或草稿泄漏
    direct_scores: dict[tuple[int, str], float] = {}
    scored: list[tuple[float, IndexedWikiPage]] = []
    for kb_id, idx in active_indexes.items():
        for indexed in idx.pages:
            if indexed.page.status != "published" or indexed.page.kb_id != kb_id:
                continue
            score = _score_indexed_wiki_page(prepared, indexed, idf_map, default_idf)
            direct_scores[(kb_id, indexed.page.slug)] = score
            if score >= score_threshold:
                scored.append((score, indexed))
    scored.sort(key=lambda item: (-item[0], item[1].page.kb_id, item[1].page.slug))

    seed_limit = max(1, min(top_k, 6))
    seeds = scored[:seed_limit]
    if not seeds:
        return [], [], []

    blocks: list[ContextBlock] = []
    direct_trace: list[dict[str, Any]] = []
    seed_keys: set[tuple[int, str]] = set()
    for score, indexed in seeds:
        page = indexed.page
        seed_keys.add((page.kb_id, page.slug))
        blocks.append(
            _build_wiki_block(
                page,
                kb_names[page.kb_id],
                score=score,
                snippet_terms=prepared.snippet_terms,
            )
        )
        direct_trace.append(
            {
                "kb_id": str(page.kb_id),
                "page_id": str(page.id),
                "slug": page.slug,
                "title": page.title,
                "version": page.version,
                "score": score,
            }
        )

    # 3. 复用单库预建双链索引，仅从高置信种子在同一知识库已发布边界内执行一跳扩展（出链 + 反链）
    expanded_trace: list[dict[str, Any]] = []
    if expand_links and max_neighbors > 0:
        best_neighbors: dict[tuple[int, str], tuple[float, WikiPageRecord, str, str]] = {}
        for seed_score, seed_indexed in seeds:
            if seed_score < min_expand_seed_score:
                continue
            seed = seed_indexed.page
            kb_idx = active_indexes.get(seed.kb_id)
            if kb_idx is None:
                continue

            # 出链一跳（严格限制在 seed.kb_id 且目标为已发布页面）
            for target_slug in seed.outbound_links:
                key = (seed.kb_id, target_slug)
                if key in seed_keys:
                    continue
                target_indexed = kb_idx.pages_by_slug.get(target_slug)
                if target_indexed is None or target_indexed.page.status != "published":
                    continue
                n_direct = direct_scores.get(key, 0.0)
                ctx_aff = _score_link_context_affinity(prepared, seed_indexed, target_slug, idf_map, default_idf)
                n_score = round(
                    min(0.92, max(seed_score * 0.68, 0.44 * seed_score + 0.48 * n_direct) + 0.14 * ctx_aff),
                    4,
                )
                prev = best_neighbors.get(key)
                if prev is None or n_score > prev[0]:
                    best_neighbors[key] = (n_score, target_indexed.page, seed.slug, "outbound")

            # 反链一跳（严格限制在 seed.kb_id 且来源为已发布页面）
            for src_indexed in kb_idx.backlinks_by_slug.get(seed.slug, ()):
                src_page = src_indexed.page
                if src_page.status != "published" or src_page.kb_id != seed.kb_id:
                    continue
                key = (seed.kb_id, src_page.slug)
                if key in seed_keys:
                    continue
                n_direct = direct_scores.get(key, 0.0)
                ctx_aff = _score_link_context_affinity(prepared, src_indexed, seed.slug, idf_map, default_idf)
                n_score = round(
                    min(0.90, max(seed_score * 0.64, 0.42 * seed_score + 0.48 * n_direct) + 0.14 * ctx_aff),
                    4,
                )
                prev = best_neighbors.get(key)
                if prev is None or n_score > prev[0]:
                    best_neighbors[key] = (n_score, src_page, seed.slug, "inbound")

        ranked_neighbors = sorted(
            best_neighbors.values(),
            key=lambda item: (-item[0], 0 if item[3] == "outbound" else 1, item[1].kb_id, item[1].slug),
        )[:max_neighbors]
        for n_score, n_page, from_slug, direction in ranked_neighbors:
            blocks.append(
                _build_wiki_block(
                    n_page,
                    kb_names[n_page.kb_id],
                    score=n_score,
                    snippet_terms=prepared.snippet_terms,
                    linked_from_slug=from_slug,
                    link_direction=direction,
                )
            )
            expanded_trace.append(
                {
                    "kb_id": str(n_page.kb_id),
                    "page_id": str(n_page.id),
                    "slug": n_page.slug,
                    "title": n_page.title,
                    "version": n_page.version,
                    "linked_from_slug": from_slug,
                    "direction": direction,
                    "score": n_score,
                }
            )

    return blocks, direct_trace, expanded_trace


def fuse_document_and_wiki_contexts(
    doc_blocks: Sequence[ContextBlock],
    wiki_blocks: Sequence[ContextBlock],
    top_k: int,
    min_complementary_score: float = 0.42,
    max_complementary_gap: float = 0.18,
) -> list[ContextBlock]:
    limit = max(1, top_k)
    if not wiki_blocks:
        final_docs = list(doc_blocks)[:limit]
        for idx, block in enumerate(final_docs, start=1):
            block.citation.index = idx
        return final_docs

    # 1. 按来源唯一键与规范化正文去重，优先保留高分与直接命中来源
    deduped: list[ContextBlock] = []
    seen_keys: set[tuple[Any, ...]] = set()
    seen_fingerprints: set[str] = set()

    combined = list(doc_blocks) + list(wiki_blocks)
    combined.sort(
        key=lambda b: (
            -b.citation.score,
            1 if b.citation.linked_from_slug else 0,
            0 if b.citation.source_type == "document" else 1,
            b.citation.kb_id,
            b.citation.doc_id,
            b.citation.start_offset,
        )
    )

    for block in combined:
        c = block.citation
        if c.source_type == "wiki":
            key: tuple[Any, ...] = ("wiki", c.kb_id, c.wiki_slug)
        else:
            key = ("document", c.kb_id, c.doc_id, c.chunk_id, c.start_offset, c.end_offset)
        if key in seen_keys:
            continue
        fp = normalize_whitespace(block.content).lower()[:240]
        if fp and fp in seen_fingerprints:
            continue
        seen_keys.add(key)
        if fp:
            seen_fingerprints.add(fp)
        deduped.append(block)

    # 2. 限制一跳扩展页在高置信直达结果存在时的占槽上限，防止双链扩展挤出高置信直达文档
    max_hop_slots = max(1, limit // 2) if doc_blocks else limit
    selected: list[ContextBlock] = []
    deferred_hops: list[ContextBlock] = []
    hop_count = 0
    for block in deduped:
        if len(selected) >= limit:
            break
        if block.citation.linked_from_slug:
            if hop_count >= max_hop_slots:
                deferred_hops.append(block)
                continue
            hop_count += 1
        selected.append(block)

    if len(selected) < limit and deferred_hops:
        selected.extend(deferred_hops[: limit - len(selected)])

    # 3. 仅在跨源候选自身置信度充足且与末位分差可控时补充跨源多样性，严禁弱匹配挤掉高置信文档
    selected_ids = {id(b) for b in selected}
    remainder = [b for b in deduped if id(b) not in selected_ids]
    if len(selected) >= limit and limit >= 2 and remainder and doc_blocks and wiki_blocks:
        has_doc = any(b.citation.source_type == "document" for b in selected)
        has_wiki = any(b.citation.source_type == "wiki" for b in selected)
        tail_score = selected[-1].citation.score
        if not has_wiki:
            best_wiki = next((b for b in remainder if b.citation.source_type == "wiki"), None)
            if (
                best_wiki is not None
                and best_wiki.citation.score >= min_complementary_score
                and (tail_score - best_wiki.citation.score) <= max_complementary_gap
            ):
                selected[-1] = best_wiki
        elif not has_doc:
            best_doc = next((b for b in remainder if b.citation.source_type == "document"), None)
            if (
                best_doc is not None
                and best_doc.citation.score >= min_complementary_score
                and (tail_score - best_doc.citation.score) <= max_complementary_gap
            ):
                selected[-1] = best_doc

    selected.sort(
        key=lambda b: (
            -b.citation.score,
            1 if b.citation.linked_from_slug else 0,
            0 if b.citation.source_type == "document" else 1,
            b.citation.kb_id,
            b.citation.doc_id,
        )
    )

    # 4. 统一重排连续引用角标 [1]、[2]... 保证上下文与引用严格对齐可追溯
    for idx, block in enumerate(selected, start=1):
        block.citation.index = idx
    return selected
