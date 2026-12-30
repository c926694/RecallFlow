from collections.abc import Sequence
from dataclasses import dataclass
import re

from app.common.text import (
    GENERIC_DOMAIN_TERMS,
    extract_content_features,
    extract_distinctive_identifiers,
    extract_version_tokens,
    normalize_whitespace,
)

_CLAUSE_SPLIT_RE = re.compile(r"[，,；;？?！!\n]+|(?:同时|以及|并且|另外|且)")


@dataclass(slots=True)
class PreparedSufficiencyClause:
    q_norm: str
    scale: float
    content_terms: frozenset[str]
    substantive_terms: frozenset[str]
    char_bigrams: frozenset[str]
    specific_bigrams: frozenset[str]
    version_tokens: frozenset[str]
    distinctive_ids: frozenset[str]
    strict_entity_ids: frozenset[str]


@dataclass(slots=True)
class PreparedSufficiencyQuery:
    raw_queries: tuple[str, ...]
    clauses: tuple[PreparedSufficiencyClause, ...]
    all_substantive_terms: frozenset[str]
    all_content_terms: frozenset[str]


@dataclass(slots=True)
class SufficiencyAssessment:
    sufficient: bool
    score_factor: float
    reason: str
    matched_substantive_hits: int
    version_conflict: bool
    entity_mismatch: bool


def _build_specific_bigrams(content_terms: set[str], char_bigrams: set[str]) -> frozenset[str]:
    generic_bi: set[str] = set()
    for gt in content_terms & GENERIC_DOMAIN_TERMS:
        for i in range(1, len(gt)):
            generic_bi.add(gt[i - 1 : i + 1])
    return frozenset(char_bigrams - generic_bi)


def _build_clause(raw_text: str, scale: float) -> PreparedSufficiencyClause:
    q_norm = normalize_whitespace(raw_text).lower()
    content_terms, specific_terms, char_bigrams = extract_content_features(raw_text)
    version_tokens = extract_version_tokens(raw_text)
    distinctive_ids, strict_entity_ids = extract_distinctive_identifiers(raw_text)
    # 过滤版本号已覆盖的纯数字形式，避免重复计数
    substantive = frozenset(t for t in specific_terms if not (len(t) == 1 and t.isdigit()))
    return PreparedSufficiencyClause(
        q_norm=q_norm,
        scale=scale,
        content_terms=frozenset(content_terms),
        substantive_terms=substantive,
        char_bigrams=frozenset(char_bigrams),
        specific_bigrams=_build_specific_bigrams(content_terms, char_bigrams),
        version_tokens=frozenset(version_tokens),
        distinctive_ids=frozenset(distinctive_ids),
        strict_entity_ids=frozenset(strict_entity_ids),
    )


def prepare_sufficiency_query(queries: Sequence[str]) -> PreparedSufficiencyQuery:
    # 1. 预计算完整查询与高信息量复合子句的结构化词项、版本号与专有标识符特征
    clean_queries: list[str] = []
    clauses: list[PreparedSufficiencyClause] = []
    seen_norm: set[str] = set()

    for raw_q in queries:
        norm_orig = normalize_whitespace(raw_q)
        if not norm_orig:
            continue
        clean_queries.append(norm_orig)
        q_low = norm_orig.lower()
        if q_low not in seen_norm:
            seen_norm.add(q_low)
            clauses.append(_build_clause(norm_orig, 1.0))
        if len(q_low) >= 22:
            for part in _CLAUSE_SPLIT_RE.split(norm_orig):
                sub_orig = normalize_whitespace(part)
                sub_low = sub_orig.lower()
                if len(sub_low) < 8 or sub_low in seen_norm:
                    continue
                sub_clause = _build_clause(sub_orig, 0.88)
                if len(sub_clause.substantive_terms) >= 3:
                    seen_norm.add(sub_low)
                    clauses.append(sub_clause)

    all_sub: set[str] = set()
    all_content: set[str] = set()
    for c in clauses:
        all_sub.update(c.substantive_terms)
        all_content.update(c.content_terms)

    return PreparedSufficiencyQuery(
        raw_queries=tuple(clean_queries),
        clauses=tuple(clauses),
        all_substantive_terms=frozenset(all_sub),
        all_content_terms=frozenset(all_content),
    )


def _count_id_hits(target_ids: frozenset[str], cand_ids: frozenset[str], cand_norm: str) -> int:
    hits = 0
    for ident in target_ids:
        if ident in cand_ids:
            hits += 1
        elif len(ident) >= 4 and ident in cand_norm:
            hits += 1
    return hits


def _assess_single_clause(
    clause: PreparedSufficiencyClause,
    cand_norm: str,
    cand_terms: frozenset[str],
    cand_bigrams: frozenset[str],
    cand_versions: frozenset[str],
    cand_header_versions: frozenset[str],
    cand_ids: frozenset[str],
    score: float,
) -> SufficiencyAssessment:
    sub_total = len(clause.substantive_terms)
    sub_hits = len(clause.substantive_terms & cand_terms)
    sub_cov = (sub_hits / sub_total) if sub_total > 0 else 1.0

    bi_total = len(clause.specific_bigrams)
    bi_hits = len(clause.specific_bigrams & cand_bigrams)
    bi_cov = (bi_hits / bi_total) if bi_total > 0 else sub_cov

    # 1. 显式版本冲突判定：问题指明版本号，但候选既不包含该版本又明确声称了其他版本
    ver_total = len(clause.version_tokens)
    ver_hits = len(clause.version_tokens & cand_versions)
    header_ver_conflict = ver_total > 0 and ver_hits == 0 and len(cand_header_versions) > 0
    body_ver_conflict = ver_total > 0 and ver_hits == 0 and len(cand_versions) > 0

    id_total = len(clause.distinctive_ids)
    id_hits = _count_id_hits(clause.distinctive_ids, cand_ids, cand_norm)
    strict_total = len(clause.strict_entity_ids)
    strict_hits = _count_id_hits(clause.strict_entity_ids, cand_ids, cand_norm)

    if header_ver_conflict:
        return SufficiencyAssessment(
            sufficient=False,
            score_factor=0.12,
            reason="header_version_conflict",
            matched_substantive_hits=sub_hits,
            version_conflict=True,
            entity_mismatch=(strict_total > 0 and strict_hits == 0),
        )
    if body_ver_conflict and (sub_cov < 0.55 or (id_total > 0 and id_hits == 0) or score < 0.45):
        return SufficiencyAssessment(
            sufficient=False,
            score_factor=0.15,
            reason="body_version_conflict",
            matched_substantive_hits=sub_hits,
            version_conflict=True,
            entity_mismatch=(strict_total > 0 and strict_hits == 0),
        )

    # 2. 专有代码/型号/驼峰实体不匹配判定：问题显式指定高辨识度专有实体但候选完全未命中
    if strict_total >= 1 and strict_hits == 0:
        return SufficiencyAssessment(
            sufficient=False,
            score_factor=0.14,
            reason="strict_entity_mismatch",
            matched_substantive_hits=sub_hits,
            version_conflict=False,
            entity_mismatch=True,
        )
    if id_total >= 2 and id_hits == 0 and sub_cov < 0.50 and bi_cov < 0.35:
        return SufficiencyAssessment(
            sufficient=False,
            score_factor=0.16,
            reason="distinctive_id_mismatch",
            matched_substantive_hits=sub_hits,
            version_conflict=False,
            entity_mismatch=True,
        )
    if id_total == 1 and id_hits == 0 and sub_cov < 0.35 and bi_cov < 0.30 and score < 0.35:
        return SufficiencyAssessment(
            sufficient=False,
            score_factor=0.20,
            reason="single_id_low_coverage",
            matched_substantive_hits=sub_hits,
            version_conflict=False,
            entity_mismatch=True,
        )

    # 3. 弱实词擦边证据筛选：多实词查询仅命中零星无关词项时拒绝作为充分证据
    if sub_total >= 3:
        if sub_hits == 0 and bi_cov < 0.20:
            return SufficiencyAssessment(
                sufficient=False,
                score_factor=0.10,
                reason="zero_substantive_overlap",
                matched_substantive_hits=0,
                version_conflict=False,
                entity_mismatch=False,
            )
        # 无词对的子句不能把单词覆盖率当作词对证据
        if sub_hits == 1 and (
            (id_hits == 0 and score < 0.35 and (bi_total == 0 or bi_cov < 0.18))
            or (sub_total >= 4 and bi_cov < 0.18 and not (id_hits >= 1 and score >= 0.15))
        ):
            return SufficiencyAssessment(
                sufficient=False,
                score_factor=0.15,
                reason="single_substantive_weak_overlap",
                matched_substantive_hits=1,
                version_conflict=False,
                entity_mismatch=False,
            )
        if sub_hits <= 2 and sub_total >= 6 and sub_cov < 0.22 and bi_cov < 0.16 and id_hits == 0 and score < 0.22:
            return SufficiencyAssessment(
                sufficient=False,
                score_factor=0.22,
                reason="sparse_substantive_overlap",
                matched_substantive_hits=sub_hits,
                version_conflict=False,
                entity_mismatch=False,
            )
    elif sub_total > 0 and sub_hits == 0 and bi_cov < 0.25 and score < 0.30:
        return SufficiencyAssessment(
            sufficient=False,
            score_factor=0.18,
            reason="short_query_no_overlap",
            matched_substantive_hits=0,
            version_conflict=False,
            entity_mismatch=False,
        )

    return SufficiencyAssessment(
        sufficient=True,
        score_factor=1.0,
        reason="sufficient",
        matched_substantive_hits=sub_hits,
        version_conflict=False,
        entity_mismatch=False,
    )


def assess_candidate_sufficiency(
    prepared: PreparedSufficiencyQuery,
    candidate_text: str,
    score: float,
    header_text: str = "",
    precomputed_norm: str | None = None,
    precomputed_terms: frozenset[str] | None = None,
    precomputed_bigrams: frozenset[str] | None = None,
    precomputed_versions: frozenset[str] | None = None,
    precomputed_header_versions: frozenset[str] | None = None,
    precomputed_ids: frozenset[str] | None = None,
) -> SufficiencyAssessment:
    if not prepared.clauses:
        return SufficiencyAssessment(True, 1.0, "empty_query", 0, False, False)

    cand_norm = precomputed_norm if precomputed_norm is not None else normalize_whitespace(candidate_text).lower()
    if precomputed_terms is not None and precomputed_bigrams is not None:
        cand_terms = precomputed_terms
        cand_bigrams = precomputed_bigrams
    else:
        c_terms, _, c_bi = extract_content_features(candidate_text)
        cand_terms = frozenset(c_terms)
        cand_bigrams = frozenset(c_bi)

    cand_versions = (
        precomputed_versions
        if precomputed_versions is not None
        else frozenset(extract_version_tokens(candidate_text))
    )
    if precomputed_header_versions is not None:
        cand_header_versions = precomputed_header_versions
    else:
        hdr = header_text if header_text else candidate_text.splitlines()[0] if candidate_text else ""
        cand_header_versions = frozenset(extract_version_tokens(hdr))

    if precomputed_ids is not None:
        cand_ids = precomputed_ids
    else:
        all_ids, _ = extract_distinctive_identifiers(candidate_text)
        cand_ids = frozenset(all_ids | set(cand_terms))

    # 复合问题中只要候选对任一完整查询或有效子句达到充分证据要求即放行，保留跨源召回
    best_rejected: SufficiencyAssessment | None = None
    for clause in prepared.clauses:
        outcome = _assess_single_clause(
            clause=clause,
            cand_norm=cand_norm,
            cand_terms=cand_terms,
            cand_bigrams=cand_bigrams,
            cand_versions=cand_versions,
            cand_header_versions=cand_header_versions,
            cand_ids=cand_ids,
            score=score,
        )
        if outcome.sufficient:
            return outcome
        if best_rejected is None or (
            outcome.matched_substantive_hits > best_rejected.matched_substantive_hits
            or (
                outcome.matched_substantive_hits == best_rejected.matched_substantive_hits
                and outcome.score_factor > best_rejected.score_factor
            )
        ):
            best_rejected = outcome

    return best_rejected or SufficiencyAssessment(False, 0.15, "insufficient", 0, False, False)
