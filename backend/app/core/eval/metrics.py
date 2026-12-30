from collections.abc import Sequence
import json
import math
import re
from typing import Any

from app.common.text import normalize_whitespace, search_terms
from app.core.agent.model.provider import ChatProvider, ChatRequest
from app.core.agent.types import Citation, Message
from app.core.eval.dataset import (
    EvalCaseSpec,
    ExpectedSourceSpec,
    GenerationMetrics,
    RetrievalMetrics,
    TrajectoryMetrics,
    WikiArmAggregateMetrics,
    WikiBenchmarkCaseSpec,
)
from app.core.rag.types import ContextBlock, RankedHit

_CITATION_RE = re.compile(r"\[(\d+)\]")


def score_retrieval_case(
    case: EvalCaseSpec,
    hits: list[RankedHit],
    top_k: int,
    threshold: float,
    latency_ms: float,
) -> tuple[RetrievalMetrics, list[dict[str, Any]]]:
    by_chunk = len(case.expected_chunk_ids) > 0
    expected = set(case.expected_chunk_ids if by_chunk else case.expected_doc_ids)
    remaining = set(expected)

    dcg = 0.0
    mrr = 0.0
    hit_count = 0
    evaluated_hits: list[dict[str, Any]] = []

    for h in hits:
        if h.score < threshold:
            continue
        rank = len(evaluated_hits) + 1
        target_id = str(h.chunk_id) if by_chunk else str(h.doc_id)
        matched = target_id in remaining
        if matched:
            remaining.discard(target_id)
            hit_count += 1
            if hit_count == 1:
                mrr = 1.0 / rank
            dcg += 1.0 / math.log2(rank + 1)
        row = h.to_dict()
        row["rank"] = rank
        row["relevant"] = matched
        evaluated_hits.append(row)
        if rank >= top_k:
            break

    recall = hit_count / len(expected) if expected else 0.0
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(top_k, len(expected)))) if expected else 0.0
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return RetrievalMetrics(recall_at_k=recall, mrr=mrr, ndcg=ndcg, avg_latency_ms=latency_ms), evaluated_hits


def _quote_in_text(quote: str, norm_target: str) -> bool:
    q_norm = normalize_whitespace(quote).lower()
    if not q_norm:
        return True
    if q_norm in norm_target:
        return True
    return q_norm.replace(" ", "") in norm_target.replace(" ", "")


def _verify_seeded_identity(
    kb_key: str,
    cit: Citation,
    seeded_doc_ids: dict[tuple[str, str], str] | None,
    seeded_wiki_ids: dict[tuple[str, str], str] | None,
) -> bool:
    if cit.source_type == "wiki":
        if not cit.wiki_slug:
            return False
        if seeded_wiki_ids is not None:
            expected_id = seeded_wiki_ids.get((kb_key, cit.wiki_slug), "")
            return bool(expected_id) and str(cit.doc_id) == expected_id
        return True
    if cit.source_type == "document":
        if not cit.doc_name:
            return False
        if seeded_doc_ids is not None:
            expected_id = seeded_doc_ids.get((kb_key, cit.doc_name), "")
            return bool(expected_id) and str(cit.doc_id) == expected_id
        return True
    return False


def score_wiki_rag_search_result(
    case: WikiBenchmarkCaseSpec,
    contexts: Sequence[ContextBlock],
    citations: Sequence[Citation],
    kb_key_by_id: dict[int, str],
    top_k: int,
    latency_ms: float,
    forbidden_canaries: Sequence[str] = (),
    seeded_doc_ids: dict[tuple[str, str], str] | None = None,
    seeded_wiki_ids: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    # 1. 仅基于 search_knowledge_bases 最终返回的 contexts 与 citations 评分（绝不读取 trace）
    limit = max(1, top_k)
    active_contexts = list(contexts)[:limit]
    active_citations = list(citations)[:limit]
    pair_count = min(len(active_contexts), len(active_citations))
    alignment_valid = len(contexts) == len(citations) and [c.index for c in active_citations] == list(
        range(1, len(active_citations) + 1)
    )

    # 2. 检查是否存在草稿、跨租户或未授权私有库的金丝雀泄露
    leaked_canaries: list[str] = []
    for idx in range(max(len(contexts), len(citations))):
        blob_parts: list[str] = []
        if idx < len(contexts):
            blob_parts.append(contexts[idx].content)
            blob_parts.append(contexts[idx].citation.snippet)
        if idx < len(citations):
            c = citations[idx]
            blob_parts.extend([c.doc_name, c.wiki_slug, c.snippet, c.heading_path])
            if c.kb_id not in kb_key_by_id:
                leaked_canaries.append(f"UNAUTHORIZED_KB:{c.kb_id}")
        joined_blob = "\n".join(blob_parts)
        for canary in forbidden_canaries:
            if canary and canary in joined_blob and canary not in leaked_canaries:
                leaked_canaries.append(canary)

    # 3. 逐条核对返回的 (kb_key, source_type, doc_name/wiki_slug) 与原文证据片段
    expected_by_key: dict[tuple[str, str, str], ExpectedSourceSpec] = {
        exp.canonical_key(): exp for exp in case.expected_sources
    }
    matched_source_ranks: dict[tuple[str, str, str], int] = {}
    matched_evidence_ranks: dict[tuple[str, str, str], int] = {}
    partial_quote_hits: dict[tuple[str, str, str], list[str]] = {}
    returned_items: list[dict[str, Any]] = []

    for rank_idx in range(pair_count):
        rank = rank_idx + 1
        block = active_contexts[rank_idx]
        cit = active_citations[rank_idx]
        kb_key = kb_key_by_id.get(cit.kb_id, f"unknown_kb_{cit.kb_id}")
        identifier = cit.wiki_slug if cit.source_type == "wiki" else cit.doc_name
        cand_key = (kb_key, cit.source_type, identifier)
        id_verified = _verify_seeded_identity(kb_key, cit, seeded_doc_ids, seeded_wiki_ids)

        source_matched = False
        evidence_matched = False
        exp_spec = expected_by_key.get(cand_key)
        if exp_spec is not None and id_verified and alignment_valid:
            source_matched = True
            matched_source_ranks.setdefault(cand_key, rank)
            norm_content = normalize_whitespace(block.content).lower()
            hit_quotes = [q for q in exp_spec.evidence_quotes if _quote_in_text(q, norm_content)]
            prev_hits = partial_quote_hits.get(cand_key, [])
            if len(hit_quotes) > len(prev_hits):
                partial_quote_hits[cand_key] = hit_quotes
            if len(hit_quotes) == len(exp_spec.evidence_quotes):
                evidence_matched = True
                matched_evidence_ranks.setdefault(cand_key, rank)

        returned_items.append(
            {
                "rank": rank,
                "kb_key": kb_key,
                "source_type": cit.source_type,
                "doc_name": cit.doc_name,
                "wiki_slug": cit.wiki_slug,
                "linked_from_slug": cit.linked_from_slug,
                "link_direction": cit.link_direction,
                "score": round(cit.score, 4),
                "source_matched": source_matched,
                "evidence_matched": evidence_matched,
            }
        )

    is_unanswerable = case.unanswerable or len(case.expected_sources) == 0
    if is_unanswerable:
        false_recalled = len(returned_items) > 0
        return {
            "case_id": case.id,
            "category": case.category,
            "query": case.query,
            "unanswerable": True,
            "alignment_valid": alignment_valid,
            "false_recalled": false_recalled,
            "false_recalled_count": len(returned_items),
            "source_recall_at_k": 1.0 if not false_recalled else 0.0,
            "source_mrr": 1.0 if not false_recalled else 0.0,
            "evidence_recall_at_k": 1.0 if not false_recalled else 0.0,
            "evidence_mrr": 1.0 if not false_recalled else 0.0,
            "latency_ms": round(latency_ms, 2),
            "leaked_canaries": leaked_canaries,
            "missing_sources": [],
            "missing_evidence": [],
            "returned": returned_items,
        }

    exp_total = len(expected_by_key)
    source_recall = len(matched_source_ranks) / exp_total
    evidence_recall = len(matched_evidence_ranks) / exp_total
    first_src_rank = min(matched_source_ranks.values()) if matched_source_ranks else 0
    first_ev_rank = min(matched_evidence_ranks.values()) if matched_evidence_ranks else 0
    source_mrr = (1.0 / first_src_rank) if first_src_rank > 0 else 0.0
    evidence_mrr = (1.0 / first_ev_rank) if first_ev_rank > 0 else 0.0

    missing_sources = [
        exp.label() for key, exp in expected_by_key.items() if key not in matched_source_ranks
    ]
    missing_evidence: list[dict[str, Any]] = []
    for key, exp in expected_by_key.items():
        if key not in matched_evidence_ranks:
            found_q = set(partial_quote_hits.get(key, []))
            missing_q = [q for q in exp.evidence_quotes if q not in found_q]
            missing_evidence.append(
                {
                    "source": exp.label(),
                    "source_recalled": key in matched_source_ranks,
                    "missing_quotes": missing_q,
                }
            )

    return {
        "case_id": case.id,
        "category": case.category,
        "query": case.query,
        "unanswerable": False,
        "alignment_valid": alignment_valid,
        "false_recalled": False,
        "false_recalled_count": 0,
        "source_recall_at_k": round(source_recall, 4),
        "source_mrr": round(source_mrr, 4),
        "evidence_recall_at_k": round(evidence_recall, 4),
        "evidence_mrr": round(evidence_mrr, 4),
        "latency_ms": round(latency_ms, 2),
        "leaked_canaries": leaked_canaries,
        "missing_sources": missing_sources,
        "missing_evidence": missing_evidence,
        "returned": returned_items,
    }


def summarize_wiki_rag_arm(strategy: str, case_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in case_rows if not r["unanswerable"]]
    unanswerable = [r for r in case_rows if r["unanswerable"]]
    latencies = [float(r["latency_ms"]) for r in case_rows]

    ans_n = max(1, len(answerable))
    unans_n = len(unanswerable)
    false_recalls = [r for r in unanswerable if r["false_recalled"]]
    canary_leaks = sum(len(r.get("leaked_canaries") or []) for r in case_rows)

    agg = WikiArmAggregateMetrics(
        strategy=strategy,
        total_cases=len(case_rows),
        answerable_cases=len(answerable),
        unanswerable_cases=unans_n,
        source_recall_at_k=sum(float(r["source_recall_at_k"]) for r in answerable) / ans_n if answerable else 0.0,
        source_mrr=sum(float(r["source_mrr"]) for r in answerable) / ans_n if answerable else 0.0,
        evidence_recall_at_k=sum(float(r["evidence_recall_at_k"]) for r in answerable) / ans_n if answerable else 0.0,
        evidence_mrr=sum(float(r["evidence_mrr"]) for r in answerable) / ans_n if answerable else 0.0,
        unanswerable_false_recall_rate=(len(false_recalls) / unans_n) if unans_n > 0 else 0.0,
        unanswerable_false_recall_count=len(false_recalls),
        avg_latency_ms=(sum(latencies) / len(latencies)) if latencies else 0.0,
        p95_latency_ms=percentile_95(latencies),
        canary_leak_count=canary_leaks,
    )

    # 按样本类别分组汇总（区分有答案类别与无答案类别）
    categories = sorted({str(r["category"]) for r in case_rows})
    group_metrics: dict[str, dict[str, Any]] = {}
    for cat in categories:
        group = [r for r in case_rows if r["category"] == cat]
        g_lat = [float(r["latency_ms"]) for r in group]
        g_ans = [r for r in group if not r["unanswerable"]]
        g_unans = [r for r in group if r["unanswerable"]]
        if g_ans:
            gn = len(g_ans)
            group_metrics[cat] = {
                "case_count": len(group),
                "source_recall_at_k": round(sum(float(r["source_recall_at_k"]) for r in g_ans) / gn, 4),
                "source_mrr": round(sum(float(r["source_mrr"]) for r in g_ans) / gn, 4),
                "evidence_recall_at_k": round(sum(float(r["evidence_recall_at_k"]) for r in g_ans) / gn, 4),
                "evidence_mrr": round(sum(float(r["evidence_mrr"]) for r in g_ans) / gn, 4),
                "avg_latency_ms": round(sum(g_lat) / len(g_lat), 2),
                "p95_latency_ms": round(percentile_95(g_lat), 2),
            }
        else:
            un = max(1, len(g_unans))
            fn_cnt = sum(1 for r in g_unans if r["false_recalled"])
            group_metrics[cat] = {
                "case_count": len(group),
                "false_recall_rate": round(fn_cnt / un, 4),
                "false_recall_count": fn_cnt,
                "clean_rejection_rate": round(1.0 - fn_cnt / un, 4),
                "avg_latency_ms": round(sum(g_lat) / len(g_lat), 2),
                "p95_latency_ms": round(percentile_95(g_lat), 2),
            }

    missed_cases = [
        {
            "case_id": r["case_id"],
            "category": r["category"],
            "query": r["query"],
            "source_recall_at_k": r["source_recall_at_k"],
            "evidence_recall_at_k": r["evidence_recall_at_k"],
            "missing_sources": r["missing_sources"],
            "missing_evidence": r["missing_evidence"],
            "returned": r["returned"],
        }
        for r in answerable
        if float(r["source_recall_at_k"]) < 1.0 or float(r["evidence_recall_at_k"]) < 1.0
    ]

    unanswerable_false_details = [
        {
            "case_id": r["case_id"],
            "query": r["query"],
            "false_recalled_count": r["false_recalled_count"],
            "returned": r["returned"],
        }
        for r in false_recalls
    ]

    return {
        "metrics": agg.to_dict(),
        "group_metrics": group_metrics,
        "missed_cases": missed_cases,
        "unanswerable_false_recalls": unanswerable_false_details,
        "case_results": list(case_rows),
    }


def _token_overlap(a: str, b: str) -> float:
    ta, ba = search_terms(a)
    tb, bb = search_terms(b)
    sa = set(ta + ba)
    sb = set(tb + bb)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa)


def evaluate_citation_precision(answer: str, citations: list[Citation]) -> float:
    found = [int(m) for m in _CITATION_RE.findall(answer)]
    if not found:
        return 1.0 if not citations else 0.0
    valid_map = {c.index: c for c in citations}
    valid_count = 0
    for idx in found:
        cit = valid_map.get(idx)
        if cit is not None and (cit.snippet.strip() or cit.doc_name.strip()):
            valid_count += 1
    return valid_count / len(found)


async def score_generation_case(
    query: str,
    expected_answer: str,
    generated_answer: str,
    contexts: list[str],
    citations: list[Citation],
    chat: ChatProvider | None = None,
    chat_configured: bool = False,
) -> GenerationMetrics:
    citation_precision = evaluate_citation_precision(generated_answer, citations)
    context_joined = "\n".join(contexts)

    if chat_configured and chat is not None and generated_answer.strip():
        prompt = (
            "请作为严格客观的 RAG 质量裁判，在 0.0 到 1.0 之间给以下两项打分：\n"
            "1. faithfulness：回答中的事实陈述是否完全由召回上下文支撑（无幻觉编造为 1.0）。\n"
            "2. answer_relevance：回答是否准确、完整回应了用户问题（如有参考答案则结合参考答案核对关键数值与事实）。\n"
            '严格输出 JSON：{"faithfulness": 0.9, "answer_relevance": 0.9}\n\n'
            f"用户问题：{query}\n"
            f"参考答案：{expected_answer or '未提供'}\n"
            f"召回上下文：\n{context_joined[:3000]}\n\n"
            f"模型回答：\n{generated_answer[:2000]}"
        )
        try:
            resp = await chat.chat(
                ChatRequest(
                    messages=[
                        Message(role="system", content="只返回合法 JSON 对象，不输出额外文字。"),
                        Message(role="user", content=prompt),
                    ],
                    temperature=0.0,
                    max_tokens=128,
                )
            )
            raw = resp.message.content.strip()
            s, e = raw.find("{"), raw.rfind("}")
            if s >= 0 and e > s:
                parsed = json.loads(raw[s : e + 1])
                faith = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0))))
                rel = max(0.0, min(1.0, float(parsed.get("answer_relevance", 0.0))))
                return GenerationMetrics(
                    faithfulness=faith,
                    answer_relevance=rel,
                    citation_precision=citation_precision,
                )
        except Exception:
            pass

    # 离线确定性评分
    faithfulness = min(1.0, _token_overlap(generated_answer, context_joined) * 1.4) if context_joined else 0.0
    ref = expected_answer.strip() or query
    answer_relevance = min(1.0, _token_overlap(ref, generated_answer) * 1.3) if generated_answer.strip() else 0.0
    return GenerationMetrics(
        faithfulness=faithfulness,
        answer_relevance=answer_relevance,
        citation_precision=citation_precision,
    )


def score_tool_selection(expected_tools: list[str], called_tools: list[str]) -> float:
    if not expected_tools:
        return 1.0 if called_tools else 0.0
    expected_set = set(expected_tools)
    called_set = set(called_tools)
    return len(expected_set & called_set) / len(expected_set)


def percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def compute_baseline_diff(
    current_hybrid: dict[str, Any],
    baseline_hybrid: dict[str, Any],
    current_gen: dict[str, Any],
    baseline_gen: dict[str, Any],
    current_traj: dict[str, Any],
    baseline_traj: dict[str, Any],
) -> dict[str, dict[str, float]]:
    def _diff(cur: dict[str, Any], base: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, val in cur.items():
            if isinstance(val, (int, float)) and isinstance(base.get(key), (int, float)):
                out[key] = round(float(val) - float(base[key]), 4)
        return out

    return {
        "retrieval": _diff(current_hybrid, baseline_hybrid),
        "generation": _diff(current_gen, baseline_gen),
        "trajectory": _diff(current_traj, baseline_traj),
    }
