import json
import math
import re
from typing import Any

from app.common.text import search_terms
from app.core.agent.model.provider import ChatProvider, ChatRequest
from app.core.agent.types import Citation, Message
from app.core.eval.dataset import EvalCaseSpec, GenerationMetrics, RetrievalMetrics, TrajectoryMetrics
from app.core.rag.types import RankedHit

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
