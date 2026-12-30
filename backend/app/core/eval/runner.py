import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
import time
from typing import Any

from app.common.text import normalize_whitespace, truncate_chars
from app.core.agent.model.provider import ChatProvider, ChatRequest
from app.core.agent.types import Citation, Message, Usage
from app.core.eval.dataset import (
    EvalCaseSpec,
    GenerationMetrics,
    RetrievalMetrics,
    TrajectoryMetrics,
    WikiBenchmarkCaseSpec,
)
from app.core.eval.metrics import (
    evaluate_citation_precision,
    percentile_95,
    score_generation_case,
    score_retrieval_case,
    score_tool_selection,
    score_wiki_rag_search_result,
    summarize_wiki_rag_arm,
)
from app.core.rag.types import RankedHit, SearchResult


@dataclass(slots=True)
class AgentEvalExecution:
    answer: str
    contexts: list[str]
    citations: list[Citation]
    called_tools: list[str]
    steps: int
    total_tokens: int
    latency_ms: float


RetrievalEvalFn = Callable[[str, bool], Awaitable[tuple[list[RankedHit], float]]]
AgentEvalFn = Callable[[str], Awaitable[AgentEvalExecution]]
WikiSearchEvalFn = Callable[[str, bool, bool, int], Awaitable[tuple[SearchResult, float]]]


@dataclass(slots=True)
class EvalRunSummary:
    vector_metrics: RetrievalMetrics
    hybrid_metrics: RetrievalMetrics
    generation_metrics: GenerationMetrics
    trajectory_metrics: TrajectoryMetrics
    case_results: list[dict[str, Any]] = field(default_factory=list)


class EvalRunner:
    def __init__(self, concurrency: int = 3) -> None:
        self._semaphore = asyncio.Semaphore(max(1, concurrency))

    async def run(
        self,
        cases: list[EvalCaseSpec],
        top_k: int,
        score_threshold: float,
        retrieval_fn: RetrievalEvalFn,
        agent_fn: AgentEvalFn | None = None,
        judge_chat: ChatProvider | None = None,
        judge_configured: bool = False,
    ) -> EvalRunSummary:
        async def _eval_one(
            case: EvalCaseSpec,
        ) -> tuple[RetrievalMetrics, RetrievalMetrics, GenerationMetrics | None, dict[str, Any] | None, dict[str, Any]]:
            async with self._semaphore:
                vec_hits, vec_ms = await retrieval_fn(case.query, False)
                vec_m, vec_eval_hits = score_retrieval_case(case, vec_hits, top_k, score_threshold, vec_ms)

                hyb_hits, hyb_ms = await retrieval_fn(case.query, True)
                hyb_m, hyb_eval_hits = score_retrieval_case(case, hyb_hits, top_k, score_threshold, hyb_ms)

                row: dict[str, Any] = {
                    "case_id": case.id,
                    "query": case.query,
                    "vector_only": {**vec_m.to_dict(), "hits": vec_eval_hits},
                    "hybrid_rerank": {**hyb_m.to_dict(), "hits": hyb_eval_hits},
                }
                gen_m: GenerationMetrics | None = None
                traj_info: dict[str, Any] | None = None
                if agent_fn is not None:
                    exec_res = await agent_fn(case.query)
                    gen_m = await score_generation_case(
                        query=case.query,
                        expected_answer=case.expected_answer,
                        generated_answer=exec_res.answer,
                        contexts=exec_res.contexts,
                        citations=exec_res.citations,
                        chat=judge_chat,
                        chat_configured=judge_configured,
                    )
                    tool_acc = score_tool_selection(case.expected_tools, exec_res.called_tools)
                    traj_info = {
                        "tool_selection_accuracy": round(tool_acc, 4),
                        "called_tools": exec_res.called_tools,
                        "steps": exec_res.steps,
                        "total_tokens": exec_res.total_tokens,
                        "latency_ms": round(exec_res.latency_ms, 2),
                    }
                    row["generation"] = {**gen_m.to_dict(), "answer_preview": exec_res.answer[:400]}
                    row["trajectory"] = traj_info
                return vec_m, hyb_m, gen_m, traj_info, row

        results = list(await asyncio.gather(*[_eval_one(c) for c in cases]))
        n = max(1, len(results))
        vec_avg = RetrievalMetrics(
            recall_at_k=sum(r[0].recall_at_k for r in results) / n,
            mrr=sum(r[0].mrr for r in results) / n,
            ndcg=sum(r[0].ndcg for r in results) / n,
            avg_latency_ms=sum(r[0].avg_latency_ms for r in results) / n,
        )
        hyb_avg = RetrievalMetrics(
            recall_at_k=sum(r[1].recall_at_k for r in results) / n,
            mrr=sum(r[1].mrr for r in results) / n,
            ndcg=sum(r[1].ndcg for r in results) / n,
            avg_latency_ms=sum(r[1].avg_latency_ms for r in results) / n,
        )

        gen_items = [r[2] for r in results if r[2] is not None]
        if gen_items:
            gn = len(gen_items)
            gen_avg = GenerationMetrics(
                faithfulness=sum(g.faithfulness for g in gen_items) / gn,
                answer_relevance=sum(g.answer_relevance for g in gen_items) / gn,
                citation_precision=sum(g.citation_precision for g in gen_items) / gn,
            )
        else:
            gen_avg = GenerationMetrics()

        traj_items = [r[3] for r in results if r[3] is not None]
        if traj_items:
            tn = len(traj_items)
            traj_avg = TrajectoryMetrics(
                tool_selection_accuracy=sum(float(t["tool_selection_accuracy"]) for t in traj_items) / tn,
                avg_steps=sum(float(t["steps"]) for t in traj_items) / tn,
                avg_tokens=sum(float(t["total_tokens"]) for t in traj_items) / tn,
                p95_latency_ms=percentile_95([float(t["latency_ms"]) for t in traj_items]),
            )
        else:
            traj_avg = TrajectoryMetrics()

        return EvalRunSummary(
            vector_metrics=vec_avg,
            hybrid_metrics=hyb_avg,
            generation_metrics=gen_avg,
            trajectory_metrics=traj_avg,
            case_results=[r[4] for r in results],
        )


WIKI_BENCHMARK_STRATEGIES: tuple[tuple[str, bool, bool], ...] = (
    ("doc_hybrid_rerank", False, False),
    ("doc_plus_wiki", True, False),
    ("doc_plus_wiki_one_hop", True, True),
)


def _metric_delta(cur: dict[str, Any], base: dict[str, Any]) -> dict[str, float]:
    keys = (
        "source_recall_at_k",
        "source_mrr",
        "evidence_recall_at_k",
        "evidence_mrr",
        "unanswerable_false_recall_rate",
        "avg_latency_ms",
        "p95_latency_ms",
    )
    return {
        k: round(float(cur.get(k, 0.0)) - float(base.get(k, 0.0)), 4)
        for k in keys
    }


async def run_wiki_rag_benchmark_arms(
    cases: Sequence[WikiBenchmarkCaseSpec],
    search_fn: WikiSearchEvalFn,
    kb_key_by_id: dict[int, str],
    top_k: int = 5,
    forbidden_canaries: Sequence[str] = (),
    seeded_doc_ids: dict[tuple[str, str], str] | None = None,
    seeded_wiki_ids: dict[tuple[str, str], str] | None = None,
    concurrency: int = 4,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(max(1, concurrency))
    strategies_out: dict[str, dict[str, Any]] = {}

    for strategy_name, include_wiki, expand_links in WIKI_BENCHMARK_STRATEGIES:
        async def _run_case(
            c: WikiBenchmarkCaseSpec,
            inc_w: bool = include_wiki,
            exp_l: bool = expand_links,
        ) -> dict[str, Any]:
            async with sem:
                res, elapsed_ms = await search_fn(c.query, inc_w, exp_l, top_k)
                return score_wiki_rag_search_result(
                    case=c,
                    contexts=res.contexts,
                    citations=res.citations,
                    kb_key_by_id=kb_key_by_id,
                    top_k=top_k,
                    latency_ms=elapsed_ms,
                    forbidden_canaries=forbidden_canaries,
                    seeded_doc_ids=seeded_doc_ids,
                    seeded_wiki_ids=seeded_wiki_ids,
                )

        rows = list(await asyncio.gather(*[_run_case(case) for case in cases]))
        strategies_out[strategy_name] = summarize_wiki_rag_arm(strategy_name, rows)

    doc_m = strategies_out["doc_hybrid_rerank"]["metrics"]
    wiki_m = strategies_out["doc_plus_wiki"]["metrics"]
    hop_m = strategies_out["doc_plus_wiki_one_hop"]["metrics"]
    comparisons = {
        "wiki_vs_doc_only": _metric_delta(wiki_m, doc_m),
        "one_hop_vs_wiki_only": _metric_delta(hop_m, wiki_m),
        "one_hop_vs_doc_only": _metric_delta(hop_m, doc_m),
    }
    return {
        "strategies": strategies_out,
        "comparisons": comparisons,
    }


def _scrub_secret(text: str, secret: str) -> str:
    if not text or not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _format_grounded_contexts(res: SearchResult) -> str:
    if not res.contexts:
        return "（未检索到相关知识库证据）"
    blocks: list[str] = []
    for block in res.contexts:
        c = block.citation
        if c.source_type == "wiki":
            hop = f", 双链扩展自 [[{c.linked_from_slug}]]" if c.linked_from_slug else ""
            hdr = f"[{c.index}] {c.kb_name} | {c.doc_name} (slug={c.wiki_slug}{hop})"
        else:
            hdr = f"[{c.index}] {c.kb_name} | {c.doc_name} | 第 {c.page_num} 页 | {c.heading_path}"
        blocks.append(f"{hdr}\n{truncate_chars(block.content, 1800)}")
    return "\n\n".join(blocks)


def _answer_quote_coverage(answer: str, case: WikiBenchmarkCaseSpec) -> float:
    all_quotes = [q for src in case.expected_sources for q in src.evidence_quotes if q.strip()]
    if not all_quotes:
        return 1.0
    norm_ans = normalize_whitespace(answer).lower()
    norm_compact = norm_ans.replace(" ", "")
    hits = sum(
        1
        for q in all_quotes
        if normalize_whitespace(q).lower() in norm_ans
        or normalize_whitespace(q).lower().replace(" ", "") in norm_compact
    )
    return round(hits / len(all_quotes), 4)


async def run_online_wiki_ab_comparison(
    cases: Sequence[WikiBenchmarkCaseSpec],
    search_fn: WikiSearchEvalFn,
    chat: ChatProvider,
    model_name: str,
    kb_key_by_id: dict[int, str],
    top_k: int = 5,
    secret_to_scrub: str = "",
) -> dict[str, Any]:
    # 针对少量跨来源题执行无 Wiki vs 有 Wiki（含一跳双链）在线回答对照与 Token Usage 统计
    ab_arms: tuple[tuple[str, bool, bool], ...] = (
        ("without_wiki", False, False),
        ("with_wiki", True, True),
    )
    usage_by_arm: dict[str, Usage] = {"without_wiki": Usage(), "with_wiki": Usage()}
    case_comparisons: list[dict[str, Any]] = []

    sys_prompt = (
        "你是严谨的企业知识库问答助手。请严格依据给定的检索证据作答，所有关键数值与结论后标注对应角标如 [1]、[2]；"
        "若证据中缺少某部分信息，请明确指出缺失，禁止脱离证据猜测编造。"
    )

    for case in cases:
        arm_outputs: dict[str, Any] = {}
        for arm_name, inc_wiki, exp_links in ab_arms:
            search_res, retrieval_ms = await search_fn(case.query, inc_wiki, exp_links, top_k)
            ret_eval = score_wiki_rag_search_result(
                case=case,
                contexts=search_res.contexts,
                citations=search_res.citations,
                kb_key_by_id=kb_key_by_id,
                top_k=top_k,
                latency_ms=retrieval_ms,
            )
            ctx_text = _format_grounded_contexts(search_res)
            user_prompt = f"检索证据：\n{ctx_text}\n\n问题：{case.query}"

            t0 = time.monotonic()
            try:
                resp = await chat.chat(
                    ChatRequest(
                        messages=[
                            Message(role="system", content=sys_prompt),
                            Message(role="user", content=user_prompt),
                        ],
                        temperature=0.0,
                        max_tokens=600,
                    )
                )
            except Exception as exc:
                safe_msg = _scrub_secret(str(exc) or exc.__class__.__name__, secret_to_scrub)
                raise RuntimeError(f"在线模型调用失败 ({arm_name}, case={case.id}): {safe_msg}") from None

            llm_ms = (time.monotonic() - t0) * 1000.0
            answer = _scrub_secret(resp.message.content.strip(), secret_to_scrub)
            usage_by_arm[arm_name].add(resp.usage)
            cit_prec = evaluate_citation_precision(answer, search_res.citations)
            quote_cov = _answer_quote_coverage(answer, case)

            arm_outputs[arm_name] = {
                "retrieval_source_recall_at_k": ret_eval["source_recall_at_k"],
                "retrieval_evidence_recall_at_k": ret_eval["evidence_recall_at_k"],
                "retrieved_sources": [
                    f"{r['kb_key']}:{r['source_type']}:{r['wiki_slug'] or r['doc_name']}"
                    for r in ret_eval["returned"]
                ],
                "answer": answer,
                "answer_evidence_quote_coverage": quote_cov,
                "citation_precision": round(cit_prec, 4),
                "retrieval_latency_ms": round(retrieval_ms, 2),
                "llm_latency_ms": round(llm_ms, 2),
                "usage": {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "total_tokens": resp.usage.total_tokens,
                },
            }

        case_comparisons.append(
            {
                "case_id": case.id,
                "category": case.category,
                "query": case.query,
                "expected_answer": case.expected_answer,
                "without_wiki": arm_outputs["without_wiki"],
                "with_wiki": arm_outputs["with_wiki"],
                "evidence_quote_coverage_gain": round(
                    arm_outputs["with_wiki"]["answer_evidence_quote_coverage"]
                    - arm_outputs["without_wiki"]["answer_evidence_quote_coverage"],
                    4,
                ),
            }
        )

    n = max(1, len(case_comparisons))
    no_u = usage_by_arm["without_wiki"]
    wi_u = usage_by_arm["with_wiki"]
    total_u = Usage(
        prompt_tokens=no_u.prompt_tokens + wi_u.prompt_tokens,
        completion_tokens=no_u.completion_tokens + wi_u.completion_tokens,
        total_tokens=no_u.total_tokens + wi_u.total_tokens,
    )
    return {
        "model": model_name,
        "case_count": len(case_comparisons),
        "secret_persisted": False,
        "summary": {
            "without_wiki_avg_quote_coverage": round(
                sum(c["without_wiki"]["answer_evidence_quote_coverage"] for c in case_comparisons) / n, 4
            ),
            "with_wiki_avg_quote_coverage": round(
                sum(c["with_wiki"]["answer_evidence_quote_coverage"] for c in case_comparisons) / n, 4
            ),
            "avg_quote_coverage_gain": round(
                sum(c["evidence_quote_coverage_gain"] for c in case_comparisons) / n, 4
            ),
            "without_wiki_avg_citation_precision": round(
                sum(c["without_wiki"]["citation_precision"] for c in case_comparisons) / n, 4
            ),
            "with_wiki_avg_citation_precision": round(
                sum(c["with_wiki"]["citation_precision"] for c in case_comparisons) / n, 4
            ),
        },
        "usage": {
            "without_wiki": {
                "prompt_tokens": no_u.prompt_tokens,
                "completion_tokens": no_u.completion_tokens,
                "total_tokens": no_u.total_tokens,
            },
            "with_wiki": {
                "prompt_tokens": wi_u.prompt_tokens,
                "completion_tokens": wi_u.completion_tokens,
                "total_tokens": wi_u.total_tokens,
            },
            "combined": {
                "prompt_tokens": total_u.prompt_tokens,
                "completion_tokens": total_u.completion_tokens,
                "total_tokens": total_u.total_tokens,
            },
        },
        "cases": case_comparisons,
    }
