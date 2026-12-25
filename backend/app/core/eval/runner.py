import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.core.agent.model.provider import ChatProvider
from app.core.agent.types import Citation
from app.core.eval.dataset import EvalCaseSpec, GenerationMetrics, RetrievalMetrics, TrajectoryMetrics
from app.core.eval.metrics import percentile_95, score_generation_case, score_retrieval_case, score_tool_selection
from app.core.rag.types import RankedHit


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
        async def _eval_one(case: EvalCaseSpec) -> tuple[RetrievalMetrics, RetrievalMetrics, GenerationMetrics | None, dict[str, Any] | None, dict[str, Any]]:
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
