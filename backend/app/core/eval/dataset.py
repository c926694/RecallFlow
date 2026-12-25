from dataclasses import dataclass, field


@dataclass(slots=True)
class EvalCaseSpec:
    id: str
    query: str
    expected_answer: str = ""
    expected_doc_ids: list[str] = field(default_factory=list)
    expected_chunk_ids: list[str] = field(default_factory=list)
    expected_tools: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalMetrics:
    recall_at_k: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0
    avg_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "recall_at_k": round(self.recall_at_k, 4),
            "mrr": round(self.mrr, 4),
            "ndcg": round(self.ndcg, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }


@dataclass(slots=True)
class GenerationMetrics:
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    citation_precision: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "faithfulness": round(self.faithfulness, 4),
            "answer_relevance": round(self.answer_relevance, 4),
            "citation_precision": round(self.citation_precision, 4),
        }


@dataclass(slots=True)
class TrajectoryMetrics:
    tool_selection_accuracy: float = 0.0
    avg_steps: float = 0.0
    avg_tokens: float = 0.0
    p95_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "tool_selection_accuracy": round(self.tool_selection_accuracy, 4),
            "avg_steps": round(self.avg_steps, 2),
            "avg_tokens": round(self.avg_tokens, 1),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
        }
