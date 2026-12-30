from dataclasses import dataclass, field
from typing import Any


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


@dataclass(slots=True)
class ExpectedSourceSpec:
    kb_key: str
    source_type: str
    doc_name: str = ""
    wiki_slug: str = ""
    evidence_quotes: list[str] = field(default_factory=list)

    def canonical_key(self) -> tuple[str, str, str]:
        identifier = self.wiki_slug if self.source_type == "wiki" else self.doc_name
        return (self.kb_key, self.source_type, identifier)

    def label(self) -> str:
        identifier = self.wiki_slug if self.source_type == "wiki" else self.doc_name
        return f"{self.kb_key}:{self.source_type}:{identifier}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kb_key": self.kb_key,
            "source_type": self.source_type,
            "doc_name": self.doc_name,
            "wiki_slug": self.wiki_slug,
            "evidence_quotes": list(self.evidence_quotes),
        }


@dataclass(slots=True)
class WikiBenchmarkCaseSpec:
    id: str
    category: str
    query: str
    expected_answer: str = ""
    expected_sources: list[ExpectedSourceSpec] = field(default_factory=list)
    unanswerable: bool = False
    online_ab_candidate: bool = False


@dataclass(slots=True)
class WikiArmAggregateMetrics:
    strategy: str
    total_cases: int = 0
    answerable_cases: int = 0
    unanswerable_cases: int = 0
    source_recall_at_k: float = 0.0
    source_mrr: float = 0.0
    evidence_recall_at_k: float = 0.0
    evidence_mrr: float = 0.0
    unanswerable_false_recall_rate: float = 0.0
    unanswerable_false_recall_count: int = 0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    canary_leak_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "total_cases": self.total_cases,
            "answerable_cases": self.answerable_cases,
            "unanswerable_cases": self.unanswerable_cases,
            "source_recall_at_k": round(self.source_recall_at_k, 4),
            "source_mrr": round(self.source_mrr, 4),
            "evidence_recall_at_k": round(self.evidence_recall_at_k, 4),
            "evidence_mrr": round(self.evidence_mrr, 4),
            "unanswerable_false_recall_rate": round(self.unanswerable_false_recall_rate, 4),
            "unanswerable_false_recall_count": self.unanswerable_false_recall_count,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "canary_leak_count": self.canary_leak_count,
        }
