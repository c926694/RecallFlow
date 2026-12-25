from dataclasses import dataclass

from app.core.rag.types import ChunkHit, SearchMode


@dataclass(slots=True)
class FusedCandidate:
    hit: ChunkHit
    fused_score: float
    final_score: float


@dataclass(slots=True)
class KBWeightConfig:
    kb_id: int
    vector_weight: float
    keyword_weight: float
    rerank_enabled: bool
    rerank_top_k: int
    score_threshold: float
    embedding_model: str
    name: str


def rrf_fuse(
    vector_lists: list[list[ChunkHit]],
    keyword_lists: list[list[ChunkHit]],
    kb_configs: dict[int, KBWeightConfig],
    mode: SearchMode,
    k: int = 60,
) -> list[FusedCandidate]:
    by_id: dict[int, FusedCandidate] = {}

    for hits in vector_lists:
        for rank_idx, hit in enumerate(hits):
            cfg = kb_configs[hit.kb_id]
            weight = 1.0 if mode == SearchMode.SEMANTIC else cfg.vector_weight
            delta = weight / float(k + 1 + rank_idx)
            existing = by_id.get(hit.chunk_id)
            if existing is None:
                by_id[hit.chunk_id] = FusedCandidate(hit=hit, fused_score=delta, final_score=max(0.0, hit.score))
            else:
                existing.fused_score += delta
                existing.final_score = max(existing.final_score, max(0.0, hit.score))

    for hits in keyword_lists:
        for rank_idx, hit in enumerate(hits):
            cfg = kb_configs[hit.kb_id]
            weight = 1.0 if mode == SearchMode.KEYWORD else cfg.keyword_weight
            delta = weight / float(k + 1 + rank_idx)
            existing = by_id.get(hit.chunk_id)
            if existing is None:
                by_id[hit.chunk_id] = FusedCandidate(hit=hit, fused_score=delta, final_score=min(1.0, max(0.0, hit.score)))
            else:
                existing.fused_score += delta
                existing.final_score = min(1.0, max(existing.final_score, hit.score))

    candidates = list(by_id.values())
    candidates.sort(key=lambda c: (-c.fused_score, c.hit.chunk_id))
    return candidates
