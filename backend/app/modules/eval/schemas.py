from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.common.snowflake import StrInt
from app.modules.eval.models import EvalDataset, EvalRun


class EvalCaseReq(BaseModel):
    id: str = ""
    query: str = Field(min_length=1)
    expected_answer: str = ""
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_chunk_ids: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)


class CreateEvalDatasetReq(BaseModel):
    kb_id: StrInt
    name: str = Field(min_length=1)
    description: str = ""
    cases: list[EvalCaseReq] = Field(min_length=1)


class RunEvalReq(BaseModel):
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["retrieval_only", "full_pipeline"] = "retrieval_only"
    baseline_run_id: StrInt = 0


class EvalDatasetSchema(BaseModel):
    id: StrInt
    kb_id: StrInt
    name: str
    description: str
    cases: list[dict[str, Any]]
    created_at: datetime


class EvalRunSchema(BaseModel):
    id: StrInt
    dataset_id: StrInt
    kb_id: StrInt
    top_k: int
    mode: str
    baseline_run_id: str
    status: str
    vector_metrics: dict[str, Any]
    hybrid_metrics: dict[str, Any]
    generation_metrics: dict[str, Any]
    trajectory_metrics: dict[str, Any]
    baseline_diff: dict[str, Any]
    case_results: list[dict[str, Any]]
    created_at: datetime
    completed_at: datetime | None = None


def to_dataset_schema(ds: EvalDataset) -> EvalDatasetSchema:
    return EvalDatasetSchema(
        id=ds.id,
        kb_id=ds.kb_id,
        name=ds.name,
        description=ds.description,
        cases=list(ds.cases or []),
        created_at=ds.created_at,
    )


def to_run_schema(run: EvalRun) -> EvalRunSchema:
    return EvalRunSchema(
        id=run.id,
        dataset_id=run.dataset_id,
        kb_id=run.kb_id,
        top_k=run.top_k,
        mode=run.mode,
        baseline_run_id=str(run.baseline_run_id) if run.baseline_run_id else "",
        status=run.status,
        vector_metrics=dict(run.vector_metrics or {}),
        hybrid_metrics=dict(run.hybrid_metrics or {}),
        generation_metrics=dict(run.generation_metrics or {}),
        trajectory_metrics=dict(run.trajectory_metrics or {}),
        baseline_diff=dict(run.baseline_diff or {}),
        case_results=list(run.case_results or []),
        created_at=run.created_at,
        completed_at=run.completed_at,
    )
