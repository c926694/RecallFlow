from typing import Any

from fastapi import APIRouter, Depends

from app.bootstrap.dependencies import CurrentAuth, get_current_auth, get_eval_service
from app.modules.eval.schemas import CreateEvalDatasetReq, EvalDatasetSchema, EvalRunSchema, RunEvalReq
from app.modules.eval.service import EvalService
from app.transport.http.response import Response, ok

router = APIRouter(prefix="/eval", tags=["eval"], dependencies=[Depends(get_current_auth)])


# 创建或导入自动化评测测试集接口
@router.post("/datasets")
async def create_dataset(
    req: CreateEvalDatasetReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: EvalService = Depends(get_eval_service),
) -> Response[EvalDatasetSchema]:
    return ok(await svc.create_dataset(auth.tenant_id, auth.user_id, req))


# 列出当前可见知识库的评测测试集接口
@router.get("/datasets")
async def list_datasets(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: EvalService = Depends(get_eval_service),
) -> Response[list[EvalDatasetSchema]]:
    return ok(await svc.list_datasets(auth.tenant_id, auth.user_id))


# 一键导入企业语料与 12 题评测基准集接口
@router.post("/datasets/seed-benchmark")
async def seed_benchmark(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: EvalService = Depends(get_eval_service),
) -> Response[dict[str, Any]]:
    return ok(await svc.seed_enterprise_benchmark(auth.tenant_id, auth.user_id))


# 一键导入大规模真实企业文档语料与 54 题评测基准集接口
@router.post("/datasets/seed-large-benchmark")
async def seed_large_benchmark(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: EvalService = Depends(get_eval_service),
) -> Response[dict[str, Any]]:
    return ok(await svc.seed_large_enterprise_benchmark(auth.tenant_id, auth.user_id))


# 删除指定评测测试集接口
@router.delete("/datasets/{dataset_id}")
async def delete_dataset(
    dataset_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: EvalService = Depends(get_eval_service),
) -> Response[None]:
    await svc.delete_dataset(auth.tenant_id, auth.user_id, dataset_id)
    return ok(None)


# 执行离线自动化评测（支持仅检索对比或三层全链路评测及历史基线对比）接口
@router.post("/datasets/{dataset_id}/run")
async def run_dataset(
    dataset_id: int,
    req: RunEvalReq | None = None,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: EvalService = Depends(get_eval_service),
) -> Response[EvalRunSchema]:
    return ok(await svc.run_dataset(auth.tenant_id, auth.user_id, dataset_id, req or RunEvalReq()))


# 列出评测历史运行记录接口
@router.get("/runs")
async def list_runs(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: EvalService = Depends(get_eval_service),
) -> Response[list[EvalRunSchema]]:
    return ok(await svc.list_runs(auth.tenant_id, auth.user_id))


# 获取单次评测详细报告与逐条用例命中对比接口
@router.get("/runs/{run_id}")
async def get_run(
    run_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: EvalService = Depends(get_eval_service),
) -> Response[EvalRunSchema]:
    return ok(await svc.get_run(auth.tenant_id, auth.user_id, run_id))
