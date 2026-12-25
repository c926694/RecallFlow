import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.common.snowflake import next_id
from app.common.tx import within_transaction
from app.core.eval.dataset import EvalCaseSpec
from app.core.eval.metrics import compute_baseline_diff
from app.core.eval.runner import AgentEvalExecution, EvalRunner
from app.core.rag.types import RankedHit, SearchMode, SearchRequest
from app.infra.llm.resolver import ResolvedProviders
from app.modules.chat.service import ChatService
from app.modules.eval.models import EvalDataset, EvalRun
from app.modules.eval.repository import Repository
from app.modules.eval.schemas import (
    CreateEvalDatasetReq,
    EvalCaseReq,
    EvalDatasetSchema,
    EvalRunSchema,
    RunEvalReq,
    to_dataset_schema,
    to_run_schema,
)
from app.modules.knowledge.schemas import KnowledgeBaseReq
from app.modules.knowledge.service import KnowledgeService
from app.transport.http.response import CODE_EVAL_NOT_FOUND, CODE_KB_NOT_FOUND, BizError


class ProviderResolverProtocol(Protocol):
    async def resolve_providers(self, tenant_id: int, override_embedding_model: str = "") -> ResolvedProviders: ...


class EvalService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repo: Repository,
        knowledge: KnowledgeService,
        chat: ChatService,
        providers: ProviderResolverProtocol,
    ) -> None:
        self._session_factory = session_factory
        self._repo = repo
        self._knowledge = knowledge
        self._chat = chat
        self._providers = providers

    async def create_dataset(self, tenant_id: int, user_id: int, req: CreateEvalDatasetReq) -> EvalDatasetSchema:
        # 1. 校验目标知识库可见性
        visible = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id, [req.kb_id])
        if not visible:
            raise BizError(CODE_KB_NOT_FOUND)
        cases = []
        for idx, item in enumerate(req.cases, start=1):
            d = item.model_dump()
            if not d.get("id"):
                d["id"] = f"case-{idx:02d}"
            cases.append(d)
        async with within_transaction(self._session_factory) as session:
            ds = await self._repo.create_dataset(
                session,
                EvalDataset(
                    id=next_id(),
                    tenant_id=tenant_id,
                    kb_id=req.kb_id,
                    name=req.name.strip(),
                    description=req.description,
                    cases=cases,
                    created_by=user_id,
                ),
            )
        return to_dataset_schema(ds)

    async def list_datasets(self, tenant_id: int, user_id: int) -> list[EvalDatasetSchema]:
        kbs = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id)
        async with self._session_factory() as session:
            items = await self._repo.list_datasets(session, tenant_id, [kb.id for kb in kbs])
        return [to_dataset_schema(d) for d in items]

    async def delete_dataset(self, tenant_id: int, user_id: int, dataset_id: int) -> None:
        async with self._session_factory() as session:
            ds = await self._repo.find_dataset(session, tenant_id, dataset_id)
            if ds is None:
                raise BizError(CODE_EVAL_NOT_FOUND)
        visible = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id, [ds.kb_id])
        if not visible:
            raise BizError(CODE_EVAL_NOT_FOUND)
        async with within_transaction(self._session_factory) as session:
            await self._repo.delete_dataset(session, tenant_id, dataset_id)

    async def list_runs(self, tenant_id: int, user_id: int) -> list[EvalRunSchema]:
        kbs = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id)
        async with self._session_factory() as session:
            items = await self._repo.list_runs(session, tenant_id, [kb.id for kb in kbs])
        return [to_run_schema(r) for r in items]

    async def get_run(self, tenant_id: int, user_id: int, run_id: int) -> EvalRunSchema:
        async with self._session_factory() as session:
            run = await self._repo.find_run(session, tenant_id, run_id)
            if run is None:
                raise BizError(CODE_EVAL_NOT_FOUND)
        visible = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id, [run.kb_id])
        if not visible:
            raise BizError(CODE_EVAL_NOT_FOUND)
        return to_run_schema(run)

    async def run_dataset(
        self, tenant_id: int, user_id: int, dataset_id: int, req: RunEvalReq
    ) -> EvalRunSchema:
        # 1. 加载评测集、知识库配置及可选历史基线运行记录
        async with self._session_factory() as session:
            ds = await self._repo.find_dataset(session, tenant_id, dataset_id)
            if ds is None:
                raise BizError(CODE_EVAL_NOT_FOUND)
            baseline = (
                await self._repo.find_run(session, tenant_id, req.baseline_run_id)
                if req.baseline_run_id > 0
                else None
            )
        visible = await self._knowledge.list_visible_kbs_raw(tenant_id, user_id, [ds.kb_id])
        if not visible:
            raise BizError(CODE_KB_NOT_FOUND)
        kb = visible[0]

        specs = [
            EvalCaseSpec(
                id=str(c.get("id") or f"case-{i}"),
                query=str(c["query"]),
                expected_answer=str(c.get("expected_answer") or ""),
                expected_doc_ids=[str(x) for x in (c.get("expected_doc_ids") or [])],
                expected_chunk_ids=[str(x) for x in (c.get("expected_chunk_ids") or [])],
                expected_tools=[str(x) for x in (c.get("expected_tools") or [])],
            )
            for i, c in enumerate(ds.cases or [], start=1)
        ]

        # 2. 定义检索层回调与可选完整三层（生成忠实度 + Agent 轨迹）回调
        async def _retrieval_fn(query: str, hybrid_rerank: bool) -> tuple[list[RankedHit], float]:
            t0 = time.monotonic()
            res = await self._knowledge.search_knowledge_bases(
                tenant_id=tenant_id,
                user_id=user_id,
                kb_ids=[kb.id],
                req=SearchRequest(
                    query=query,
                    mode=SearchMode.HYBRID if hybrid_rerank else SearchMode.SEMANTIC,
                    top_k=req.top_k,
                    rerank=hybrid_rerank,
                ),
            )
            elapsed = (time.monotonic() - t0) * 1000.0
            if not hybrid_rerank:
                return res.trace.vector_hits, elapsed
            by_id = {h.chunk_id: h for h in res.trace.rrf_hits}
            ranked: list[RankedHit] = []
            for change in res.trace.rerank_changes:
                base = by_id.get(change.chunk_id)
                if base is not None:
                    ranked.append(
                        RankedHit(
                            chunk_id=base.chunk_id,
                            kb_id=base.kb_id,
                            doc_id=base.doc_id,
                            rank=change.rank,
                            score=change.score,
                        )
                    )
            return (ranked or res.trace.rrf_hits), elapsed

        agent_fn = None
        providers = await self._providers.resolve_providers(tenant_id)
        if req.mode == "full_pipeline":

            async def _agent_fn(query: str) -> AgentEvalExecution:
                out = await self._chat.run_stateless_agent_eval(tenant_id, user_id, kb.id, query, max_steps=5)
                return AgentEvalExecution(
                    answer=out["answer"],
                    contexts=out["contexts"],
                    citations=out["citations"],
                    called_tools=out["called_tools"],
                    steps=out["steps"],
                    total_tokens=out["total_tokens"],
                    latency_ms=out["latency_ms"],
                )

            agent_fn = _agent_fn

        # 3. 并发运行评测并计算与历史基线的三层差异
        summary = await EvalRunner(concurrency=3).run(
            cases=specs,
            top_k=req.top_k,
            score_threshold=kb.score_threshold,
            retrieval_fn=_retrieval_fn,
            agent_fn=agent_fn,
            judge_chat=providers.chat,
            judge_configured=providers.chat_configured,
        )

        vec_dict = summary.vector_metrics.to_dict()
        hyb_dict = summary.hybrid_metrics.to_dict()
        gen_dict = summary.generation_metrics.to_dict() if req.mode == "full_pipeline" else {}
        traj_dict = summary.trajectory_metrics.to_dict() if req.mode == "full_pipeline" else {}
        diff_dict = (
            compute_baseline_diff(
                hyb_dict,
                dict(baseline.hybrid_metrics or {}),
                gen_dict,
                dict(baseline.generation_metrics or {}),
                traj_dict,
                dict(baseline.trajectory_metrics or {}),
            )
            if baseline is not None
            else {}
        )

        # 4. 持久化评测报告
        async with within_transaction(self._session_factory) as session:
            run = await self._repo.create_run(
                session,
                EvalRun(
                    id=next_id(),
                    tenant_id=tenant_id,
                    dataset_id=ds.id,
                    kb_id=kb.id,
                    top_k=req.top_k,
                    mode=req.mode,
                    baseline_run_id=baseline.id if baseline is not None else 0,
                    status="completed",
                    vector_metrics=vec_dict,
                    hybrid_metrics=hyb_dict,
                    generation_metrics=gen_dict,
                    trajectory_metrics=traj_dict,
                    baseline_diff=diff_dict,
                    case_results=summary.case_results,
                    created_by=user_id,
                    completed_at=datetime.now(timezone.utc),
                ),
            )
        return to_run_schema(run)

    async def seed_enterprise_benchmark(self, tenant_id: int, user_id: int) -> dict[str, Any]:
        return await self._seed_benchmark_from_dir(
            tenant_id=tenant_id,
            user_id=user_id,
            kb_name="星云科技企业知识库（基准集）",
            kb_description="自动导入的企业产品手册、会议纪要、员工手册与技术方案基准语料",
            corpus_subdir="enterprise",
            benchmark_filename="enterprise_benchmark.json",
            glob_patterns=("*.md",),
        )

    async def seed_large_enterprise_benchmark(self, tenant_id: int, user_id: int) -> dict[str, Any]:
        return await self._seed_benchmark_from_dir(
            tenant_id=tenant_id,
            user_id=user_id,
            kb_name="大规模真实企业文档知识库（54题基准集）",
            kb_description="基于阿里巴巴 Java 开发手册、AWS Well-Architected Security Pillar、阿里云 AI Agent 白皮书与 Google 代码审查规范构建的大规模企业检索评测库",
            corpus_subdir="enterprise_large",
            benchmark_filename="enterprise_large_benchmark.json",
            glob_patterns=("*.pdf", "*.md"),
        )

    async def _seed_benchmark_from_dir(
        self,
        tenant_id: int,
        user_id: int,
        kb_name: str,
        kb_description: str,
        corpus_subdir: str,
        benchmark_filename: str,
        glob_patterns: tuple[str, ...],
    ) -> dict[str, Any]:
        # 1. 创建目标基准知识库并导入指定目录下的企业文档语料
        testdata_dir = Path(__file__).resolve().parents[3] / "testdata"
        bench_path = testdata_dir / "eval" / benchmark_filename
        source = json.loads(bench_path.read_text(encoding="utf-8"))

        kb = await self._knowledge.create_kb(
            tenant_id,
            user_id,
            KnowledgeBaseReq(
                name=kb_name,
                description=kb_description,
            ),
        )
        corpus_dir = testdata_dir / corpus_subdir
        files: list[Path] = []
        for pattern in glob_patterns:
            files.extend(corpus_dir.glob(pattern))
        files = sorted({p for p in files if p.is_file()}, key=lambda p: p.name)

        mime_by_ext = {
            ".md": "text/markdown",
            ".pdf": "application/pdf",
            ".txt": "text/plain",
            ".html": "text/html",
        }
        doc_id_by_name: dict[str, str] = {}
        docs: list[dict[str, Any]] = []
        for doc_file in files:
            uploaded = await self._knowledge.upload_document(
                tenant_id=tenant_id,
                user_id=user_id,
                kb_id=kb.id,
                filename=doc_file.name,
                mime_type=mime_by_ext.get(doc_file.suffix.lower(), "application/octet-stream"),
                content=doc_file.read_bytes(),
                publish_event=False,
            )
            # 直接同步完成基准语料入库，确保评测立即可用
            await self._knowledge.ingest_document(tenant_id, kb.id, uploaded.id, uploaded.version)
            ready_doc = await self._knowledge.get_document(tenant_id, user_id, uploaded.id)
            doc_id_by_name[doc_file.name] = str(ready_doc.id)
            docs.append(ready_doc.model_dump(mode="json"))

        # 2. 绑定已入库文档 ID 创建评测测试集
        case_reqs: list[EvalCaseReq] = []
        for item in source["cases"]:
            doc_ids = [doc_id_by_name[name] for name in item.get("expected_doc_names", []) if name in doc_id_by_name]
            case_reqs.append(
                EvalCaseReq(
                    id=str(item.get("id", "")),
                    query=str(item["query"]),
                    expected_answer=str(item.get("expected_answer", "")),
                    expected_doc_ids=doc_ids,
                    expected_tools=list(item.get("expected_tools") or ["search_knowledge"]),
                )
            )
        dataset = await self.create_dataset(
            tenant_id,
            user_id,
            CreateEvalDatasetReq(
                kb_id=kb.id,
                name=str(source["name"]),
                description=str(source.get("description", "")),
                cases=case_reqs,
            ),
        )
        return {
            "kb": kb.model_dump(mode="json"),
            "documents": docs,
            "dataset": dataset.model_dump(mode="json"),
        }
