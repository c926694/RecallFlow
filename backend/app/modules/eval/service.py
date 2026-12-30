import asyncio
from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Protocol
import uuid

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.common.snowflake import current_node_id, next_id
from app.common.tx import within_transaction
from app.core.agent.model.provider import ChatProvider
from app.core.eval.dataset import EvalCaseSpec, ExpectedSourceSpec, WikiBenchmarkCaseSpec
from app.core.eval.metrics import compute_baseline_diff
from app.core.eval.runner import (
    AgentEvalExecution,
    EvalRunner,
    run_online_wiki_ab_comparison,
    run_wiki_rag_benchmark_arms,
)
from app.core.eval.scale_stress import (
    SCALE_STRESS_FORBIDDEN_CANARIES,
    build_failed_scale_stress_case,
    build_scale_stress_cases,
    generate_scale_wiki_pages,
    generate_synthetic_distractor_docs,
    generate_versioned_synthetic_docs,
    score_scale_stress_case,
    summarize_scale_stress_results,
)
from app.core.rag.types import RankedHit, SearchMode, SearchRequest, SearchResult
from app.infra.llm.chat import OpenAIChatProvider
from app.infra.llm.resolver import ResolvedProviders
from app.infra.logger import logger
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
from app.modules.knowledge.schemas import KnowledgeBaseReq, WikiPageCreateReq
from app.modules.knowledge.service import KnowledgeService
from app.modules.knowledge.wiki_service import WikiService
from app.modules.user.schemas import RegisterReq
from app.transport.http.response import CODE_EVAL_NOT_FOUND, CODE_KB_NOT_FOUND, BizError

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"


class ProviderResolverProtocol(Protocol):
    async def resolve_providers(self, tenant_id: int, override_embedding_model: str = "") -> ResolvedProviders: ...


class IsolatedTenantManagerProtocol(Protocol):
    async def register(self, req: RegisterReq) -> Any: ...
    async def delete_ephemeral_tenant(self, tenant_id: int) -> None: ...


class EvalService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repo: Repository,
        knowledge: KnowledgeService,
        chat: ChatService,
        providers: ProviderResolverProtocol,
        wiki: WikiService | None = None,
        users: IsolatedTenantManagerProtocol | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._repo = repo
        self._knowledge = knowledge
        self._chat = chat
        self._providers = providers
        self._wiki = wiki
        self._users = users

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

    async def run_wiki_rag_benchmark(
        self,
        top_k: int = 5,
        keep_tenant: bool = False,
        online_deepseek_compare: bool = False,
        online_limit: int = 4,
        online_case_ids: list[str] | None = None,
        online_chat_override: ChatProvider | None = None,
        online_model_override: str = "",
        benchmark_filename: str = "wiki_rag_benchmark_v1.json",
    ) -> dict[str, Any]:
        if self._wiki is None or self._users is None:
            raise RuntimeError("Wiki+RAG 独立基准评测需要注入 WikiService 与 UserService")

        # 1. 加载版本化基准集清单与语料文件
        testdata_dir = Path(__file__).resolve().parents[3] / "testdata"
        manifest_path = testdata_dir / "eval" / benchmark_filename
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        corpus_dir = testdata_dir / str(manifest["corpus_dir"])
        forbidden_canaries = [str(x) for x in (manifest.get("forbidden_canaries") or [])]

        # 2. 创建全新隔离测试租户、同租户非授权私有用户以及跨租户影子隔离空间
        tag = uuid.uuid4().hex[:8]
        bench_reg = await self._users.register(
            RegisterReq(username=f"wbench_{tag}", password="bench_ephemeral_pwd", tenant_name=f"WikiBench-{tag}")
        )
        bench_tenant_id = int(bench_reg.tenant.id)
        bench_user_id = int(bench_reg.user.id)

        peer_reg = await self._users.register(
            RegisterReq(username=f"wpeer_{tag}", password="bench_ephemeral_pwd", tenant_id=str(bench_tenant_id))
        )
        peer_user_id = int(peer_reg.user.id)

        other_reg = await self._users.register(
            RegisterReq(username=f"wother_{tag}", password="bench_ephemeral_pwd", tenant_name=f"WikiShadow-{tag}")
        )
        other_tenant_id = int(other_reg.tenant.id)
        other_user_id = int(other_reg.user.id)

        created_kbs: list[tuple[int, int, str, int]] = []
        kb_id_by_key: dict[str, int] = {}
        kb_key_by_id: dict[int, str] = {}
        seeded_doc_ids: dict[tuple[str, str], str] = {}
        seeded_wiki_ids: dict[tuple[str, str], str] = {}

        try:
            # 3. 同步入库授权多知识库文档与已发布/草稿 Wiki 页面，并写入跨租户与私有库隔离金丝雀数据
            for kb_spec in manifest["knowledge_bases"]:
                kb_key = str(kb_spec["kb_key"])
                kb = await self._knowledge.create_kb(
                    bench_tenant_id,
                    bench_user_id,
                    KnowledgeBaseReq(
                        name=str(kb_spec["name"]),
                        description=str(kb_spec.get("description", "")),
                        visibility=str(kb_spec.get("visibility", "tenant")),
                    ),
                )
                created_kbs.append((bench_tenant_id, bench_user_id, "admin", kb.id))
                kb_id_by_key[kb_key] = kb.id
                kb_key_by_id[kb.id] = kb_key

                local_doc_map: dict[str, str] = {}
                for doc_name in kb_spec.get("documents") or []:
                    doc_path = corpus_dir / str(doc_name)
                    uploaded = await self._knowledge.upload_document(
                        tenant_id=bench_tenant_id,
                        user_id=bench_user_id,
                        kb_id=kb.id,
                        filename=doc_path.name,
                        mime_type="text/markdown",
                        content=doc_path.read_bytes(),
                        publish_event=False,
                    )
                    await self._knowledge.ingest_document(bench_tenant_id, kb.id, uploaded.id, uploaded.version)
                    ready_doc = await self._knowledge.get_document(bench_tenant_id, bench_user_id, uploaded.id)
                    local_doc_map[doc_path.name] = str(ready_doc.id)
                    seeded_doc_ids[(kb_key, doc_path.name)] = str(ready_doc.id)

                for wp in kb_spec.get("wiki_pages") or []:
                    src_ids = [
                        local_doc_map[dname]
                        for dname in (wp.get("source_doc_names") or [])
                        if dname in local_doc_map
                    ]
                    created_page = await self._wiki.create_page(
                        bench_tenant_id,
                        bench_user_id,
                        kb.id,
                        WikiPageCreateReq(
                            slug=str(wp["slug"]),
                            title=str(wp["title"]),
                            page_type=str(wp.get("page_type", "concept")),
                            folder_path=str(wp.get("folder_path", "")),
                            status=str(wp.get("status", "published")),
                            summary=str(wp.get("summary", "")),
                            content=str(wp.get("content", "")),
                            source_doc_ids=src_ids,
                        ),
                    )
                    seeded_wiki_ids[(kb_key, created_page.slug)] = str(created_page.id)

            iso = manifest.get("isolation_fixtures") or {}
            if iso:
                other_kb = await self._knowledge.create_kb(
                    other_tenant_id,
                    other_user_id,
                    KnowledgeBaseReq(name=f"异租户隔离库-{tag}", visibility="tenant"),
                )
                created_kbs.append((other_tenant_id, other_user_id, "admin", other_kb.id))
                ot_doc = iso.get("other_tenant_doc") or {}
                if ot_doc:
                    up_ot = await self._knowledge.upload_document(
                        tenant_id=other_tenant_id,
                        user_id=other_user_id,
                        kb_id=other_kb.id,
                        filename=str(ot_doc["filename"]),
                        mime_type="text/markdown",
                        content=str(ot_doc["content"]).encode("utf-8"),
                        publish_event=False,
                    )
                    await self._knowledge.ingest_document(other_tenant_id, other_kb.id, up_ot.id, up_ot.version)
                ot_wiki = iso.get("other_tenant_wiki") or {}
                if ot_wiki:
                    await self._wiki.create_page(
                        other_tenant_id,
                        other_user_id,
                        other_kb.id,
                        WikiPageCreateReq(
                            slug=str(ot_wiki["slug"]),
                            title=str(ot_wiki["title"]),
                            content=str(ot_wiki["content"]),
                        ),
                    )

                priv_kb = await self._knowledge.create_kb(
                    bench_tenant_id,
                    peer_user_id,
                    KnowledgeBaseReq(name=f"他人私有隔离库-{tag}", visibility="private"),
                )
                created_kbs.append((bench_tenant_id, peer_user_id, "member", priv_kb.id))
                priv_wiki = iso.get("private_other_user_wiki") or {}
                if priv_wiki:
                    await self._wiki.create_page(
                        bench_tenant_id,
                        peer_user_id,
                        priv_kb.id,
                        WikiPageCreateReq(
                            slug=str(priv_wiki["slug"]),
                            title=str(priv_wiki["title"]),
                            content=str(priv_wiki["content"]),
                        ),
                    )

            # 4. 构造样本规范并基于真实 search_knowledge_bases 执行三组对照评测
            cases = _parse_wiki_benchmark_cases(manifest["cases"])
            authorized_kb_ids = [kb_id_by_key[str(k["kb_key"])] for k in manifest["knowledge_bases"]]

            async def _search_exec(
                query: str,
                include_wiki: bool,
                expand_links: bool,
                k: int,
            ) -> tuple[SearchResult, float]:
                t0 = time.monotonic()
                res = await self._knowledge.search_knowledge_bases(
                    tenant_id=bench_tenant_id,
                    user_id=bench_user_id,
                    kb_ids=authorized_kb_ids,
                    req=SearchRequest(
                        query=query,
                        mode=SearchMode.HYBRID,
                        top_k=k,
                        rerank=True,
                        include_wiki=include_wiki,
                        expand_wiki_links=expand_links,
                    ),
                )
                return res, (time.monotonic() - t0) * 1000.0

            arms_report = await run_wiki_rag_benchmark_arms(
                cases=cases,
                search_fn=_search_exec,
                kb_key_by_id=kb_key_by_id,
                top_k=top_k,
                forbidden_canaries=forbidden_canaries,
                seeded_doc_ids=seeded_doc_ids,
                seeded_wiki_ids=seeded_wiki_ids,
            )

            # 5. 执行专项权限、空范围与跨库双链边界探针校验
            sre_kb_id = kb_id_by_key.get("sre_compliance", 0)
            cross_kb_probe = await self._knowledge.search_knowledge_bases(
                tenant_id=bench_tenant_id,
                user_id=bench_user_id,
                kb_ids=[sre_kb_id] if sre_kb_id else [],
                req=SearchRequest(
                    query="P0级重大故障战情室调度规程",
                    mode=SearchMode.HYBRID,
                    top_k=6,
                    rerank=True,
                    include_wiki=True,
                    expand_wiki_links=True,
                ),
            )
            empty_scope_probe = await self._knowledge.search_knowledge_bases(
                tenant_id=bench_tenant_id,
                user_id=bench_user_id,
                kb_ids=[],
                req=SearchRequest(query="云枢2.0分布式网关", mode=SearchMode.HYBRID, top_k=5),
            )
            sre_only_slugs = {c.wiki_slug for c in cross_kb_probe.citations if c.source_type == "wiki"}
            total_canary_leaks = sum(
                int(arms_report["strategies"][arm]["metrics"]["canary_leak_count"])
                for arm in arms_report["strategies"]
            )
            isolation_audit = {
                "isolated_tenant_id": str(bench_tenant_id),
                "canary_leak_count": total_canary_leaks,
                "draft_pages_excluded": "postmortem-draft-2026" not in sre_only_slugs and total_canary_leaks == 0,
                "cross_kb_one_hop_blocked": "aurora-consensus" not in sre_only_slugs
                and all(c.kb_id == sre_kb_id for c in cross_kb_probe.citations),
                "empty_kb_scope_blocked": len(empty_scope_probe.citations) == 0 and len(empty_scope_probe.contexts) == 0,
            }

            # 6. 可选在线环境变量 DeepSeek 有/无 Wiki 回答对照（严禁将密钥存入数据库、文件或日志）
            online_report: dict[str, Any] | None = None
            if online_deepseek_compare or online_chat_override is not None:
                online_report = await self._run_ephemeral_online_ab(
                    all_cases=cases,
                    search_fn=_search_exec,
                    kb_key_by_id=kb_key_by_id,
                    top_k=top_k,
                    online_limit=online_limit,
                    online_case_ids=online_case_ids,
                    chat_override=online_chat_override,
                    model_override=online_model_override,
                )

            cat_counts: dict[str, int] = {}
            for c in cases:
                cat_counts[c.category] = cat_counts.get(c.category, 0) + 1

            report: dict[str, Any] = {
                "suite": "wiki_rag",
                "schema_version": str(manifest["schema_version"]),
                "dataset_version": str(manifest["dataset_version"]),
                "dataset_name": str(manifest["name"]),
                "top_k": top_k,
                "kb_count": len(manifest["knowledge_bases"]),
                "document_count": len(seeded_doc_ids),
                "wiki_page_count": len(seeded_wiki_ids),
                "case_count": len(cases),
                "category_counts": cat_counts,
                "isolation_audit": isolation_audit,
                "strategies": arms_report["strategies"],
                "comparisons": arms_report["comparisons"],
            }
            if online_report is not None:
                report["online_deepseek_ab"] = online_report
            return report
        finally:
            if not keep_tenant:
                # 先删除租户分区，避免知识库清理逐行删除分片。
                await self._users.delete_ephemeral_tenant(bench_tenant_id)
                await self._users.delete_ephemeral_tenant(other_tenant_id)
                for t_id, u_id, role, kid in reversed(created_kbs):
                    await self._knowledge.delete_kb(t_id, u_id, role, kid)

    async def run_scale_stress_benchmark(
        self,
        synthetic_docs: int = 1000,
        sections_per_doc: int = 10,
        synthetic_wiki_pages: int = 60,
        concurrency: int = 8,
        concurrency_levels: Sequence[int] | None = None,
        rounds: int = 2,
        top_k: int = 5,
        ingest_concurrency: int = 4,
        seed: int = 20261229,
        keep_tenant: bool = False,
    ) -> dict[str, Any]:
        if self._wiki is None or self._users is None:
            raise RuntimeError("海量混合检索压力评测需要注入 WikiService 与 UserService")

        raw_levels = list(concurrency_levels) if concurrency_levels else [concurrency]
        active_levels: list[int] = []
        for lv in raw_levels:
            if lv <= 0:
                raise ValueError(f"并发档位必须为正整数，收到：{lv}")
            if lv not in active_levels:
                active_levels.append(lv)
        if not active_levels:
            raise ValueError("至少需要指定一个并发档位")

        # 1. 创建独立隔离测试租户与异租户影子空间，确保测试结束可彻底清理零残留
        tag = uuid.uuid4().hex[:8]
        bench_reg = await self._users.register(
            RegisterReq(username=f"sbench_{tag}", password="bench_ephemeral_pwd", tenant_name=f"ScaleBench-{tag}")
        )
        bench_tenant_id = int(bench_reg.tenant.id)
        bench_user_id = int(bench_reg.user.id)

        other_reg = await self._users.register(
            RegisterReq(username=f"sother_{tag}", password="bench_ephemeral_pwd", tenant_name=f"ScaleShadow-{tag}")
        )
        other_tenant_id = int(other_reg.tenant.id)
        other_user_id = int(other_reg.user.id)

        created_kbs: list[tuple[int, int, str, int]] = []
        try:
            # 2. 创建单一可见混合候选池知识库（真实长文档 + 同名异版 + 合成干扰长文 + Wiki 同池检索，严禁预筛答案库）
            pool_kb = await self._knowledge.create_kb(
                bench_tenant_id,
                bench_user_id,
                KnowledgeBaseReq(
                    name=f"大规模混合候选池-{tag}",
                    description="混合 11 篇真实长文档（含240页PDF）、Wiki、同名异版与合成近似干扰长文的统一检索池",
                    visibility="tenant",
                ),
            )
            created_kbs.append((bench_tenant_id, bench_user_id, "admin", pool_kb.id))

            other_kb = await self._knowledge.create_kb(
                other_tenant_id,
                other_user_id,
                KnowledgeBaseReq(name=f"异租户隔离库-{tag}", visibility="tenant"),
            )
            created_kbs.append((other_tenant_id, other_user_id, "admin", other_kb.id))

            t_ingest_start = time.monotonic()

            # 3. 真实入库 11 篇已有企业长文档（55页 + 240页 PDF 与 9 篇长 Markdown）
            testdata_dir = Path(__file__).resolve().parents[3] / "testdata" / "enterprise_large"
            real_files = sorted(
                {p for pat in ("*.pdf", "*.md") for p in testdata_dir.glob(pat) if p.is_file()},
                key=lambda p: p.name,
            )
            mime_map = {".pdf": "application/pdf", ".md": "text/markdown"}
            real_doc_count = 0
            for doc_file in real_files:
                uploaded = await self._knowledge.upload_document(
                    tenant_id=bench_tenant_id,
                    user_id=bench_user_id,
                    kb_id=pool_kb.id,
                    filename=doc_file.name,
                    mime_type=mime_map.get(doc_file.suffix.lower(), "application/octet-stream"),
                    content=doc_file.read_bytes(),
                    publish_event=False,
                )
                await self._knowledge.ingest_document(bench_tenant_id, pool_kb.id, uploaded.id, uploaded.version)
                real_doc_count += 1

            # 4. 真实入库同名异版与大量各不相同的合成近似干扰长文（受控并发，控制内存与数据库连接）
            versioned_specs = generate_versioned_synthetic_docs()
            distractor_specs = generate_synthetic_distractor_docs(
                count=max(0, synthetic_docs),
                sections_per_doc=sections_per_doc,
                seed=seed,
            )
            all_synth_specs = versioned_specs + distractor_specs
            unique_hashes = {hashlib.sha256(s.content.encode("utf-8")).hexdigest() for s in all_synth_specs}

            ingest_sem = asyncio.Semaphore(max(1, min(ingest_concurrency, 8)))

            async def _ingest_one_synth(filename: str, text_content: str) -> None:
                async with ingest_sem:
                    raw = text_content.encode("utf-8")
                    up = await self._knowledge.upload_document(
                        tenant_id=bench_tenant_id,
                        user_id=bench_user_id,
                        kb_id=pool_kb.id,
                        filename=filename,
                        mime_type="text/markdown",
                        content=raw,
                        publish_event=False,
                    )
                    await self._knowledge.ingest_document(bench_tenant_id, pool_kb.id, up.id, up.version)

            # 分批调度以防大规模文档一次创建过多协程占用内存
            batch_size = 50
            for start in range(0, len(all_synth_specs), batch_size):
                batch = all_synth_specs[start : start + batch_size]
                await asyncio.gather(*[_ingest_one_synth(spec.filename, spec.content) for spec in batch])

            # 写入异租户影子隔离金丝雀文档
            shadow_up = await self._knowledge.upload_document(
                tenant_id=other_tenant_id,
                user_id=other_user_id,
                kb_id=other_kb.id,
                filename="shadow-canary.md",
                mime_type="text/markdown",
                content=(
                    "# 异租户机密规范\n\n"
                    "SCALE_OTHER_TENANT_CANARY_991：HorizonStream 4.0 与 QuantumLedger 5.0 内部机密参数。\n"
                ).encode("utf-8"),
                publish_event=False,
            )
            await self._knowledge.ingest_document(other_tenant_id, other_kb.id, shadow_up.id, shadow_up.version)

            # 5. 写入核心多跳 Wiki、未发布草稿金丝雀与可配置合成干扰 Wiki 页面
            wiki_specs = generate_scale_wiki_pages(
                synthetic_distractor_count=max(0, synthetic_wiki_pages),
                seed=seed,
            )
            for wp in wiki_specs:
                await self._wiki.create_page(
                    bench_tenant_id,
                    bench_user_id,
                    pool_kb.id,
                    WikiPageCreateReq(
                        slug=wp.slug,
                        title=wp.title,
                        page_type="concept",
                        folder_path=wp.folder_path,
                        status=wp.status,
                        summary=wp.summary,
                        content=wp.content,
                    ),
                )

            ingest_seconds = round(time.monotonic() - t_ingest_start, 3)

            # 6. 强校验全部文档均已 ready 且数量与分片完整（任何入库失败立即中止，禁止产出残缺跑分）
            pool_docs = await self._knowledge.list_documents(bench_tenant_id, bench_user_id, pool_kb.id)
            shadow_docs = await self._knowledge.list_documents(other_tenant_id, other_user_id, other_kb.id)
            expected_pool_docs = real_doc_count + len(all_synth_specs)
            expected_published_wikis = sum(1 for w in wiki_specs if w.status == "published")
            draft_wiki_count = len(wiki_specs) - expected_published_wikis
            pool_stats = await self._knowledge.get_visible_pool_stats(bench_tenant_id, bench_user_id)

            _assert_scale_ingest_complete(
                pool_docs=pool_docs,
                shadow_docs=shadow_docs,
                expected_pool_docs=expected_pool_docs,
                expected_published_wikis=expected_published_wikis,
                pool_stats=pool_stats,
            )
            await self._knowledge.analyze_document_chunks(bench_tenant_id)

            # 7. 一次入库后按配置的多个并发档位（如 1,4,8）在完整可见候选池（kb_ids=None，无预筛）上分别压测并独立汇总
            cases = build_scale_stress_cases()
            total_rounds = max(1, rounds)
            concurrency_runs: list[dict[str, Any]] = []
            concurrency_summary: dict[str, dict[str, Any]] = {}

            for conc in active_levels:
                run_summary, run_rows = await self._run_scale_concurrency_tier(
                    tenant_id=bench_tenant_id,
                    user_id=bench_user_id,
                    cases=cases,
                    concurrency=conc,
                    total_rounds=total_rounds,
                    top_k=top_k,
                )
                concurrency_runs.append(
                    {
                        "concurrency": conc,
                        "metrics": run_summary,
                        "case_results": run_rows,
                    }
                )
                concurrency_summary[str(conc)] = {
                    "concurrency": conc,
                    "completed_cleanly": run_summary["completed_cleanly"],
                    "total_requests": run_summary["total_requests"],
                    "success_count": run_summary["success_count"],
                    "failure_count": run_summary["failure_count"],
                    "failure_rate": run_summary["failure_rate"],
                    "throughput_qps": run_summary["throughput_qps"],
                    "avg_latency_ms": run_summary["avg_latency_ms"],
                    "p50_latency_ms": run_summary["p50_latency_ms"],
                    "p95_latency_ms": run_summary["p95_latency_ms"],
                    "p99_latency_ms": run_summary["p99_latency_ms"],
                    "source_recall_at_k": run_summary["source_recall_at_k"],
                    "evidence_recall_at_k": run_summary["evidence_recall_at_k"],
                    "deep_pdf_page_range_accuracy_at_k": run_summary["deep_pdf_page_range_accuracy_at_k"],
                    "mrr": run_summary["mrr"],
                    "unanswerable_false_recall_rate": run_summary["unanswerable_false_recall_rate"],
                    "canary_leak_count": run_summary["canary_leak_count"],
                }

            primary_run = concurrency_runs[-1]
            return {
                "suite": "scale_stress",
                "synthetic_corpus_notice": (
                    "本压力评测在同一可见候选池内混合 11 篇真实企业长文档（含 55 页与 240 页 PDF）、"
                    "合成同名异版长文档、合成多跳 Wiki 与可配置数量各不相同的合成近似干扰长文档（全部合成文档均显式标注且内容哈希互异）。"
                ),
                "config": {
                    "snowflake_node_id": current_node_id(),
                    "synthetic_docs_requested": max(0, synthetic_docs),
                    "versioned_synthetic_docs": len(versioned_specs),
                    "sections_per_doc": sections_per_doc,
                    "synthetic_wiki_pages_requested": max(0, synthetic_wiki_pages),
                    "concurrency": active_levels[-1],
                    "concurrency_levels": active_levels,
                    "rounds": total_rounds,
                    "top_k": top_k,
                    "ingest_concurrency": ingest_concurrency,
                    "seed": seed,
                    "pre_filtered_answer_kb": False,
                },
                "corpus_integrity": {
                    "real_long_docs": real_doc_count,
                    "synthetic_total_docs": len(all_synth_specs),
                    "synthetic_unique_sha256_count": len(unique_hashes),
                    "synthetic_duplicate_count": len(all_synth_specs) - len(unique_hashes),
                    "ready_pool_docs_verified": len(pool_docs),
                    "failed_pool_docs": 0,
                    "draft_wiki_canary_count": draft_wiki_count,
                },
                "candidate_pool_verified": pool_stats,
                "ingest_telemetry": {
                    "ingest_seconds": ingest_seconds,
                    "docs_per_sec": round(pool_stats["visible_doc_count"] / max(0.001, ingest_seconds), 2),
                    "child_chunks_per_sec": round(
                        pool_stats["visible_child_chunk_count"] / max(0.001, ingest_seconds), 2
                    ),
                },
                "concurrency_summary": concurrency_summary,
                "concurrency_runs": concurrency_runs,
                "metrics": primary_run["metrics"],
                "case_results": primary_run["case_results"],
            }
        finally:
            if not keep_tenant:
                # 先删除租户分区，避免知识库清理逐行删除分片。
                await self._users.delete_ephemeral_tenant(bench_tenant_id)
                await self._users.delete_ephemeral_tenant(other_tenant_id)
                for t_id, u_id, role, kid in reversed(created_kbs):
                    await self._knowledge.delete_kb(t_id, u_id, role, kid)

    async def _run_scale_concurrency_tier(
        self,
        tenant_id: int,
        user_id: int,
        cases: Sequence[Any],
        concurrency: int,
        total_rounds: int,
        top_k: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        query_sem = asyncio.Semaphore(max(1, concurrency))
        all_latencies: list[float] = []
        failure_count = 0
        error_records: list[dict[str, Any]] = []
        first_round_rows: dict[str, dict[str, Any]] = {}

        async def _exec_one(round_idx: int, case: Any) -> None:
            nonlocal failure_count
            async with query_sem:
                t0 = time.monotonic()
                try:
                    res = await self._knowledge.search_knowledge_bases(
                        tenant_id=tenant_id,
                        user_id=user_id,
                        kb_ids=None,
                        req=SearchRequest(
                            query=case.query,
                            mode=SearchMode.HYBRID,
                            top_k=top_k,
                            rerank=True,
                            include_wiki=True,
                            expand_wiki_links=True,
                        ),
                    )
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    all_latencies.append(elapsed_ms)
                    if round_idx == 0:
                        first_round_rows[case.id] = score_scale_stress_case(
                            case=case,
                            contexts=res.contexts,
                            citations=res.citations,
                            top_k=top_k,
                            latency_ms=elapsed_ms,
                            forbidden_canaries=SCALE_STRESS_FORBIDDEN_CANARIES,
                        )
                except Exception as exc:
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    failure_count += 1
                    err_type = exc.__class__.__name__
                    err_msg = (str(exc) or err_type)[:300]
                    logger.error(
                        "压力评测检索失败: concurrency=%s round=%s case_id=%s err=%s: %s",
                        concurrency,
                        round_idx,
                        case.id,
                        err_type,
                        err_msg,
                    )
                    error_records.append(
                        {
                            "concurrency": concurrency,
                            "round": round_idx,
                            "case_id": case.id,
                            "error_type": err_type,
                            "error_message": err_msg,
                        }
                    )
                    if round_idx == 0:
                        first_round_rows[case.id] = build_failed_scale_stress_case(
                            case=case,
                            latency_ms=elapsed_ms,
                            error_type=err_type,
                            error_message=err_msg,
                        )

        t_query_start = time.monotonic()
        tasks = [
            _exec_one(r_idx, c)
            for r_idx in range(total_rounds)
            for c in cases
        ]
        await asyncio.gather(*tasks)
        wall_seconds = time.monotonic() - t_query_start

        ordered_rows = [first_round_rows[c.id] for c in cases]
        summary = summarize_scale_stress_results(
            case_rows=ordered_rows,
            all_latencies_ms=all_latencies,
            wall_seconds=wall_seconds,
            total_requests=len(tasks),
            failure_count=failure_count,
            expected_case_count=len(cases),
            error_records=error_records,
        )
        return summary, ordered_rows

    async def _run_ephemeral_online_ab(
        self,
        all_cases: list[WikiBenchmarkCaseSpec],
        search_fn: Any,
        kb_key_by_id: dict[int, str],
        top_k: int,
        online_limit: int,
        online_case_ids: list[str] | None,
        chat_override: ChatProvider | None,
        model_override: str,
    ) -> dict[str, Any]:
        # 仅从进程环境变量构造一次性内存客户端，不写入 tenants.model_config、不落文件、不写带密钥日志
        raw_secret = ""
        if chat_override is not None:
            chat = chat_override
            model_name = model_override or "injected-ephemeral-model"
        else:
            raw_secret = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if not raw_secret:
                raise RuntimeError("未检测到环境变量 DEEPSEEK_API_KEY，无法执行在线 DeepSeek 有/无 Wiki 回答对照")
            base_url = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL).strip() or DEFAULT_DEEPSEEK_BASE_URL
            model_name = os.getenv("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL).strip() or DEFAULT_DEEPSEEK_MODEL
            chat = OpenAIChatProvider(base_url=base_url, api_key=raw_secret, model=model_name)

        if online_case_ids:
            wanted = set(online_case_ids)
            selected = [c for c in all_cases if c.id in wanted]
        else:
            flagged = [c for c in all_cases if c.online_ab_candidate]
            fallback = [c for c in all_cases if c.category in {"multi_source", "wiki_dual_link"}]
            pool = flagged or fallback
            selected = pool[: max(1, online_limit)]

        return await run_online_wiki_ab_comparison(
            cases=selected,
            search_fn=search_fn,
            chat=chat,
            model_name=model_name,
            kb_key_by_id=kb_key_by_id,
            top_k=top_k,
            secret_to_scrub=raw_secret,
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


def _assert_scale_ingest_complete(
    pool_docs: Sequence[Any],
    shadow_docs: Sequence[Any],
    expected_pool_docs: int,
    expected_published_wikis: int,
    pool_stats: dict[str, int],
) -> None:
    # 严禁在存在入库失败、缺篇或零分片文档时继续跑分或输出残缺评测结果
    errors: list[str] = []
    if len(pool_docs) != expected_pool_docs:
        errors.append(f"主候选池文档数量不符：期望 {expected_pool_docs}，实际 {len(pool_docs)}")
    if int(pool_stats.get("visible_doc_count", 0)) != expected_pool_docs:
        errors.append(
            f"数据库可见文档数不符：期望 {expected_pool_docs}，实际 {pool_stats.get('visible_doc_count', 0)}"
        )

    not_ready = [d for d in pool_docs if getattr(d, "status", "") != "ready"]
    if not_ready:
        sample = "; ".join(
            f"{d.filename}(status={d.status}, err={getattr(d, 'error_message', '')[:120]})"
            for d in not_ready[:5]
        )
        errors.append(f"主候选池存在 {len(not_ready)} 篇未就绪/失败文档：{sample}")

    zero_chunks = [
        d
        for d in pool_docs
        if getattr(d, "status", "") == "ready"
        and (int(getattr(d, "parent_chunk_count", 0)) <= 0 or int(getattr(d, "child_chunk_count", 0)) <= 0)
    ]
    if zero_chunks:
        sample = ", ".join(d.filename for d in zero_chunks[:5])
        errors.append(f"主候选池存在 {len(zero_chunks)} 篇零分片文档：{sample}")

    if len(shadow_docs) != 1 or getattr(shadow_docs[0], "status", "") != "ready":
        errors.append(f"异租户隔离金丝雀文档入库未就绪（count={len(shadow_docs)}）")

    if int(pool_stats.get("visible_published_wiki_count", 0)) != expected_published_wikis:
        errors.append(
            f"已发布 Wiki 数量不符：期望 {expected_published_wikis}，实际 {pool_stats.get('visible_published_wiki_count', 0)}"
        )

    if errors:
        detail = " | ".join(errors)
        logger.error("海量混合检索压力评测入库完整性校验失败：%s", detail)
        raise RuntimeError(f"压力评测入库未完整就绪，已中止跑分：{detail}")


def _parse_wiki_benchmark_cases(raw_cases: list[dict[str, Any]]) -> list[WikiBenchmarkCaseSpec]:
    cases: list[WikiBenchmarkCaseSpec] = []
    for idx, item in enumerate(raw_cases, start=1):
        sources = [
            ExpectedSourceSpec(
                kb_key=str(s["kb_key"]),
                source_type=str(s["source_type"]),
                doc_name=str(s.get("doc_name") or ""),
                wiki_slug=str(s.get("wiki_slug") or ""),
                evidence_quotes=[str(q) for q in (s.get("evidence_quotes") or [])],
            )
            for s in (item.get("expected_sources") or [])
        ]
        cases.append(
            WikiBenchmarkCaseSpec(
                id=str(item.get("id") or f"wr-{idx:02d}"),
                category=str(item.get("category") or "general"),
                query=str(item["query"]),
                expected_answer=str(item.get("expected_answer") or ""),
                expected_sources=sources,
                unanswerable=bool(item.get("unanswerable", False)) or len(sources) == 0,
                online_ab_candidate=bool(item.get("online_ab_candidate", False)),
            )
        )
    return cases
