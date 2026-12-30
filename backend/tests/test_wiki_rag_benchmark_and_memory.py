from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any
import uuid

import httpx
import pytest
from sqlalchemy import select

from app.cli.eval import _write_safe_json_report
from app.common.text import estimate_tokens
from app.core.agent.collaboration.runtime import CollaborationRuntime
from app.core.agent.memory.manager import (
    DEFAULT_MEMORY_BUDGET_CHARS,
    CandidateMemory,
    MemoryAction,
    MemoryEvolutionManager,
    MemoryRecord,
    format_memories_within_budget,
)
from app.core.agent.sandbox.manager import SandboxManager
from app.core.agent.types import Citation
from app.core.eval.dataset import ExpectedSourceSpec, WikiBenchmarkCaseSpec
from app.core.eval.metrics import score_wiki_rag_search_result
from app.core.rag.retrieval.wiki import fuse_document_and_wiki_contexts, search_and_expand_wiki
from app.core.rag.types import ContextBlock, RetrievalTrace, SearchResult, WikiPageRecord
from app.infra.llm.web_search import WebSearchClient
from app.modules.chat.tools import build_agent_tools
from app.modules.user.models import Tenant


@pytest.mark.asyncio
async def test_wiki_fusion_guards_against_weak_wiki_crowding_and_tool_scope_leaks(
    client: httpx.AsyncClient,
) -> None:
    # 1. 验证 5 条高置信文档存在时，弱相关 Wiki 候选绝不会通过多样性保底槽挤掉第 5 条高置信文档
    high_docs = [
        ContextBlock(
            citation=Citation(
                index=i,
                kb_id=10,
                kb_name="架构库",
                doc_id=100 + i,
                doc_name=f"doc_{i}.md",
                chunk_id=1000 + i,
                score=round(0.92 - i * 0.04, 4),
                source_type="document",
            ),
            content=f"高置信核心技术规范正文片段 #{i}，规定生产阈值为 {i * 100}。",
        )
        for i in range(1, 6)
    ]
    weak_wiki = [
        ContextBlock(
            citation=Citation(
                index=1,
                kb_id=10,
                kb_name="架构库",
                doc_id=901,
                doc_name="Wiki: 边缘弱相关页",
                score=0.27,
                source_type="wiki",
                wiki_slug="weak-note",
            ),
            content="# 边缘弱相关页\n仅擦边提及通用名词，置信度远低于主文档。",
        )
    ]
    fused_weak = fuse_document_and_wiki_contexts(high_docs, weak_wiki, top_k=5)
    assert len(fused_weak) == 5
    assert all(b.citation.source_type == "document" for b in fused_weak)
    assert [b.citation.index for b in fused_weak] == [1, 2, 3, 4, 5]

    # 2. 验证高置信互补 Wiki 候选（分值充足且与末位文档分差可控）能正常进入融合结果并保持角标连续
    strong_wiki = [
        ContextBlock(
            citation=Citation(
                index=1,
                kb_id=10,
                kb_name="架构库",
                doc_id=902,
                doc_name="Wiki: 强相关协同规程",
                score=0.64,
                source_type="wiki",
                wiki_slug="strong-sop",
                wiki_version=3,
            ),
            content="# 强相关协同规程\n补充关键双签与回退时间约束。",
        )
    ]
    fused_strong = fuse_document_and_wiki_contexts(high_docs, strong_wiki, top_k=5)
    assert any(b.citation.source_type == "wiki" and b.citation.wiki_slug == "strong-sop" for b in fused_strong)
    assert [b.citation.index for b in fused_strong] == [1, 2, 3, 4, 5]

    # 3. 验证同库一跳扩展结合锚点上下文排序、标记方向（outbound/inbound）与版本号，且过滤草稿与异库页面
    pages = [
        WikiPageRecord(
            id=1,
            kb_id=10,
            slug="hub-seed",
            title="核心网关调度总览",
            folder_path="架构",
            summary="网关总览",
            content="常规监控参见 [[ unrelated-a ]] 与 [[ unrelated-b ]]；紧急熔断双签细则参见 [[target-breaker|紧急熔断双签开关]]；草稿 [[draft-secret]]。",
            outbound_links=["unrelated-a", "unrelated-b", "target-breaker", "draft-secret", "other-kb-page"],
            source_doc_ids=["501"],
            status="published",
            version=4,
        ),
        WikiPageRecord(
            id=2,
            kb_id=10,
            slug="unrelated-a",
            title="行政值班表",
            folder_path="日常",
            summary="",
            content="前台绿植养护排班说明。",
            status="published",
            version=1,
        ),
        WikiPageRecord(
            id=3,
            kb_id=10,
            slug="unrelated-b",
            title="食堂菜单",
            folder_path="日常",
            summary="",
            content="每周五供应特色面点。",
            status="published",
            version=1,
        ),
        WikiPageRecord(
            id=4,
            kb_id=10,
            slug="target-breaker",
            title="硬件旁路令牌细则",
            folder_path="应急",
            summary="",
            content="需双人硬件密钥联合签名，生效 45 分钟自动恢复。",
            status="published",
            version=2,
        ),
        WikiPageRecord(
            id=5,
            kb_id=10,
            slug="backlink-drill",
            title="第四季度断网演练复盘",
            folder_path="演练",
            summary="",
            content="本次熔断演练全面检验了 [[hub-seed]] 的容灾切换能力，耗时 1.2 秒。",
            outbound_links=["hub-seed"],
            status="published",
            version=1,
        ),
        WikiPageRecord(
            id=6,
            kb_id=10,
            slug="draft-secret",
            title="未发布草稿",
            folder_path="架构",
            summary="",
            content="DRAFT_CANARY_NEVER_EXPOSE",
            status="draft",
            version=1,
        ),
        WikiPageRecord(
            id=7,
            kb_id=99,
            slug="other-kb-page",
            title="跨库同名页",
            folder_path="架构",
            summary="",
            content="OTHER_KB_NEVER_EXPAND",
            status="published",
            version=1,
        ),
    ]
    w_blocks, _, exp_trace = search_and_expand_wiki(
        queries=["核心网关调度总览的紧急熔断演练规定"],
        pages=pages,
        kb_names={10: "架构库"},
        top_k=5,
        expand_links=True,
        max_neighbors=2,
    )
    slugs = [b.citation.wiki_slug for b in w_blocks]
    assert "hub-seed" in slugs
    assert "target-breaker" in slugs
    assert "draft-secret" not in slugs
    assert "other-kb-page" not in slugs
    seed_cit = next(b.citation for b in w_blocks if b.citation.wiki_slug == "hub-seed")
    assert seed_cit.wiki_version == 4
    assert seed_cit.source_doc_ids == ["501"]
    hop_cit = next(b.citation for b in w_blocks if b.citation.wiki_slug == "target-breaker")
    assert hop_cit.linked_from_slug == "hub-seed"
    assert hop_cit.link_direction == "outbound"
    assert any(item["direction"] in {"outbound", "inbound"} for item in exp_trace)

    # 4. 验证 chat/tools 中空 kb_map 不回退全库、全 Wiki 工具强校验授权 kb_map 且拒绝读取草稿页
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    suf = uuid.uuid4().hex[:6]
    reg = (
        await client.post(
            "/api/v1/auth/register",
            json={"username": f"tscope_{suf}", "password": "p", "tenant_name": f"ToolScope-{suf}"},
        )
    ).json()["data"]
    hdrs = {"Authorization": f"Bearer {reg['token']}"}
    t_id = int(reg["tenant"]["id"])
    u_id = int(reg["user"]["id"])

    kb1 = int((await client.post("/api/v1/kbs", headers=hdrs, json={"name": f"授权库1-{suf}"})).json()["data"]["id"])
    kb2 = int((await client.post("/api/v1/kbs", headers=hdrs, json={"name": f"未绑定库2-{suf}"})).json()["data"]["id"])
    await client.post(
        f"/api/v1/kbs/{kb1}/wiki/pages",
        headers=hdrs,
        json={"slug": "pub-doc", "title": "已发布页", "status": "published", "content": "正式发布内容"},
    )
    await client.post(
        f"/api/v1/kbs/{kb1}/wiki/pages",
        headers=hdrs,
        json={"slug": "draft-doc", "title": "草稿页", "status": "draft", "content": "内部草稿内容"},
    )
    await client.post(
        f"/api/v1/kbs/{kb2}/wiki/pages",
        headers=hdrs,
        json={"slug": "kb2-secret", "title": "未绑定库页面", "status": "published", "content": "UNBOUND_KB2_CONTENT"},
    )

    empty_tools = build_agent_tools(
        tenant_id=t_id,
        user_id=u_id,
        session_id=1,
        kb_map={},
        knowledge=container.knowledge_service,
        wiki=container.wiki_service,
        memories=container.memory_service,
        web_search=WebSearchClient("", "", ""),
        sandbox=SandboxManager(base_dir=".scratch/test_sandboxes"),
        collab=CollaborationRuntime(container.chat_service._collab._store),
        recent_history=[],
        enable_sandbox=False,
    )
    empty_res = await empty_tools.execute_safe("search_knowledge", {"query": "正式发布内容"}, call_id="c_empty")
    assert empty_res.data["citations"] == []
    assert "未绑定授权知识库" in empty_res.output

    scoped_tools = build_agent_tools(
        tenant_id=t_id,
        user_id=u_id,
        session_id=2,
        kb_map={kb1: "授权库1"},
        knowledge=container.knowledge_service,
        wiki=container.wiki_service,
        memories=container.memory_service,
        web_search=WebSearchClient("", "", ""),
        sandbox=SandboxManager(base_dir=".scratch/test_sandboxes"),
        collab=CollaborationRuntime(container.chat_service._collab._store),
        recent_history=[],
        enable_sandbox=False,
    )
    list_out = await scoped_tools.execute_safe("wiki_list_pages", {"kb_id": str(kb1)}, call_id="c_wlist")
    assert "pub-doc" in list_out.output
    assert "draft-doc" not in list_out.output

    pub_read = await scoped_tools.execute_safe("wiki_read_page", {"kb_id": str(kb1), "slug": "pub-doc"}, call_id="c_wpub")
    assert pub_read.success is True
    assert len(pub_read.data["citations"]) == 1
    assert pub_read.data["citations"][0].source_type == "wiki"

    draft_read = await scoped_tools.execute_safe("wiki_read_page", {"kb_id": str(kb1), "slug": "draft-doc"}, call_id="c_wdraft")
    assert draft_read.success is False
    assert "尚未发布" in (draft_read.error or draft_read.output)

    cross_kb_read = await scoped_tools.execute_safe("wiki_read_page", {"kb_id": str(kb2), "slug": "kb2-secret"}, call_id="c_wcross")
    assert cross_kb_read.success is False
    assert "不在当前会话授权范围内" in (cross_kb_read.error or cross_kb_read.output)


def test_strict_context_and_citation_scorer_ignores_trace_and_checks_kb_type_and_quotes() -> None:
    case = WikiBenchmarkCaseSpec(
        id="strict-01",
        category="multi_source",
        query="测试严格上下文与引用评分",
        expected_sources=[
            ExpectedSourceSpec(
                kb_key="kb_alpha",
                source_type="wiki",
                wiki_slug="target-slug",
                evidence_quotes=["Leader 租约 1200ms"],
            )
        ],
    )
    # 故意构造 trace 命中但最终 contexts/citations 属于错误知识库或错误 source_type 的结果
    fake_res = SearchResult(
        contexts=[
            ContextBlock(
                citation=Citation(
                    index=1,
                    kb_id=200,
                    kb_name="kb_beta",
                    doc_id=88,
                    doc_name="Wiki: target-slug",
                    source_type="wiki",
                    wiki_slug="target-slug",
                    score=0.9,
                ),
                content="Leader 租约 1200ms",
            ),
            ContextBlock(
                citation=Citation(
                    index=2,
                    kb_id=100,
                    kb_name="kb_alpha",
                    doc_id=99,
                    doc_name="target-slug",
                    source_type="document",
                    wiki_slug="",
                    score=0.8,
                ),
                content="Leader 租约 1200ms",
            ),
        ],
        citations=[],
        trace=RetrievalTrace(wiki_hits=[{"kb_id": "100", "slug": "target-slug", "score": 0.99}]),
    )
    fake_res.citations = [b.citation for b in fake_res.contexts]

    wrong_kb_or_type = score_wiki_rag_search_result(
        case=case,
        contexts=fake_res.contexts,
        citations=fake_res.citations,
        kb_key_by_id={100: "kb_alpha", 200: "kb_beta"},
        top_k=5,
        latency_ms=10.0,
    )
    assert wrong_kb_or_type["source_recall_at_k"] == 0.0
    assert wrong_kb_or_type["evidence_recall_at_k"] == 0.0

    # 来源正确但正文缺少预期证据原文片段时：source_recall=1.0 而 evidence_recall=0.0
    missing_quote_block = ContextBlock(
        citation=Citation(
            index=1,
            kb_id=100,
            kb_name="kb_alpha",
            doc_id=77,
            doc_name="Wiki: target-slug",
            source_type="wiki",
            wiki_slug="target-slug",
            score=0.91,
        ),
        content="本段仅描述概述背景，不包含具体毫秒阈值。",
    )
    partial = score_wiki_rag_search_result(
        case=case,
        contexts=[missing_quote_block],
        citations=[missing_quote_block.citation],
        kb_key_by_id={100: "kb_alpha"},
        top_k=5,
        latency_ms=8.0,
        seeded_wiki_ids={("kb_alpha", "target-slug"): "77"},
    )
    assert partial["source_recall_at_k"] == 1.0
    assert partial["evidence_recall_at_k"] == 0.0
    assert partial["missing_evidence"][0]["missing_quotes"] == ["Leader 租约 1200ms"]


@pytest.mark.asyncio
async def test_wiki_rag_versioned_benchmark_three_arms_and_legacy_compatibility(
    client: httpx.AsyncClient,
) -> None:
    # 1. 校验原 12 题与 54 题基准文件完整保留、新增版本化基准样本 >= 30 条且无模板重复
    eval_dir = Path(__file__).resolve().parents[1] / "testdata" / "eval"
    std_data = json.loads((eval_dir / "enterprise_benchmark.json").read_text(encoding="utf-8"))
    lrg_data = json.loads((eval_dir / "enterprise_large_benchmark.json").read_text(encoding="utf-8"))
    wiki_data = json.loads((eval_dir / "wiki_rag_benchmark_v1.json").read_text(encoding="utf-8"))
    assert len(std_data["cases"]) == 12
    assert len(lrg_data["cases"]) == 54
    assert len(wiki_data["cases"]) >= 30
    queries = [c["query"].strip() for c in wiki_data["cases"]]
    assert len(set(queries)) == len(queries)

    # 2. 在隔离测试租户上运行真实三组对照基准（仅混合重排文档、+Wiki、+一跳）
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    report = await container.eval_service.run_wiki_rag_benchmark(top_k=5, keep_tenant=False)

    assert report["dataset_version"] == "wiki-rag-bench-2026.12.v1"
    assert report["case_count"] == len(wiki_data["cases"])
    assert set(report["category_counts"].keys()) == {
        "document_only",
        "wiki_only",
        "wiki_dual_link",
        "multi_source",
        "near_distractor",
        "unanswerable",
    }
    iso = report["isolation_audit"]
    assert iso["canary_leak_count"] == 0
    assert iso["draft_pages_excluded"] is True
    assert iso["cross_kb_one_hop_blocked"] is True
    assert iso["empty_kb_scope_blocked"] is True

    doc_arm = report["strategies"]["doc_hybrid_rerank"]
    wiki_arm = report["strategies"]["doc_plus_wiki"]
    hop_arm = report["strategies"]["doc_plus_wiki_one_hop"]

    # 纯文档组无法命中 Wiki 专属知识，但纯文档题保持高召回；+Wiki 与 +一跳逐级显著提升且不挤掉纯文档召回
    assert doc_arm["group_metrics"]["document_only"]["evidence_recall_at_k"] == 1.0
    assert wiki_arm["group_metrics"]["document_only"]["evidence_recall_at_k"] == 1.0
    assert hop_arm["group_metrics"]["document_only"]["evidence_recall_at_k"] == 1.0

    assert wiki_arm["metrics"]["evidence_recall_at_k"] > doc_arm["metrics"]["evidence_recall_at_k"] + 0.35
    assert hop_arm["group_metrics"]["wiki_dual_link"]["evidence_recall_at_k"] > wiki_arm["group_metrics"]["wiki_dual_link"]["evidence_recall_at_k"]
    assert hop_arm["metrics"]["evidence_recall_at_k"] >= 0.95
    assert hop_arm["metrics"]["source_mrr"] >= 0.95
    assert hop_arm["metrics"]["unanswerable_false_recall_rate"] <= 0.2
    assert hop_arm["metrics"]["p95_latency_ms"] > 0.0

    # 校验临时隔离租户已清理干净
    async with container.session_factory() as session:
        rem = (
            await session.execute(select(Tenant).where(Tenant.id == int(iso["isolated_tenant_id"])))
        ).scalar_one_or_none()
    assert rem is None


@pytest.mark.asyncio
async def test_ephemeral_online_ab_no_secret_persistence_with_local_mock(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    canary_secret = f"sk-ephemeral-canary-{uuid.uuid4().hex}"

    class _LocalMockDeepSeekHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {canary_secret}":
                self.send_response(401)
                self.end_headers()
                return
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.loads(raw.decode("utf-8"))
            user_text = "\n".join(m.get("content", "") for m in body.get("messages", []))
            # 仅原样复述检索上下文中实际出现的事实与角标，真实反映有/无 Wiki 的上下文差异
            synthesized = f"基于召回证据回答 [1]：{user_text[:900]}"
            resp = {
                "id": "mock-cmpl-1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": synthesized}}],
                "usage": {"prompt_tokens": 310, "completion_tokens": 95, "total_tokens": 405},
            }
            payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LocalMockDeepSeekHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        monkeypatch.setenv("DEEPSEEK_API_KEY", canary_secret)
        monkeypatch.setenv("DEEPSEEK_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")

        container = client._transport.app.state.container  # type: ignore[attr-defined]
        with caplog.at_level(logging.DEBUG):
            report = await container.eval_service.run_wiki_rag_benchmark(
                top_k=5,
                keep_tenant=False,
                online_deepseek_compare=True,
                online_case_ids=["wr-link-01", "wr-multi-01"],
            )

        ab = report["online_deepseek_ab"]
        assert ab["secret_persisted"] is False
        assert ab["case_count"] == 2
        assert ab["summary"]["with_wiki_avg_quote_coverage"] > ab["summary"]["without_wiki_avg_quote_coverage"]
        assert ab["usage"]["without_wiki"]["total_tokens"] == 810
        assert ab["usage"]["with_wiki"]["total_tokens"] == 810
        assert ab["usage"]["combined"]["total_tokens"] == 1620

        out_file = tmp_path / "wiki_ab_report.json"
        _write_safe_json_report(report, str(out_file))
        written_text = out_file.read_text(encoding="utf-8")
        assert canary_secret not in written_text
        assert canary_secret not in caplog.text

        # 核实数据库全部租户配置中绝无写入该环境变量密钥
        async with container.session_factory() as session:
            tenants = list((await session.execute(select(Tenant))).scalars().all())
        for t in tenants:
            assert canary_secret not in json.dumps(t.model_config or {}, ensure_ascii=False)
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.asyncio
async def test_optional_live_deepseek_wiki_ab_comparison(client: httpx.AsyncClient) -> None:
    # 可选真实 DeepSeek 在线对照入口：仅在调用方显式设置 RUN_DEEPSEEK_LIVE_COMPARE=1 与 DEEPSEEK_API_KEY 时触发
    if os.getenv("RUN_DEEPSEEK_LIVE_COMPARE", "").strip() != "1" or not os.getenv("DEEPSEEK_API_KEY", "").strip():
        pytest.skip("默认离线模式不发起外部网络请求；设置 RUN_DEEPSEEK_LIVE_COMPARE=1 与 DEEPSEEK_API_KEY 可调用在线有/无 Wiki 回答对照")

    secret = os.environ["DEEPSEEK_API_KEY"].strip()
    container = client._transport.app.state.container  # type: ignore[attr-defined]
    report = await container.eval_service.run_wiki_rag_benchmark(
        top_k=5,
        keep_tenant=False,
        online_deepseek_compare=True,
        online_limit=3,
    )
    ab = report["online_deepseek_ab"]
    assert ab["case_count"] >= 1
    assert ab["usage"]["combined"]["total_tokens"] > 0
    assert secret not in json.dumps(report, ensure_ascii=False)


@pytest.mark.asyncio
async def test_memory_offline_evolution_general_regression_and_budget() -> None:
    mgr = MemoryEvolutionManager(None)  # type: ignore[arg-type]

    # 覆盖跨领域通用句式（同义改写、指令倒装、细节扩充、单值槽位替换、数值演进、极性反转、开放谓词新增）
    general_matrix: dict[MemoryAction, list[tuple[str, str, str]]] = {
        MemoryAction.NOOP: [
            ("fact", "主力开发工具是 Rust", "主力开发工具是 Rust。"),
            ("profile", "我常住在深圳", "我的居住地是深圳"),
            ("preference", "我偏好简洁列表回答", "回答请用简洁列表"),
            ("profile", "我在杭州滨江办公", "我在杭州办公"),
            ("preference", "I prefer concise markdown tables", "Please use concise markdown tables"),
        ],
        MemoryAction.UPDATE: [
            ("fact", "服务端使用 Go", "服务端使用 Go 和 Rust"),
            ("habit", "周三团队例会", "周三下午两点团队例会"),
            ("profile", "我在成都负责数据平台", "我在成都高新区负责数据平台，主要使用 Flink"),
            ("preference", "我喜欢喝咖啡", "我喜欢喝无糖冰美式咖啡"),
            ("fact", "网关支持 HTTP/2", "网关支持 HTTP/2 以及 gRPC 双向流"),
        ],
        MemoryAction.INVALIDATE: [
            ("profile", "我定居在广州", "我现在定居在苏州"),
            ("fact", "缓存集群采用 Memcached", "缓存集群已切换为 Redis Cluster"),
            ("profile", "服务监听端口是 8080", "服务监听端口是 9090"),
            ("preference", "我习惯开启邮件日报推送", "我不再开启邮件日报推送"),
            ("fact", "默认主分支是 master", "默认主分支改为 main"),
            ("preference", "我不用暗色主题", "我现在喜欢用暗色主题"),
        ],
        MemoryAction.ADD: [
            ("profile", "我常住在武汉", "我平时喜欢徒步摄影"),
            ("fact", "后端使用 PostgreSQL", "下个月计划考取架构师认证"),
            ("preference", "我喜欢打羽毛球", "我喜欢听古典交响乐"),
            ("fact", "主力开发语言是 TypeScript", "家里养了两只布偶猫"),
            ("habit", "每天早上阅读技术博客", "报销单一般周五统一提交"),
        ],
    }

    for expected_action, triples in general_matrix.items():
        for cat, old_text, new_text in triples:
            decision = await mgr.decide_evolution(
                CandidateMemory(category=cat, topic="", content=new_text),
                [MemoryRecord(id=10, category=cat, topic="", content=old_text)],
            )
            assert decision.action == expected_action, (
                f"expected={expected_action.value}, got={decision.action.value} ({decision.reason}) "
                f"for old={old_text!r} -> new={new_text!r}"
            )

    # 验证多条候选相似记忆并存时能精准定位真正冲突的目标记忆 ID（而非盲取 similar[0]）
    multi_similar = [
        MemoryRecord(id=101, category="preference", topic="编辑器", content="日常使用 Neovim 编写代码"),
        MemoryRecord(id=102, category="profile", topic="城市", content="我住在南京"),
        MemoryRecord(id=103, category="fact", topic="数据库", content="生产使用 PostgreSQL 16"),
    ]
    targeted = await mgr.decide_evolution(
        CandidateMemory(category="fact", topic="", content="我现在住在西安"),
        multi_similar,
    )
    assert targeted.action == MemoryAction.INVALIDATE
    assert targeted.target_id == 102

    # 验证不同规模记忆条目下的 Token 与字符预算硬约束及失效项过滤
    sample_pool = [
        MemoryRecord(
            id=idx,
            category="fact",
            topic=f"规则-{idx}",
            content=f"这是第 {idx} 条较长的跨会话工程规范与个人偏好说明，用于检验上下文注入预算控制。",
            status="invalidated" if idx == 2 else "active",
        )
        for idx in range(1, 21)
    ]
    for budget_tokens in (120, 320):
        lines = format_memories_within_budget(
            sample_pool,
            max_budget_tokens=budget_tokens,
            max_budget_chars=DEFAULT_MEMORY_BUDGET_CHARS,
        )
        assert len(lines) >= 1
        assert all("规则-2：" not in ln for ln in lines)
        assert sum(estimate_tokens(ln) for ln in lines) <= budget_tokens
        assert sum(len(ln) for ln in lines) <= DEFAULT_MEMORY_BUDGET_CHARS
