import uuid

import httpx
import pytest


@pytest.mark.asyncio
async def test_large_enterprise_corpus_ingest_benchmark_and_targeted_retrieval(
    client: httpx.AsyncClient,
) -> None:
    # 1. 创建独立测试租户并导入 11 篇大规模真实企业文档（约 82 万字符，含 55 页与 240 页 PDF）
    u = f"large_{uuid.uuid4().hex[:8]}"
    reg = (
        await client.post(
            "/api/v1/auth/register",
            json={"username": u, "password": "p", "tenant_name": f"LargeEval-WS-{u}"},
        )
    ).json()["data"]
    headers = {"Authorization": f"Bearer {reg['token']}"}

    seed_resp = await client.post(
        "/api/v1/eval/datasets/seed-large-benchmark",
        headers=headers,
        timeout=300.0,
    )
    assert seed_resp.status_code == 200
    seed_body = seed_resp.json()
    assert seed_body["code"] == 0, seed_body
    seeded = seed_body["data"]

    kb_id = seeded["kb"]["id"]
    dataset_id = seeded["dataset"]["id"]
    docs = seeded["documents"]

    # 2. 验证 11 篇大规模文档的 L0 摘要、L1 大纲与 L2 分片入库规模
    assert len(docs) == 11
    assert len(seeded["dataset"]["cases"]) == 54
    total_parents = sum(int(d["parent_chunk_count"]) for d in docs)
    total_children = sum(int(d["child_chunk_count"]) for d in docs)
    assert total_parents >= 1500
    assert total_children >= 3000
    for doc in docs:
        assert doc["status"] == "ready"
        assert doc["summary"].strip() != ""
        assert len(doc["outline"]) >= 5
        if doc["filename"].endswith(".pdf"):
            assert int(doc["page_count"]) >= 50

    # 3. 执行 54 题大规模检索基准评测（对比纯向量与混合重排）
    run_resp = await client.post(
        f"/api/v1/eval/datasets/{dataset_id}/run",
        headers=headers,
        json={"top_k": 5, "mode": "retrieval_only"},
        timeout=300.0,
    )
    assert run_resp.status_code == 200
    run = run_resp.json()["data"]
    assert run["status"] == "completed"
    assert len(run["case_results"]) == 54

    vec = run["vector_metrics"]
    hyb = run["hybrid_metrics"]
    assert hyb["recall_at_k"] >= 0.85
    assert hyb["mrr"] >= 0.85
    assert hyb["ndcg"] >= 0.84
    assert hyb["mrr"] > vec["mrr"]
    assert hyb["ndcg"] > vec["ndcg"]
    assert hyb["avg_latency_ms"] < 500.0

    # 4. 多维度专项在线检索验证：中文长 PDF、英文超长 PDF、同域近邻干扰、英文 Markdown 与引用溯源
    targeted_checks = [
        (
            "阿里巴巴 Java 开发手册对单元测试的语句覆盖率和核心模块分支覆盖率有什么基本目标要求？",
            "01-alibaba-java-coding-guidelines-huangshan.pdf",
            "70%",
        ),
        (
            "How does SEC03-BP04 recommend using IAM Access Analyzer to reduce permissions continuously?",
            "02-aws-well-architected-security-pillar.pdf",
            "IAM Access Analyzer",
        ),
        (
            "AI 网关中 Higress 的 ai-token-ratelimit 和 ai-quota 插件分别如何统计与扣减额度？",
            "06-aliyun-ai-gateway-traffic-governance.md",
            "ai-token-ratelimit",
        ),
        (
            "LoongSuite Python 自动插桩如何安装和启动？LoongSuite Pilot 支持哪些 Coding Agent？",
            "08-aliyun-agent-observability.md",
            "LoongSuite",
        ),
        (
            "Agent 身份安全管控闭环中，Token Vault 如何实现无密钥开发？Cedar 策略如何实现动态授权？",
            "09-aliyun-agent-security.md",
            "Token Vault",
        ),
        (
            "Nacos 3.3 版本线的 AI 发布 Pipeline 纳入了哪五类资源？",
            "10-aliyun-ai-asset-management.md",
            "Nacos",
        ),
        (
            "In Google Engineering Practices, what is the right size for a Small CL?",
            "11-google-engineering-code-review-practices.md",
            "self-contained",
        ),
    ]

    for query, expected_doc, expected_keyword in targeted_checks:
        res = (
            await client.post(
                f"/api/v1/kbs/{kb_id}/search",
                headers=headers,
                json={"query": query, "mode": "hybrid", "top_k": 5, "rerank": True},
            )
        ).json()["data"]
        contexts = res["contexts"]
        citations = res["citations"]
        trace = res["trace"]
        assert len(contexts) >= 1
        assert len(citations) >= 1
        assert len(trace["vector_hits"]) >= 1
        assert len(trace["keyword_hits"]) >= 1
        assert len(trace["rrf_hits"]) >= 1
        assert len(trace["rerank_changes"]) >= 1

        top_doc_names = [c["doc_name"] for c in citations[:3]]
        assert expected_doc in top_doc_names, f"query={query!r}, top_docs={top_doc_names}"
        joined_content = "\n".join(ctx["content"] for ctx in contexts[:3])
        assert expected_keyword.lower() in joined_content.lower(), (
            f"query={query!r} 未在 Top-3 父块正文中找到关键词 {expected_keyword!r}"
        )

    # 5. 验证三种检索模式（semantic / keyword / hybrid）在大规模语料下均可独立正常工作
    for mode in ("semantic", "keyword", "hybrid"):
        mode_res = (
            await client.post(
                f"/api/v1/kbs/{kb_id}/search",
                headers=headers,
                json={
                    "query": "SEC10-BP06 Amazon GuardDuty CloudTrail Insights anomaly detection",
                    "mode": mode,
                    "top_k": 5,
                    "rerank": mode == "hybrid",
                },
            )
        ).json()["data"]
        assert len(mode_res["citations"]) >= 1
        assert any(
            c["doc_name"] == "02-aws-well-architected-security-pillar.pdf" for c in mode_res["citations"]
        )
