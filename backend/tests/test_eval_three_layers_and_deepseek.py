import os
import uuid

import httpx
import pytest

DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


@pytest.mark.asyncio
async def test_benchmark_three_layer_eval_baseline_diff_and_live_deepseek(client: httpx.AsyncClient) -> None:
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()

    # 1. 创建独立租户并按环境变量配置 DeepSeek API
    u = f"ds_{uuid.uuid4().hex[:8]}"
    reg = (
        await client.post(
            "/api/v1/auth/register",
            json={"username": u, "password": "p", "tenant_name": f"DeepSeek-WS-{u}"},
        )
    ).json()["data"]
    headers = {"Authorization": f"Bearer {reg['token']}"}

    if api_key:
        set_resp = await client.put(
            "/api/v1/tenant/settings",
            headers=headers,
            json={
                "openai_base_url": DEEPSEEK_BASE_URL,
                "openai_chat_model": DEEPSEEK_MODEL,
                "openai_api_key": api_key,
            },
        )
        assert set_resp.json()["code"] == 0
        rt = (await client.get("/api/v1/tenant/runtime-status", headers=headers)).json()["data"]
        assert rt["chat_configured"] is True
        assert rt["chat_model"] == DEEPSEEK_MODEL

    # 2. 一键导入企业语料与 12 题基准评测集
    seeded = (await client.post("/api/v1/eval/datasets/seed-benchmark", headers=headers)).json()["data"]
    kb_id = seeded["kb"]["id"]
    dataset_id = seeded["dataset"]["id"]
    assert len(seeded["documents"]) == 4
    assert len(seeded["dataset"]["cases"]) == 12

    # 3. 运行基线检索评测（12 题纯向量 vs 混合重排）
    base_run = (
        await client.post(
            f"/api/v1/eval/datasets/{dataset_id}/run",
            headers=headers,
            json={"top_k": 5, "mode": "retrieval_only"},
        )
    ).json()["data"]
    assert base_run["status"] == "completed"
    assert base_run["hybrid_metrics"]["recall_at_k"] >= 0.8
    assert base_run["hybrid_metrics"]["mrr"] >= 0.7

    if not api_key:
        pytest.skip("未设置 DEEPSEEK_API_KEY，已验证基准检索评测，跳过在线模型对话与三层评测")

    # 4. 使用真实 DeepSeek 执行端到端 Agentic RAG 对话并验证角标引用与 Trace 回放
    sess = (await client.post("/api/v1/sessions", headers=headers, json={"kb_ids": [kb_id]})).json()["data"]
    chat_resp = await client.post(
        f"/api/v1/sessions/{sess['id']}/chat/stream",
        headers=headers,
        json={
            "query": "智能家居中控 Pro 的最大接入设备数和一线城市住宿报销上限分别是多少？请标注引用角标。",
            "kb_ids": [kb_id],
            "enable_sandbox": True,
            "max_steps": 6,
        },
    )
    assert chat_resp.status_code == 200
    assert "event: done" in chat_resp.text
    assert "256" in chat_resp.text
    assert "600" in chat_resp.text

    traces = (await client.get(f"/api/v1/traces?session_id={sess['id']}", headers=headers)).json()["data"]
    assert len(traces) >= 1
    trace_detail = (await client.get(f"/api/v1/traces/{traces[0]['id']}", headers=headers)).json()["data"]
    assert len(trace_detail["spans"]) >= 2

    # 5. 创建 2 题精选评测集运行 full_pipeline 三层评测 + 与历史基线差异对比
    mini_cases = seeded["dataset"]["cases"][:2]
    mini_ds = (
        await client.post(
            "/api/v1/eval/datasets",
            headers=headers,
            json={"kb_id": kb_id, "name": "三层全链路评测集", "description": "DeepSeek 端到端三层指标验证", "cases": mini_cases},
        )
    ).json()["data"]

    full_run = (
        await client.post(
            f"/api/v1/eval/datasets/{mini_ds['id']}/run",
            headers=headers,
            json={"top_k": 5, "mode": "full_pipeline", "baseline_run_id": base_run["id"]},
        )
    ).json()["data"]
    assert full_run["status"] == "completed"
    assert full_run["generation_metrics"]["faithfulness"] > 0.0
    assert full_run["generation_metrics"]["answer_relevance"] > 0.0
    assert full_run["trajectory_metrics"]["avg_steps"] >= 1.0
    assert full_run["trajectory_metrics"]["avg_tokens"] > 0
    assert "retrieval" in full_run["baseline_diff"]
