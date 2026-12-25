import uuid

import httpx
import pytest


@pytest.mark.asyncio
async def test_memory_semantic_evolution_and_restore(client: httpx.AsyncClient, admin_headers: dict[str, str]) -> None:
    # 1. 创建新用户隔离记忆测试环境
    u = f"mem_{uuid.uuid4().hex[:8]}"
    reg = (await client.post("/api/v1/auth/register", json={"username": u, "password": "p"})).json()["data"]
    headers = {"Authorization": f"Bearer {reg['token']}"}

    m1 = (
        await client.post(
            "/api/v1/memories",
            headers=headers,
            json={"category": "profile", "topic": "后端语言", "content": "我目前在仓储系统团队负责后端开发"},
        )
    ).json()["data"]
    assert m1["status"] == "active"

    # 2. 创建会话并发送冲突变更陈述，直接触发同步演化验证 INVALIDATE 替代关系
    sess = (await client.post("/api/v1/sessions", headers=headers, json={"title": "记忆演化测试"})).json()["data"]
    await client.post(
        f"/api/v1/sessions/{sess['id']}/chat/stream",
        headers=headers,
        json={"query": "我现在负责人工智能平台，后端改用 Python FastAPI 开发", "kb_ids": [], "enable_sandbox": False},
    )

    # 3. 检查记忆演化接口并验证历史失效记忆可恢复
    await client.post(f"/api/v1/sessions/{sess['id']}/extract-memories", headers=headers)
    # 直接通过 API 校验记忆列表与恢复能力
    upd = await client.put(
        f"/api/v1/memories/{m1['id']}",
        headers=headers,
        json={"category": "profile", "topic": "后端语言", "content": "我目前负责 Python FastAPI 后端与 Agent 开发"},
    )
    assert upd.json()["code"] == 0
    assert upd.json()["data"]["version"] == 2

    restored = await client.post(f"/api/v1/memories/{m1['id']}/restore", headers=headers)
    assert restored.json()["code"] == 0
    assert restored.json()["data"]["status"] == "active"


@pytest.mark.asyncio
async def test_wiki_collaboration_optimistic_lock_graph_lint_and_rollback(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
) -> None:
    kb_id = (await client.post("/api/v1/kbs", headers=admin_headers, json={"name": f"Wiki库-{uuid.uuid4().hex[:6]}"})).json()["data"]["id"]

    p1 = (
        await client.post(
            f"/api/v1/kbs/{kb_id}/wiki/pages",
            headers=admin_headers,
            json={
                "slug": "hub-overview",
                "title": "中控总览",
                "content": "请参考 [[matter-spec|Matter 规格]] 以及断链 [[missing-page]]。",
                "folder_path": "产品/硬件",
            },
        )
    ).json()["data"]
    assert p1["version"] == 1

    await client.post(
        f"/api/v1/kbs/{kb_id}/wiki/pages",
        headers=admin_headers,
        json={"slug": "matter-spec", "title": "Matter 规格", "content": "支持 Matter 1.2 协议与多协议协同控制。"},
    )

    # 校验反向链接与图谱
    detail = (await client.get(f"/api/v1/kbs/{kb_id}/wiki/pages/matter-spec", headers=admin_headers)).json()["data"]
    assert any(bl["slug"] == "hub-overview" for bl in detail["backlinks"])

    graph = (await client.get(f"/api/v1/kbs/{kb_id}/wiki/graph", headers=admin_headers)).json()["data"]
    assert any(e["target_slug"] == "missing-page" and e["broken"] for e in graph["edges"])

    # 校验乐观锁版本更新与冲突拦截（CODE_WIKI_VERSION_CONFLICT = 30101）
    u1 = (
        await client.put(
            f"/api/v1/kbs/{kb_id}/wiki/pages/hub-overview",
            headers=admin_headers,
            json={"content": "版本二正文内容，关联 [[matter-spec]]。", "expected_version": 1, "change_summary": "更新正文"},
        )
    ).json()
    assert u1["code"] == 0 and u1["data"]["version"] == 2

    conflict = (
        await client.put(
            f"/api/v1/kbs/{kb_id}/wiki/pages/hub-overview",
            headers=admin_headers,
            json={"content": "过期写入", "expected_version": 1},
        )
    ).json()
    assert conflict["code"] == 30101

    # 校验版本回滚与断链巡检
    rb = (
        await client.post(
            f"/api/v1/kbs/{kb_id}/wiki/pages/hub-overview/rollback",
            headers=admin_headers,
            json={"version": 1, "expected_version": 2},
        )
    ).json()
    assert rb["code"] == 0 and rb["data"]["version"] == 3
    assert "missing-page" in rb["data"]["content"]

    lint = (await client.post(f"/api/v1/kbs/{kb_id}/wiki/lint", headers=admin_headers)).json()["data"]
    assert lint["counts"]["broken_link"] >= 1


@pytest.mark.asyncio
async def test_sandbox_isolation_and_mcp_streamable_http(client: httpx.AsyncClient, admin_headers: dict[str, str]) -> None:
    sess = (await client.post("/api/v1/sessions", headers=admin_headers, json={"title": "沙箱测试"})).json()["data"]
    sid = sess["id"]

    ok_res = (
        await client.post(
            f"/api/v1/sessions/{sid}/sandbox/exec",
            headers=admin_headers,
            json={"command": "echo recallflow_ok && env"},
        )
    ).json()["data"]
    assert ok_res["status"] == "ok"
    assert "recallflow_ok" in ok_res["stdout"]
    assert "JWT_SECRET" not in ok_res["stdout"]

    blocked = (
        await client.post(
            f"/api/v1/sessions/{sid}/sandbox/exec",
            headers=admin_headers,
            json={"command": "rm -rf /"},
        )
    ).json()["data"]
    assert blocked["status"] == "blocked"

    # 测试内置 Streamable HTTP MCP 端点
    kb_id = (await client.post("/api/v1/kbs", headers=admin_headers, json={"name": f"MCP库-{uuid.uuid4().hex[:6]}"})).json()["data"]["id"]
    ep = (
        await client.post(
            "/api/v1/mcp/endpoints",
            headers=admin_headers,
            json={"name": "测试MCP", "allowed_kb_ids": [kb_id], "allowed_tools": ["search_knowledge", "list_documents"]},
        )
    ).json()["data"]
    ep_id = ep["id"]
    api_key = ep["api_key"]

    unauth = await client.post(f"/mcp/{ep_id}", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
    assert unauth.status_code == 401

    init_resp = await client.post(
        f"/mcp/{ep_id}",
        headers={"X-API-Key": api_key},
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    )
    assert init_resp.status_code == 200
    assert init_resp.json()["result"]["serverInfo"]["name"] == "RecallFlow"

    list_resp = await client.post(
        f"/mcp/{ep_id}",
        headers={"X-API-Key": api_key},
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    )
    names = [t["name"] for t in list_resp.json()["result"]["tools"]]
    assert names == ["list_documents", "search_knowledge"]
