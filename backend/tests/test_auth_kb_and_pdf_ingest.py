import asyncio
import uuid

import httpx
import pymupdf
import pytest

from app.core.rag.table_analyzer import analyze_table_bytes


def _build_sample_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "RecallFlow Product Guide", fontsize=20)
    p1.insert_text((72, 110), "1. Hardware Specification", fontsize=15)
    p1.insert_text((72, 140), "Max devices supported is 256 and recommended count is 120 for low latency.", fontsize=10.5)
    p1.insert_text((72, 180), "2. Warranty Policy", fontsize=15)
    p1.insert_text((72, 210), "Main hub warranty is 24 months and battery accessories warranty is 12 months.", fontsize=10.5)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.asyncio
async def test_healthz_auth_and_tenant_isolation(client: httpx.AsyncClient, admin_headers: dict[str, str]) -> None:
    health = await client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["data"]["status"] == "ok"

    me = await client.get("/api/v1/auth/me", headers=admin_headers)
    assert me.json()["code"] == 0
    assert me.json()["data"]["user"]["username"] == "admin"

    # 注册独立租户并确认无法看到默认租户私有知识库
    u = f"user_{uuid.uuid4().hex[:8]}"
    reg = await client.post("/api/v1/auth/register", json={"username": u, "password": "a", "tenant_name": f"WS-{u}"})
    assert reg.json()["code"] == 0
    other_headers = {"Authorization": f"Bearer {reg.json()['data']['token']}"}

    kb_resp = await client.post("/api/v1/kbs", headers=admin_headers, json={"name": f"私有库-{u}", "visibility": "private"})
    assert kb_resp.json()["code"] == 0
    kb_id = kb_resp.json()["data"]["id"]

    other_get = await client.get(f"/api/v1/kbs/{kb_id}", headers=other_headers)
    assert other_get.json()["code"] != 0


@pytest.mark.asyncio
async def test_native_pdf_l0_l1_l2_ingest_hybrid_search_and_chunk_edit(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
) -> None:
    kb_resp = await client.post("/api/v1/kbs", headers=admin_headers, json={"name": f"PDF测试库-{uuid.uuid4().hex[:6]}"})
    assert kb_resp.json()["code"] == 0
    kb_id = kb_resp.json()["data"]["id"]

    pdf_bytes = _build_sample_pdf()
    up = await client.post(
        f"/api/v1/kbs/{kb_id}/documents/upload",
        headers=admin_headers,
        files={"file": ("manual.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.json()["code"] == 0
    doc_id = up.json()["data"]["id"]

    # 等待异步 Worker 完成解析、分片与向量化
    doc_data = None
    for _ in range(50):
        res = await client.get(f"/api/v1/documents/{doc_id}", headers=admin_headers)
        doc_data = res.json()["data"]
        if doc_data["status"] == "ready":
            break
        assert doc_data["status"] != "failed", doc_data["error_message"]
        await asyncio.sleep(0.15)

    assert doc_data is not None and doc_data["status"] == "ready"
    assert doc_data["summary"] != ""
    assert len(doc_data["outline"]) >= 2
    assert any("Hardware Specification" in n["heading_path"] for n in doc_data["outline"])

    # 验证混合检索命中与引用返回
    search = await client.post(
        f"/api/v1/kbs/{kb_id}/search",
        headers=admin_headers,
        json={"query": "Max devices supported 256", "mode": "hybrid", "top_k": 5, "rerank": True},
    )
    sdata = search.json()["data"]
    assert len(sdata["contexts"]) >= 1
    assert "256" in sdata["contexts"][0]["content"]

    # 验证在线修正分片触发增量重算
    chunks = (await client.get(f"/api/v1/documents/{doc_id}/chunks?chunk_type=child", headers=admin_headers)).json()["data"]
    assert len(chunks) >= 1
    target_chunk_id = chunks[0]["id"]
    upd = await client.put(
        f"/api/v1/chunks/{target_chunk_id}",
        headers=admin_headers,
        json={"content": "Updated firmware note: RecallFlow supports 512 devices in cluster mode."},
    )
    assert upd.json()["code"] == 0
    search2 = await client.post(
        f"/api/v1/kbs/{kb_id}/search",
        headers=admin_headers,
        json={"query": "512 devices cluster mode", "mode": "hybrid", "top_k": 3},
    )
    assert any("512" in c["content"] for c in search2.json()["data"]["contexts"])


@pytest.mark.asyncio
async def test_readonly_sqlite_table_analyzer_blocks_writes() -> None:
    csv_bytes = "region,sales,units\nEast,1200,10\nWest,800,5\nEast,300,3\n".encode("utf-8")
    schema = await analyze_table_bytes("csv", csv_bytes, action="schema")
    assert schema["table_name"] == "dataset"
    assert len(schema["columns"]) == 3

    agg = await analyze_table_bytes("csv", csv_bytes, action="query", sql="SELECT region, SUM(sales) AS total FROM dataset GROUP BY region ORDER BY total DESC")
    assert agg["rows"][0] == ["East", 1500]

    with pytest.raises(ValueError):
        await analyze_table_bytes("csv", csv_bytes, action="query", sql="DELETE FROM dataset")
    with pytest.raises(ValueError):
        await analyze_table_bytes("csv", csv_bytes, action="query", sql="PRAGMA table_info(dataset)")
