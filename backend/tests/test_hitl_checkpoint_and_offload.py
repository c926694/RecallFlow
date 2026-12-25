import json

import httpx
import pytest

from app.core.agent.sandbox.manager import SandboxManager, SandboxScope
from app.core.agent.sandbox.tool import SessionOffloadSink
from app.core.agent.tool.truncate import protect_tool_output


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    cur_event = ""
    cur_data: list[str] = []
    for line in raw.splitlines():
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].strip())
        elif line == "" and cur_event:
            events.append((cur_event, json.loads("\n".join(cur_data))))
            cur_event = ""
            cur_data = []
    return events


@pytest.mark.asyncio
async def test_hitl_checkpoint_pause_reload_edit_args_and_resume(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
) -> None:
    # 1. 创建会话并发送触发高风险工具 save_memory 的消息
    sess = (await client.post("/api/v1/sessions", headers=admin_headers, json={"title": "HITL检查点测试"})).json()["data"]
    sid = sess["id"]

    stream_resp = await client.post(
        f"/api/v1/sessions/{sid}/chat/stream",
        headers=admin_headers,
        json={"query": "请记住：我偏好用简洁表格输出结论", "kb_ids": [], "enable_sandbox": True, "max_steps": 6},
    )
    assert stream_resp.status_code == 200
    events = _parse_sse(stream_resp.text)
    event_names = [e[0] for e in events]
    assert "hitl_request" in event_names
    assert "paused" in event_names

    paused_ev = next(d for name, d in events if name == "paused")
    approval_id = paused_ev["approval_id"]

    # 2. 模拟前端页面刷新断开连接后重新查询会话详情，确认挂起审批单依然存在
    detail = (await client.get(f"/api/v1/sessions/{sid}", headers=admin_headers)).json()["data"]
    assert detail["pending_approval"] is not None
    assert detail["pending_approval"]["approval_id"] == approval_id
    assert detail["pending_approval"]["tool_name"] == "save_memory"

    # 3. 修改工具参数后批准，通过 SSE 从检查点无损恢复执行
    edited_content = "我偏好用 Markdown 简洁表格输出对比结论（已人工修订）"
    resume_resp = await client.post(
        f"/api/v1/sessions/{sid}/approvals/{approval_id}/resume",
        headers=admin_headers,
        json={
            "approved": True,
            "note": "已补充说明后批准",
            "edited_args": {"category": "preference", "topic": "输出格式", "content": edited_content},
        },
    )
    assert resume_resp.status_code == 200
    resume_events = _parse_sse(resume_resp.text)
    r_names = [e[0] for e in resume_events]
    assert "hitl_resolved" in r_names
    assert "done" in r_names

    # 4. 确认修改后的记忆已写入长期记忆表，且重复审批被原子拦截
    mems = (await client.get("/api/v1/memories?status=active", headers=admin_headers)).json()["data"]
    assert any(edited_content in m["content"] for m in mems)

    dup = await client.post(
        f"/api/v1/agent/approvals/{approval_id}/resolve",
        headers=admin_headers,
        json={"approved": True, "note": "重复点击"},
    )
    assert dup.json()["code"] == 40003


@pytest.mark.asyncio
async def test_oversized_tool_output_offloads_to_sandbox_file() -> None:
    mgr = SandboxManager(base_dir=".scratch/test_sandboxes")
    scope = SandboxScope(tenant_id=1, user_id=1, session_id=999001)
    sink = SessionOffloadSink(mgr, scope)

    lines = [f"LINE-{i:04d}: secret_payload_value_{i}" for i in range(1, 801)]
    huge_output = "\n".join(lines)
    assert len(huge_output) > 16000

    preview, rel_path = await protect_tool_output(huge_output, call_id="call_big_01", max_chars=2000, offload_sink=sink)
    assert rel_path == "tool_outputs/call_big_01.txt"
    assert "tool_outputs/call_big_01.txt" in preview
    assert "LINE-0001" in preview
    assert "LINE-0800" in preview
    assert "LINE-0400" not in preview

    # 按行区间从沙箱无损找回中间内容
    middle = await mgr.read_file(scope, rel_path, start_line=398, end_line=402)
    assert "LINE-0400: secret_payload_value_400" in middle
    await mgr.reset(scope)
