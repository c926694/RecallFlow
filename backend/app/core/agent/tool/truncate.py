from app.core.agent.tool.base import OffloadSink

DEFAULT_MAX_TOOL_OUTPUT = 16000
_MARKER_RESERVE = 360


async def protect_tool_output(
    output: str,
    call_id: str,
    max_chars: int = DEFAULT_MAX_TOOL_OUTPUT,
    offload_sink: OffloadSink | None = None,
) -> tuple[str, str]:
    count = len(output)
    if max_chars <= 0 or count <= max_chars:
        return output, ""

    offloaded_path = ""
    if offload_sink is not None:
        offloaded_path = await offload_sink.offload_tool_output(call_id, output)

    total_lines = output.count("\n") + 1
    usable = max(200, max_chars - _MARKER_RESERVE)
    head_len = usable * 70 // 100
    tail_len = usable - head_len

    if offloaded_path:
        marker = (
            f"\n\n... [输出共 {total_lines} 行 / {count} 字符，超出窗口预算，完整内容已保存至沙箱文件 "
            f"`{offloaded_path}`；可使用 `sandbox_read_file` 按行区间或 `shell_exec` 检索细节，"
            f"当前展示前 {head_len} 字符 + 后 {tail_len} 字符] ...\n\n"
        )
    else:
        marker = f"\n\n... [输出已截断：{count} -> {max_chars} 字符，展示前 {head_len} + 后 {tail_len} 字符] ...\n\n"

    preview = output[:head_len] + marker + (output[-tail_len:] if tail_len > 0 else "")
    return preview, offloaded_path
