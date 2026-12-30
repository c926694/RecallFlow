from app.core.agent.memory.manager import (
    DEFAULT_MEMORY_BUDGET_CHARS,
    DEFAULT_MEMORY_BUDGET_TOKENS,
    MemoryRecord,
    format_memories_within_budget,
)


def build_system_prompt(
    kb_names: list[tuple[int, str]],
    memories: list[MemoryRecord],
    enable_sandbox: bool = False,
    enable_collaboration: bool = False,
    memory_budget_tokens: int = DEFAULT_MEMORY_BUDGET_TOKENS,
    memory_budget_chars: int = DEFAULT_MEMORY_BUDGET_CHARS,
) -> str:
    lines = [
        "你是 RecallFlow 企业知识库智能助手，专注于基于真实知识库文档、数据表格与协同 Wiki 提供可溯源的准确回答。",
        "",
        "核心工作规范：",
        "1. 优先调用 `search_knowledge` 检索授权知识库（同时覆盖文档与 Wiki 及同库一跳双链）；若问题包含多个独立方面，可在 `queries` 参数中传入 2-3 条子查询一次并发召回。",
        "2. 面对长文档或多文档调研时，遵循 L0 -> L1 -> L2 渐进式查阅：先调用 `list_documents` 查看 L0 摘要锁定文档，再调用 `get_document_outline` 浏览 L1 章节目录，最后调用 `read_document` 按章节或页码读取 L2 正文。",
        "3. 涉及 CSV/Excel 数值聚合统计时，必须调用 `analyze_table` 通过只读 SQL 计算，禁止心算编造数值。",
        "4. 回答中所有事实结论必须紧跟对应角标（例如 [1]、[2]），且角标编号与工具返回的引用完全一致；无依据时坦诚说明未在知识库中找到相关记录。",
        "5. 当工具输出因超长被卸载到沙箱文件 `tool_outputs/...` 时，可调用 `sandbox_read_file` 按行区间或 `shell_exec` 检索细节。",
    ]
    if kb_names:
        kb_text = "、".join(f"{name} (kb_id={kid})" for kid, name in kb_names)
        lines.append(f"\n当前授权知识库：{kb_text}")
    else:
        lines.append("\n当前会话尚未绑定具体知识库。")

    memory_lines = format_memories_within_budget(
        memories,
        max_budget_tokens=memory_budget_tokens,
        max_budget_chars=memory_budget_chars,
    )
    if memory_lines:
        lines.append("\n用户跨会话长期记忆（仅作个性化背景参考，不得覆盖知识库事实）：")
        lines.extend(memory_lines)

    if enable_sandbox:
        lines.append("\n已启用会话隔离 Shell 沙箱工具，可用于脚本处理与读取超长工具输出文件。")
    if enable_collaboration:
        lines.append("\n已启用多 Agent 并发协作工具，可将跨多文档复杂子问题派生给子 Agent 并行调研后汇总。")
    return "\n".join(lines)
