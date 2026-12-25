from app.common.text import estimate_tokens
from app.core.agent.types import Message


# 计算安全截断点：从尾部保留最近 Token 预算内的完整对话回合，绝不切断 tool_calls 与 tool 返回配对
def find_cut_point(messages: list[Message], keep_recent_tokens: int) -> int:
    if len(messages) <= 2:
        return 1
    accumulated = 0
    cut = len(messages)
    for idx in range(len(messages) - 1, 0, -1):
        accumulated += estimate_tokens(messages[idx].content) + 16
        if accumulated >= keep_recent_tokens:
            cut = idx
            break
    else:
        return 1

    # 向前对齐到 user 消息起点，避免把 assistant(tool_calls) 与后续 tool 消息分开
    while cut > 1 and messages[cut].role != "user":
        cut -= 1
    return max(1, cut)
