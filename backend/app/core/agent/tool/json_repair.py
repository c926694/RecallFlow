import json
import re
from typing import Any

_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_BAD_ESCAPE_RE = re.compile(r'\\(?!["\\/bfnrtu])')


# 修复模型输出中常见的尾随逗号、非法转义与缺失闭合括号等畸形 JSON
def repair_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start > 0:
        text = text[start:]

    fixed = _BAD_ESCAPE_RE.sub(r"\\\\", text)
    fixed = _TRAILING_COMMA_RE.sub(r"\1", fixed)

    # 补齐未闭合的花括号与方括号
    stack: list[str] = []
    in_str = False
    escaped = False
    for ch in fixed:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack and stack[-1] == ch:
            stack.pop()

    if in_str:
        fixed += '"'
    if stack:
        fixed += "".join(reversed(stack))
    fixed = _TRAILING_COMMA_RE.sub(r"\1", fixed)

    parsed = json.loads(fixed)
    return parsed if isinstance(parsed, dict) else {"value": parsed}
