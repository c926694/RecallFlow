import os
import re

MAX_COMMAND_BYTES = 8192

_BLOCKED_PATTERNS = [
    re.compile(r"(?i)\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+/(\s|$)"),
    re.compile(r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;\s*:"),
    re.compile(r"(?i)\bmkfs(\.[a-z0-9]+)?\b"),
    re.compile(r"(?i)\bdd\s+[^\n]*\bof=/dev/"),
    re.compile(r"(?i)\b(shutdown|reboot|halt|poweroff)\b"),
    re.compile(r"(?i)\bnohup\b"),
    re.compile(r"(^|[^&])&\s*$"),
]


class SandboxBlockedError(PermissionError):
    pass


def validate_command(command: str) -> None:
    stripped = command.strip()
    if not stripped:
        raise SandboxBlockedError("命令不能为空")
    if len(stripped.encode("utf-8")) > MAX_COMMAND_BYTES:
        raise SandboxBlockedError("命令长度超过 8 KiB 上限")
    for pattern in _BLOCKED_PATTERNS:
        if pattern.search(stripped):
            raise SandboxBlockedError("命令命中沙箱安全拦截规则")


def safe_env(root_dir: str) -> dict[str, str]:
    # 剥离全部服务端密钥与数据库凭据，仅保留最小安全运行环境
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": root_dir,
        "PWD": root_dir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TERM": "dumb",
    }


def resolve_sandbox_path(root_dir: str, rel_path: str) -> str:
    root_real = os.path.realpath(root_dir)
    cleaned = (rel_path or ".").strip()
    if os.path.isabs(cleaned):
        raise SandboxBlockedError("沙箱路径禁止使用绝对路径")
    candidate = os.path.realpath(os.path.join(root_real, cleaned))
    if candidate != root_real and not candidate.startswith(root_real + os.sep):
        raise SandboxBlockedError("检测到路径越界或符号链接穿越")
    return candidate
