import os
import re
import resource
import sys
from collections.abc import Callable
from dataclasses import dataclass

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


@dataclass(slots=True)
class SandboxConfig:
    mode: str = "local"
    default_timeout_seconds: float = 30.0
    max_timeout_seconds: float = 120.0
    max_stdout_bytes: int = 16384
    max_stderr_bytes: int = 8192
    cpu_time_seconds: int = 30
    memory_limit_mb: int = 256
    max_file_size_mb: int = 16
    max_open_files: int = 128
    max_processes: int = 64
    docker_image: str = "alpine:3.20"
    docker_cpus: float = 1.0
    docker_network: str = "none"
    docker_binary: str = "docker"
    docker_read_only_root: bool = True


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


def _set_clamped_rlimit(res_kind: int, target_limit: int) -> None:
    if target_limit <= 0:
        return
    try:
        _, hard = resource.getrlimit(res_kind)
        if hard == resource.RLIM_INFINITY:
            new_soft = target_limit
            new_hard = target_limit
        else:
            new_soft = min(target_limit, hard)
            new_hard = hard
        resource.setrlimit(res_kind, (new_soft, new_hard))
    except (ValueError, OSError):
        # 个别宿主或容器环境不支持特定 rlimit 时跳过，不阻断其余限制生效
        return


def build_rlimit_preexec(config: SandboxConfig) -> Callable[[], None]:
    cpu_sec = max(0, int(config.cpu_time_seconds))
    fsize_bytes = max(0, int(config.max_file_size_mb)) * 1024 * 1024
    nofile = max(0, int(config.max_open_files))
    mem_bytes = max(0, int(config.memory_limit_mb)) * 1024 * 1024
    nproc = max(0, int(config.max_processes))
    is_linux = sys.platform.startswith("linux")

    def _apply() -> None:
        if cpu_sec > 0:
            _set_clamped_rlimit(resource.RLIMIT_CPU, cpu_sec)
        if fsize_bytes > 0:
            _set_clamped_rlimit(resource.RLIMIT_FSIZE, fsize_bytes)
        if nofile > 0:
            _set_clamped_rlimit(resource.RLIMIT_NOFILE, nofile)
        # macOS dyld 共享缓存映射超大虚拟地址空间且 RLIMIT_NPROC 按 UID 全局计数，故仅在 Linux 施加这两项
        if is_linux:
            if mem_bytes > 0 and hasattr(resource, "RLIMIT_AS"):
                _set_clamped_rlimit(resource.RLIMIT_AS, mem_bytes)
            if nproc > 0 and hasattr(resource, "RLIMIT_NPROC"):
                _set_clamped_rlimit(resource.RLIMIT_NPROC, nproc)

    return _apply


def build_docker_exec_args(
    config: SandboxConfig,
    root_dir: str,
    rel_work_dir: str,
    command: str,
    container_name: str,
) -> list[str]:
    root_real = os.path.realpath(root_dir)
    cwd_real = resolve_sandbox_path(root_real, rel_work_dir or ".")
    rel_sub = os.path.relpath(cwd_real, root_real).replace(os.sep, "/")
    container_cwd = "/workspace" if rel_sub in {"", "."} else f"/workspace/{rel_sub}"

    args = [
        config.docker_binary,
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        config.docker_network or "none",
        "--memory",
        f"{max(32, int(config.memory_limit_mb))}m",
        "--memory-swap",
        f"{max(32, int(config.memory_limit_mb))}m",
        "--cpus",
        str(max(0.1, float(config.docker_cpus))),
        "--pids-limit",
        str(max(8, int(config.max_processes))),
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
    ]
    if config.docker_read_only_root:
        args.extend(["--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m"])
    args.extend(
        [
            "-v",
            f"{root_real}:/workspace:rw",
            "-w",
            container_cwd,
            "-e",
            "HOME=/workspace",
            "-e",
            "LANG=C.UTF-8",
            "-e",
            "LC_ALL=C.UTF-8",
            "-e",
            "TERM=dumb",
            config.docker_image,
            "/bin/sh",
            "-c",
            command,
        ]
    )
    return args
