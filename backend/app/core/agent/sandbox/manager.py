import asyncio
import difflib
import logging
import os
import re
import shutil
import signal
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from app.core.agent.sandbox.policy import (
    SandboxBlockedError,
    SandboxConfig,
    build_docker_exec_args,
    build_rlimit_preexec,
    resolve_sandbox_path,
    safe_env,
    validate_command,
)

MAX_READ_BYTES = 256 * 1024
MAX_WRITE_BYTES = 1024 * 1024
_STREAM_CHUNK_BYTES = 4096
_logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SandboxScope:
    tenant_id: int
    user_id: int
    session_id: int


@dataclass(slots=True)
class SandboxExecResult:
    exit_code: int
    stdout: str
    stderr: str
    status: str
    duration_ms: int
    error_message: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    execution_mode: str = "local"


@dataclass(slots=True)
class SandboxFileEntry:
    path: str
    is_dir: bool
    size: int
    mod_time: datetime


@dataclass(slots=True)
class SandboxAuditRecord:
    tenant_id: int
    user_id: int
    session_id: int
    tool_name: str
    command: str = ""
    work_dir: str = "."
    target_path: str = ""
    exit_code: int = 0
    stdout_preview: str = ""
    stderr_preview: str = ""
    duration_ms: int = 0
    status: str = "ok"
    error_message: str = ""


class SandboxAuditStore(Protocol):
    # 写入单条沙箱执行审计记录
    async def create_execution(self, record: SandboxAuditRecord) -> None: ...


class SandboxManager:
    def __init__(
        self,
        base_dir: str = ".scratch/sandboxes",
        audit_store: SandboxAuditStore | None = None,
        config: SandboxConfig | None = None,
    ) -> None:
        self._base_dir = base_dir
        self._audit = audit_store
        self._config = config or SandboxConfig()

    @property
    def config(self) -> SandboxConfig:
        return self._config

    def session_dir(self, scope: SandboxScope) -> str:
        base_abs = os.path.abspath(self._base_dir)
        os.makedirs(base_abs, mode=0o700, exist_ok=True)
        root = os.path.join(os.path.realpath(base_abs), str(scope.tenant_id), str(scope.session_id))
        os.makedirs(root, mode=0o700, exist_ok=True)
        return os.path.realpath(root)

    async def _record_audit(self, record: SandboxAuditRecord) -> None:
        if self._audit is not None:
            await self._audit.create_execution(record)

    async def reset(self, scope: SandboxScope) -> None:
        root = self.session_dir(scope)
        await asyncio.to_thread(shutil.rmtree, root, True)

    async def offload_output(self, scope: SandboxScope, call_id: str, content: str) -> str:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", call_id or "output")[:64]
        rel_path = f"tool_outputs/{safe_id}.txt"
        root = self.session_dir(scope)
        target = resolve_sandbox_path(root, rel_path)
        os.makedirs(os.path.dirname(target), mode=0o700, exist_ok=True)
        await asyncio.to_thread(self._write_bytes, target, content.encode("utf-8"), False)
        return rel_path

    def _write_bytes(self, target: str, data: bytes, append: bool) -> int:
        mode = "ab" if append else "wb"
        with open(target, mode) as fp:
            return fp.write(data)

    async def exec_command(
        self, scope: SandboxScope, command: str, work_dir: str = ".", timeout_seconds: float = 0.0
    ) -> SandboxExecResult:
        started = time.monotonic()
        work_dir = work_dir or "."
        mode = (self._config.mode or "local").strip().lower()
        if mode not in {"local", "docker"}:
            mode = "local"

        try:
            validate_command(command)
            root = self.session_dir(scope)
            cwd = resolve_sandbox_path(root, work_dir)
        except SandboxBlockedError as exc:
            dur = int((time.monotonic() - started) * 1000)
            res = SandboxExecResult(
                exit_code=-1,
                stdout="",
                stderr="",
                status="blocked",
                duration_ms=dur,
                error_message=str(exc),
                execution_mode=mode,
            )
            await self._record_audit(
                SandboxAuditRecord(
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    session_id=scope.session_id,
                    tool_name="shell_exec",
                    command=command,
                    work_dir=work_dir,
                    exit_code=-1,
                    duration_ms=dur,
                    status="blocked",
                    error_message=str(exc),
                )
            )
            return res

        requested_timeout = timeout_seconds if timeout_seconds > 0 else self._config.default_timeout_seconds
        timeout = max(0.5, min(float(requested_timeout), float(self._config.max_timeout_seconds)))
        max_stdout = max(256, int(self._config.max_stdout_bytes))
        max_stderr = max(256, int(self._config.max_stderr_bytes))
        container_name = ""

        # 1. 按配置启动受限本地子进程或受限 Docker 容器
        try:
            if mode == "docker":
                container_name = f"rf-sbx-{scope.tenant_id}-{scope.session_id}-{uuid.uuid4().hex[:8]}"
                docker_args = build_docker_exec_args(self._config, root, work_dir, command, container_name)
                proc = await asyncio.create_subprocess_exec(
                    *docker_args,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            else:
                proc = await asyncio.create_subprocess_exec(
                    "/bin/sh",
                    "-c",
                    command,
                    cwd=cwd,
                    env=safe_env(root),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                    preexec_fn=build_rlimit_preexec(self._config),
                )
        except FileNotFoundError as exc:
            dur = int((time.monotonic() - started) * 1000)
            err = f"沙箱运行器不可用（mode={mode}）：{exc}"
            await self._record_audit(
                SandboxAuditRecord(
                    tenant_id=scope.tenant_id,
                    user_id=scope.user_id,
                    session_id=scope.session_id,
                    tool_name="shell_exec",
                    command=command,
                    work_dir=work_dir,
                    exit_code=-1,
                    duration_ms=dur,
                    status="error",
                    error_message=err,
                )
            )
            return SandboxExecResult(
                exit_code=-1, stdout="", stderr="", status="error", duration_ms=dur, error_message=err, execution_mode=mode
            )

        # 2. 有界读取标准输出与标准错误流，避免巨量输出引发内存膨胀，同时保留超时回收
        stdout_buf = bytearray()
        stderr_buf = bytearray()
        out_state = {"truncated": False}
        err_state = {"truncated": False}

        async def _drain_bounded(
            stream: asyncio.StreamReader | None,
            buf: bytearray,
            limit: int,
            state: dict[str, bool],
        ) -> None:
            if stream is None:
                return
            while True:
                chunk = await stream.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                remaining = limit - len(buf)
                if remaining > 0:
                    buf.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        state["truncated"] = True
                else:
                    state["truncated"] = True

        out_task = asyncio.create_task(_drain_bounded(proc.stdout, stdout_buf, max_stdout, out_state))
        err_task = asyncio.create_task(_drain_bounded(proc.stderr, stderr_buf, max_stderr, err_state))
        wait_task = asyncio.create_task(proc.wait())

        status = "ok"
        error_msg = ""
        try:
            await asyncio.wait_for(asyncio.gather(out_task, err_task, wait_task), timeout=timeout)
            exit_code = int(proc.returncode or 0)
            if exit_code != 0:
                status = "error"
        except asyncio.TimeoutError:
            cleanup_errors = await self._reap_process(proc, container_name=container_name)
            await self._cancel_stream_tasks(out_task, err_task, wait_task)
            exit_code = -1
            status = "timeout"
            error_msg = f"命令执行超过 {timeout:g} 秒已超时终止"
            if cleanup_errors:
                error_msg = f"{error_msg}（回收异常：{'；'.join(cleanup_errors)}）"
        except asyncio.CancelledError:
            # 外部取消协程时必须先回收进程组与 Docker 容器，记录清理异常后再原样重抛 CancelledError
            cleanup_errors = await self._reap_process(proc, container_name=container_name)
            await self._cancel_stream_tasks(out_task, err_task, wait_task)
            if cleanup_errors:
                _logger.error("沙箱命令取消后的进程/容器回收异常: %s", "; ".join(cleanup_errors))
            raise
        except Exception:
            cleanup_errors = await self._reap_process(proc, container_name=container_name)
            await self._cancel_stream_tasks(out_task, err_task, wait_task)
            if cleanup_errors:
                _logger.error("沙箱命令异常中断后的进程/容器回收异常: %s", "; ".join(cleanup_errors))
            raise

        stdout = bytes(stdout_buf).decode("utf-8", errors="replace")
        stderr = bytes(stderr_buf).decode("utf-8", errors="replace")
        dur = int((time.monotonic() - started) * 1000)

        # 3. 写入沙箱执行审计记录并返回结构化结果
        await self._record_audit(
            SandboxAuditRecord(
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                session_id=scope.session_id,
                tool_name="shell_exec",
                command=command,
                work_dir=work_dir,
                exit_code=exit_code,
                stdout_preview=stdout[:2000],
                stderr_preview=stderr[:2000],
                duration_ms=dur,
                status=status,
                error_message=error_msg,
            )
        )
        return SandboxExecResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            status=status,
            duration_ms=dur,
            error_message=error_msg,
            stdout_truncated=out_state["truncated"],
            stderr_truncated=err_state["truncated"],
            execution_mode=mode,
        )

    async def _cancel_stream_tasks(self, *tasks: asyncio.Task[object]) -> None:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _reap_process(self, proc: asyncio.subprocess.Process, container_name: str = "") -> list[str]:
        # 优先按进程组强杀，Docker 模式额外执行 docker rm -f 并显式上报清理异常
        errors: list[str] = []
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            except OSError as exc:
                errors.append(f"终止子进程失败：{exc}")
        except OSError as exc:
            errors.append(f"终止进程组失败：{exc}")
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            except OSError as kill_exc:
                errors.append(f"回退终止子进程失败：{kill_exc}")

        if container_name:
            try:
                rm_proc = await asyncio.create_subprocess_exec(
                    self._config.docker_binary,
                    "rm",
                    "-f",
                    container_name,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, rm_err = await asyncio.wait_for(rm_proc.communicate(), timeout=5.0)
                if rm_proc.returncode not in (0, None):
                    err_text = rm_err.decode("utf-8", errors="replace").strip()
                    if "no such container" not in err_text.lower():
                        errors.append(f"清理容器 {container_name} 失败（rc={rm_proc.returncode}）：{err_text or '未知错误'}")
            except Exception as exc:
                errors.append(f"执行 docker rm -f {container_name} 异常：{exc or exc.__class__.__name__}")

        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except Exception as exc:
            errors.append(f"等待子进程退出异常：{exc or exc.__class__.__name__}")

        if errors:
            _logger.warning("沙箱进程/容器回收存在异常: %s", "; ".join(errors))
        return errors

    async def list_files(self, scope: SandboxScope, rel_path: str = ".") -> list[SandboxFileEntry]:
        root = self.session_dir(scope)
        target = resolve_sandbox_path(root, rel_path or ".")
        if not os.path.isdir(target):
            return []
        entries: list[SandboxFileEntry] = []
        for entry in sorted(os.scandir(target), key=lambda e: (not e.is_dir(), e.name)):
            stat = entry.stat(follow_symlinks=False)
            rel = os.path.relpath(entry.path, root).replace(os.sep, "/")
            entries.append(
                SandboxFileEntry(
                    path=rel,
                    is_dir=entry.is_dir(follow_symlinks=False),
                    size=stat.st_size,
                    mod_time=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
                )
            )
        return entries

    async def read_file(self, scope: SandboxScope, rel_path: str, start_line: int = 0, end_line: int = 0) -> str:
        root = self.session_dir(scope)
        target = resolve_sandbox_path(root, rel_path)
        if not os.path.isfile(target):
            raise FileNotFoundError(f"文件不存在：{rel_path}")
        if start_line > 0 or end_line > 0:
            with open(target, "r", encoding="utf-8", errors="replace") as fp:
                lines = fp.readlines()
            s = max(1, start_line) if start_line > 0 else 1
            e = min(len(lines), end_line) if end_line > 0 else len(lines)
            selected = [f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
            return f"文件 {rel_path}（共 {len(lines)} 行，当前第 {s}-{e} 行）：\n" + "".join(selected)
        size = os.path.getsize(target)
        if size > MAX_READ_BYTES:
            raise ValueError("文件内容超过 256 KiB 上限，请使用 start_line 与 end_line 分段读取")
        with open(target, "r", encoding="utf-8", errors="replace") as fp:
            return fp.read()

    async def write_file(self, scope: SandboxScope, rel_path: str, content: str, append: bool = False) -> int:
        started = time.monotonic()
        data = content.encode("utf-8")
        if len(data) > MAX_WRITE_BYTES:
            raise ValueError("写入内容超过 1 MiB 上限")
        root = self.session_dir(scope)
        target = resolve_sandbox_path(root, rel_path)
        os.makedirs(os.path.dirname(target), mode=0o700, exist_ok=True)
        written = await asyncio.to_thread(self._write_bytes, target, data, append)
        await self._record_audit(
            SandboxAuditRecord(
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                session_id=scope.session_id,
                tool_name="sandbox_write",
                target_path=rel_path,
                duration_ms=int((time.monotonic() - started) * 1000),
                status="ok",
            )
        )
        return written

    async def edit_file(self, scope: SandboxScope, rel_path: str, old_text: str, new_text: str) -> int:
        started = time.monotonic()
        current = await self.read_file(scope, rel_path)
        if not old_text or current.count(old_text) != 1:
            raise ValueError("old_text 必须在文件中恰好出现一次")
        updated = current.replace(old_text, new_text, 1)
        root = self.session_dir(scope)
        target = resolve_sandbox_path(root, rel_path)
        await asyncio.to_thread(self._write_bytes, target, updated.encode("utf-8"), False)
        await self._record_audit(
            SandboxAuditRecord(
                tenant_id=scope.tenant_id,
                user_id=scope.user_id,
                session_id=scope.session_id,
                tool_name="sandbox_edit",
                target_path=rel_path,
                duration_ms=int((time.monotonic() - started) * 1000),
                status="ok",
            )
        )
        return 1

    async def diff_file(self, scope: SandboxScope, rel_path: str, proposed: str) -> str:
        current = await self.read_file(scope, rel_path)
        diff_lines = difflib.unified_diff(
            current.splitlines(keepends=True),
            proposed.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
        return "".join(diff_lines)
