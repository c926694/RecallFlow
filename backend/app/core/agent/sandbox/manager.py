import asyncio
import difflib
import os
import re
import shutil
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from app.core.agent.sandbox.policy import SandboxBlockedError, resolve_sandbox_path, safe_env, validate_command

MAX_READ_BYTES = 256 * 1024
MAX_WRITE_BYTES = 1024 * 1024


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
    def __init__(self, base_dir: str = ".scratch/sandboxes", audit_store: SandboxAuditStore | None = None) -> None:
        self._base_dir = base_dir
        self._audit = audit_store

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
        self, scope: SandboxScope, command: str, work_dir: str = ".", timeout_seconds: float = 30.0
    ) -> SandboxExecResult:
        started = time.monotonic()
        work_dir = work_dir or "."
        try:
            validate_command(command)
            root = self.session_dir(scope)
            cwd = resolve_sandbox_path(root, work_dir)
        except SandboxBlockedError as exc:
            dur = int((time.monotonic() - started) * 1000)
            res = SandboxExecResult(exit_code=-1, stdout="", stderr="", status="blocked", duration_ms=dur, error_message=str(exc))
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

        timeout = max(1.0, min(timeout_seconds, 120.0))
        proc = await asyncio.create_subprocess_exec(
            "/bin/sh",
            "-c",
            command,
            cwd=cwd,
            env=safe_env(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        status = "ok"
        error_msg = ""
        try:
            raw_out, raw_err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            exit_code = int(proc.returncode or 0)
            if exit_code != 0:
                status = "error"
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raw_out, raw_err = await proc.communicate()
            exit_code = -1
            status = "timeout"
            error_msg = f"命令执行超过 {int(timeout)} 秒已超时终止"

        stdout = raw_out.decode("utf-8", errors="replace")[:16384]
        stderr = raw_err.decode("utf-8", errors="replace")[:8192]
        dur = int((time.monotonic() - started) * 1000)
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
        )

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
