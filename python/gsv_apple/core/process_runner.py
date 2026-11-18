"""Subprocess stage runner enforcing GIL isolation between PyTorch and Apple runtimes.

PyTorch work (checkpoint inspection, golden reference generation, graph capture)
and native Apple runtime work (Core ML / Core AI prediction and verification)
always execute in separate OS processes, exchanging descriptors and array files
through an external temporary directory outside the git worktree.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
import importlib.abc
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

from gsv_apple.core.contract import ensure_output_outside_git_worktree


StageRole = Literal["pytorch", "apple_runtime"]

_BLOCKED_TOP_LEVEL_BY_ROLE: dict[StageRole, frozenset[str]] = {
    "pytorch": frozenset({"coremltools", "coreai_torch"}),
    "apple_runtime": frozenset({"torch", "torchaudio", "torchvision"}),
}


class StageExecutionError(RuntimeError):
    """Structured error raised when an isolated subprocess stage fails."""

    def __init__(
        self,
        *,
        role: StageRole,
        entrypoint: str,
        returncode: int,
        error_type: str,
        error_message: str,
        traceback_text: str = "",
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        """Initialize with structured subprocess failure diagnostics."""
        self.role = role
        self.entrypoint = entrypoint
        self.returncode = returncode
        self.error_type = error_type
        self.error_message = error_message
        self.traceback_text = traceback_text
        self.stdout = stdout
        self.stderr = stderr
        super().__init__(
            f"Stage {entrypoint!r} (role={role}, rc={returncode}) failed with "
            f"{error_type}: {error_message}"
        )


class StageTimeoutError(StageExecutionError):
    """Raised when an isolated subprocess stage exceeds its timeout."""


@dataclasses.dataclass(frozen=True, slots=True)
class StageResult:
    """Structured descriptor returned by a completed isolated subprocess stage.

    Attributes:
        role: Worker role (`pytorch` or `apple_runtime`).
        entrypoint: Imported `module:callable` entrypoint string.
        pid: OS process ID of the worker subprocess.
        ppid: Parent OS process ID observed by the worker.
        duration_ms: Wall-clock stage execution duration in milliseconds.
        payload: JSON-serializable dictionary returned by the stage callable.
        work_dir: External workspace directory used for artifact/array exchange.
        stdout: Captured standard output from the subprocess.
        stderr: Captured standard error from the subprocess.
    """

    role: StageRole
    entrypoint: str
    pid: int
    ppid: int
    duration_ms: float
    payload: dict[str, Any]
    work_dir: pathlib.Path
    stdout: str
    stderr: str


class _RoleImportFirewall(importlib.abc.MetaPathFinder):
    """`sys.meta_path` finder that blocks cross-runtime imports inside a worker.

    `importlib.abc.MetaPathFinder.find_spec` is called by Python's import
    machinery before any module is loaded, allowing us to enforce the GIL
    process-isolation rule dynamically at runtime.
    """

    def __init__(self, role: StageRole) -> None:
        """Store the active worker role and its forbidden top-level module set."""
        self._role = role
        self._blocked = _BLOCKED_TOP_LEVEL_BY_ROLE[role]

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: Any = None,
    ) -> None:
        """Raise `ImportError` if `fullname` belongs to the opposite runtime."""
        top_level = fullname.split(".", 1)[0]
        if top_level in self._blocked:
            raise ImportError(
                f"GIL isolation violation: role={self._role!r} worker is forbidden from importing {fullname!r}"
            )
        return None


def _install_role_firewall(role: StageRole) -> None:
    """Install `_RoleImportFirewall` at the front of `sys.meta_path`."""
    # Remove any prior instance first so repeated in-test worker calls stay clean.
    sys.meta_path[:] = [
        finder for finder in sys.meta_path if not isinstance(finder, _RoleImportFirewall)
    ]
    sys.meta_path.insert(0, _RoleImportFirewall(role))


def _load_entrypoint(entrypoint: str) -> Callable[[dict[str, Any], pathlib.Path], dict[str, Any]]:
    """Import `module:callable` from an entrypoint specification string."""
    if ":" not in entrypoint:
        raise ValueError(f"Entrypoint must use 'module:callable' syntax, got {entrypoint!r}")
    mod_name, attr_path = entrypoint.split(":", 1)
    module = importlib.import_module(mod_name)
    obj: Any = module
    for attr in attr_path.split("."):
        obj = getattr(obj, attr)
    if not callable(obj):
        raise TypeError(f"Entrypoint {entrypoint!r} is not callable")
    return obj


class SubprocessStageRunner:
    """Launches isolated `pytorch` and `apple_runtime` stages in fresh subprocesses."""

    def __init__(
        self,
        *,
        python_executable: str | pathlib.Path | None = None,
        default_timeout_s: float = 120.0,
        repo_root: pathlib.Path | None = None,
    ) -> None:
        """Configure the stage runner.

        Args:
            python_executable: Python interpreter used for worker subprocesses.
                Defaults to `sys.executable`.
            default_timeout_s: Default per-stage subprocess timeout in seconds.
            repo_root: Optional repository root for the L4 output-path firewall.
        """
        self.python_executable = (
            str(python_executable) if python_executable is not None else sys.executable
        )
        self.default_timeout_s = float(default_timeout_s)
        self.repo_root = repo_root

    @contextlib.contextmanager
    def external_workspace(self, prefix: str = "gsv_stage_") -> Iterator[pathlib.Path]:
        """Create an external temporary workspace verified outside git worktrees.

        Args:
            prefix: Prefix passed to `tempfile.TemporaryDirectory`.

        Yields:
            Resolved `Path` to the temporary workspace directory.
        """
        # `tempfile.TemporaryDirectory` allocates a private OS temp dir outside the repo.
        with tempfile.TemporaryDirectory(prefix=prefix) as raw_dir:
            verified = ensure_output_outside_git_worktree(
                pathlib.Path(raw_dir), repo_root=self.repo_root
            )
            yield verified

    def run_stage(
        self,
        role: StageRole,
        entrypoint: str,
        payload: Mapping[str, Any],
        *,
        work_dir: pathlib.Path | None = None,
        timeout_s: float | None = None,
        extra_python_paths: Sequence[pathlib.Path] = (),
        env_overrides: Mapping[str, str] | None = None,
    ) -> StageResult:
        """Run one stage in a fresh isolated subprocess.

        Args:
            role: Worker runtime role (`'pytorch'` or `'apple_runtime'`).
            entrypoint: Target callable in `'module.path:func_name'` format.
            payload: JSON-serializable input descriptor passed to the callable.
            work_dir: Optional external directory shared across paired stages.
                Must reside outside any git worktree. If omitted, a temporary
                directory is created for this call.
            timeout_s: Subprocess timeout in seconds (defaults to `default_timeout_s`).
            extra_python_paths: Additional directories prepended to `PYTHONPATH`.
            env_overrides: Extra environment variables for the worker process.

        Returns:
            `StageResult` containing the worker PID, timing, and output payload.

        Raises:
            ValueError: If `role` is invalid.
            OutputPathFirewallError: If `work_dir` lies inside a git worktree.
            StageTimeoutError: If the worker exceeds `timeout_s`.
            StageExecutionError: If the worker exits non-zero or raises an exception.
        """
        if role not in ("pytorch", "apple_runtime"):
            raise ValueError(f"Invalid stage role {role!r}; expected 'pytorch' or 'apple_runtime'")

        effective_timeout = self.default_timeout_s if timeout_s is None else float(timeout_s)

        if work_dir is None:
            with self.external_workspace(prefix=f"gsv_{role}_") as tmp_dir:
                return self._execute_in_dir(
                    role=role,
                    entrypoint=entrypoint,
                    payload=payload,
                    work_dir=tmp_dir,
                    timeout_s=effective_timeout,
                    extra_python_paths=extra_python_paths,
                    env_overrides=env_overrides,
                )

        verified_dir = ensure_output_outside_git_worktree(work_dir, repo_root=self.repo_root)
        verified_dir.mkdir(parents=True, exist_ok=True)
        return self._execute_in_dir(
            role=role,
            entrypoint=entrypoint,
            payload=payload,
            work_dir=verified_dir,
            timeout_s=effective_timeout,
            extra_python_paths=extra_python_paths,
            env_overrides=env_overrides,
        )

    def _execute_in_dir(
        self,
        *,
        role: StageRole,
        entrypoint: str,
        payload: Mapping[str, Any],
        work_dir: pathlib.Path,
        timeout_s: float,
        extra_python_paths: Sequence[pathlib.Path],
        env_overrides: Mapping[str, str] | None,
    ) -> StageResult:
        """Write descriptor files, invoke the worker subprocess, and parse results."""
        stage_dir = work_dir / f".stage_{uuid.uuid4().hex}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        request_path = stage_dir / "request.json"
        response_path = stage_dir / "response.json"

        request_doc = {
            "role": role,
            "entrypoint": entrypoint,
            "work_dir": str(work_dir),
            "payload": dict(payload),
        }
        request_path.write_text(json.dumps(request_doc), encoding="utf-8")

        python_root = pathlib.Path(__file__).resolve().parents[2]
        py_paths = [str(p.resolve()) for p in extra_python_paths]
        py_paths.append(str(python_root))
        if os.environ.get("PYTHONPATH"):
            py_paths.append(os.environ["PYTHONPATH"])

        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        env["GSV_STAGE_ROLE"] = role
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if env_overrides:
            env.update(env_overrides)

        cmd = [
            self.python_executable,
            "-B",
            "-m",
            "gsv_apple.core.process_runner",
            "--worker",
            "--role",
            role,
            "--entrypoint",
            entrypoint,
            "--request",
            str(request_path),
            "--response",
            str(response_path),
        ]

        try:
            # `subprocess.run` isolates the runtime and captures stdout/stderr cleanly.
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
                cwd=str(work_dir),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout_str = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr_str = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            raise StageTimeoutError(
                role=role,
                entrypoint=entrypoint,
                returncode=-1,
                error_type="TimeoutExpired",
                error_message=f"Stage timed out after {timeout_s:.2f}s",
                stdout=stdout_str,
                stderr=stderr_str,
            ) from exc

        response_data: dict[str, Any] | None = None
        if response_path.is_file():
            try:
                response_data = json.loads(response_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                response_data = None

        if proc.returncode != 0 or not response_data or not response_data.get("ok"):
            if response_data and not response_data.get("ok"):
                raise StageExecutionError(
                    role=role,
                    entrypoint=entrypoint,
                    returncode=proc.returncode,
                    error_type=str(response_data.get("error_type", "StageError")),
                    error_message=str(response_data.get("error_message", "Unknown stage error")),
                    traceback_text=str(response_data.get("traceback", "")),
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                )
            raise StageExecutionError(
                role=role,
                entrypoint=entrypoint,
                returncode=proc.returncode,
                error_type="SubprocessCrash",
                error_message=proc.stderr.strip() or f"Worker exited with code {proc.returncode}",
                stdout=proc.stdout,
                stderr=proc.stderr,
            )

        return StageResult(
            role=role,
            entrypoint=entrypoint,
            pid=int(response_data["pid"]),
            ppid=int(response_data["ppid"]),
            duration_ms=float(response_data["duration_ms"]),
            payload=dict(response_data["payload"]),
            work_dir=work_dir,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )


def _worker_main(argv: Sequence[str] | None = None) -> int:
    """Subprocess worker entrypoint invoked via `python -m gsv_apple.core.process_runner --worker`."""
    parser = argparse.ArgumentParser(description="gsv_apple isolated stage worker")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--role", choices=("pytorch", "apple_runtime"), required=True)
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--request", type=pathlib.Path, required=True)
    parser.add_argument("--response", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    role: StageRole = args.role
    os.environ["GSV_STAGE_ROLE"] = role
    _install_role_firewall(role)

    t0 = time.perf_counter()
    try:
        request_doc = json.loads(args.request.read_text(encoding="utf-8"))
        work_dir = pathlib.Path(request_doc["work_dir"]).resolve()
        ensure_output_outside_git_worktree(work_dir)
        fn = _load_entrypoint(args.entrypoint)
        result_payload = fn(dict(request_doc["payload"]), work_dir)
        if not isinstance(result_payload, Mapping):
            raise TypeError(
                f"Stage entrypoint {args.entrypoint!r} must return a dict/Mapping, got {type(result_payload).__name__}"
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response_doc = {
            "ok": True,
            "role": role,
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "duration_ms": elapsed_ms,
            "payload": dict(result_payload),
        }
        args.response.write_text(json.dumps(response_doc), encoding="utf-8")
        return 0
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        error_doc = {
            "ok": False,
            "role": role,
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "duration_ms": elapsed_ms,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
        }
        args.response.write_text(json.dumps(error_doc), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(_worker_main())
