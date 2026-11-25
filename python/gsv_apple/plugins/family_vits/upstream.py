from __future__ import annotations

import hashlib
import io
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping

import torch

from gsv_apple.core.contract import ensure_output_outside_git_worktree


UPSTREAM_REPO_URL = "https://github.com/RVC-Boss/GPT-SoVITS.git"
DEFAULT_UPSTREAM_COMMIT = "0000000000000000000000000000000000000000"
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")

# Upstream GPT-SoVITS replaces the first two ZIP magic bytes ("PK") with a
# 2-byte ASCII version tag on newer SoVITS checkpoints ("06" for v2ProPlus).
SOVITS_HEADER_TAG_TO_VARIANT: dict[bytes, str] = {
    b"06": "v2ProPlus",
    b"05": "v2Pro",
    b"04": "v4",
    b"03": "v3",
}
VARIANT_TO_SOVITS_HEADER_TAG: dict[str, bytes] = {
    "v2ProPlus": b"06",
    "v2Pro": b"05",
}


def default_upstream_cache_dir() -> Path:
    return Path.home() / "Library" / "Application Support" / "gsv-apple" / "upstream-cache"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_sovits_header_tag(path: Path) -> bytes | None:
    with path.open("rb") as fh:
        head = fh.read(4)
    if len(head) >= 2 and head[:2] in SOVITS_HEADER_TAG_TO_VARIANT:
        return head[:2]
    return None


def load_sovits_checkpoint(path: Path) -> dict[str, Any]:
    ckpt_path = Path(path)
    with ckpt_path.open("rb") as fh:
        head = fh.read(4)
        if len(head) >= 2 and head[:2] in SOVITS_HEADER_TAG_TO_VARIANT:
            rest = fh.read()
            raw = head + rest
            # Support both upstream in-place "PK" replacement and 2-byte prefix.
            zip_bytes = raw[2:] if raw[2:4] == b"PK" else (b"PK" + raw[2:])
            data = torch.load(io.BytesIO(zip_bytes), map_location="cpu", weights_only=False)
        else:
            data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}, got {type(data).__name__}")
    return data


def save_sovits_checkpoint(
    payload: Mapping[str, Any],
    path: Path,
    *,
    header_tag: bytes | None = None,
) -> Path:
    dest = ensure_output_outside_git_worktree(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(dict(payload), buf)
    raw = buf.getvalue()
    if header_tag is not None:
        if len(header_tag) != 2:
            raise ValueError(f"header_tag must be 2 bytes, got {header_tag!r}")
        if raw[:2] != b"PK":
            raise RuntimeError("Expected PyTorch ZIP archive header ('PK') when tagging checkpoint")
        raw = header_tag + raw[2:]
    dest.write_bytes(raw)
    return dest


class UpstreamSourceManager:
    def __init__(
        self,
        commit: str = DEFAULT_UPSTREAM_COMMIT,
        *,
        repo_url: str = UPSTREAM_REPO_URL,
        cache_dir: Path | None = None,
    ) -> None:
        if _COMMIT_RE.match(commit) is None:
            raise ValueError(f"Invalid upstream commit SHA: {commit!r}")
        self.commit = commit
        self.repo_url = repo_url
        self.cache_dir = cache_dir

    def _verify_git_commit(self, repo_dir: Path) -> None:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to resolve HEAD in {repo_dir}: {proc.stderr.strip()}")
        actual = proc.stdout.strip().lower()
        if not (actual == self.commit or actual.startswith(self.commit)):
            raise ValueError(
                f"Upstream commit mismatch in {repo_dir}: expected {self.commit}, got {actual}"
            )

    def _ensure_cached_clone(self) -> Path:
        base_cache = ensure_output_outside_git_worktree(
            self.cache_dir if self.cache_dir is not None else default_upstream_cache_dir()
        )
        base_cache.mkdir(parents=True, exist_ok=True)
        cached_repo = base_cache / f"gpt-sovits-{self.commit[:12]}"
        if (cached_repo / ".git").exists():
            self._verify_git_commit(cached_repo)
            return cached_repo

        staging = base_cache / f".staging-{self.commit[:12]}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            for cmd in (
                ["git", "init", str(staging)],
                ["git", "-C", str(staging), "remote", "add", "origin", self.repo_url],
                ["git", "-C", str(staging), "fetch", "--depth", "1", "origin", self.commit],
                ["git", "-C", str(staging), "checkout", "--detach", "FETCH_HEAD"],
            ):
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"Command {' '.join(cmd)} failed: {proc.stderr.strip()}")
            self._verify_git_commit(staging)
            if cached_repo.exists():
                shutil.rmtree(cached_repo)
            staging.rename(cached_repo)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return cached_repo

    def prepare_temp_copy(
        self,
        work_dir: Path,
        *,
        local_source: Path | None = None,
        verify_commit: bool = True,
        subdir_name: str = "upstream_copy",
    ) -> Path:
        verified_work = ensure_output_outside_git_worktree(work_dir)
        verified_work.mkdir(parents=True, exist_ok=True)

        if local_source is not None:
            src = Path(local_source).expanduser().resolve()
            if not src.is_dir():
                raise FileNotFoundError(f"Local upstream source not found: {src}")
            if verify_commit and (src / ".git").exists():
                self._verify_git_commit(src)
        else:
            src = self._ensure_cached_clone()

        dst = verified_work / subdir_name
        if dst.exists():
            shutil.rmtree(dst)
        # Copy excluding VCS metadata and bytecode so original checkout/cache stays read-only.
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "*.pyo"),
        )
        return dst
