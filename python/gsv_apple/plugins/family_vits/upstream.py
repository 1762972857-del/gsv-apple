from __future__ import annotations

import dataclasses
import hashlib
import io
import pickle
import re
import shutil
import subprocess
import types
from pathlib import Path
from typing import Any, Mapping

import torch

from gsv_apple.core.contract import ensure_output_outside_git_worktree


UPSTREAM_REPO_URL = "https://github.com/RVC-Boss/GPT-SoVITS.git"
DEFAULT_UPSTREAM_COMMIT = "b4570b876f5c086819ba84e3215472733c6a7b70"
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

REQUIRED_UPSTREAM_FILES: tuple[str, ...] = (
    "GPT_SoVITS/AR/models/t2s_model.py",
    "GPT_SoVITS/module/models.py",
    "GPT_SoVITS/module/mel_processing.py",
    "GPT_SoVITS/eres2net/ERes2NetV2.py",
    "GPT_SoVITS/feature_extractor/cnhubert.py",
    "GPT_SoVITS/utils.py",
)

_COPY_IGNORE_PATTERNS: tuple[str, ...] = (
    ".git",
    "pretrained_models",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
)


class _FallbackHParams:
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, _FallbackHParams(**v) if type(v) is dict else v)

    def keys(self) -> Any:
        return self.__dict__.keys()

    def items(self) -> Any:
        return self.__dict__.items()

    def values(self) -> Any:
        return self.__dict__.values()

    def get(self, key: str, default: Any = None) -> Any:
        return self.__dict__.get(key, default)

    def __iter__(self) -> Any:
        return iter(self.__dict__)

    def __len__(self) -> int:
        return len(self.__dict__)

    def __getitem__(self, key: str) -> Any:
        return self.__dict__[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.__dict__[key] = value

    def __contains__(self, key: object) -> bool:
        return key in self.__dict__


class _HParamsUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        # Upstream SoVITS checkpoints pickle config as utils.HParams; resolve to a
        # dict-backed fallback when GPT_SoVITS/utils.py is not on sys.path.
        if name == "HParams" and (module == "utils" or module.endswith(".utils")):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                return _FallbackHParams
        return super().find_class(module, name)


def _make_hparams_pickle_module() -> types.ModuleType:
    mod = types.ModuleType("_gsv_hparams_pickle")
    mod.Unpickler = _HParamsUnpickler  # type: ignore[attr-defined]
    mod.load = lambda fh, **kw: _HParamsUnpickler(fh, **kw).load()  # type: ignore[attr-defined]
    mod.loads = lambda data, **kw: _HParamsUnpickler(io.BytesIO(data), **kw).load()  # type: ignore[attr-defined]
    mod.dump = pickle.dump  # type: ignore[attr-defined]
    mod.dumps = pickle.dumps  # type: ignore[attr-defined]
    mod.HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL  # type: ignore[attr-defined]
    mod.DEFAULT_PROTOCOL = pickle.DEFAULT_PROTOCOL  # type: ignore[attr-defined]
    return mod


_HPARAMS_PICKLE_MODULE = _make_hparams_pickle_module()


def _normalize_hparams(obj: Any) -> Any:
    if isinstance(obj, _FallbackHParams) or type(obj).__name__ == "HParams":
        return {k: _normalize_hparams(v) for k, v in obj.__dict__.items()}
    if isinstance(obj, dict):
        return {k: _normalize_hparams(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_hparams(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_normalize_hparams(v) for v in obj)
    return obj


@dataclasses.dataclass(frozen=True, slots=True)
class UpstreamWorkspace:
    root: Path
    source_mode: str
    resolved_commit: str | None
    warnings: tuple[str, ...] = ()
    discovered_pretrained: Mapping[str, Path] = dataclasses.field(default_factory=dict)


def default_upstream_cache_dir() -> Path:
    return Path.home() / "Library" / "Application Support" / "gsv-apple" / "upstream-cache"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_upstream_layout(source_dir: Path) -> list[str]:
    root = Path(source_dir)
    return [rel for rel in REQUIRED_UPSTREAM_FILES if not (root / rel).is_file()]


def discover_pretrained_assets(source_dir: Path) -> dict[str, Path]:
    root = Path(source_dir).expanduser().resolve()
    found: dict[str, Path] = {}
    candidate_roots = (
        root / "GPT_SoVITS" / "pretrained_models",
        root / "pretrained_models",
    )
    for base in candidate_roots:
        if not base.is_dir():
            continue
        if "hubert" not in found:
            hubert_dir = base / "chinese-hubert-base"
            if hubert_dir.is_dir() and (hubert_dir / "config.json").is_file():
                found["hubert"] = hubert_dir
        if "sv" not in found:
            sv_ckpt = base / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"
            if sv_ckpt.is_file():
                found["sv"] = sv_ckpt
    return found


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
            raw = head + fh.read()
            # Support both upstream in-place "PK" replacement and 2-byte prefix.
            zip_bytes = raw[2:] if raw[2:4] == b"PK" else (b"PK" + raw[2:])
            data = torch.load(
                io.BytesIO(zip_bytes),
                map_location="cpu",
                weights_only=False,
                pickle_module=_HPARAMS_PICKLE_MODULE,
            )
        else:
            data = torch.load(
                ckpt_path,
                map_location="cpu",
                weights_only=False,
                pickle_module=_HPARAMS_PICKLE_MODULE,
            )
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}, got {type(data).__name__}")
    if "config" in data:
        data = dict(data)
        data["config"] = _normalize_hparams(data["config"])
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

    def _read_git_head(self, repo_dir: Path) -> str:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to resolve HEAD in {repo_dir}: {proc.stderr.strip()}")
        return proc.stdout.strip().lower()

    def _commit_matches(self, actual: str) -> bool:
        return actual == self.commit or actual.startswith(self.commit)

    def _ensure_cached_clone(self) -> Path:
        base_cache = ensure_output_outside_git_worktree(
            self.cache_dir if self.cache_dir is not None else default_upstream_cache_dir()
        )
        base_cache.mkdir(parents=True, exist_ok=True)
        cached_repo = base_cache / f"gpt-sovits-{self.commit[:12]}"
        if (cached_repo / ".git").exists():
            actual = self._read_git_head(cached_repo)
            if not self._commit_matches(actual):
                raise ValueError(
                    f"Cached upstream commit mismatch in {cached_repo}: expected {self.commit}, got {actual}"
                )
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
            actual = self._read_git_head(staging)
            if not self._commit_matches(actual):
                raise ValueError(
                    f"Fetched upstream commit mismatch: expected {self.commit}, got {actual}"
                )
            if cached_repo.exists():
                shutil.rmtree(cached_repo)
            staging.rename(cached_repo)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return cached_repo

    def prepare_workspace(
        self,
        work_dir: Path,
        *,
        local_source: Path | None = None,
        strict_upstream: bool = False,
        subdir_name: str = "upstream_copy",
    ) -> UpstreamWorkspace:
        verified_work = ensure_output_outside_git_worktree(work_dir)
        verified_work.mkdir(parents=True, exist_ok=True)
        warnings: list[str] = []
        discovered: dict[str, Path] = {}

        if local_source is not None:
            src = Path(local_source).expanduser().resolve()
            if not src.is_dir():
                raise FileNotFoundError(f"Local upstream source not found: {src}")
            discovered = discover_pretrained_assets(src)

            if (src / ".git").exists():
                actual = self._read_git_head(src)
                if self._commit_matches(actual):
                    source_mode = "local_pinned"
                    resolved_commit: str | None = actual
                else:
                    if strict_upstream:
                        raise ValueError(
                            f"Upstream commit mismatch in {src}: expected {self.commit}, got {actual}"
                        )
                    missing = probe_upstream_layout(src)
                    if missing:
                        raise ValueError(
                            f"Local upstream checkout commit ({actual}) != {self.commit} and failed layout probe; "
                            f"missing required files: {missing}. Omit local_source to use pinned shallow-clone fallback."
                        )
                    source_mode = "local_unpinned"
                    resolved_commit = actual
                    warnings.append(
                        f"Using unpinned local upstream checkout ({actual} != {self.commit}) after passing layout probe."
                    )
            else:
                if strict_upstream:
                    raise ValueError(
                        f"strict_upstream=True requires a git checkout pinned to {self.commit}, "
                        f"but {src} has no .git directory."
                    )
                missing = probe_upstream_layout(src)
                if missing:
                    raise ValueError(
                        f"Non-git upstream snapshot at {src} failed layout probe; "
                        f"missing required files: {missing}. Omit local_source to use pinned shallow-clone fallback."
                    )
                source_mode = "local_unpinned"
                resolved_commit = None
                warnings.append(
                    f"Using non-git local upstream snapshot (unpinned against {self.commit}) after passing layout probe."
                )
        else:
            src = self._ensure_cached_clone()
            discovered = discover_pretrained_assets(src)
            source_mode = "remote_pinned"
            resolved_commit = self.commit

        dst = verified_work / subdir_name
        if dst.exists():
            shutil.rmtree(dst)
        # Exclude pretrained_models, VCS metadata, and bytecode so original trees stay untouched.
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns(*_COPY_IGNORE_PATTERNS),
        )
        return UpstreamWorkspace(
            root=dst,
            source_mode=source_mode,
            resolved_commit=resolved_commit,
            warnings=tuple(warnings),
            discovered_pretrained=discovered,
        )

    def prepare_temp_copy(
        self,
        work_dir: Path,
        *,
        local_source: Path | None = None,
        verify_commit: bool = True,
        subdir_name: str = "upstream_copy",
    ) -> Path:
        ws = self.prepare_workspace(
            work_dir,
            local_source=local_source,
            strict_upstream=verify_commit,
            subdir_name=subdir_name,
        )
        return ws.root
