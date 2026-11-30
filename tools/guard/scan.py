#!/usr/bin/env python3
"""Zero-weight and zero-host-path repository guard scanner (100% Python stdlib).

Implements Layer 2 (pre-commit / local) and Layer 3 (CI) checks for gsv-apple:
1. Forbidden extensions, filenames, and directory segments.
2. Content magic-byte signatures even when files are renamed to `.txt`:
   - ZIP archives containing `data.pkl`, `archive/data.pkl`, or Apple/model payloads
   - Python pickle streams (`0x80` header)
   - Safetensors header (uint64 length + JSON tensor descriptor)
   - RIFF/WAVE and other audio / NumPy array magic bytes
   - Core ML `weight.bin` (`0xDEADBEEF` blob sentinel), `model.mil`, `coremldata.bin`,
     and compiled/proto Core ML signatures
3. Non-allowlisted binary size cap (`> 256 KiB` by default via `guard-allowlist.toml`).
4. Absolute host user paths (`/Users/<name>/`, `/home/<name>/`, `/mnt/<drive>/`,
   and Windows `<drive>:\\Users\\<name>\\`) while ignoring documentation placeholders
   such as `/Users/<name>/` or `/Users/...`.
5. `.gitattributes` entries enabling Git LFS (`filter=lfs`).
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import hashlib
import io
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import tomllib
import zipfile
from typing import Iterable, Sequence


DEFAULT_MAX_BINARY_BYTES = 256 * 1024

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

FORBIDDEN_EXACT_FILENAMES: frozenset[str] = frozenset(
    {
        "coremldata.bin",
        "weight.bin",
        "user.dict",
        "userdict.csv",
        ".ds_store",
        "thumbs.db",
    }
)

FORBIDDEN_FILENAME_PATTERNS: tuple[str, ...] = (
    "._*",
    "*userdic*.csv",
    "*.espresso.*",
    "*.data-*",
    "*.model3.json",
    "*.motion3.json",
    "*.exp3.json",
    "*.physics3.json",
    "*.pose3.json",
    "*.cdi3.json",
    "*.userdata3.json",
)

FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        # PyTorch / tensor containers
        ".ckpt",
        ".pth",
        ".pt",
        ".pt2",
        ".bin",
        ".safetensors",
        ".onnx",
        ".ort",
        ".tflite",
        ".gguf",
        ".ggml",
        ".h5",
        ".hdf5",
        ".pkl",
        ".pickle",
        ".joblib",
        ".npy",
        ".npz",
        ".mat",
        ".params",
        ".weights",
        ".index",
        ".msgpack",
        # Apple model formats and build packages
        ".mlmodel",
        ".mlpackage",
        ".mlmodelc",
        ".mlarchive",
        ".aimodel",
        ".aimodelc",
        ".mil",
        ".ipa",
        # Audio formats
        ".wav",
        ".wave",
        ".flac",
        ".mp3",
        ".m4a",
        ".aac",
        ".aif",
        ".aiff",
        ".caf",
        ".ogg",
        ".opus",
        ".webm",
        ".pcm",
        ".raw",
        # Dictionaries and native frameworks/libraries
        ".dic",
        ".dict",
        ".a",
        ".dylib",
        ".so",
        # Python compiled bytecode caches
        ".pyc",
        ".pyo",
        # Character / scene assets
        ".moc",
        ".moc3",
        ".can3",
        ".cmo3",
        ".trace",
    }
)

FORBIDDEN_DIR_PATTERNS: tuple[str, ...] = (
    ".build",
    ".swiftpm",
    "DerivedData",
    "__pycache__",
    ".pytest_cache",
    "*.dSYM",
    "*.xcarchive",
    "*.mlpackage",
    "*.mlmodelc",
    "*.aimodel",
    "*.aimodelc",
    "*.voicebundle",
    "*.gsvbundle",
    "*.xcframework",
    "*.framework",
    "*.trace",
    "open_jtalk_dic*",
    "naist-jdic*",
    "mecab-*",
    "bundles",
    "VoiceBundle",
    "exports",
    "weights",
    "checkpoints",
    "pretrained_models",
    "pretrained",
    "reference_audio",
    "reference_packs",
    "characters",
)

ZIP_FORBIDDEN_MEMBER_NAMES: frozenset[str] = frozenset(
    {
        "data.pkl",
        "constants.pkl",
        "coremldata.bin",
        "model.mil",
        "weight.bin",
        "model.mlmodel",
    }
)

ZIP_FORBIDDEN_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pkl",
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".mlmodel",
        ".mil",
    }
)

# Host-path regexes require a concrete username/drive segment beginning with an
# ASCII alphanumeric character so documentation placeholders like `<name>` or
# `...` never trigger false positives.
HOST_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "posix_user_home",
        re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home)/([A-Za-z0-9][A-Za-z0-9._-]*)(?:/|\b)"),
    ),
    (
        "posix_mnt_drive",
        re.compile(r"(?<![A-Za-z0-9_])/mnt/([A-Za-z0-9][A-Za-z0-9._-]*)(?:/|\b)"),
    ),
    (
        "windows_user_home",
        re.compile(
            r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)([A-Za-z0-9][A-Za-z0-9._-]*)(?:\\\\|\\|/|\b)"
        ),
    ),
)

MIL_PROGRAM_RE = re.compile(rb"^\s*program\(\s*\d+\.\d+\s*\)")
LFS_FILTER_RE = re.compile(r"(?i)\bfilter\s*=\s*lfs\b")
XCODE_DEV_TEAM_RE = re.compile(
    r'^\s*(?:"DEVELOPMENT_TEAM(?:\[[^\]]*\])?"|DEVELOPMENT_TEAM(?:\[[^\]]*\])?)\s*=\s*(.*)$'
)
XCODE_VAR_REF_RE = re.compile(r"^(?:\$\([^)]+\)|\$\{[^}]+\})+$")


@dataclasses.dataclass(frozen=True, slots=True)
class AllowlistEntry:
    """Single SHA-256 allowlist entry loaded from `guard-allowlist.toml`."""

    path: str
    sha256: str
    reason: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class GuardConfig:
    """Loaded guard configuration and allowlist state."""

    max_binary_bytes: int = DEFAULT_MAX_BINARY_BYTES
    allowlist: tuple[AllowlistEntry, ...] = ()

    def is_allowlisted(self, relpath: str, sha256_hex: str) -> bool:
        """Return True if `(relpath, sha256_hex)` matches an allowlist entry."""
        norm = relpath.replace("\\", "/")
        for entry in self.allowlist:
            if entry.path == norm and entry.sha256 == sha256_hex:
                return True
        return False


@dataclasses.dataclass(frozen=True, slots=True)
class Finding:
    """One policy violation detected by the guard scanner."""

    rule: str
    path: str
    detail: str
    commit: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize the finding to a JSON-compatible dictionary."""
        out: dict[str, object] = {
            "rule": self.rule,
            "path": self.path,
            "detail": self.detail,
        }
        if self.commit is not None:
            out["commit"] = self.commit
        return out


def load_allowlist(allowlist_path: pathlib.Path | None) -> GuardConfig:
    """Load `guard-allowlist.toml` using Python stdlib `tomllib`.

    Args:
        allowlist_path: Optional path to the TOML config. If None or missing,
            returns default configuration with an empty allowlist.

    Returns:
        Parsed `GuardConfig`.

    Raises:
        ValueError: If the TOML structure or SHA-256 format is invalid.
    """
    if allowlist_path is None or not allowlist_path.exists():
        return GuardConfig()

    # `tomllib.loads` is Python 3.11+ stdlib for strict TOML v1.0 parsing.
    raw = tomllib.loads(allowlist_path.read_text(encoding="utf-8"))
    max_bytes = int(raw.get("max_binary_bytes", DEFAULT_MAX_BINARY_BYTES))
    if max_bytes <= 0:
        raise ValueError(f"max_binary_bytes must be positive, got {max_bytes}")

    entries: list[AllowlistEntry] = []
    for item in raw.get("allow", []):
        if not isinstance(item, dict):
            raise ValueError("Each [[allow]] entry must be a TOML table")
        path = str(item["path"]).replace("\\", "/")
        sha = str(item["sha256"]).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"Invalid sha256 in allowlist for {path}: {sha}")
        reason = str(item.get("reason", ""))
        entries.append(AllowlistEntry(path=path, sha256=sha, reason=reason))

    return GuardConfig(max_binary_bytes=max_bytes, allowlist=tuple(entries))


def is_binary_bytes(data: bytes) -> bool:
    """Heuristically classify raw bytes as binary vs UTF-8 text.

    Args:
        data: File bytes to inspect.

    Returns:
        True if the bytes contain NUL bytes or fail strict UTF-8 decoding.
    """
    if not data:
        return False
    if b"\x00" in data[:65536]:
        return True
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def check_forbidden_path(relpath: str) -> list[Finding]:
    """Check whether a repository-relative path violates extension/dir rules.

    Args:
        relpath: POSIX-normalized path relative to scan root.

    Returns:
        List of `Finding` objects (empty if path name is allowed).
    """
    findings: list[Finding] = []
    posix = pathlib.PurePosixPath(relpath.replace("\\", "/"))
    name = posix.name
    name_lower = name.lower()

    # Check every parent directory segment against the forbidden directory patterns.
    for part in posix.parts[:-1]:
        for dir_pat in FORBIDDEN_DIR_PATTERNS:
            if fnmatch.fnmatch(part, dir_pat) or fnmatch.fnmatch(part.lower(), dir_pat.lower()):
                findings.append(
                    Finding(
                        rule="forbidden_directory",
                        path=relpath,
                        detail=f"Path lies inside forbidden directory segment {part!r} ({dir_pat})",
                    )
                )
                return findings

    if name_lower in FORBIDDEN_EXACT_FILENAMES:
        findings.append(
            Finding(
                rule="forbidden_filename",
                path=relpath,
                detail=f"Forbidden filename {name!r}",
            )
        )
        return findings

    for pat in FORBIDDEN_FILENAME_PATTERNS:
        if fnmatch.fnmatch(name_lower, pat.lower()):
            findings.append(
                Finding(
                    rule="forbidden_filename_pattern",
                    path=relpath,
                    detail=f"Filename matches forbidden pattern {pat!r}",
                )
            )
            return findings

    for suffix in posix.suffixes:
        if suffix.lower() in FORBIDDEN_EXTENSIONS:
            findings.append(
                Finding(
                    rule="forbidden_extension",
                    path=relpath,
                    detail=f"Forbidden file extension {suffix!r}",
                )
            )
            return findings

    return findings


def _detect_safetensors(data: bytes) -> bool:
    """Return True if `data` starts with a valid safetensors header."""
    if len(data) < 10:
        return False
    # Safetensors begins with an 8-byte little-endian uint64 JSON header length.
    (header_len,) = struct.unpack("<Q", data[:8])
    if header_len < 2 or header_len > 64 * 1024 * 1024:
        return False
    if 8 + header_len > len(data):
        return False
    header_bytes = data[8 : 8 + header_len]
    if not header_bytes.lstrip().startswith(b"{"):
        return False
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(header, dict):
        return False
    if len(header) == 0 and len(data) == 8 + header_len:
        return True
    for value in header.values():
        if isinstance(value, dict) and {"dtype", "shape", "data_offsets"} <= value.keys():
            return True
    return False


def _detect_zip_payload(data: bytes) -> str | None:
    """Inspect a ZIP archive in memory for disguised PyTorch/Core ML payloads."""
    if not data.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        return None
    try:
        # `zipfile.ZipFile` reads the central directory directly from memory.
        with zipfile.ZipFile(io.BytesIO(data), mode="r") as zf:
            for member in zf.namelist():
                member_posix = pathlib.PurePosixPath(member.replace("\\", "/"))
                member_name = member_posix.name.lower()
                if member_name in ZIP_FORBIDDEN_MEMBER_NAMES:
                    return f"ZIP contains forbidden payload entry {member!r}"
                if member_posix.suffix.lower() in ZIP_FORBIDDEN_SUFFIXES:
                    return f"ZIP contains forbidden model entry {member!r}"
    except zipfile.BadZipFile:
        return None
    return None


def check_magic_bytes(relpath: str, data: bytes) -> list[Finding]:
    """Inspect raw bytes for disguised weights, checkpoints, audio, or Apple models.

    Args:
        relpath: Repository-relative POSIX path for reporting.
        data: Full file bytes.

    Returns:
        List of `Finding` objects describing any matched binary/model signatures.
    """
    findings: list[Finding] = []
    if not data:
        return findings

    zip_reason = _detect_zip_payload(data)
    if zip_reason is not None:
        findings.append(Finding(rule="magic_zip_model", path=relpath, detail=zip_reason))

    # Pickle protocol >= 2 starts with 0x80 followed by protocol byte (2..5);
    # 0x80 is also never a valid UTF-8 leading byte, preventing text false positives.
    if data[0] == 0x80 and (
        (len(data) >= 2 and 2 <= data[1] <= 5)
        or b"GLOBAL" in data[:256]
        or b"REDUCE" in data[:256]
        or b"torch" in data[:256]
    ):
        findings.append(
            Finding(
                rule="magic_pickle",
                path=relpath,
                detail="File starts with Python pickle binary header (0x80)",
            )
        )

    if _detect_safetensors(data):
        findings.append(
            Finding(
                rule="magic_safetensors",
                path=relpath,
                detail="File starts with a safetensors JSON tensor header",
            )
        )

    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        findings.append(
            Finding(
                rule="magic_riff_wave",
                path=relpath,
                detail="File contains RIFF/WAVE audio signature",
            )
        )
    elif data.startswith(b"fLaC"):
        findings.append(Finding(rule="magic_audio", path=relpath, detail="FLAC audio header"))
    elif data.startswith(b"OggS"):
        findings.append(Finding(rule="magic_audio", path=relpath, detail="Ogg audio header"))
    elif len(data) >= 12 and data[:4] == b"FORM" and data[8:12] in (b"AIFF", b"AIFC"):
        findings.append(Finding(rule="magic_audio", path=relpath, detail="AIFF audio header"))
    elif data.startswith(b"caff\x00\x01"):
        findings.append(Finding(rule="magic_audio", path=relpath, detail="Core Audio CAF header"))
    elif data.startswith(b"\x93NUMPY"):
        findings.append(Finding(rule="magic_numpy", path=relpath, detail="NumPy .npy binary header"))

    # Core ML MIL blob storage (`weight.bin`): 64-byte storage header (version=1..16)
    # followed immediately by the 0xDEADBEEF little-endian metadata sentinel.
    if len(data) >= 68:
        (storage_ver,) = struct.unpack("<I", data[0:4])
        if 1 <= storage_ver <= 16 and data[64:68] == b"\xef\xbe\xad\xde":
            findings.append(
                Finding(
                    rule="magic_coreml_weight_blob",
                    path=relpath,
                    detail="Core ML MIL weight.bin storage header and 0xDEADBEEF sentinel",
                )
            )

    # Core ML textual MIL program (`model.mil`).
    head = data[:8192]
    if MIL_PROGRAM_RE.search(head) and b"func " in head and b"tensor<" in head:
        findings.append(
            Finding(
                rule="magic_coreml_mil",
                path=relpath,
                detail="Core ML textual MIL program signature",
            )
        )

    # Compiled `coremldata.bin` and Core ML protobuf (`model.mlmodel`) signatures.
    has_nul = b"\x00" in head
    if has_nul:
        if (
            b"NeuralNetworkModelDetails" in head
            or b"com.github.apple.coremltools" in head
            or (len(data) >= 43 and data[28:43] == b"\x07\x00\x00\x00\x00\x00\x00\x00generic")
        ):
            findings.append(
                Finding(
                    rule="magic_coreml_binary",
                    path=relpath,
                    detail="Compiled Core ML coremldata.bin / model metadata signature",
                )
            )
        elif data[0] == 0x08 and b"\x12" in data[2:8] and (
            b"milinternal" in head or b"MLModel" in head or b"specificationVersion" in head
        ):
            findings.append(
                Finding(
                    rule="magic_coreml_protobuf",
                    path=relpath,
                    detail="Core ML protobuf model signature",
                )
            )

    return findings


def check_text_content(relpath: str, data: bytes) -> list[Finding]:
    """Scan UTF-8 text files for absolute host user paths and Git LFS filters.

    Args:
        relpath: Repository-relative POSIX path for reporting.
        data: Raw file bytes.

    Returns:
        List of `Finding` objects for any matched host paths or `.gitattributes` LFS.
    """
    findings: list[Finding] = []
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return findings

    posix_path = pathlib.PurePosixPath(relpath)
    if posix_path.name == ".gitattributes":
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if LFS_FILTER_RE.search(stripped):
                findings.append(
                    Finding(
                        rule="git_lfs_forbidden",
                        path=relpath,
                        detail=f"Line {lineno}: Git LFS filter=lfs is forbidden",
                    )
                )

    if posix_path.suffix.lower() in {".pbxproj", ".xcconfig"}:
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("//") or stripped.startswith("/*"):
                continue
            match = XCODE_DEV_TEAM_RE.match(stripped)
            if match is None:
                continue
            rhs = re.sub(r"\s*//.*$", "", match.group(1)).strip()
            rhs = re.sub(r"\s*/\*.*?\*/\s*$", "", rhs).strip()
            if rhs.endswith(";"):
                rhs = rhs[:-1].strip()
            if len(rhs) >= 2 and rhs[0] == rhs[-1] and rhs[0] in {'"', "'"}:
                rhs = rhs[1:-1].strip()
            if not rhs or XCODE_VAR_REF_RE.fullmatch(rhs):
                continue
            findings.append(
                Finding(
                    rule="xcode_development_team",
                    path=relpath,
                    detail=f"Line {lineno}: non-empty DEVELOPMENT_TEAM assignment is forbidden",
                )
            )

    for lineno, line in enumerate(text.splitlines(), start=1):
        for kind, pattern in HOST_PATH_PATTERNS:
            match = pattern.search(line)
            if match is not None:
                findings.append(
                    Finding(
                        rule="host_user_path",
                        path=relpath,
                        detail=f"Line {lineno}: detected {kind} path fragment {match.group(0)!r}",
                    )
                )

    return findings


def scan_blob(
    relpath: str,
    data: bytes,
    config: GuardConfig,
    commit: str | None = None,
) -> list[Finding]:
    """Run all guard checks on a single file's path and byte contents.

    Args:
        relpath: Repository-relative POSIX path.
        data: File byte payload.
        config: Loaded `GuardConfig` with binary size cap and SHA-256 allowlist.
        commit: Optional commit hash when scanning git history.

    Returns:
        List of `Finding` objects attached with `commit` if provided.
    """
    norm_path = relpath.replace("\\", "/")
    found: list[Finding] = []
    found.extend(check_forbidden_path(norm_path))
    found.extend(check_magic_bytes(norm_path, data))
    found.extend(check_text_content(norm_path, data))

    if is_binary_bytes(data) and len(data) > config.max_binary_bytes:
        digest = hashlib.sha256(data).hexdigest()
        if not config.is_allowlisted(norm_path, digest):
            found.append(
                Finding(
                    rule="binary_size_cap",
                    path=norm_path,
                    detail=(
                        f"Binary file size {len(data)} bytes exceeds cap "
                        f"{config.max_binary_bytes} bytes (sha256={digest}) and is not allowlisted"
                    ),
                )
            )

    if commit is not None:
        return [
            Finding(rule=f.rule, path=f.path, detail=f.detail, commit=commit)
            for f in found
        ]
    return found


def scan_directory(
    root: pathlib.Path,
    config: GuardConfig,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
) -> list[Finding]:
    """Recursively scan a directory tree on disk.

    Args:
        root: Directory root to walk.
        config: Guard configuration.
        skip_dirs: Directory basenames to prune during traversal.

    Returns:
        Sorted list of `Finding` objects across all visited files.
    """
    root = root.resolve()
    findings: list[Finding] = []

    # Prune ignored local environments/caches in-place while scanning all other paths.
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        for fname in sorted(filenames):
            fpath = pathlib.Path(dirpath) / fname
            if fpath.is_symlink():
                continue
            relpath = fpath.relative_to(root).as_posix()
            data = fpath.read_bytes()
            findings.extend(scan_blob(relpath, data, config))

    return findings


def _run_git(repo_root: pathlib.Path, args: Sequence[str]) -> bytes:
    """Execute a git subcommand inside `repo_root` and return raw stdout bytes."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}): {stderr}")
    return proc.stdout


def scan_staged(repo_root: pathlib.Path, config: GuardConfig) -> list[Finding]:
    """Scan all files currently staged in the Git index.

    Reads staged blob contents directly from the index (`git show :<path>`)
    rather than the working tree so uncommitted edits cannot mask staged weights.

    Args:
        repo_root: Git repository root directory.
        config: Guard configuration.

    Returns:
        List of `Finding` objects for staged additions/modifications.
    """
    raw_names = _run_git(
        repo_root,
        ["diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"],
    )
    if not raw_names:
        return []

    findings: list[Finding] = []
    # Split NUL-delimited paths safely so filenames with spaces work cleanly.
    for item in raw_names.split(b"\x00"):
        if not item:
            continue
        relpath = item.decode("utf-8", errors="surrogateescape")
        blob = _run_git(repo_root, ["show", f":{relpath}"])
        findings.extend(scan_blob(relpath, blob, config))
    return findings


def scan_history(
    repo_root: pathlib.Path,
    config: GuardConfig,
    rev_range: str = "--all",
) -> list[Finding]:
    """Scan unique blobs across Git commit history.

    Args:
        repo_root: Git repository root directory.
        config: Guard configuration.
        rev_range: Git revision range (defaults to `--all`).

    Returns:
        List of `Finding` objects annotated with the introducing commit hash.
    """
    head_check = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        check=False,
    )
    if head_check.returncode != 0:
        return []

    rev_out = _run_git(repo_root, ["rev-list", rev_range]).decode("utf-8")
    commits = [line.strip() for line in rev_out.splitlines() if line.strip()]
    if not commits:
        return []

    findings: list[Finding] = []
    seen_blobs: set[tuple[str, str]] = set()

    # Walk each commit's tree and deduplicate identical `(blob_oid, relpath)` pairs.
    for commit in commits:
        tree_raw = _run_git(repo_root, ["ls-tree", "-r", "-z", commit])
        for entry in tree_raw.split(b"\x00"):
            if not entry:
                continue
            meta, path_bytes = entry.split(b"\t", 1)
            parts = meta.decode("ascii").split(" ")
            if len(parts) < 3 or parts[1] != "blob":
                continue
            oid = parts[2]
            relpath = path_bytes.decode("utf-8", errors="surrogateescape")
            key = (oid, relpath)
            if key in seen_blobs:
                continue
            seen_blobs.add(key)
            blob = _run_git(repo_root, ["cat-file", "blob", oid])
            findings.extend(scan_blob(relpath, blob, config, commit=commit))

    return findings


def _default_allowlist_path() -> pathlib.Path:
    """Return the default `guard-allowlist.toml` adjacent to `scan.py`."""
    return pathlib.Path(__file__).resolve().with_name("guard-allowlist.toml")


def _default_repo_root() -> pathlib.Path:
    """Return the repository root (`gsv-apple/`) two levels above `tools/guard/`."""
    return pathlib.Path(__file__).resolve().parents[2]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the guard scanner."""
    parser = argparse.ArgumentParser(
        description="Zero-weight and zero-host-path scanner for gsv-apple."
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=_default_repo_root(),
        help="Target directory or repository root (default: gsv-apple root).",
    )
    parser.add_argument(
        "--allowlist",
        type=pathlib.Path,
        default=_default_allowlist_path(),
        help="Path to guard-allowlist.toml.",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Scan staged git index contents instead of the working tree.",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Scan git commit history instead of the working tree.",
    )
    parser.add_argument(
        "--rev-range",
        default="--all",
        help="Git revision range used with --history (default: --all).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit findings as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `tools/guard/scan.py`.

    Returns:
        0 if zero findings were detected, 1 otherwise.
    """
    args = parse_args(argv)
    config = load_allowlist(args.allowlist)
    root = args.root.resolve()

    findings: list[Finding] = []
    if args.staged:
        findings.extend(scan_staged(root, config))
    elif args.history:
        findings.extend(scan_history(root, config, rev_range=args.rev_range))
    else:
        findings.extend(scan_directory(root, config))

    if args.json:
        print(
            json.dumps(
                {"ok": len(findings) == 0, "count": len(findings), "findings": [f.to_dict() for f in findings]},
                indent=2,
            )
        )
    else:
        if not findings:
            print(f"guard-scan: OK ({root})")
        else:
            for item in findings:
                prefix = f"[{item.commit[:10]}] " if item.commit else ""
                print(f"FAIL {prefix}{item.rule}: {item.path} -- {item.detail}", file=sys.stderr)
            print(f"guard-scan: {len(findings)} violation(s) found.", file=sys.stderr)

    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
