"""Tests for `tools/guard/scan.py` using disguised binaries outside the repo."""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
import pickle
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
GUARD_DIR = REPO_ROOT / "tools" / "guard"
if str(GUARD_DIR) not in sys.path:
    sys.path.insert(0, str(GUARD_DIR))

import scan as guard_scan  # noqa: E402


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    """Create an in-memory ZIP archive with the specified member payloads."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, payload in entries.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def _make_safetensors_bytes(tensor_name: str = "weight") -> bytes:
    """Create a minimal syntactically valid safetensors payload."""
    header_obj = {
        tensor_name: {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 16],
        }
    }
    header_bytes = json.dumps(header_obj).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * 16)


def _make_wav_bytes() -> bytes:
    """Create a minimal RIFF/WAVE header payload."""
    return b"RIFF" + struct.pack("<I", 36) + b"WAVEfmt " + (b"\x00" * 28)


def _make_weight_bin_bytes() -> bytes:
    """Create a minimal Core ML MIL weight.bin header with 0xDEADBEEF sentinel."""
    header = struct.pack("<II", 1, 1) + (b"\x00" * 56)
    sentinel = b"\xef\xbe\xad\xde" + (b"\x00" * 16)
    return header + sentinel


def _make_coremldata_bin_bytes() -> bytes:
    """Create a minimal compiled coremldata.bin binary signature."""
    return b"\xf6\x01\x00\x00" + (b"\x00" * 24) + b"\x07\x00\x00\x00\x00\x00\x00\x00generic\x00"


class GuardScannerTest(unittest.TestCase):
    """Verify L2/L3 guard checks in external temporary directories."""

    def test_current_repository_passes_cleanly(self) -> None:
        """The real `gsv-apple` tree must pass `scan.py` with zero findings."""
        config = guard_scan.load_allowlist(GUARD_DIR / "guard-allowlist.toml")
        findings = guard_scan.scan_directory(REPO_ROOT, config)
        self.assertEqual(findings, [])

    def test_disguised_binaries_renamed_to_txt_are_caught(self) -> None:
        """All forbidden binary/model formats must be caught even as `.txt` files."""
        with tempfile.TemporaryDirectory(prefix="gsv_guard_test_") as tmp:
            root = pathlib.Path(tmp)
            (root / "zip_data.txt").write_bytes(_make_zip_bytes({"archive/data.pkl": b"x"}))
            (root / "zip_root.txt").write_bytes(_make_zip_bytes({"data.pkl": b"x"}))
            (root / "pickle_obj.txt").write_bytes(pickle.dumps({"a": [1, 2, 3]}, protocol=4))
            (root / "st_weights.txt").write_bytes(_make_safetensors_bytes())
            (root / "audio_clip.txt").write_bytes(_make_wav_bytes())
            (root / "blob_weights.txt").write_bytes(_make_weight_bin_bytes())
            (root / "coreml_meta.txt").write_bytes(_make_coremldata_bin_bytes())
            (root / "mil_prog.txt").write_text(
                'program(1.0)\n[buildInfo = dict<tensor<string, []>, tensor<string, []>>({})]\n{\n  func main<ios18>(tensor<fp16, [1, 4]> x) {\n    return (%x);\n  }\n}\n',
                encoding="utf-8",
            )

            findings = guard_scan.scan_directory(root, guard_scan.GuardConfig())
            rules_by_path = {f.path: f.rule for f in findings}

            self.assertEqual(rules_by_path.get("zip_data.txt"), "magic_zip_model")
            self.assertEqual(rules_by_path.get("zip_root.txt"), "magic_zip_model")
            self.assertEqual(rules_by_path.get("pickle_obj.txt"), "magic_pickle")
            self.assertEqual(rules_by_path.get("st_weights.txt"), "magic_safetensors")
            self.assertEqual(rules_by_path.get("audio_clip.txt"), "magic_riff_wave")
            self.assertEqual(rules_by_path.get("blob_weights.txt"), "magic_coreml_weight_blob")
            self.assertEqual(rules_by_path.get("coreml_meta.txt"), "magic_coreml_binary")
            self.assertEqual(rules_by_path.get("mil_prog.txt"), "magic_coreml_mil")

    def test_forbidden_extensions_and_directories(self) -> None:
        """Forbidden extensions and directory segments must be rejected."""
        with tempfile.TemporaryDirectory(prefix="gsv_guard_ext_") as tmp:
            root = pathlib.Path(tmp)
            (root / "model.ckpt").write_bytes(b"dummy")
            (root / "weights").mkdir()
            (root / "weights" / "readme.md").write_text("hi", encoding="utf-8")
            (root / "Stage.mlmodelc").mkdir()
            (root / "Stage.mlmodelc" / "metadata.json").write_text("{}", encoding="utf-8")

            findings = guard_scan.scan_directory(root, guard_scan.GuardConfig())
            paths = {f.path for f in findings}
            self.assertIn("model.ckpt", paths)
            self.assertIn("weights/readme.md", paths)
            self.assertIn("Stage.mlmodelc/metadata.json", paths)

    def test_leftover_build_os_and_staged_bytecode_caught(self) -> None:
        """Leftover `.build/`, `.DS_Store`, `._*`, and staged `.pyc` must be caught."""
        with tempfile.TemporaryDirectory(prefix="gsv_guard_build_") as tmp:
            root = pathlib.Path(tmp)
            (root / ".build").mkdir()
            (root / ".build" / "workspace-state.json").write_text("{}", encoding="utf-8")
            (root / ".DS_Store").write_bytes(b"Bud1")
            (root / "._resource").write_bytes(b"AppleDouble")

            findings = guard_scan.scan_directory(root, guard_scan.GuardConfig())
            paths = {f.path for f in findings}
            self.assertIn(".build/workspace-state.json", paths)
            self.assertIn(".DS_Store", paths)
            self.assertIn("._resource", paths)

        with tempfile.TemporaryDirectory(prefix="gsv_guard_pyc_") as tmp:
            repo = pathlib.Path(tmp)
            subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
            (repo / "__pycache__").mkdir()
            (repo / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\xcb\x0d\x0d\x0a")
            subprocess.run(["git", "-C", str(repo), "add", "-f", "__pycache__/mod.cpython-312.pyc"], check=True)
            staged = guard_scan.scan_staged(repo, guard_scan.GuardConfig())
            self.assertEqual(len(staged), 1)
            self.assertEqual(staged[0].path, "__pycache__/mod.cpython-312.pyc")

    def test_binary_size_cap_and_sha256_allowlist(self) -> None:
        """Binaries >256 KiB fail unless `(path, sha256)` is allowlisted in TOML."""
        payload = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (260 * 1024))
        digest = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory(prefix="gsv_guard_cap_") as tmp:
            root = pathlib.Path(tmp)
            (root / "docs").mkdir()
            img = root / "docs" / "diagram.png"
            img.write_bytes(payload)

            # Without allowlist -> blocked.
            findings_blocked = guard_scan.scan_directory(root, guard_scan.GuardConfig())
            self.assertEqual([f.rule for f in findings_blocked], ["binary_size_cap"])

            # With matching allowlist -> allowed.
            allowlist_file = root / "allow.toml"
            allowlist_file.write_text(
                f'version = 1\nmax_binary_bytes = 262144\n\n[[allow]]\npath = "docs/diagram.png"\nsha256 = "{digest}"\nreason = "test"\n',
                encoding="utf-8",
            )
            cfg = guard_scan.load_allowlist(allowlist_file)
            findings_allowed = guard_scan.scan_directory(root, cfg)
            self.assertEqual(findings_allowed, [])

    def test_host_user_paths_vs_documentation_placeholders(self) -> None:
        """Real user paths fail while rule documentation placeholders pass."""
        with tempfile.TemporaryDirectory(prefix="gsv_guard_paths_") as tmp:
            root = pathlib.Path(tmp)
            (root / "docs_ok.md").write_text(
                "Never commit /Users/<name>/, /Users/..., /home/<username>/, or /mnt/<drive>/.\n",
                encoding="utf-8",
            )
            # Construct test literals dynamically so this test file itself never embeds one.
            bad_lines = "\n".join(
                [
                    "/Users/" + "alice/models/voice.ckpt",
                    "/home/" + "bob/work/out",
                    "/mnt/" + "c/datasets/audio",
                    "C:\\Users\\" + "alice\\Documents\\out",
                ]
            )
            (root / "leaked.txt").write_text(bad_lines + "\n", encoding="utf-8")

            findings = guard_scan.scan_directory(root, guard_scan.GuardConfig())
            self.assertEqual(len(findings), 4)
            self.assertTrue(all(f.path == "leaked.txt" and f.rule == "host_user_path" for f in findings))

    def test_gitattributes_lfs_rejected(self) -> None:
        """`.gitattributes` enabling `filter=lfs` must be rejected."""
        with tempfile.TemporaryDirectory(prefix="gsv_guard_lfs_") as tmp:
            root = pathlib.Path(tmp)
            (root / ".gitattributes").write_text(
                "# comment filter=lfs\n*.bin filter=lfs diff=lfs merge=lfs -text\n",
                encoding="utf-8",
            )
            findings = guard_scan.scan_directory(root, guard_scan.GuardConfig())
            self.assertEqual([f.rule for f in findings], ["git_lfs_forbidden"])

    def test_xcode_development_team_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gsv_guard_team_") as tmp:
            root = pathlib.Path(tmp)
            (root / "ok.pbxproj").write_text(
                "\n".join(
                    [
                        '// DEVELOPMENT_TEAM = ABC1234567;',
                        '/* DEVELOPMENT_TEAM = ABC1234567; */',
                        'DEVELOPMENT_TEAM = "";',
                        'DEVELOPMENT_TEAM = ;',
                        'DEVELOPMENT_TEAM = ""; // local override',
                        'DEVELOPMENT_TEAM = "$(GSV_DEV_TEAM)";',
                        '"DEVELOPMENT_TEAM[sdk=iphoneos*]" = "${TEAM_ID}";',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "ok.xcconfig").write_text(
                "\n".join(
                    [
                        "// DEVELOPMENT_TEAM = TEAM123456",
                        "DEVELOPMENT_TEAM =",
                        "DEVELOPMENT_TEAM = ",
                        "DEVELOPMENT_TEAM = $(inherited)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "notes.md").write_text("DEVELOPMENT_TEAM = ABC1234567\n", encoding="utf-8")
            (root / "bad.pbxproj").write_text(
                "\n".join(
                    [
                        "\t\t\t\tDEVELOPMENT_TEAM = ABC1234567;",
                        '\t\t\t\tDEVELOPMENT_TEAM = "DEF9876543";',
                        '\t\t\t\t"DEVELOPMENT_TEAM[sdk=iphoneos*]" = "XYZ1111111";',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "bad.xcconfig").write_text(
                "\n".join(
                    [
                        "DEVELOPMENT_TEAM = TEAM123456",
                        "DEVELOPMENT_TEAM = TEAM654321 // personal team",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            findings = guard_scan.scan_directory(root, guard_scan.GuardConfig())
            by_path: dict[str, list[str]] = {}
            for finding in findings:
                by_path.setdefault(finding.path, []).append(finding.rule)

            self.assertEqual(
                by_path,
                {
                    "bad.pbxproj": ["xcode_development_team"] * 3,
                    "bad.xcconfig": ["xcode_development_team"] * 2,
                },
            )

    def test_staged_and_history_git_modes(self) -> None:
        """`scan_staged` and `scan_history` catch disguised payloads in git blobs."""
        with tempfile.TemporaryDirectory(prefix="gsv_guard_git_") as tmp:
            repo = pathlib.Path(tmp)
            subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "ci@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "CI"], check=True)

            bad = repo / "hidden.txt"
            bad.write_bytes(_make_wav_bytes())
            subprocess.run(["git", "-C", str(repo), "add", "hidden.txt"], check=True)

            staged_findings = guard_scan.scan_staged(repo, guard_scan.GuardConfig())
            self.assertEqual([f.rule for f in staged_findings], ["magic_riff_wave"])

            subprocess.run(["git", "-C", str(repo), "commit", "-m", "add bad"], check=True, capture_output=True)
            # Delete from working tree and commit removal; history scan must still catch it.
            bad.unlink()
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "remove bad"], check=True, capture_output=True)

            hist_findings = guard_scan.scan_history(repo, guard_scan.GuardConfig())
            self.assertEqual(len(hist_findings), 1)
            self.assertEqual(hist_findings[0].rule, "magic_riff_wave")
            self.assertIsNotNone(hist_findings[0].commit)


if __name__ == "__main__":
    unittest.main()
