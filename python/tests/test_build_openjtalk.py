from __future__ import annotations

import json
import os
import pathlib
import sqlite3
import subprocess
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "tools" / "build_openjtalk.sh"


def _create_manifest_db(db_path: pathlib.Path, rows: list[tuple[str, bytes]]) -> None:
    con = sqlite3.connect(str(db_path))
    try:
        with con:
            con.execute(
                "CREATE TABLE MANIFEST_CACHE ("
                "key STRING PRIMARY KEY NOT NULL, "
                "value BLOB NOT NULL)"
            )
            con.executemany(
                "INSERT INTO MANIFEST_CACHE (key, value) VALUES (?, ?)",
                rows,
            )
    finally:
        con.close()


def _remaining_keys(db_path: pathlib.Path) -> set[str]:
    con = sqlite3.connect(str(db_path))
    try:
        return {row[0] for row in con.execute("SELECT key FROM MANIFEST_CACHE")}
    finally:
        con.close()


def _manifest_blob(package_swift: pathlib.Path) -> bytes:
    payload = {
        "compilerCommandLine": [
            "/usr/bin/swiftc",
            "-package-description-version",
            "6.0",
            str(package_swift),
        ]
    }
    return json.dumps(payload).encode("utf-8")


class TestBuildOpenJTalkScript(unittest.TestCase):
    def _run_script(
        self,
        args: list[str],
        *,
        vendor_dir: pathlib.Path,
        package_swift: pathlib.Path,
        manifest_db: pathlib.Path,
        timeout_sec: str = "0.2",
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.update(
            {
                "GSV_VENDOR_DIR": str(vendor_dir),
                "GSV_PACKAGE_SWIFT_PATH": str(package_swift),
                "GSV_SWIFTPM_MANIFEST_DB": str(manifest_db),
                "GSV_SKIP_XCODE_CHECK": "1",
                "GSV_SWIFTPM_SQLITE_TIMEOUT_SEC": timeout_sec,
            }
        )
        return subprocess.run(
            ["bash", str(SCRIPT_PATH), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_install_link_clears_matching_and_symlinked_rows_preserves_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            out_dir = root / "out cache"
            xcf = out_dir / "OpenJTalk.xcframework"
            xcf.mkdir(parents=True)
            (xcf / "Info.plist").write_text("<plist/>", encoding="utf-8")

            pkg_dir = root / "workspace space" / "GSVKit"
            pkg_dir.mkdir(parents=True)
            pkg_swift = pkg_dir / "Package.swift"
            pkg_swift.write_text("// swift-tools-version: 6.0\n", encoding="utf-8")

            symlink_dir = root / "symlink_gsvkit"
            os.symlink(pkg_dir, symlink_dir)
            symlink_pkg = symlink_dir / "Package.swift"

            sibling_dir = root / "workspace space" / "GSVKit2"
            sibling_dir.mkdir(parents=True)
            sibling_pkg = sibling_dir / "Package.swift"
            sibling_pkg.write_text("// swift-tools-version: 6.0\n", encoding="utf-8")

            other_pkg = root / "other" / "Package.swift"
            vendor_dir = pkg_dir / "Vendor"
            db_path = root / "manifest.db"

            _create_manifest_db(
                db_path,
                [
                    ("k_real", _manifest_blob(pkg_swift)),
                    ("k_symlink", _manifest_blob(symlink_pkg)),
                    ("k_sibling", _manifest_blob(sibling_pkg)),
                    ("k_other", _manifest_blob(other_pkg)),
                    ("k_raw_match", f"raw-entry '{pkg_swift}' ok".encode("utf-8")),
                    ("k_raw_sibling", f"raw-entry '{sibling_pkg}' ok".encode("utf-8")),
                ],
            )

            proc = self._run_script(
                ["--output-dir", str(out_dir), "--install-link", "--skip-build"],
                vendor_dir=vendor_dir,
                package_swift=pkg_swift,
                manifest_db=db_path,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            link_path = vendor_dir / "OpenJTalk.xcframework"
            self.assertTrue(link_path.is_symlink())
            self.assertEqual(link_path.resolve(), xcf.resolve())
            self.assertIn("Cleared 3 stale SwiftPM manifest cache entries", proc.stdout)
            self.assertEqual(
                _remaining_keys(db_path),
                {"k_sibling", "k_other", "k_raw_sibling"},
            )

    def test_unlink_removes_symlink_empty_vendor_and_clears_matching_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            xcf = root / "cache" / "OpenJTalk.xcframework"
            xcf.mkdir(parents=True)
            (xcf / "Info.plist").write_text("<plist/>", encoding="utf-8")

            pkg_dir = root / "GSVKit"
            pkg_dir.mkdir()
            pkg_swift = pkg_dir / "Package.swift"
            pkg_swift.write_text("// swift-tools-version: 6.0\n", encoding="utf-8")
            sibling_pkg = root / "GSVKit2" / "Package.swift"

            vendor_dir = pkg_dir / "Vendor"
            vendor_dir.mkdir()
            link_path = vendor_dir / "OpenJTalk.xcframework"
            os.symlink(xcf, link_path)

            db_path = root / "manifest.db"
            _create_manifest_db(
                db_path,
                [
                    ("k_match", _manifest_blob(pkg_swift)),
                    ("k_sibling", _manifest_blob(sibling_pkg)),
                    ("k_other", _manifest_blob(root / "Other" / "Package.swift")),
                ],
            )

            proc = self._run_script(
                ["--unlink"],
                vendor_dir=vendor_dir,
                package_swift=pkg_swift,
                manifest_db=db_path,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertFalse(link_path.exists())
            self.assertFalse(link_path.is_symlink())
            self.assertFalse(vendor_dir.exists())
            self.assertIn("Cleared 1 stale SwiftPM manifest cache entry", proc.stdout)
            self.assertEqual(_remaining_keys(db_path), {"k_sibling", "k_other"})

    def test_install_link_rejects_xcframework_missing_info_plist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            out_dir = root / "cache"
            (out_dir / "OpenJTalk.xcframework").mkdir(parents=True)
            pkg_swift = root / "GSVKit" / "Package.swift"
            vendor_dir = root / "GSVKit" / "Vendor"
            db_path = root / "manifest.db"

            proc = self._run_script(
                ["--output-dir", str(out_dir), "--install-link", "--skip-build"],
                vendor_dir=vendor_dir,
                package_swift=pkg_swift,
                manifest_db=db_path,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Info.plist", proc.stderr)
            self.assertFalse((vendor_dir / "OpenJTalk.xcframework").is_symlink())
            self.assertFalse(vendor_dir.exists())

    def test_missing_db_and_missing_table_succeed_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            out_dir = root / "cache"
            xcf = out_dir / "OpenJTalk.xcframework"
            xcf.mkdir(parents=True)
            (xcf / "Info.plist").write_text("<plist/>", encoding="utf-8")

            pkg_swift = root / "GSVKit" / "Package.swift"
            vendor_dir = root / "GSVKit" / "Vendor"
            missing_db = root / "does_not_exist.db"

            proc_install = self._run_script(
                ["--output-dir", str(out_dir), "--install-link", "--skip-build"],
                vendor_dir=vendor_dir,
                package_swift=pkg_swift,
                manifest_db=missing_db,
            )
            self.assertEqual(proc_install.returncode, 0, msg=proc_install.stderr)
            self.assertTrue((vendor_dir / "OpenJTalk.xcframework").is_symlink())

            empty_db = root / "empty.db"
            con = sqlite3.connect(str(empty_db))
            try:
                with con:
                    con.execute("CREATE TABLE UNRELATED (id INTEGER PRIMARY KEY)")
            finally:
                con.close()

            proc_unlink = self._run_script(
                ["--unlink"],
                vendor_dir=vendor_dir,
                package_swift=pkg_swift,
                manifest_db=empty_db,
            )
            self.assertEqual(proc_unlink.returncode, 0, msg=proc_unlink.stderr)
            self.assertFalse(vendor_dir.exists())

    def test_locked_manifest_db_warns_non_fatally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            out_dir = root / "cache"
            xcf = out_dir / "OpenJTalk.xcframework"
            xcf.mkdir(parents=True)
            (xcf / "Info.plist").write_text("<plist/>", encoding="utf-8")

            pkg_dir = root / "GSVKit"
            pkg_dir.mkdir()
            pkg_swift = pkg_dir / "Package.swift"
            pkg_swift.write_text("// swift-tools-version: 6.0\n", encoding="utf-8")
            vendor_dir = pkg_dir / "Vendor"
            db_path = root / "manifest.db"
            _create_manifest_db(db_path, [("k_match", _manifest_blob(pkg_swift))])

            locker = sqlite3.connect(str(db_path), isolation_level=None)
            try:
                locker.execute("BEGIN EXCLUSIVE")
                proc = self._run_script(
                    ["--output-dir", str(out_dir), "--install-link", "--skip-build"],
                    vendor_dir=vendor_dir,
                    package_swift=pkg_swift,
                    manifest_db=db_path,
                    timeout_sec="0.2",
                )
            finally:
                locker.execute("ROLLBACK")
                locker.close()

            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((vendor_dir / "OpenJTalk.xcframework").is_symlink())
            self.assertIn("Cmd+Q", proc.stderr)
            self.assertIn("manifests", proc.stderr)


if __name__ == "__main__":
    unittest.main()
