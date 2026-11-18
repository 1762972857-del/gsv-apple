"""AST import-boundary tests for the immutable `gsv_apple.core` base."""

from __future__ import annotations

import ast
import pathlib
import unittest


CORE_DIR = pathlib.Path(__file__).resolve().parents[1] / "gsv_apple" / "core"
FORBIDDEN_PREFIXES = (
    "torch",
    "torchaudio",
    "torchvision",
    "coremltools",
    "coreai_torch",
    "gsv_apple.plugins",
)


class ImportBoundaryTest(unittest.TestCase):
    """Verify via AST that `gsv_apple.core` never imports runtime or plugin modules."""

    def test_core_has_zero_forbidden_imports(self) -> None:
        """Every module under `gsv_apple/core` must be free of forbidden imports."""
        py_files = sorted(CORE_DIR.rglob("*.py"))
        self.assertGreater(len(py_files), 0, "Expected Python modules in gsv_apple/core")

        violations: list[str] = []
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            rel = py_file.relative_to(CORE_DIR.parent.parent).as_posix()

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(
                            alias.name == p or alias.name.startswith(p + ".")
                            for p in FORBIDDEN_PREFIXES
                        ):
                            violations.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_PREFIXES):
                        violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
                    if mod == "gsv_apple":
                        for alias in node.names:
                            if alias.name == "plugins":
                                violations.append(f"{rel}:{node.lineno}: from gsv_apple import plugins")
                elif isinstance(node, ast.Call):
                    # Also disallow hardcoded `__import__("torch")` style escapes.
                    if (
                        isinstance(node.func, ast.Name)
                        and node.func.id == "__import__"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        target = node.args[0].value
                        if any(target == p or target.startswith(p + ".") for p in FORBIDDEN_PREFIXES):
                            violations.append(f"{rel}:{node.lineno}: __import__({target!r})")

        self.assertEqual(violations, [], f"Forbidden imports in gsv_apple.core: {violations}")


if __name__ == "__main__":
    unittest.main()
