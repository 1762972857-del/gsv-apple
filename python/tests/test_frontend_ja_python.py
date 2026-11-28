from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gsv_apple.core.interfaces import LanguageFrontendPlugin, PluginRegistry
from gsv_apple.plugins.frontend_ja_openjtalk import (
    DICT_DIR_NAME,
    ORDERED_SYMBOLS,
    REQUIRED_DICT_SHA256,
    SYMBOL_SET,
    SYMBOL_TO_ID,
    JapaneseOpenJTalkFrontendPlugin,
    apply_ascii_acronym_prepass,
    discover_default_dict_dir,
    map_symbols,
    verify_dict_dir,
)


_HAS_PYOPENJTALK = importlib.util.find_spec("pyopenjtalk") is not None

_FIVE_SENTENCE_GOLDENS: tuple[tuple[str, list[int]], ...] = (
    (
        "今日はとても良い天気ですね。",
        [
            223, 229, 323, 229, 316, 96, 86, 252, 229, 322, 252, 129, 225, 229, 86,
            318, 229, 323, 160, 86, 252, 129, 323, 64, 222, 160, 127, 129, 250, 254,
            227, 129, 3,
        ],
    ),
    (
        "成功率は99.9％？\u3000ちょっと待って！",
        [
            250, 129, 322, 129, 222, 229, 229, 323, 248, 160, 253, 254, 316, 96, 86,
            223, 254, 323, 254, 221, 254, 254, 86, 223, 254, 323, 254, 3, 223, 254,
            322, 254, 245, 96, 96, 250, 129, 323, 64, 252, 229, 4, 86, 125, 229, 323,
            126, 252, 229, 86, 225, 96, 323, 126, 252, 129, 0,
        ],
    ),
    ("おはよう。", [229, 322, 158, 96, 318, 229, 229, 3]),
    ("あ", [3, 3, 96, 3]),
    (
        "AIとGPTを使って32000HzのCoreML推論をiOSとWi-Fi経由のAPIでJSON取得する。",
        [
            129, 322, 129, 96, 323, 160, 252, 229, 86, 221, 160, 322, 160, 86, 245, 160, 323, 160,
            86, 252, 160, 323, 160, 229, 86, 253, 254, 322, 222, 96, 126, 252, 129, 86, 250, 96,
            322, 64, 225, 96, 323, 64, 86, 227, 160, 322, 250, 129, 64, 158, 129, 323, 248, 254,
            253, 254, 227, 229, 86, 222, 229, 322, 96, 129, 323, 225, 254, 86, 129, 322, 248, 254,
            250, 254, 323, 160, 248, 229, 64, 229, 86, 96, 322, 160, 323, 229, 229, 129, 250, 254,
            252, 229, 86, 316, 96, 322, 160, 155, 96, 160, 222, 129, 323, 129, 318, 254, 227, 229,
            86, 129, 322, 129, 245, 160, 160, 323, 96, 160, 127, 129, 86, 221, 129, 322, 160, 250,
            229, 64, 251, 254, 323, 252, 229, 222, 254, 86, 250, 254, 322, 248, 254, 3,
        ],
    ),
)


class FrontendJAPythonTests(unittest.TestCase):
    def test_symbols_v2_and_protocol_conformance(self) -> None:
        self.assertEqual(SYMBOL_SET, "gsv-symbols-v2")
        self.assertEqual(len(ORDERED_SYMBOLS), 732)
        self.assertEqual(len(SYMBOL_TO_ID), 732)
        self.assertEqual(SYMBOL_TO_ID["UNK"], 86)
        self.assertEqual(SYMBOL_TO_ID["_"], 95)
        self.assertEqual(SYMBOL_TO_ID["["], 322)
        self.assertEqual(SYMBOL_TO_ID["]"], 323)
        self.assertNotIn("#", SYMBOL_TO_ID)

        syms, ids = map_symbols(["#", "[", "]", "\u3000", "_"])
        self.assertEqual(syms, ["UNK", "[", "]", "UNK", "_"])
        self.assertEqual(ids, [86, 322, 323, 86, 95])

        fe = JapaneseOpenJTalkFrontendPlugin()
        self.assertIsInstance(fe, LanguageFrontendPlugin)
        self.assertEqual(fe.frontend_id, "ja-openjtalk")
        self.assertEqual(fe.symbol_set, "gsv-symbols-v2")

        reg = PluginRegistry()
        reg.register_frontend(fe)
        self.assertIs(reg.get_frontend("ja-openjtalk"), fe)

        with self.assertRaises(ValueError):
            fe.text_to_segments("hello", language="en")

        self.assertEqual(apply_ascii_acronym_prepass("BOOK"), "ビーオーオーケイ")

    @unittest.skipUnless(_HAS_PYOPENJTALK, "pyopenjtalk not installed")
    def test_five_japanese_sentences_match_swift_goldens(self) -> None:
        fe = JapaneseOpenJTalkFrontendPlugin()
        for sentence, expected_ids in _FIVE_SENTENCE_GOLDENS:
            segs = fe.text_to_segments(sentence, language="ja")
            self.assertEqual(len(segs), 1, f"Unexpected segment count for {sentence!r}")
            self.assertEqual(segs[0].language, "ja")
            self.assertEqual(list(segs[0].phone_ids), expected_ids, f"Mismatch for {sentence!r}")

        self.assertEqual(fe.text_to_segments("   \n\n  ", language="ja"), ())

    def test_missing_pyopenjtalk_raises_clear_error(self) -> None:
        fe = JapaneseOpenJTalkFrontendPlugin()
        with mock.patch.dict(sys.modules, {"pyopenjtalk": None}):
            with self.assertRaises(RuntimeError) as ctx:
                fe.text_to_segments("おはよう。", language="ja")
        self.assertIn("pyopenjtalk", str(ctx.exception))

    def test_verify_assets_valid_and_tampered(self) -> None:
        fe = JapaneseOpenJTalkFrontendPlugin()

        with tempfile.TemporaryDirectory(prefix="gsv_dict_test_") as td:
            root = Path(td)
            dic_dir = root / DICT_DIR_NAME
            dic_dir.mkdir(parents=True)

            # Hermetic mock dictionary with patched expected hashes.
            mock_contents = {
                "sys.dic": b"mock-sys-dic-v1.11",
                "unk.dic": b"mock-unk-dic-v1.11",
                "matrix.bin": b"mock-matrix-bin-v1.11",
                "char.bin": b"mock-char-bin-v1.11",
            }
            mock_hashes = {
                name: hashlib.sha256(data).hexdigest()
                for name, data in mock_contents.items()
            }
            for name, data in mock_contents.items():
                (dic_dir / name).write_bytes(data)

            with mock.patch.dict(REQUIRED_DICT_SHA256, mock_hashes, clear=True):
                self.assertTrue(fe.verify_assets(dic_dir))
                # Parent dir containing open_jtalk_dic_utf_8-1.11 also resolves cleanly.
                self.assertTrue(fe.verify_assets(root))
                ok, errs = verify_dict_dir(dic_dir)
                self.assertTrue(ok)
                self.assertEqual(errs, [])

                # Tamper one byte in sys.dic -> must fail.
                (dic_dir / "sys.dic").write_bytes(b"tampered-sys-dic")
                self.assertFalse(fe.verify_assets(dic_dir))
                ok, errs = verify_dict_dir(dic_dir)
                self.assertFalse(ok)
                self.assertTrue(any("sys.dic" in e for e in errs))

                # Missing file -> must fail.
                (dic_dir / "sys.dic").write_bytes(mock_contents["sys.dic"])
                (dic_dir / "char.bin").unlink()
                self.assertFalse(fe.verify_assets(dic_dir))
                ok, errs = verify_dict_dir(dic_dir)
                self.assertFalse(ok)
                self.assertTrue(any("char.bin" in e for e in errs))

        # Verify real pyopenjtalk bundled dictionary if present and standard v1.11.
        if _HAS_PYOPENJTALK:
            import pyopenjtalk

            bundled = Path(os.fsdecode(pyopenjtalk.OPEN_JTALK_DICT_DIR))
            if bundled.is_dir() and (bundled / "sys.dic").is_file():
                self.assertTrue(fe.verify_assets(bundled))

    def test_discover_default_dict_dir_respects_env(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gsv_cache_test_") as td:
            cache_root = Path(td)
            with mock.patch.dict(os.environ, {"GSV_CACHE_DIR": str(cache_root)}):
                self.assertIsNone(discover_default_dict_dir())

                dic_dir = cache_root / "openjtalk" / DICT_DIR_NAME
                dic_dir.mkdir(parents=True)
                found = discover_default_dict_dir()
                self.assertIsNotNone(found)
                self.assertEqual(found, dic_dir.resolve())


if __name__ == "__main__":
    unittest.main()
