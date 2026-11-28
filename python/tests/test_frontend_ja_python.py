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
    normalize_japanese,
    preprocess_japanese_segments,
    split_for_openjtalk,
    verify_dict_dir,
)
from gsv_apple.plugins.frontend_ja_openjtalk.plugin import (
    choose_natural_split_index,
    is_decimal_point,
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
            223, 254, 323, 254, 221, 254, 254, 86, 223, 254, 323, 254, 252, 129, 64,
            86, 223, 254, 322, 254, 245, 96, 96, 250, 129, 323, 64, 252, 229, 4, 86,
            125, 229, 323, 126, 252, 229, 86, 225, 96, 323, 126, 252, 129, 0,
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

_CURATED_GOLDENS_FULL: tuple[tuple[str, str, list[int]], ...] = (
    (
        "T1",
        "こんにちは。音声合成のテストを開始します。",
        [
            222, 229, 322, 64, 227, 160, 125, 160, 316, 96, 3, 229, 322, 64, 250, 129,
            129, 156, 229, 323, 229, 250, 129, 129, 227, 229, 86, 252, 129, 323, 250,
            254, 252, 229, 229, 86, 222, 96, 322, 160, 251, 160, 86, 251, 160, 322,
            225, 96, 323, 250, 254, 3,
        ],
    ),
    (
        "T2",
        "今日は朝からよく晴れていて、午後も穏やかな風が続きます。散歩に出かけるにはちょうど良い天気です。",
        [
            223, 229, 323, 229, 316, 96, 86, 96, 323, 250, 96, 222, 96, 248, 96, 86,
            318, 229, 323, 222, 254, 86, 158, 96, 322, 248, 129, 323, 252, 129, 86,
            160, 322, 252, 129, 1, 156, 229, 323, 156, 229, 225, 229, 86, 229, 322,
            127, 96, 323, 318, 96, 222, 96, 227, 96, 86, 222, 96, 322, 319, 129, 156,
            96, 86, 253, 254, 322, 319, 254, 222, 160, 225, 96, 323, 250, 254, 3, 250,
            96, 322, 64, 245, 229, 227, 160, 86, 127, 129, 322, 222, 96, 222, 129,
            248, 254, 227, 160, 316, 96, 86, 125, 229, 322, 229, 127, 229, 86, 318,
            229, 323, 160, 86, 252, 129, 323, 64, 222, 160, 127, 129, 250, 254, 3,
        ],
    ),
    (
        "T3",
        "サンプリング周波数は32000Hz、音声品質スコアは98.5パーセント、処理時間はおよそ0.42秒です。",
        [
            250, 96, 322, 64, 245, 254, 248, 160, 64, 156, 254, 251, 254, 254, 158,
            96, 323, 250, 254, 254, 316, 96, 86, 250, 96, 322, 64, 225, 96, 323, 64,
            86, 227, 160, 322, 250, 129, 64, 158, 129, 323, 248, 254, 253, 254, 1,
            229, 322, 64, 250, 129, 129, 158, 160, 64, 251, 160, 253, 254, 250, 254,
            222, 229, 323, 96, 316, 96, 86, 223, 254, 323, 254, 221, 254, 254, 86,
            158, 96, 323, 126, 252, 129, 64, 86, 156, 229, 322, 245, 96, 96, 250, 129,
            323, 64, 252, 229, 1, 251, 229, 323, 248, 160, 86, 221, 160, 322, 222, 96,
            64, 316, 96, 86, 229, 322, 318, 229, 250, 229, 86, 248, 129, 323, 129,
            252, 129, 64, 86, 318, 229, 322, 64, 86, 227, 160, 322, 160, 323, 123,
            229, 229, 127, 129, 250, 254, 3,
        ],
    ),
    (
        "T4",
        "えっ、本当に端末の中だけで動いているんですか？ネットワークなしでも、はっきり聞こえてすごいですね！",
        [
            129, 323, 126, 1, 158, 229, 322, 64, 252, 229, 229, 227, 160, 86, 252, 96,
            322, 64, 225, 96, 253, 254, 227, 229, 86, 227, 96, 322, 222, 96, 127, 96,
            222, 129, 127, 129, 86, 254, 322, 156, 229, 323, 160, 252, 129, 86, 160,
            322, 248, 254, 86, 64, 323, 127, 129, 250, 254, 222, 96, 4, 227, 129, 322,
            126, 252, 229, 316, 96, 323, 96, 222, 254, 86, 227, 96, 323, 251, 160,
            127, 129, 225, 229, 1, 158, 96, 322, 126, 222, 160, 323, 248, 160, 86,
            222, 160, 322, 222, 229, 129, 252, 129, 86, 250, 254, 322, 156, 229, 323,
            160, 127, 129, 250, 254, 227, 129, 0,
        ],
    ),
    (
        "T5",
        "このテスト文章は、長い発話で複数のスライドウィンドウが途切れなく接続されるかを確認するためのものです。端末上のニューラルエンジンとGPUが協調して波形を生成し、継ぎ目のない自然な音声出力と安定したメモリ使用量を維持できるか検証します。",
        [
            222, 229, 322, 227, 229, 86, 252, 129, 322, 250, 254, 252, 229, 122, 254,
            323, 64, 251, 229, 229, 316, 96, 1, 227, 96, 322, 156, 96, 323, 160, 86,
            158, 96, 322, 253, 254, 316, 96, 127, 129, 86, 155, 254, 322, 222, 254,
            250, 254, 323, 254, 227, 229, 86, 250, 254, 322, 248, 96, 160, 127, 229,
            316, 160, 323, 64, 127, 229, 229, 156, 96, 86, 252, 229, 322, 156, 160,
            248, 129, 323, 227, 96, 222, 254, 86, 250, 129, 322, 253, 254, 319, 229,
            222, 254, 86, 250, 96, 322, 248, 129, 248, 254, 323, 222, 96, 229, 86,
            222, 96, 322, 222, 254, 227, 160, 64, 86, 250, 254, 322, 248, 254, 86,
            252, 96, 322, 225, 129, 323, 227, 229, 86, 225, 229, 322, 227, 229, 323,
            127, 129, 250, 254, 3, 252, 96, 322, 64, 225, 96, 253, 254, 221, 229, 229,
            227, 229, 86, 228, 254, 323, 254, 248, 96, 248, 254, 86, 129, 323, 64,
            221, 160, 64, 252, 229, 86, 221, 160, 323, 160, 245, 160, 160, 318, 254,
            254, 156, 96, 86, 223, 229, 322, 229, 125, 229, 229, 86, 251, 160, 322,
            252, 129, 86, 158, 96, 322, 222, 129, 129, 229, 86, 250, 129, 322, 129,
            250, 129, 129, 86, 251, 160, 1, 253, 254, 322, 156, 160, 225, 129, 227,
            229, 86, 227, 96, 323, 160, 86, 251, 160, 322, 319, 129, 64, 227, 96, 86,
            229, 322, 64, 250, 129, 129, 251, 254, 253, 254, 323, 249, 229, 222, 254,
            252, 229, 86, 96, 322, 64, 252, 129, 129, 86, 251, 160, 322, 252, 96, 86,
            225, 129, 322, 225, 229, 248, 160, 251, 160, 318, 229, 229, 323, 249, 229,
            254, 229, 86, 160, 323, 221, 160, 86, 127, 129, 322, 222, 160, 323, 248,
            254, 222, 96, 86, 222, 129, 322, 64, 251, 229, 229, 86, 251, 160, 322,
            225, 96, 323, 250, 254, 3,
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

    def test_decimal_point_protection_rules(self) -> None:
        self.assertTrue(is_decimal_point("98.5", 2))
        self.assertTrue(is_decimal_point("９８．５", 2))
        self.assertFalse(is_decimal_point("98..5", 2))
        self.assertFalse(is_decimal_point("98..5", 3))
        self.assertFalse(is_decimal_point(".5", 0))
        self.assertFalse(is_decimal_point("5.", 1))

        self.assertEqual(split_for_openjtalk("98.5パーセント"), (["98.5パーセント"], []))
        self.assertEqual(split_for_openjtalk("0.42秒"), (["0.42秒"], []))
        self.assertEqual(split_for_openjtalk("９８．５"), (["９８.５"], []))
        self.assertEqual(split_for_openjtalk("こんにちは.テスト"), (["こんにちは", "テスト"], ["."]))
        self.assertEqual(split_for_openjtalk("Dr. A"), (["dr", "", "a"], [".", " "]))
        self.assertEqual(split_for_openjtalk("98..5"), (["98", "", "5"], [".", "."]))
        self.assertEqual(split_for_openjtalk(".0.5"), (["", "0.5"], ["."]))
        self.assertEqual(split_for_openjtalk("98.5."), (["98.5", ""], ["."]))

        # Short decimal: getFirstClause must not stop at decimal point ("0.5秒" has 4 scalars).
        self.assertEqual(preprocess_japanese_segments("0.5秒"), ["0.5秒。"])
        self.assertEqual(preprocess_japanese_segments("0.5"), ["。0.5。"])
        self.assertEqual(normalize_japanese("98.5"), "98.5")
        self.assertEqual(normalize_japanese("98..5"), "98.5")

        # splitBigText must not split inside a decimal token straddling 510 scalars.
        long_text = "あ" * 508 + "98.5パーセント。"
        big_segs = preprocess_japanese_segments(long_text)
        self.assertTrue(any("98.5" in seg for seg in big_segs))
        self.assertEqual("".join(big_segs), long_text)

    def test_choose_natural_split_index_and_termination(self) -> None:
        gpu_clause = "端末上のニューラルエンジンとジーピーユーが協調して波形を生成し、"
        split_idx = choose_natural_split_index(gpu_clause)
        self.assertEqual(gpu_clause[:split_idx], "端末上のニューラルエンジンと")
        self.assertEqual(gpu_clause[split_idx:], "ジーピーユーが協調して波形を生成し、")

        score_clause = "音声品質スコアは98.5パーセント、"
        score_idx = choose_natural_split_index(score_clause)
        self.assertEqual(score_clause[:score_idx], "音声品質スコアは")
        self.assertEqual(score_clause[score_idx:], "98.5パーセント、")

        # Trailing punctuation must not become an orphan fragment.
        kata_punct = "アイウエオカキクケコサシスセソタチツテト。"
        kp_idx = choose_natural_split_index(kata_punct)
        self.assertGreater(kp_idx, 1)
        self.assertLess(kp_idx, len(kata_punct) - 1)

        # Tier 4 must avoid starting the right half with prolonged sound mark 'ー'.
        prolonged = "アーアーアーアーアーアーアーアーアーア"
        pr_idx = choose_natural_split_index(prolonged)
        self.assertNotEqual(prolonged[pr_idx], "ー")

    @unittest.skipUnless(_HAS_PYOPENJTALK, "pyopenjtalk not installed")
    def test_curated_cases_decimal_pronunciation_and_word_safe_split(self) -> None:
        fe_full = JapaneseOpenJTalkFrontendPlugin(max_target_phones=500)
        for case_id, sentence, expected_ids in _CURATED_GOLDENS_FULL:
            segs = fe_full.text_to_segments(sentence, language="ja")
            self.assertEqual(len(segs), 1, f"Unexpected segment count for {case_id}")
            self.assertEqual(list(segs[0].phone_ids), expected_ids, f"Mismatch for {case_id}")

        # Native decimal pronunciation: "t e N" present, zero "." pause between digits.
        ten_ids = [SYMBOL_TO_ID["t"], SYMBOL_TO_ID["e"], SYMBOL_TO_ID["N"]]
        dot_id = SYMBOL_TO_ID["."]
        for sample in ("98.5パーセント", "0.42秒", "９８．５"):
            segs = fe_full.text_to_segments(sample, language="ja")
            self.assertEqual(len(segs), 1)
            ids = list(segs[0].phone_ids)
            has_ten = any(ids[i : i + 3] == ten_ids for i in range(len(ids) - 2))
            self.assertTrue(has_ten, f"Expected t e N in {sample!r}, got {ids}")
            # Trailing sentence-final "." is expected, but zero "." before the final symbol.
            self.assertNotIn(dot_id, ids[:-1], f"Unexpected internal '.' pause in {sample!r}")

        # Word-safe split on the exact v2pp-quick limit (maxTargetPhones=51).
        fe51 = JapaneseOpenJTalkFrontendPlugin(max_target_phones=51)
        gpu_segs = fe51.text_to_segments("端末上のニューラルエンジンとGPUが協調して波形を生成し、", language="ja")
        self.assertEqual(
            [s.text for s in gpu_segs],
            ["端末上のニューラルエンジンと", "ジーピーユーが協調して波形を生成し、。"],
        )
        self.assertEqual(
            [list(s.phone_ids) for s in gpu_segs],
            [
                [
                    252, 96, 322, 64, 225, 96, 253, 254, 221, 229, 229, 227, 229, 86,
                    228, 254, 323, 254, 248, 96, 248, 254, 86, 129, 323, 64, 221, 160,
                    64, 252, 229,
                ],
                [
                    221, 160, 323, 160, 245, 160, 160, 318, 254, 254, 156, 96, 86, 223,
                    229, 322, 229, 125, 229, 229, 86, 251, 160, 322, 252, 129, 86, 158,
                    96, 322, 222, 129, 129, 229, 86, 250, 129, 322, 129, 250, 129, 129,
                    86, 251, 160, 1, 3,
                ],
            ],
        )

        # Full T5 under max_target_phones=51 keeps katakana words intact across all 9 segments.
        t5_segs = fe51.text_to_segments(_CURATED_GOLDENS_FULL[4][1], language="ja")
        self.assertEqual(
            [s.text for s in t5_segs],
            [
                "このテスト文章は、",
                "長い発話で複数のスライドウィンドウが",
                "途切れなく接続されるかを",
                "確認するためのものです。",
                "端末上のニューラルエンジンと",
                "ジーピーユーが協調して波形を生成し、",
                "継ぎ目のない自然な音声出力と",
                "安定したメモリ使用量を",
                "維持できるか検証します。",
            ],
        )
        self.assertTrue(all(len(s.phone_ids) <= 51 for s in t5_segs))

        # Indivisible atomic katakana string > limit must terminate cleanly.
        fe16 = JapaneseOpenJTalkFrontendPlugin(max_target_phones=16)
        atomic_segs = fe16.text_to_segments(
            "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホ",
            language="ja",
        )
        self.assertGreater(len(atomic_segs), 1)
        self.assertTrue(all(len(s.phone_ids) <= 16 for s in atomic_segs))

        # Closing bracket followed by sentence period must not emit a standalone "。" orphan.
        bracket_segs = fe51.text_to_segments(
            "「端末上のニューラルエンジンとGPUが協調して波形を生成します」。",
            language="ja",
        )
        self.assertTrue(all(s.text not in ("。", ".。") for s in bracket_segs))
        self.assertTrue(all(len(s.phone_ids) <= 51 for s in bracket_segs))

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
