from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Callable, Sequence

from gsv_apple.core.interfaces import FrontendSegment
from gsv_apple.plugins.frontend_ja_openjtalk.symbols import SYMBOL_SET, map_symbols


DICT_DIR_NAME = "open_jtalk_dic_utf_8-1.11"

# Exact SHA-256 constants from tools/build_openjtalk.sh for open_jtalk_dic_utf_8-1.11.
REQUIRED_DICT_SHA256: dict[str, str] = {
    "sys.dic": "ca57d9029691a70a5dfb99afc2844180256161d7130da65b1a867510e129b9a6",
    "unk.dic": "ce97851ecda075914fa3ffe7294a1ab34ee4f6d56ba6bf9197d74143b5dffbfe",
    "matrix.bin": "62fd16b4f64c851d5dc352ef0d5740c5fc83ddc7c203b2b0b1fc5271969a14ce",
    "char.bin": "888ee94c5a8a7a26d24ab3f1b7155441351954fd51ea06b4a2f78bd742492b2f",
}

_SPLITS_SET: frozenset[str] = frozenset(
    {"!", ",", ".", ":", "?", "~", "\u2014", "\u2026", "\u3002", "\uff01", "\uff0c", "\uff1a", "\uff1f"}
)
_STEP1_PUNCT_SET: frozenset[str] = frozenset({"!", ",", "-", ".", "?", "\u2026"})
_NORM_PUNCT_SET: frozenset[str] = frozenset({"!", "?", "\u2026", ",", ".", "-"})
_CUT0_PURE_PUNCT_SET: frozenset[str] = frozenset({" ", "!", ",", "-", ".", "?", "\u2026"})
_MERGE_SHORT_THRESHOLD = 5
_SPLIT_BIG_MAX_LEN = 510

_SYMBOLS_TO_JAPANESE: tuple[tuple[str, str], ...] = (
    ("\uff05", "\u30d1\u30fc\u30bb\u30f3\u30c8"),
)

_LETTER_KATAKANA: dict[str, str] = {
    "A": "エー", "B": "ビー", "C": "シー", "D": "ディー", "E": "イー",
    "F": "エフ", "G": "ジー", "H": "エイチ", "I": "アイ", "J": "ジェイ",
    "K": "ケイ", "L": "エル", "M": "エム", "N": "エヌ", "O": "オー",
    "P": "ピー", "Q": "キュー", "R": "アール", "S": "エス", "T": "ティー",
    "U": "ユー", "V": "ブイ", "W": "ダブリュー", "X": "エックス", "Y": "ワイ",
    "Z": "ゼット",
}

_RAW_ACRONYMS: tuple[tuple[str, str], ...] = (
    ("OpenJTalk", "オープンジェイトーク"),
    ("Core ML", "コアエムエル"),
    ("MacBook", "マックブック"),
    ("PyTorch", "パイトーチ"),
    ("watchOS", "ウォッチオーエス"),
    ("CoreML", "コアエムエル"),
    ("iPadOS", "アイパッドオーエス"),
    ("iPhone", "アイフォーン"),
    ("Python", "パイソン"),
    ("ASCII", "アスキー"),
    ("HTTPS", "エイチティーティーピーエス"),
    ("macOS", "マックオーエス"),
    ("Swift", "スウィフト"),
    ("Wi-Fi", "ワイファイ"),
    ("Xcode", "エックスコード"),
    ("HTML", "エイチティーエムエル"),
    ("HTTP", "エイチティーティーピー"),
    ("iPad", "アイパッド"),
    ("JSON", "ジェイソン"),
    ("UUID", "ユーユーアイディー"),
    ("ANE", "エーエヌイー"),
    ("API", "エーピーアイ"),
    ("BGM", "ビージーエム"),
    ("CPU", "シーピーユー"),
    ("CRT", "シーアールティー"),
    ("DVD", "ディーブイディー"),
    ("G2P", "ジーツーピー"),
    ("GHz", "ギガヘルツ"),
    ("GPS", "ジーピーエス"),
    ("GPT", "ジーピーティー"),
    ("GPU", "ジーピーユー"),
    ("IBM", "アイビーエム"),
    ("iOS", "アイオーエス"),
    ("kHz", "キロヘルツ"),
    ("LCD", "エルシーディー"),
    ("LED", "エルイーディー"),
    ("LLM", "エルエルエム"),
    ("MHz", "メガヘルツ"),
    ("NLP", "エヌエルピー"),
    ("NPU", "エヌピーユー"),
    ("PCM", "ピーシーエム"),
    ("RAM", "ラム"),
    ("ROM", "ロム"),
    ("SDK", "エスディーケー"),
    ("SNS", "エスエヌエス"),
    ("SSD", "エスエスディー"),
    ("TTS", "ティーティーエス"),
    ("URL", "ユーアールエル"),
    ("USB", "ユーエスビー"),
    ("UTF", "ユーティーエフ"),
    ("WAV", "ワブ"),
    ("AI", "エーアイ"),
    ("AR", "エーアール"),
    ("CD", "シーディー"),
    ("Hz", "ヘルツ"),
    ("ID", "アイディー"),
    ("IP", "アイピー"),
    ("MR", "エムアール"),
    ("NG", "エヌジー"),
    ("OK", "オーケー"),
    ("OS", "オーエス"),
    ("PC", "ピーシー"),
    ("TV", "ティーブイ"),
    ("UI", "ユーアイ"),
    ("UX", "ユーエックス"),
    ("VR", "ブイアール"),
    ("VS", "ブイエス"),
)


def _compile_acronyms() -> tuple[tuple[re.Pattern[str], str], ...]:
    ordered = sorted(_RAW_ACRONYMS, key=lambda item: (-len(item[0]), item[0].lower()))
    compiled: list[tuple[re.Pattern[str], str]] = []
    for key, katakana in ordered:
        first = key[0]
        last = key[-1]
        left = "(?<![A-Za-z])" if first.isascii() and first.isalpha() else (
            "(?<![0-9])" if first.isascii() and first.isdigit() else ""
        )
        right = "(?![A-Za-z])" if last.isascii() and last.isalpha() else (
            "(?![0-9])" if last.isascii() and last.isdigit() else ""
        )
        compiled.append((re.compile(f"{left}{re.escape(key)}{right}", re.IGNORECASE), katakana))
    return tuple(compiled)


_COMPILED_ACRONYMS = _compile_acronyms()
_ASCII_RUN_RE = re.compile(r"[A-Za-z]+")

_UNVOICED_VOWELS: frozenset[str] = frozenset({"A", "E", "I", "O", "U"})
_MISSING_NUMERIC_DEFAULT = -50
_POST_REPLACE_PH_MAP: dict[str, str] = {
    "\uff1a": ",",
    "\uff1b": ",",
    "\uff0c": ",",
    "\u3002": ".",
    "\uff01": "!",
    "\uff1f": "?",
    "\n": ".",
    "\u00b7": ",",
    "\u3001": ",",
    "...": "\u2026",
}

_RE_P3 = re.compile(r"\-(.*?)\+")
_RE_E3 = re.compile(r"!(\d+)_")
_RE_A1 = re.compile(r"/A:([0-9\-]+)\+")
_RE_A2 = re.compile(r"\+(\d+)\+")
_RE_A3 = re.compile(r"\+(\d+)/")
_RE_F1 = re.compile(r"/F:(\d+)_")


def default_dict_dir_path() -> Path:
    cache_root = os.environ.get("GSV_CACHE_DIR")
    base = (
        Path(cache_root).expanduser()
        if cache_root
        else Path.home() / "Library" / "Application Support" / "gsv-apple"
    )
    return base / "openjtalk" / DICT_DIR_NAME


def discover_default_dict_dir() -> Path | None:
    candidate = default_dict_dir_path()
    if candidate.is_dir():
        return candidate.resolve()
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dict_dir(assets_dir: Path | None) -> tuple[bool, list[str]]:
    if assets_dir is None:
        return False, ["Dictionary directory not found"]
    root = Path(assets_dir).expanduser()
    if (root / DICT_DIR_NAME).is_dir() and not (root / "sys.dic").is_file():
        root = root / DICT_DIR_NAME
    if not root.is_dir():
        return False, [f"Dictionary directory does not exist: {root}"]

    errors: list[str] = []
    for filename, expected_sha in REQUIRED_DICT_SHA256.items():
        target = root / filename
        if not target.is_file():
            errors.append(f"Missing required dictionary file: {filename}")
            continue
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            errors.append(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
    return len(errors) == 0, errors


def apply_ascii_acronym_prepass(text: str) -> str:
    result = text
    for pattern, katakana in _COMPILED_ACRONYMS:
        result = pattern.sub(lambda _m, rep=katakana: rep, result)

    def _spell(match: re.Match[str]) -> str:
        return "".join(_LETTER_KATAKANA.get(ch, ch) for ch in match.group(0).upper())

    return _ASCII_RUN_RE.sub(_spell, result)


_SMALL_OR_PROLONGED: frozenset[str] = frozenset(
    "\u3041\u3043\u3045\u3047\u3049\u3063\u3083\u3085\u3087\u308e"
    "\u30a1\u30a3\u30a5\u30a7\u30a9\u30c3\u30e3\u30e5\u30e7\u30ee\u30f5\u30f6\u30fc"
)
_PARTICLES: frozenset[str] = frozenset(
    "\u306f\u304c\u3092\u306b\u3067\u3068\u306e\u3078\u3082\u3084"
)


def _is_decimal_digit(ch: str) -> bool:
    v = ord(ch)
    return (0x30 <= v <= 0x39) or (0xFF10 <= v <= 0xFF19)


def is_decimal_point(text: str, idx: int) -> bool:
    if idx <= 0 or idx + 1 >= len(text):
        return False
    v = ord(text[idx])
    return (
        (v == 0x002E or v == 0xFF0E)
        and _is_decimal_digit(text[idx - 1])
        and _is_decimal_digit(text[idx + 1])
    )


def _classify_scalar(text: str, idx: int) -> str:
    ch = text[idx]
    v = ord(ch)
    if (0x30A1 <= v <= 0x30FA) or v == 0x30FC or (0xFF66 <= v <= 0xFF9D):
        return "katakana"
    if 0x3041 <= v <= 0x3096:
        return "hiragana"
    if v == 0x3005 or (0x4E00 <= v <= 0x9FFF):
        return "kanji"
    if _is_decimal_digit(ch) or is_decimal_point(text, idx):
        return "digit"
    if (
        (0x41 <= v <= 0x5A)
        or (0x61 <= v <= 0x7A)
        or (0xFF21 <= v <= 0xFF3A)
        or (0xFF41 <= v <= 0xFF5A)
    ):
        return "asciiLetter"
    return "other"


def choose_natural_split_index(text: str) -> int:
    count = len(text)
    if count <= 1:
        return 0
    mid = count // 2
    classes: list[str] = []
    first_content = count
    last_content = -1
    for i in range(count):
        cls = _classify_scalar(text, i)
        classes.append(cls)
        if cls != "other":
            if first_content == count:
                first_content = i
            last_content = i

    tier1a: list[int] = []
    tier1b: list[int] = []
    tier2: list[int] = []
    tier3: list[int] = []
    tier4_non_small: list[int] = []

    for i in range(1, count):
        left_cls = classes[i - 1]
        right_cls = classes[i]
        is_small = text[i] in _SMALL_OR_PROLONGED
        if not is_small:
            tier4_non_small.append(i)
        in_atomic = (
            (left_cls == "katakana" and right_cls == "katakana")
            or (left_cls == "digit" and right_cls == "digit")
            or (left_cls == "asciiLetter" and right_cls == "asciiLetter")
            or is_small
        )
        if in_atomic:
            continue
        # Avoid peeling off pure-punctuation/whitespace orphans in natural tiers.
        if not (first_content < i <= last_content):
            continue
        if text[i - 1] in _PARTICLES:
            if right_cls in ("kanji", "katakana", "digit", "asciiLetter"):
                tier1a.append(i)
            tier1b.append(i)
        if left_cls != right_cls:
            tier2.append(i)
        tier3.append(i)

    for tier in (tier1a, tier1b, tier2, tier3, tier4_non_small):
        if tier:
            return min(tier, key=lambda idx: (abs(idx - mid), idx))
    return mid


def _replace_consecutive_punctuation(text: str, punct_set: frozenset[str]) -> str:
    out: list[str] = []
    in_run = False
    for idx, ch in enumerate(text):
        if not is_decimal_point(text, idx) and ch in punct_set:
            if not in_run:
                out.append(ch)
                in_run = True
        else:
            out.append(ch)
            in_run = False
    return "".join(out)


def _get_first_clause(text: str) -> str:
    buf: list[str] = []
    for idx, ch in enumerate(text):
        if not is_decimal_point(text, idx) and ch in _SPLITS_SET:
            break
        buf.append(ch)
    return "".join(buf).strip()


def _merge_short_text_in_array(texts: Sequence[str], threshold: int) -> list[str]:
    if len(texts) < 2:
        return list(texts)
    result: list[str] = []
    acc = ""
    for elem in texts:
        acc += elem
        if len(acc) >= threshold:
            result.append(acc)
            acc = ""
    if acc:
        if not result:
            result.append(acc)
        else:
            result[-1] += acc
    return result


def _split_big_text(text: str, max_len: int) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    for idx, ch in enumerate(text):
        if not is_decimal_point(text, idx) and ch in _SPLITS_SET:
            parts.append("".join(buf))
            buf.clear()
            parts.append(ch)
        else:
            buf.append(ch)
    parts.append("".join(buf))

    result: list[str] = []
    current = ""
    for part in parts:
        if len(current) + len(part) > max_len:
            if current:
                result.append(current)
            current = part
        else:
            current += part
    if current:
        result.append(current)
    return result


def preprocess_japanese_segments(raw_text: str, *, mode: str = "target_cut0") -> list[str]:
    if mode == "prompt":
        text = raw_text.strip("\n")
        if not text:
            return []
        if text[-1] not in _SPLITS_SET:
            text += "\u3002"
        return [text]

    text = _replace_consecutive_punctuation(raw_text, _STEP1_PUNCT_SET).strip("\n")
    if not text:
        return []

    if text[0] not in _SPLITS_SET and len(_get_first_clause(text)) < 4:
        text = "\u3002" + text

    if all(ch in _CUT0_PURE_PUNCT_SET for ch in text):
        text = "\n"

    while "\n\n" in text:
        text = text.replace("\n\n", "\n")

    raw_lines = text.split("\n")
    if all(line in (" ", "") for line in raw_lines):
        return []

    filtered = [line for line in raw_lines if line not in (" ", "")]
    merged = _merge_short_text_in_array(filtered, _MERGE_SHORT_THRESHOLD)

    segments: list[str] = []
    for seg in merged:
        if not seg.strip():
            continue
        if not any(ch.isalnum() or ch == "_" for ch in seg):
            continue
        if seg[-1] not in _SPLITS_SET:
            seg += "\u3002"
        if len(seg) > _SPLIT_BIG_MAX_LEN:
            segments.extend(_split_big_text(seg, _SPLIT_BIG_MAX_LEN))
        else:
            segments.append(seg)
    return segments


def normalize_japanese(text: str) -> str:
    # Collapse runs of ASCII space while preserving full-width U+3000.
    out: list[str] = []
    prev_space = False
    for ch in text:
        if ch == " ":
            if not prev_space:
                out.append(ch)
                prev_space = True
        else:
            out.append(ch)
            prev_space = False
    return _replace_consecutive_punctuation("".join(out), _NORM_PUNCT_SET)


def _is_ja_or_alnum(ch: str) -> bool:
    v = ord(ch)
    if (0x41 <= v <= 0x5A) or (0x61 <= v <= 0x7A):
        return True
    if ch.isdecimal():
        return True
    if v == 0x3005 or (0x3040 <= v <= 0x30FF) or (0x4E00 <= v <= 0x9FFF):
        return True
    if (0xFF10 <= v <= 0xFF19) or (0xFF21 <= v <= 0xFF3A) or (0xFF41 <= v <= 0xFF5A):
        return True
    return 0xFF66 <= v <= 0xFF9D


def split_for_openjtalk(norm_text: str) -> tuple[list[str], list[str]]:
    text = norm_text
    for pat, rep in _SYMBOLS_TO_JAPANESE:
        text = text.replace(pat, rep)
    text = text.lower()

    # Keep decimal points inside the chunk (normalizing full-width U+FF0E to ".") so OpenJTalk reads "ten".
    chunks: list[str] = []
    marks: list[str] = []
    buf: list[str] = []
    for idx, ch in enumerate(text):
        if _is_ja_or_alnum(ch):
            buf.append(ch)
        elif is_decimal_point(text, idx):
            buf.append(".")
        else:
            chunks.append("".join(buf))
            buf.clear()
            marks.append(ch)
    chunks.append("".join(buf))
    return chunks, marks


def _split_keeping_delimiters(text: str, delimiters: str) -> list[str]:
    delim_set = set(delimiters)
    clauses: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in delim_set:
            candidate = "".join(buf)
            if candidate.strip():
                clauses.append(candidate)
            buf.clear()
    if buf:
        candidate = "".join(buf)
        if candidate.strip():
            clauses.append(candidate)
    return clauses


def _merge_non_substantive_clauses(clauses: Sequence[str]) -> list[str]:
    merged: list[str] = []
    pending_prefix = ""
    for clause in clauses:
        if any(_is_ja_or_alnum(ch) for ch in clause):
            merged.append(pending_prefix + clause)
            pending_prefix = ""
        elif merged:
            merged[-1] += clause
        else:
            pending_prefix += clause
    if pending_prefix:
        merged.append(pending_prefix)
    return merged


def _numeric_feature(pattern: re.Pattern[str], text: str) -> int:
    m = pattern.search(text)
    if m is None:
        return _MISSING_NUMERIC_DEFAULT
    return int(m.group(1))


def parse_fullcontext_labels(
    labels_per_chunk: Sequence[Sequence[str]],
    marks: Sequence[str],
) -> list[str]:
    raw_symbols: list[str] = []
    for idx, chunk_labels in enumerate(labels_per_chunk):
        if chunk_labels:
            n_labels = len(chunk_labels)
            chunk_phones: list[str] = []
            for pos, lab_curr in enumerate(chunk_labels):
                m_p3 = _RE_P3.search(lab_curr)
                if m_p3 is None:
                    raise ValueError(f"Missing p3 phoneme feature in label: {lab_curr!r}")
                p3 = m_p3.group(1)
                if p3 in _UNVOICED_VOWELS:
                    p3 = p3.lower()

                if p3 == "sil":
                    if pos == 0:
                        chunk_phones.append("^")
                    elif pos == n_labels - 1:
                        e3 = _numeric_feature(_RE_E3, lab_curr)
                        if e3 == 0:
                            chunk_phones.append("$")
                        elif e3 == 1:
                            chunk_phones.append("?")
                    continue
                if p3 == "pau":
                    chunk_phones.append("_")
                    continue

                chunk_phones.append(p3)
                a1 = _numeric_feature(_RE_A1, lab_curr)
                a2 = _numeric_feature(_RE_A2, lab_curr)
                a3 = _numeric_feature(_RE_A3, lab_curr)
                f1 = _numeric_feature(_RE_F1, lab_curr)
                a2_next = (
                    _numeric_feature(_RE_A2, chunk_labels[pos + 1])
                    if pos + 1 < n_labels
                    else _MISSING_NUMERIC_DEFAULT
                )

                if a3 == 1 and a2_next == 1 and p3 in "aeiouAEIOUNcl":
                    chunk_phones.append("#")
                elif a1 == 0 and a2_next == a2 + 1 and a2 != f1:
                    chunk_phones.append("]")
                elif a2 == 1 and a2_next == 2:
                    chunk_phones.append("[")

            # Drop outer sil boundary markers (^ and $/?), matching Swift FullContextLabelParser.
            if len(chunk_phones) >= 2:
                raw_symbols.extend(chunk_phones[1:-1])

        if idx < len(marks):
            if marks[idx] == " ":
                continue
            raw_symbols.append(marks[idx].replace(" ", ""))

    return [_POST_REPLACE_PH_MAP.get(sym, sym) for sym in raw_symbols]


class JapaneseOpenJTalkFrontendPlugin:
    def __init__(
        self,
        *,
        dict_dir: Path | None = None,
        user_dict: Path | None = None,
        max_target_phones: int = 500,
        ascii_prepass: bool = True,
        mode: str = "target_cut0",
        label_provider: Callable[[str], Sequence[str]] | None = None,
    ) -> None:
        if mode not in ("target_cut0", "prompt"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'target_cut0' or 'prompt'")
        self._dict_dir = Path(dict_dir).expanduser().resolve() if dict_dir is not None else None
        self._user_dict = Path(user_dict).expanduser().resolve() if user_dict is not None else None
        self._max_target_phones = max(1, int(max_target_phones))
        self._ascii_prepass = bool(ascii_prepass)
        self._mode = mode
        self._label_provider = label_provider
        self._jtalk: object | None = None

    @property
    def frontend_id(self) -> str:
        return "ja-openjtalk"

    @property
    def symbol_set(self) -> str:
        return SYMBOL_SET

    def _extract_labels(self, chunk: str) -> Sequence[str]:
        if self._label_provider is not None:
            return self._label_provider(chunk)
        try:
            import pyopenjtalk
        except ImportError as exc:
            raise RuntimeError(
                "pyopenjtalk is required for Japanese G2P; install pyopenjtalk in the active Python environment."
            ) from exc

        if self._dict_dir is not None or self._user_dict is not None:
            if self._jtalk is None:
                dic_bytes = (
                    os.fsencode(self._dict_dir)
                    if self._dict_dir is not None
                    else pyopenjtalk.OPEN_JTALK_DICT_DIR
                )
                user_bytes = os.fsencode(self._user_dict) if self._user_dict is not None else b""
                self._jtalk = pyopenjtalk.OpenJTalk(dn_mecab=dic_bytes, userdic=user_bytes)
            njd_features = self._jtalk.run_frontend(chunk)  # type: ignore[attr-defined]
            return pyopenjtalk.make_label(njd_features)

        return pyopenjtalk.extract_fullcontext(chunk)

    def _run_normalized(self, norm_text: str) -> tuple[list[str], list[int]]:
        chunks, marks = split_for_openjtalk(norm_text)
        labels_per_chunk: list[Sequence[str]] = [
            self._extract_labels(chunk) if chunk else () for chunk in chunks
        ]
        raw_symbols = parse_fullcontext_labels(labels_per_chunk, marks)
        _mapped_syms, phone_ids = map_symbols(raw_symbols)
        return raw_symbols, phone_ids

    def _process_segment(self, preprocessed_segment: str) -> tuple[str, list[int]]:
        norm_text = normalize_japanese(preprocessed_segment)
        _, phone_ids = self._run_normalized(norm_text)
        if len(phone_ids) < 6:
            norm_text = normalize_japanese("." + preprocessed_segment)
            _, phone_ids = self._run_normalized(norm_text)
        return norm_text, phone_ids

    def _subsplit_if_oversized(
        self,
        segment_text: str,
        limit: int,
    ) -> list[tuple[str, list[int]]]:
        norm_text, phone_ids = self._process_segment(segment_text)
        if len(phone_ids) <= limit:
            return [(norm_text, phone_ids)]

        sub_limit = min(limit, 240)
        for delims in (
            "\u3002\uff01\uff1f!?",
            "\u3001\uff0c,;\uff1b:\uff1a",
            " \u3000\uff09)\u300d\u300f\u3011",
        ):
            clauses = _merge_non_substantive_clauses(_split_keeping_delimiters(segment_text, delims))
            if len(clauses) > 1:
                result: list[tuple[str, list[int]]] = []
                current = ""
                for clause in clauses:
                    candidate = current + clause
                    _, cand_ids = self._process_segment(candidate)
                    if len(cand_ids) <= sub_limit:
                        current = candidate
                    elif current:
                        result.extend(self._subsplit_if_oversized(current, sub_limit))
                        current = clause
                    else:
                        result.extend(self._subsplit_if_oversized(clause, sub_limit))
                        current = ""
                if current:
                    result.extend(self._subsplit_if_oversized(current, sub_limit))
                return result

        if len(segment_text) <= 1:
            raise ValueError(
                f"Single character produces {len(phone_ids)} phones > max_target_phones={limit}"
            )
        split_idx = choose_natural_split_index(segment_text)
        return self._subsplit_if_oversized(
            segment_text[:split_idx], sub_limit
        ) + self._subsplit_if_oversized(segment_text[split_idx:], sub_limit)

    def text_to_segments(
        self,
        text: str,
        language: str | None = None,
    ) -> tuple[FrontendSegment, ...]:
        lang = (language or "ja").strip().lower()
        if lang != "ja":
            raise ValueError(f"ja-openjtalk frontend only supports language='ja', got {language!r}")

        effective_text = (
            apply_ascii_acronym_prepass(text)
            if self._ascii_prepass and _ASCII_RUN_RE.search(text) is not None
            else text
        )
        cut_segments = preprocess_japanese_segments(effective_text, mode=self._mode)
        if not cut_segments:
            return ()

        segments: list[FrontendSegment] = []
        for seg_text in cut_segments:
            for norm_text, phone_ids in self._subsplit_if_oversized(
                seg_text, self._max_target_phones
            ):
                segments.append(
                    FrontendSegment(
                        text=norm_text,
                        phone_ids=tuple(int(pid) for pid in phone_ids),
                        language="ja",
                    )
                )
        return tuple(segments)

    def verify_assets(self, assets_dir: Path | None = None) -> bool:
        target = (
            Path(assets_dir)
            if assets_dir is not None
            else (self._dict_dir if self._dict_dir is not None else discover_default_dict_dir())
        )
        ok, _ = verify_dict_dir(target)
        return ok
