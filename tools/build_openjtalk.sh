#!/usr/bin/env bash
set -euo pipefail

OPENJTALK_REPO_URL="https://github.com/r9y9/open_jtalk.git"
OPENJTALK_COMMIT="462fc38e7520aa89e4d32b2611749208528c901e"
DICT_URL_DEFAULT="https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz"
DICT_DIR_NAME="open_jtalk_dic_utf_8-1.11"

SYS_DIC_SHA256="ca57d9029691a70a5dfb99afc2844180256161d7130da65b1a867510e129b9a6"
UNK_DIC_SHA256="ce97851ecda075914fa3ffe7294a1ab34ee4f6d56ba6bf9197d74143b5dffbfe"
MATRIX_BIN_SHA256="62fd16b4f64c851d5dc352ef0d5740c5fc83ddc7c203b2b0b1fc5271969a14ce"
CHAR_BIN_SHA256="888ee94c5a8a7a26d24ab3f1b7155441351954fd51ea06b4a2f78bd742492b2f"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
VENDOR_DIR="${GSV_VENDOR_DIR:-${REPO_ROOT}/swift/GSVKit/Vendor}"
VENDOR_LINK="${VENDOR_DIR}/OpenJTalk.xcframework"
PACKAGE_SWIFT_PATH="${GSV_PACKAGE_SWIFT_PATH:-${REPO_ROOT}/swift/GSVKit/Package.swift}"
SWIFTPM_MANIFEST_DB="${GSV_SWIFTPM_MANIFEST_DB:-${HOME}/Library/Caches/org.swift.swiftpm/manifests/manifest.db}"
SWIFTPM_SQLITE_TIMEOUT_SEC="${GSV_SWIFTPM_SQLITE_TIMEOUT_SEC:-5.0}"

DEFAULT_CACHE_ROOT="${GSV_CACHE_DIR:-${HOME}/Library/Application Support/gsv-apple}/openjtalk"
OUTPUT_DIR="${DEFAULT_CACHE_ROOT}"
INSTALL_LINK=0
UNLINK_ONLY=0
FETCH_DICT=0
SKIP_BUILD=0
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

usage() {
    cat <<'EOF'
Usage: tools/build_openjtalk.sh [options]

Build OpenJTalk.xcframework (macos-arm64, ios-arm64, ios-arm64-simulator) into
an out-of-repo cache directory using only Xcode command-line tools.

Options:
  --output-dir <dir>   Out-of-repo cache directory (default:
                       ${GSV_CACHE_DIR:-$HOME/Library/Application Support/gsv-apple}/openjtalk)
  --install-link       Symlink swift/GSVKit/Vendor/OpenJTalk.xcframework and clear matching
                       SwiftPM manifest cache entries
  --unlink             Remove swift/GSVKit/Vendor/OpenJTalk.xcframework symlink, clear matching
                       SwiftPM manifest cache entries, and exit
  --fetch-dict         Download and SHA-256 verify open_jtalk_dic_utf_8-1.11 into <output-dir>
  --skip-build         Skip XCFramework build (combine with --fetch-dict or --install-link)
  -h, --help           Show this help message

Environment:
  OPENJTALK_SRC_DIR    Optional local r9y9/open_jtalk checkout (copied read-only to work dir)
  OPENJTALK_DICT_URL   Optional override URL for open_jtalk_dic_utf_8-1.11.tar.gz
  GSV_CACHE_DIR        Base cache directory when --output-dir is omitted
  JOBS                 Parallel compiler jobs (default: hw.ncpu)
EOF
}

invalidate_swiftpm_manifest_cache() {
    if [ -f "${SWIFTPM_MANIFEST_DB}" ]; then
        if command -v python3 >/dev/null 2>&1; then
            python3 -B - "${SWIFTPM_MANIFEST_DB}" "${PACKAGE_SWIFT_PATH}" "${SWIFTPM_SQLITE_TIMEOUT_SEC}" <<'PY'
import json
import os
import re
import sqlite3
import sys

db_path, pkg_path, raw_timeout = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    timeout_sec = max(0.0, float(raw_timeout))
except ValueError:
    timeout_sec = 5.0

targets = {
    os.path.normpath(pkg_path),
    os.path.normpath(os.path.abspath(pkg_path)),
    os.path.normpath(os.path.realpath(pkg_path)),
}
target_basename = os.path.basename(os.path.normpath(pkg_path))
fallback_patterns = [
    re.compile(r'(?:^|[\s"\'=,:;(\[{])' + re.escape(t) + r'(?=$|[\s"\',;)\]}])')
    for t in targets
]


def path_matches(candidate: str) -> bool:
    norm = os.path.normpath(candidate)
    if norm in targets:
        return True
    if os.path.isabs(norm) and os.path.basename(norm) == target_basename:
        return os.path.normpath(os.path.realpath(norm)) in targets
    return False


def json_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from json_strings(item)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from json_strings(v)


def value_matches(raw_value) -> bool:
    if isinstance(raw_value, (bytes, bytearray, memoryview)):
        text = bytes(raw_value).decode("utf-8", errors="ignore")
    elif isinstance(raw_value, str):
        text = raw_value
    else:
        return False

    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict) and isinstance(parsed.get("compilerCommandLine"), list):
        return any(
            isinstance(item, str) and path_matches(item)
            for item in parsed["compilerCommandLine"]
        )
    if parsed is not None:
        return any(path_matches(s) for s in json_strings(parsed))
    return any(pat.search(text) is not None for pat in fallback_patterns)


con = None
try:
    con = sqlite3.connect(db_path, timeout=timeout_sec)
    cur = con.cursor()
    cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='MANIFEST_CACHE' LIMIT 1"
    )
    if cur.fetchone() is None:
        sys.exit(0)

    matched = [
        rowid
        for rowid, value in cur.execute("SELECT rowid, value FROM MANIFEST_CACHE")
        if value_matches(value)
    ]
    if matched:
        with con:
            con.executemany(
                "DELETE FROM MANIFEST_CACHE WHERE rowid = ?",
                [(rowid,) for rowid in matched],
            )
        noun = "entry" if len(matched) == 1 else "entries"
        print(
            f"[openjtalk] Cleared {len(matched)} stale SwiftPM manifest cache {noun} for {pkg_path}"
        )
except (sqlite3.Error, OSError) as exc:
    print(
        f"[openjtalk] warning: unable to update SwiftPM manifest cache ({db_path}): {exc}. "
        "Quit Xcode (Cmd+Q) and remove ~/Library/Caches/org.swift.swiftpm/manifests before reopening.",
        file=sys.stderr,
    )
finally:
    if con is not None:
        try:
            con.close()
        except sqlite3.Error:
            pass
PY
        else
            echo "[openjtalk] warning: python3 not found; skip clearing SwiftPM manifest cache (${SWIFTPM_MANIFEST_DB})" >&2
        fi
    fi

    if [ "${GSV_SKIP_XCODE_CHECK:-0}" != "1" ] && pgrep -x Xcode >/dev/null 2>&1; then
        echo "[openjtalk] NOTE: Xcode is running. Quit Xcode (Cmd+Q) and reopen the project so it drops its in-memory SwiftPM package graph cache."
    fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --output-dir)
            [ "$#" -ge 2 ] || { echo "error: --output-dir requires a value" >&2; exit 1; }
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --install-link)
            INSTALL_LINK=1
            shift
            ;;
        --unlink)
            UNLINK_ONLY=1
            shift
            ;;
        --fetch-dict)
            FETCH_DICT=1
            shift
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [ "${UNLINK_ONLY}" -eq 1 ]; then
    if [ -L "${VENDOR_LINK}" ]; then
        rm -f "${VENDOR_LINK}"
        echo "[openjtalk] Removed symlink ${VENDOR_LINK}"
    elif [ -e "${VENDOR_LINK}" ]; then
        echo "error: ${VENDOR_LINK} exists and is not a symlink; remove manually" >&2
        exit 1
    fi
    if [ -d "${VENDOR_DIR}" ] && [ -z "$(ls -A "${VENDOR_DIR}")" ]; then
        rmdir "${VENDOR_DIR}"
    fi
    invalidate_swiftpm_manifest_cache
    exit 0
fi

resolve_abs_path() {
    local target="$1"
    local rest=""
    if [ "${target#/}" = "${target}" ]; then
        target="$(pwd -P)/${target}"
    fi
    local cur="${target}"
    while [ ! -d "${cur}" ]; do
        rest="/$(basename "${cur}")${rest}"
        local parent
        parent="$(dirname "${cur}")"
        if [ "${parent}" = "${cur}" ]; then
            break
        fi
        cur="${parent}"
    done
    local prefix
    prefix="$(cd "${cur}" && pwd -P)"
    printf '%s%s\n' "${prefix%/}" "${rest}"
}

OUTPUT_DIR="$(resolve_abs_path "${OUTPUT_DIR}")"

case "${OUTPUT_DIR}" in
    "${REPO_ROOT}"|"${REPO_ROOT}/"*)
        echo "error: --output-dir must be outside the git repository (${REPO_ROOT}): ${OUTPUT_DIR}" >&2
        exit 1
        ;;
esac

mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd -P)"

verify_sha256() {
    local file_path="$1"
    local expected="$2"
    if [ ! -f "${file_path}" ]; then
        echo "error: missing expected file: ${file_path}" >&2
        return 1
    fi
    local actual
    actual="$(shasum -a 256 "${file_path}" | awk '{print $1}')"
    if [ "${actual}" != "${expected}" ]; then
        echo "error: sha256 mismatch for ${file_path}: expected ${expected}, got ${actual}" >&2
        return 1
    fi
}

verify_dict_dir() {
    local dic_dir="$1"
    verify_sha256 "${dic_dir}/sys.dic" "${SYS_DIC_SHA256}"
    verify_sha256 "${dic_dir}/unk.dic" "${UNK_DIC_SHA256}"
    verify_sha256 "${dic_dir}/matrix.bin" "${MATRIX_BIN_SHA256}"
    verify_sha256 "${dic_dir}/char.bin" "${CHAR_BIN_SHA256}"
}

fetch_dictionary() {
    local dic_dest="${OUTPUT_DIR}/${DICT_DIR_NAME}"
    if [ -d "${dic_dest}" ] && verify_dict_dir "${dic_dest}" 2>/dev/null; then
        echo "[openjtalk] Verified existing dictionary at ${dic_dest}"
        return 0
    fi

    local dict_url="${OPENJTALK_DICT_URL:-${DICT_URL_DEFAULT}}"
    local tmp_dir
    tmp_dir="$(mktemp -d "${OUTPUT_DIR}/dict-tmp.XXXXXX")"
    trap 'rm -rf "${tmp_dir}"' RETURN

    local tarball="${tmp_dir}/${DICT_DIR_NAME}.tar.gz"
    echo "[openjtalk] Downloading ${dict_url}"
    curl -fsSL --retry 3 "${dict_url}" -o "${tarball}"
    tar -xzf "${tarball}" -C "${tmp_dir}"

    if [ ! -d "${tmp_dir}/${DICT_DIR_NAME}" ]; then
        echo "error: archive did not contain ${DICT_DIR_NAME}" >&2
        exit 1
    fi
    verify_dict_dir "${tmp_dir}/${DICT_DIR_NAME}"
    rm -rf "${dic_dest}"
    mv "${tmp_dir}/${DICT_DIR_NAME}" "${dic_dest}"
    echo "[openjtalk] Installed and verified dictionary at ${dic_dest}"
}

write_generated_sources() {
    local config_dir="$1"
    local headers_dir="$2"
    local bridge_dir="$3"

    mkdir -p "${config_dir}" "${headers_dir}" "${bridge_dir}"

    cat > "${config_dir}/config.h" <<'EOF'
#ifndef GSV_MECAB_CONFIG_H
#define GSV_MECAB_CONFIG_H

#define HAVE_CTYPE_H 1
#define HAVE_DIRENT_H 1
#define HAVE_FCNTL_H 1
#define HAVE_INTTYPES_H 1
#define HAVE_MEMORY_H 1
#define HAVE_SETJMP_H 1
#define HAVE_STDINT_H 1
#define HAVE_STDLIB_H 1
#define HAVE_STRINGS_H 1
#define HAVE_STRING_H 1
#define HAVE_SYS_MMAN_H 1
#define HAVE_SYS_PARAM_H 1
#define HAVE_SYS_STAT_H 1
#define HAVE_SYS_TIMES_H 1
#define HAVE_SYS_TYPES_H 1
#define HAVE_UNISTD_H 1

#define HAVE_GETENV 1
#define HAVE_GETPAGESIZE 1
#define HAVE_MMAP 1
#define HAVE_OPENDIR 1
#define HAVE_SETJMP 1
#define HAVE_SQRT 1
#define HAVE_STRSTR 1
#define HAVE_LIBM 1
#define STDC_HEADERS 1

#define SIZEOF_CHAR 1
#define SIZEOF_INT 4
#define SIZEOF_LONG 8
#define SIZEOF_LONG_LONG 8
#define SIZEOF_SHORT 2
#define SIZEOF_SIZE_T 8

#ifndef PACKAGE
#define PACKAGE "open_jtalk"
#endif
#ifndef VERSION
#define VERSION "1.11"
#endif

#endif
EOF

    cat > "${headers_dir}/COpenJTalk.h" <<'EOF'
#ifndef GSV_COPENJTALK_H
#define GSV_COPENJTALK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GSVOpenJTalkHandle GSVOpenJTalkHandle;

typedef struct GSVLabelList {
    char* _Nullable * _Nullable labels;
    int32_t count;
} GSVLabelList;

GSVOpenJTalkHandle* _Nullable gsv_ojt_create(
    const char* _Nonnull dic_dir,
    const char* _Nullable user_dic_path,
    char* _Nullable err_buf,
    size_t err_buf_len
);

void gsv_ojt_destroy(GSVOpenJTalkHandle* _Nullable handle);

int32_t gsv_ojt_extract_fullcontext(
    GSVOpenJTalkHandle* _Nonnull handle,
    const char* _Nonnull utf8_text,
    GSVLabelList* _Nonnull out_labels,
    char* _Nullable err_buf,
    size_t err_buf_len
);

void gsv_ojt_free_labels(GSVLabelList* _Nullable labels);

#ifdef __cplusplus
}
#endif

#endif
EOF

    cat > "${headers_dir}/module.modulemap" <<'EOF'
module COpenJTalk {
    header "COpenJTalk.h"
    export *
}
EOF

    cat > "${bridge_dir}/COpenJTalkBridge.cpp" <<'EOF'
#include "COpenJTalk.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "jpcommon.h"
#include "mecab.h"
#include "njd.h"
#include "mecab2njd.h"
#include "njd2jpcommon.h"
#include "njd_set_accent_phrase.h"
#include "njd_set_accent_type.h"
#include "njd_set_digit.h"
#include "njd_set_long_vowel.h"
#include "njd_set_pronunciation.h"
#include "njd_set_unvoiced_vowel.h"
#include "text2mecab.h"

struct GSVOpenJTalkHandle {
    Mecab mecab;
    NJD njd;
    JPCommon jpcommon;
    std::mutex mutex;
};

namespace {

void write_error(char* err_buf, size_t err_buf_len, const char* message) {
    if (err_buf == nullptr || err_buf_len == 0) {
        return;
    }
    std::snprintf(err_buf, err_buf_len, "%s", message != nullptr ? message : "unknown error");
}

int mecab_load_with_userdic(Mecab* m, const char* dic_dir, const char* user_dic_path) {
    if (user_dic_path == nullptr || std::strlen(user_dic_path) == 0) {
        return Mecab_load(m, dic_dir);
    }
    if (m == nullptr || dic_dir == nullptr || std::strlen(dic_dir) == 0) {
        return 0;
    }

    Mecab_clear(m);

    const char* argv_const[5] = {"mecab", "-d", dic_dir, "-u", user_dic_path};
    char* argv[5] = {
        const_cast<char*>(argv_const[0]),
        const_cast<char*>(argv_const[1]),
        const_cast<char*>(argv_const[2]),
        const_cast<char*>(argv_const[3]),
        const_cast<char*>(argv_const[4]),
    };

    MeCab::Model* model = MeCab::createModel(5, argv);
    if (model == nullptr) {
        return 0;
    }
    m->model = static_cast<void*>(model);

    MeCab::Tagger* tagger = model->createTagger();
    if (tagger == nullptr) {
        Mecab_clear(m);
        return 0;
    }
    m->tagger = static_cast<void*>(tagger);

    MeCab::Lattice* lattice = model->createLattice();
    if (lattice == nullptr) {
        Mecab_clear(m);
        return 0;
    }
    m->lattice = static_cast<void*>(lattice);

    return 1;
}

}  // namespace

GSVOpenJTalkHandle* gsv_ojt_create(
    const char* dic_dir,
    const char* user_dic_path,
    char* err_buf,
    size_t err_buf_len
) {
    if (dic_dir == nullptr || std::strlen(dic_dir) == 0) {
        write_error(err_buf, err_buf_len, "dic_dir must not be empty");
        return nullptr;
    }

    GSVOpenJTalkHandle* handle = new GSVOpenJTalkHandle();
    Mecab_initialize(&handle->mecab);
    NJD_initialize(&handle->njd);
    JPCommon_initialize(&handle->jpcommon);

    if (mecab_load_with_userdic(&handle->mecab, dic_dir, user_dic_path) != 1) {
        write_error(err_buf, err_buf_len, "Mecab_load_with_userdic failed");
        Mecab_clear(&handle->mecab);
        NJD_clear(&handle->njd);
        JPCommon_clear(&handle->jpcommon);
        delete handle;
        return nullptr;
    }
    return handle;
}

void gsv_ojt_destroy(GSVOpenJTalkHandle* handle) {
    if (handle == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(handle->mutex);
        Mecab_clear(&handle->mecab);
        NJD_clear(&handle->njd);
        JPCommon_clear(&handle->jpcommon);
    }
    delete handle;
}

int32_t gsv_ojt_extract_fullcontext(
    GSVOpenJTalkHandle* handle,
    const char* utf8_text,
    GSVLabelList* out_labels,
    char* err_buf,
    size_t err_buf_len
) {
    if (out_labels != nullptr) {
        out_labels->labels = nullptr;
        out_labels->count = 0;
    }
    if (handle == nullptr || utf8_text == nullptr || out_labels == nullptr) {
        write_error(err_buf, err_buf_len, "Invalid null argument to gsv_ojt_extract_fullcontext");
        return -1;
    }

    std::lock_guard<std::mutex> lock(handle->mutex);

    const size_t input_len = std::strlen(utf8_text);
    // text2mecab expands ASCII bytes to UTF-8 full-width characters.
    const size_t buf_cap = std::max<size_t>(8192, input_len * 4 + 16);
    std::vector<char> buff(buf_cap, 0);

    text2mecab(buff.data(), utf8_text);
    Mecab_analysis(&handle->mecab, buff.data());
    mecab2njd(&handle->njd, Mecab_get_feature(&handle->mecab), Mecab_get_size(&handle->mecab));

    // Exact pyopenjtalk NJD linguistic pass order.
    njd_set_pronunciation(&handle->njd);
    njd_set_digit(&handle->njd);
    njd_set_accent_phrase(&handle->njd);
    njd_set_accent_type(&handle->njd);
    njd_set_unvoiced_vowel(&handle->njd);
    njd_set_long_vowel(&handle->njd);

    njd2jpcommon(&handle->jpcommon, &handle->njd);
    JPCommon_make_label(&handle->jpcommon);

    const int label_size = JPCommon_get_label_size(&handle->jpcommon);
    char** label_feature = JPCommon_get_label_feature(&handle->jpcommon);

    if (label_size > 0 && label_feature != nullptr) {
        char** copied = static_cast<char**>(std::calloc(static_cast<size_t>(label_size), sizeof(char*)));
        if (copied == nullptr) {
            JPCommon_refresh(&handle->jpcommon);
            NJD_refresh(&handle->njd);
            Mecab_refresh(&handle->mecab);
            write_error(err_buf, err_buf_len, "Failed to allocate label pointer array");
            return -1;
        }
        for (int i = 0; i < label_size; ++i) {
            const char* src = label_feature[i] != nullptr ? label_feature[i] : "";
            copied[i] = strdup(src);
        }
        out_labels->labels = copied;
        out_labels->count = static_cast<int32_t>(label_size);
    }

    JPCommon_refresh(&handle->jpcommon);
    NJD_refresh(&handle->njd);
    Mecab_refresh(&handle->mecab);

    return 0;
}

void gsv_ojt_free_labels(GSVLabelList* labels) {
    if (labels == nullptr) {
        return;
    }
    if (labels->labels != nullptr) {
        for (int32_t i = 0; i < labels->count; ++i) {
            std::free(labels->labels[i]);
        }
        std::free(labels->labels);
    }
    labels->labels = nullptr;
    labels->count = 0;
}
EOF
}

prepare_openjtalk_src_copy() {
    local dst_src_root="$1"
    rm -rf "${dst_src_root}"

    if [ -n "${OPENJTALK_SRC_DIR:-}" ]; then
        if [ ! -f "${OPENJTALK_SRC_DIR}/src/mecab/src/mecab.cpp" ]; then
            echo "error: OPENJTALK_SRC_DIR missing src/mecab/src/mecab.cpp: ${OPENJTALK_SRC_DIR}" >&2
            exit 1
        fi
        if [ -d "${OPENJTALK_SRC_DIR}/.git" ]; then
            local src_sha
            src_sha="$(git -C "${OPENJTALK_SRC_DIR}" rev-parse HEAD)"
            if [ "${src_sha}" != "${OPENJTALK_COMMIT}" ]; then
                echo "error: OPENJTALK_SRC_DIR commit ${src_sha} != pinned ${OPENJTALK_COMMIT}" >&2
                exit 1
            fi
        fi
        echo "[openjtalk] Copying read-only OPENJTALK_SRC_DIR (${OPENJTALK_COMMIT})"
        mkdir -p "${dst_src_root}"
        cp -R "${OPENJTALK_SRC_DIR}/src" "${dst_src_root}/src"
        return 0
    fi

    local cached_src="${OUTPUT_DIR}/open_jtalk-src"
    local need_clone=1
    if [ -d "${cached_src}/.git" ] && [ -f "${cached_src}/src/mecab/src/mecab.cpp" ]; then
        local head_sha
        head_sha="$(git -C "${cached_src}" rev-parse HEAD)"
        if [ "${head_sha}" = "${OPENJTALK_COMMIT}" ]; then
            need_clone=0
            echo "[openjtalk] Reusing cached checkout at ${cached_src} (${head_sha})"
        fi
    fi

    if [ "${need_clone}" -eq 1 ]; then
        rm -rf "${cached_src}"
        mkdir -p "${cached_src}"
        echo "[openjtalk] Fetching ${OPENJTALK_REPO_URL} @ ${OPENJTALK_COMMIT}"
        git -C "${cached_src}" init -q
        git -C "${cached_src}" remote add origin "${OPENJTALK_REPO_URL}"
        git -C "${cached_src}" fetch -q --depth 1 origin "${OPENJTALK_COMMIT}"
        git -C "${cached_src}" checkout -q FETCH_HEAD
        local fetched_sha
        fetched_sha="$(git -C "${cached_src}" rev-parse HEAD)"
        if [ "${fetched_sha}" != "${OPENJTALK_COMMIT}" ]; then
            echo "error: fetched commit ${fetched_sha} != expected ${OPENJTALK_COMMIT}" >&2
            exit 1
        fi
    fi

    mkdir -p "${dst_src_root}"
    cp -R "${cached_src}/src" "${dst_src_root}/src"
}

build_xcframework() {
    local work_dir="${OUTPUT_DIR}/build-work"
    local src_copy="${work_dir}/open_jtalk-copy"
    local config_dir="${work_dir}/config_include"
    local headers_dir="${work_dir}/headers"
    local bridge_dir="${work_dir}/bridge_src"
    local bridge_cpp="${bridge_dir}/COpenJTalkBridge.cpp"

    rm -rf "${work_dir}"
    mkdir -p "${work_dir}"

    prepare_openjtalk_src_copy "${src_copy}"
    write_generated_sources "${config_dir}" "${headers_dir}" "${bridge_dir}"

    local subdirs=(
        "jpcommon"
        "mecab/src"
        "mecab2njd"
        "njd"
        "njd2jpcommon"
        "njd_set_accent_phrase"
        "njd_set_accent_type"
        "njd_set_digit"
        "njd_set_long_vowel"
        "njd_set_pronunciation"
        "njd_set_unvoiced_vowel"
        "text2mecab"
    )

    local include_flags=("-I${config_dir}" "-I${headers_dir}")
    local c_sources=()
    local cpp_sources=("${bridge_cpp}")

    local subdir dir_path fpath base
    for subdir in "${subdirs[@]}"; do
        dir_path="${src_copy}/src/${subdir}"
        include_flags+=("-I${dir_path}")
        while IFS= read -r fpath; do
            base="$(basename "${fpath}")"
            if [ "${base}" = "mecab-dict-index.cpp" ]; then
                continue
            fi
            case "${base}" in
                *.c) c_sources+=("${fpath}") ;;
                *.cpp) cpp_sources+=("${fpath}") ;;
            esac
        done < <(find "${dir_path}" -maxdepth 1 -type f \( -name '*.c' -o -name '*.cpp' \) | LC_ALL=C sort)
    done

    local common_defines=(
        "-DHAVE_CONFIG_H"
        "-DDIC_VERSION=102"
        '-DMECAB_DEFAULT_RC="dummy"'
        "-DMECAB_WITHOUT_SHARE_DIC"
        '-DPACKAGE="open_jtalk"'
        '-DVERSION="1.11"'
        "-DCHARSET_UTF_8"
        "-DMECAB_CHARSET=utf-8"
        "-DMECAB_UTF8_USE_ONLY"
    )

    local clang_bin clangxx_bin libtool_bin
    clang_bin="$(xcrun --find clang)"
    clangxx_bin="$(xcrun --find clang++)"
    libtool_bin="$(xcrun --find libtool)"

    local slice_names=("macos-arm64" "ios-arm64" "ios-arm64-simulator")
    local slice_sdks=("macosx" "iphoneos" "iphonesimulator")
    local slice_targets=("arm64-apple-macos15.0" "arm64-apple-ios18.0" "arm64-apple-ios18.0-simulator")
    local slice_libs=()

    local s_idx
    for s_idx in 0 1 2; do
        local sname="${slice_names[${s_idx}]}"
        local sdk="${slice_sdks[${s_idx}]}"
        local target="${slice_targets[${s_idx}]}"
        local sdk_path
        sdk_path="$(xcrun --sdk "${sdk}" --show-sdk-path)"

        local obj_dir="${work_dir}/obj/${sname}"
        local lib_dir="${work_dir}/lib/${sname}"
        mkdir -p "${obj_dir}" "${lib_dir}"

        local base_flags=(
            "-O2"
            "-target" "${target}"
            "-isysroot" "${sdk_path}"
            "-fvisibility=hidden"
            "-w"
            "${common_defines[@]}"
            "${include_flags[@]}"
        )

        local obj_files=()
        local pids=()
        local idx=0
        local f stem out_o

        for f in "${c_sources[@]}"; do
            stem="$(basename "${f}" .c)"
            out_o="${obj_dir}/c_$(printf '%03d' "${idx}")_${stem}.o"
            obj_files+=("${out_o}")
            "${clang_bin}" "${base_flags[@]}" -c "${f}" -o "${out_o}" &
            pids+=("$!")
            idx=$((idx + 1))
            if [ "${#pids[@]}" -ge "${JOBS}" ]; then
                for p in "${pids[@]}"; do
                    wait "${p}"
                done
                pids=()
            fi
        done

        idx=0
        for f in "${cpp_sources[@]}"; do
            stem="$(basename "${f}" .cpp)"
            out_o="${obj_dir}/cpp_$(printf '%03d' "${idx}")_${stem}.o"
            obj_files+=("${out_o}")
            if [ "${f}" = "${bridge_cpp}" ]; then
                "${clangxx_bin}" -std=c++14 "${base_flags[@]}" -fvisibility=default -c "${f}" -o "${out_o}" &
            else
                "${clangxx_bin}" -std=c++14 "${base_flags[@]}" -c "${f}" -o "${out_o}" &
            fi
            pids+=("$!")
            idx=$((idx + 1))
            if [ "${#pids[@]}" -ge "${JOBS}" ]; then
                for p in "${pids[@]}"; do
                    wait "${p}"
                done
                pids=()
            fi
        done

        for p in "${pids[@]}"; do
            wait "${p}"
        done

        local static_lib="${lib_dir}/libCOpenJTalk.a"
        "${libtool_bin}" -static -o "${static_lib}" "${obj_files[@]}"
        local lib_sha
        lib_sha="$(shasum -a 256 "${static_lib}" | awk '{print $1}')"
        echo "[openjtalk] Built ${sname}: ${static_lib} (sha256=${lib_sha:0:16}...)"
        slice_libs+=("${static_lib}")
    done

    local xcf_tmp="${work_dir}/OpenJTalk.xcframework"
    xcodebuild -create-xcframework \
        -library "${slice_libs[0]}" -headers "${headers_dir}" \
        -library "${slice_libs[1]}" -headers "${headers_dir}" \
        -library "${slice_libs[2]}" -headers "${headers_dir}" \
        -output "${xcf_tmp}" >/dev/null

    local xcf_dest="${OUTPUT_DIR}/OpenJTalk.xcframework"
    rm -rf "${xcf_dest}"
    mv "${xcf_tmp}" "${xcf_dest}"
    rm -rf "${work_dir}"
    echo "[openjtalk] Created ${xcf_dest}"
}

if [ "${SKIP_BUILD}" -eq 0 ]; then
    build_xcframework
fi

if [ "${FETCH_DICT}" -eq 1 ]; then
    fetch_dictionary
fi

if [ "${INSTALL_LINK}" -eq 1 ]; then
    xcf_dest="${OUTPUT_DIR}/OpenJTalk.xcframework"
    if [ ! -d "${xcf_dest}" ] || [ ! -f "${xcf_dest}/Info.plist" ]; then
        echo "error: ${xcf_dest} is missing or incomplete (Info.plist not found); build first without --skip-build" >&2
        exit 1
    fi
    mkdir -p "${VENDOR_DIR}"
    if [ -L "${VENDOR_LINK}" ]; then
        rm -f "${VENDOR_LINK}"
    elif [ -e "${VENDOR_LINK}" ]; then
        echo "error: ${VENDOR_LINK} exists and is not a symlink" >&2
        exit 1
    fi
    ln -s "${xcf_dest}" "${VENDOR_LINK}"
    echo "[openjtalk] Linked ${VENDOR_LINK} -> ${xcf_dest}"
    invalidate_swiftpm_manifest_cache
fi
