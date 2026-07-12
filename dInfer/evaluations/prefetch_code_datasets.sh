#!/bin/bash
###############################################################################
# prefetch_code_datasets.sh
#
# 为 run_code_full_sweep_dp8.sh 预下载 4 个 code 数据集到 ${HF_HOME}：
#
#   - openai/openai_humaneval        (humaneval_instruct 用)
#   - evalplus/humanevalplus         (humaneval_plus 用)
#   - evalplus/mbppplus              (mbpp_plus 用)
#   - Muennighoff sanitized-mbpp.json (mbpp_sanitized_llada_mini 用；
#       下载到 ${TEST_DATASETS_ROOT}/mbpp_sanitized/sanitized-mbpp.json)
#
# 走 HF 镜像（默认 https://hf-mirror.com）以避开 huggingface.co 直连问题。
# 跑完之后 run_code_full_sweep_dp8.sh 可以在默认的离线模式下命中本地缓存。
#
# 使用：
#   # 默认镜像 (hf-mirror.com)
#   bash prefetch_code_datasets.sh
#
#   # 自定义镜像
#   HF_ENDPOINT=https://hf-mirror.com bash prefetch_code_datasets.sh
#
#   # 强制重新下载（datasets 库默认 cache 命中即跳过）
#   FORCE_REDOWNLOAD=1 bash prefetch_code_datasets.sh
#
# 跑完后 sweep 脚本默认的离线读取链路：
#   - openai_humaneval / humanevalplus / mbppplus  -> HF_HOME/datasets 缓存
#   - sanitized-mbpp.json                          -> MBPP_SANITIZED_JSON
#       本脚本会自动 export 提示，把 json 落到 mbpp_sanitized/sanitized-mbpp.json
#       并在结尾打印 `export MBPP_SANITIZED_JSON=...` 给 sweep 用。
###############################################################################

set -euo pipefail

# ─── conda env ──────────────────────────────────────────────────────────────
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
if [ ! -x "${PYTHON_BIN}" ]; then
    echo "[ERROR] python interpreter not found: ${PYTHON_BIN}"
    echo "        export PYTHON_BIN=<path/to/python> 或修改本脚本"
    exit 1
fi
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"

# ─── 路径 / 缓存 ────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DATASETS_ROOT="${TEST_DATASETS_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)/test_datasets/code}"
export HF_HOME="${HF_HOME:-${TEST_DATASETS_ROOT}/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
mkdir -p "${HF_DATASETS_CACHE}" "${HF_HUB_CACHE}"

# ─── 镜像 + 联网 ────────────────────────────────────────────────────────────
# 默认走 huggingface.co 原站（本机实测可直连）。
# 国内网络不通时可改成镜像，例如：
#   HF_ENDPOINT=https://hf-mirror.com bash prefetch_code_datasets.sh
# 注意：hf-mirror 对 datasets 库的 hf_hub_download 链路在某些 datasets
# 版本会出现 308 重定向解析失败，遇到时回退到原站即可。
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
# prefetch 阶段强制联网，覆盖用户可能 export 的离线变量
export HF_DATASETS_OFFLINE=0
export HF_HUB_OFFLINE=0
export HF_DATASETS_TRUST_REMOTE_CODE=1
export TRANSFORMERS_TRUST_REMOTE_CODE=1
# 部分 evalplus 数据集开了 trust_remote_code 校验
export HF_DATASETS_TRUST_REMOTE_CODE=1

FORCE_REDOWNLOAD="${FORCE_REDOWNLOAD:-0}"

# ─── sanitized-mbpp.json 本地落盘路径 ───────────────────────────────────────
SANITIZED_LOCAL_DIR="${TEST_DATASETS_ROOT}/mbpp_sanitized"
SANITIZED_LOCAL_JSON="${SANITIZED_LOCAL_DIR}/sanitized-mbpp.json"
SANITIZED_URL="${HF_ENDPOINT}/datasets/Muennighoff/mbpp/resolve/main/data/sanitized-mbpp.json"
mkdir -p "${SANITIZED_LOCAL_DIR}"

# evalplus 系列在 HF 上是 loading-script 仓库，datasets>=3 离线模式下不会
# 自动回退到已缓存的 parquet。我们把 parquet 文件直接拷贝到固定路径，
# 然后通过 HUMANEVALPLUS_PARQUET / MBPPPLUS_PARQUET env 让
# prepare_task_subset.py 直接走 load_dataset("parquet", data_files=...)。
HUMANEVALPLUS_LOCAL="${TEST_DATASETS_ROOT}/humanevalplus/test.parquet"
MBPPPLUS_LOCAL="${TEST_DATASETS_ROOT}/mbppplus/test.parquet"
mkdir -p "$(dirname "${HUMANEVALPLUS_LOCAL}")" "$(dirname "${MBPPPLUS_LOCAL}")"

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║  Prefetch code datasets via HF mirror                            ║"
echo "╠══════════════════════════════════════════════════════════════════╣"
echo "║  HF_ENDPOINT        : ${HF_ENDPOINT}"
echo "║  HF_HOME            : ${HF_HOME}"
echo "║  TEST_DATASETS_ROOT : ${TEST_DATASETS_ROOT}"
echo "║  FORCE_REDOWNLOAD   : ${FORCE_REDOWNLOAD}"
echo "║  sanitized-mbpp.json -> ${SANITIZED_LOCAL_JSON}"
echo "╚══════════════════════════════════════════════════════════════════╝"

# ─── 1-3) HF datasets through datasets.load_dataset (mirror-aware) ──────────
"${PYTHON_BIN}" - "${FORCE_REDOWNLOAD}" <<'PY'
import os
import sys
import traceback

force = sys.argv[1] not in ("", "0", "false", "False")
download_mode = "force_redownload" if force else "reuse_dataset_if_exists"

from datasets import load_dataset

targets = [
    # (path, name, split, label)
    ("openai/openai_humaneval", None, "test",  "humaneval (164)"),
    ("evalplus/humanevalplus",  None, "test",  "humanevalplus (164)"),
    ("evalplus/mbppplus",       None, "test",  "mbppplus (378)"),
]

errors = []
for path, name, split, label in targets:
    print(f"[prefetch] load_dataset({path!r}, name={name}, split={split!r}, "
          f"download_mode={download_mode})")
    try:
        # NOTE: 不传 trust_remote_code —— 新版 datasets (>=3.0) 已删除
        # 该参数；传入会触发 LocalEntryNotFoundError 而非真去下载。
        # 这 3 个 code 数据集都是 Parquet/JSON，不依赖 loading script。
        if name:
            ds = load_dataset(path, name, split=split, download_mode=download_mode)
        else:
            ds = load_dataset(path, split=split, download_mode=download_mode)
        print(f"  -> {label}: {len(ds)} samples cached.")
    except Exception as e:
        print(f"  !! FAILED ({type(e).__name__}): {e}")
        traceback.print_exc()
        errors.append((path, e))

if errors:
    print("\n[prefetch] HF dataset failures:")
    for path, e in errors:
        print(f"  - {path}: {type(e).__name__}: {e}")
    sys.exit(2)
PY
HF_RC=$?

# ─── 4) sanitized-mbpp.json: 直接 wget/curl 到本地 ──────────────────────────
# 用 curl/wget 而不是 datasets("json", data_files=URL) 落盘，避免 HF
# cache 路径下生成形如 .../downloads/<hash> 的不可读名字，便于 sweep 显式
# 通过 MBPP_SANITIZED_JSON env 引用。
need_dl=1
if [ -s "${SANITIZED_LOCAL_JSON}" ] && [ "${FORCE_REDOWNLOAD}" = "0" ]; then
    echo "[prefetch] sanitized-mbpp.json already exists ($(stat -c '%s bytes' "${SANITIZED_LOCAL_JSON}")), skip; rerun with FORCE_REDOWNLOAD=1 to overwrite."
    need_dl=0
fi

DL_RC=0
if [ "${need_dl}" -eq 1 ]; then
    echo "[prefetch] downloading ${SANITIZED_URL}"
    TMP_JSON="${SANITIZED_LOCAL_JSON}.partial"
    rm -f "${TMP_JSON}"
    if command -v curl >/dev/null 2>&1; then
        if curl -fSL --retry 3 --connect-timeout 10 --max-time 600 \
                -o "${TMP_JSON}" "${SANITIZED_URL}"; then
            mv "${TMP_JSON}" "${SANITIZED_LOCAL_JSON}"
        else
            DL_RC=$?
            rm -f "${TMP_JSON}"
        fi
    elif command -v wget >/dev/null 2>&1; then
        if wget -q --tries=3 --timeout=600 -O "${TMP_JSON}" "${SANITIZED_URL}"; then
            mv "${TMP_JSON}" "${SANITIZED_LOCAL_JSON}"
        else
            DL_RC=$?
            rm -f "${TMP_JSON}"
        fi
    else
        echo "[prefetch] need curl or wget to download sanitized-mbpp.json"
        DL_RC=127
    fi

    if [ "${DL_RC}" -eq 0 ] && [ -s "${SANITIZED_LOCAL_JSON}" ]; then
        bytes=$(stat -c '%s' "${SANITIZED_LOCAL_JSON}")
        echo "  -> saved: ${SANITIZED_LOCAL_JSON} (${bytes} bytes)"
    else
        echo "  !! sanitized-mbpp.json download FAILED (exit=${DL_RC})"
    fi
fi

# ─── 让 datasets("json", data_files=...) 也能离线命中：用本地路径 sanity check ─
if [ -s "${SANITIZED_LOCAL_JSON}" ]; then
    "${PYTHON_BIN}" - "${SANITIZED_LOCAL_JSON}" <<'PY'
import sys
from datasets import load_dataset
path = sys.argv[1]
ds = load_dataset("json", data_files=path, split="train",
                  download_mode="reuse_dataset_if_exists")
print(f"[prefetch] sanitized-mbpp.json sanity-load: {len(ds)} samples")
PY
fi

# ─── 把 evalplus 的 parquet 物化到固定路径 ──────────────────────────────────
# 在 hf_cache/hub/datasets--evalplus--<name>/snapshots/<sha>/data/test-*.parquet
# 找到 parquet，复制（不是软链 —— 软链跨文件系统 / 后续清理 cache 时容易断）
# 到 TEST_DATASETS_ROOT/<name>/test.parquet。
materialize_parquet() {
    local repo_dir="$1"
    local dst="$2"
    local src
    # parquet under snapshots/<sha>/data/ is usually a symlink to ../../blobs/<hash>;
    # use -L so find follows symlinks and accept both -type f and -type l.
    src=$(find -L "${repo_dir}/snapshots" -maxdepth 4 -name '*.parquet' 2>/dev/null | head -1)
    if [ -z "${src}" ] || [ ! -s "${src}" ]; then
        echo "[prefetch] !! parquet not found under ${repo_dir}/snapshots"
        return 1
    fi
    if [ -s "${dst}" ] && cmp -s "${src}" "${dst}"; then
        echo "[prefetch] parquet already up-to-date: ${dst}"
        return 0
    fi
    cp -f "${src}" "${dst}.tmp" && mv -f "${dst}.tmp" "${dst}"
    echo "[prefetch] materialized parquet: ${dst} (from $(basename "${src}"))"
}

EVALPLUS_PARQUET_RC=0
materialize_parquet "${HF_HUB_CACHE}/datasets--evalplus--humanevalplus" \
                    "${HUMANEVALPLUS_LOCAL}" || EVALPLUS_PARQUET_RC=$?
materialize_parquet "${HF_HUB_CACHE}/datasets--evalplus--mbppplus" \
                    "${MBPPPLUS_LOCAL}"      || EVALPLUS_PARQUET_RC=$?

# Sanity-load the parquet to confirm the file isn't corrupted
if [ -s "${HUMANEVALPLUS_LOCAL}" ] && [ -s "${MBPPPLUS_LOCAL}" ]; then
    "${PYTHON_BIN}" - "${HUMANEVALPLUS_LOCAL}" "${MBPPPLUS_LOCAL}" <<'PY'
import sys
from datasets import load_dataset
for p in sys.argv[1:]:
    ds = load_dataset("parquet", data_files=p, split="train",
                      download_mode="reuse_dataset_if_exists")
    print(f"[prefetch] parquet sanity-load ({p}): {len(ds)} samples, cols={ds.column_names[:5]}")
PY
fi

# ─── 退出汇总 + 给 sweep 的环境变量提示 ──────────────────────────────────────
echo ""
if [ "${HF_RC}" -ne 0 ] || [ "${DL_RC}" -ne 0 ]; then
    echo "[prefetch] !! Some datasets failed (HF_RC=${HF_RC} DL_RC=${DL_RC})."
    echo "           Inspect logs above; you may need to:"
    echo "             - re-export HF_ENDPOINT=<another mirror>"
    echo "             - or unset proxy and rerun"
    exit 1
fi

cat <<EOF

╔══════════════════════════════════════════════════════════════════╗
║  Prefetch DONE                                                   ║
╚══════════════════════════════════════════════════════════════════╝

For fully-offline sweeps, export these env vars before calling
run_code_full_sweep_dp8.sh:

    export TEST_DATASETS_ROOT=${TEST_DATASETS_ROOT}
    export MBPP_SANITIZED_JSON=${SANITIZED_LOCAL_JSON}
    export HUMANEVALPLUS_PARQUET=${HUMANEVALPLUS_LOCAL}
    export MBPPPLUS_PARQUET=${MBPPPLUS_LOCAL}
    bash run_code_full_sweep_dp8.sh

Notes:
  * HF dataset cache lives at \${TEST_DATASETS_ROOT}/hf_cache and is
    auto-discovered via HF_HOME — no extra env needed for
    openai/openai_humaneval.
  * humaneval_plus / mbpp_plus go through the *parquet* loader because
    their HF repos contain loading scripts that datasets>=3 refuses to
    use offline.
  * mbpp_sanitized_llada_mini reads sanitized-mbpp.json directly.
EOF
