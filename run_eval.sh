#!/bin/bash
###############################################################################
# FlowBlock evaluation entry point.
#
# A user-friendly wrapper around dInfer/evaluations/run_flowblock_joint_batch_compare.sh
# for evaluating FlowBlock and the LLaDA-2.x serial baselines on math / code
# benchmarks.
#
# Quick start:
#   # FlowBlock on GSM8K (math defaults: W=2, spawn threshold 0.6)
#   bash run_eval.sh --method flowblock --task math \
#       --model-path /path/to/LLaDA2.1-mini
#
#   # FlowBlock on HumanEval (code defaults: W=2, spawn threshold 0.8)
#   bash run_eval.sh --method flowblock --task code \
#       --model-path /path/to/LLaDA2.1-mini
#
#   # LLaDA-2.1 serial baseline on MATH500
#   bash run_eval.sh --method llada2.1 --benchmark math500 \
#       --model-path /path/to/LLaDA2.1-mini
#
#   # LLaDA-2.0 baseline (requires LLaDA2.0-mini weights)
#   bash run_eval.sh --method llada2.0 --task math \
#       --model-path /path/to/LLaDA2.0-mini
#
#   # Run FlowBlock and LLaDA-2.1 back-to-back on the same subset
#   bash run_eval.sh --method flowblock,llada2.1 --task math \
#       --model-path /path/to/LLaDA2.1-mini
###############################################################################

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPARE_SCRIPT="${SCRIPT_DIR}/dInfer/evaluations/run_flowblock_joint_batch_compare.sh"

usage() {
    cat <<'EOF'
Usage: bash run_eval.sh --model-path PATH [options]

Required:
  --model-path PATH       Path to the model checkpoint.
                          FlowBlock / LLaDA-2.1 -> LLaDA2.1-mini weights
                          LLaDA-2.0             -> LLaDA2.0-mini weights

Method / task selection:
  --method LIST           Comma-separated methods to run (default: flowblock)
                            flowblock : FlowBlock wavefront-parallel decoding
                            llada2.1  : LLaDA-2.1 serial joint-threshold baseline
                            llada2.0  : LLaDA-2.0 serial threshold baseline
  --task FAMILY           math | code (default: math). Picks the default
                          benchmark of the family (math -> gsm8k, code -> humaneval).
  --benchmark NAME        Run a specific benchmark (overrides --task default):
                            math: gsm8k | math500 | algebra | asdiv
                            code: humaneval | humaneval_plus | mbpp | mbpp_plus

FlowBlock hyper-parameters (defaults follow the paper):
  --window W              Wavefront window size W (default: 2)
  --spawn-th TH           Readiness gate threshold θ_spawn
                          (default: 0.6 for math, 0.8 for code)

Common options:
  --llada20-model-path P  Separate LLaDA2.0-mini weights, only needed when
                          combining llada2.0 with other methods in one run.
  --gpus LIST             GPU ids for data-parallel sharding, e.g. "0" or
                          "0,1,2,3" (default: 0). One shard per GPU.
  --batch-size N          Per-GPU batch size (default: 4)
  --gen-length N          Max generation length (default: 2048)
  --block-length N        Diffusion block length (default: 32)
  --threshold TH          Decode (commit) threshold override. Defaults:
                          llada2.0 0.95; llada2.1/flowblock 0.5 (math), 0.9 (code)
  --num-samples N         Evaluate only the first N samples of a seed-shuffled
                          subset (default: full benchmark)
  --seed N                Subset shuffling seed (default: 42)
  --datasets-root DIR     Cache root for benchmark data
                          (default: <repo>/test_datasets/<family>)
  --output-dir DIR        Result directory
                          (default: <repo>/outputs/<benchmark>_<ts>)
  --offline               Force HuggingFace offline mode (datasets must be
                          prefetched, see dInfer/evaluations/prefetch_code_datasets.sh)
  -h, --help              Show this help.

Results:
  <output-dir>/<method>/summary.json   per-method accuracy / TPS / latency
  <output-dir>/global_summary.log      side-by-side comparison table
EOF
}

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
METHODS="flowblock"
TASK_FAMILY=""
BENCHMARK=""
MODEL_PATH=""
LLADA20_MODEL_PATH_ARG=""
GPUS="0"
BATCH_SIZE="4"
GEN_LENGTH="2048"
BLOCK_LENGTH="32"
FB_WINDOW="2"
FB_SPAWN_TH=""
DECODE_THRESHOLD=""
NUM_SAMPLES=""
SEED="42"
DATASETS_ROOT=""
OUTPUT_DIR=""
OFFLINE="0"

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --method)             METHODS="$2"; shift 2 ;;
        --task)               TASK_FAMILY="$2"; shift 2 ;;
        --benchmark)          BENCHMARK="$2"; shift 2 ;;
        --model-path)         MODEL_PATH="$2"; shift 2 ;;
        --llada20-model-path) LLADA20_MODEL_PATH_ARG="$2"; shift 2 ;;
        --gpus)               GPUS="$2"; shift 2 ;;
        --batch-size)         BATCH_SIZE="$2"; shift 2 ;;
        --gen-length)         GEN_LENGTH="$2"; shift 2 ;;
        --block-length)       BLOCK_LENGTH="$2"; shift 2 ;;
        --window)             FB_WINDOW="$2"; shift 2 ;;
        --spawn-th)           FB_SPAWN_TH="$2"; shift 2 ;;
        --threshold)          DECODE_THRESHOLD="$2"; shift 2 ;;
        --num-samples)        NUM_SAMPLES="$2"; shift 2 ;;
        --seed)               SEED="$2"; shift 2 ;;
        --datasets-root)      DATASETS_ROOT="$2"; shift 2 ;;
        --output-dir)         OUTPUT_DIR="$2"; shift 2 ;;
        --offline)            OFFLINE="1"; shift ;;
        -h|--help)            usage; exit 0 ;;
        *) echo "[ERROR] unknown option: $1"; echo; usage; exit 1 ;;
    esac
done

if [ -z "${MODEL_PATH}" ]; then
    echo "[ERROR] --model-path is required."
    echo
    usage
    exit 1
fi
if [ ! -e "${MODEL_PATH}" ]; then
    echo "[ERROR] model path does not exist: ${MODEL_PATH}"
    exit 1
fi
if [ ! -f "${COMPARE_SCRIPT}" ]; then
    echo "[ERROR] backend script not found: ${COMPARE_SCRIPT}"
    exit 1
fi

# ---------------------------------------------------------------------------
# Benchmark resolution
# ---------------------------------------------------------------------------
resolve_benchmark() {
    case "$1" in
        gsm8k)          echo "gsm8k_llada_mini math" ;;
        math500)        echo "minerva_math500 math" ;;
        algebra)        echo "minerva_math_algebra math" ;;
        asdiv)          echo "asdiv_llada_mini math" ;;
        humaneval)      echo "humaneval_instruct code" ;;
        humaneval_plus) echo "humaneval_plus code" ;;
        mbpp)           echo "mbpp_sanitized_llada_mini code" ;;
        mbpp_plus)      echo "mbpp_plus code" ;;
        *)              echo "" ;;
    esac
}

if [ -z "${BENCHMARK}" ]; then
    case "${TASK_FAMILY:-math}" in
        math) BENCHMARK="gsm8k" ;;
        code) BENCHMARK="humaneval" ;;
        *) echo "[ERROR] --task must be 'math' or 'code' (got '${TASK_FAMILY}')"; exit 1 ;;
    esac
fi

RESOLVED="$(resolve_benchmark "${BENCHMARK}")"
if [ -z "${RESOLVED}" ]; then
    echo "[ERROR] unknown benchmark '${BENCHMARK}'."
    echo "        math: gsm8k | math500 | algebra | asdiv"
    echo "        code: humaneval | humaneval_plus | mbpp | mbpp_plus"
    exit 1
fi
TASK_NAME="${RESOLVED%% *}"
BENCH_FAMILY="${RESOLVED##* }"
if [ -n "${TASK_FAMILY}" ] && [ "${TASK_FAMILY}" != "${BENCH_FAMILY}" ]; then
    echo "[WARN] --task ${TASK_FAMILY} does not match --benchmark ${BENCHMARK} (a ${BENCH_FAMILY} benchmark); using ${BENCH_FAMILY}."
fi
TASK_FAMILY="${BENCH_FAMILY}"

# FlowBlock paper defaults: W=2 for both families; θ_spawn 0.6 (math) / 0.8 (code)
if [ -z "${FB_SPAWN_TH}" ]; then
    if [ "${TASK_FAMILY}" = "code" ]; then
        FB_SPAWN_TH="0.8"
    else
        FB_SPAWN_TH="0.6"
    fi
fi

# ---------------------------------------------------------------------------
# Method flags
# ---------------------------------------------------------------------------
RUN_FLOWBLOCK="False"
RUN_LLADA21="False"
RUN_LLADA20="False"
IFS=',' read -ra METHOD_LIST <<< "${METHODS}"
for m in "${METHOD_LIST[@]}"; do
    case "$(echo "$m" | tr '[:upper:]' '[:lower:]' | tr -d ' ')" in
        flowblock)          RUN_FLOWBLOCK="True" ;;
        llada2.1|llada21)   RUN_LLADA21="True" ;;
        llada2.0|llada20)   RUN_LLADA20="True" ;;
        "") ;;
        *) echo "[ERROR] unknown method '$m' (expected flowblock | llada2.1 | llada2.0)"; exit 1 ;;
    esac
done
if [ "${RUN_FLOWBLOCK}" = "False" ] && [ "${RUN_LLADA21}" = "False" ] && [ "${RUN_LLADA20}" = "False" ]; then
    echo "[ERROR] no valid method selected."
    exit 1
fi

LLADA20_MODEL_PATH_FINAL="${LLADA20_MODEL_PATH_ARG:-${MODEL_PATH}}"
if [ "${RUN_LLADA20}" = "True" ] && [ ! -e "${LLADA20_MODEL_PATH_FINAL}" ]; then
    echo "[ERROR] LLaDA2.0 model path does not exist: ${LLADA20_MODEL_PATH_FINAL}"
    exit 1
fi

# ---------------------------------------------------------------------------
# GPUs -> data-parallel shards
# ---------------------------------------------------------------------------
GPUS="$(echo "${GPUS}" | tr -d ' ')"
IFS=',' read -ra GPU_ARR <<< "${GPUS}"
NUM_GPUS="${#GPU_ARR[@]}"
if [ "${NUM_GPUS}" -lt 1 ]; then
    echo "[ERROR] --gpus must list at least one GPU id."
    exit 1
fi

# ---------------------------------------------------------------------------
# Python interpreter
# ---------------------------------------------------------------------------
if [ -z "${PYTHON_BIN:-}" ]; then
    PYTHON_BIN="$(command -v python3 || command -v python || true)"
fi
if [ -z "${PYTHON_BIN}" ] || [ ! -x "${PYTHON_BIN}" ]; then
    echo "[ERROR] no usable python interpreter found; set PYTHON_BIN explicitly."
    exit 1
fi

# ---------------------------------------------------------------------------
# Dataset root + GSM8K auto-download
# ---------------------------------------------------------------------------
DATASETS_ROOT="${DATASETS_ROOT:-${SCRIPT_DIR}/test_datasets/${TASK_FAMILY}}"
mkdir -p "${DATASETS_ROOT}"

if [ "${TASK_NAME}" = "gsm8k_llada_mini" ]; then
    GSM8K_DIR="${DATASETS_ROOT}/gsm8k_llada_mini/main"
    if [ ! -s "${GSM8K_DIR}/test.jsonl" ]; then
        if [ "${OFFLINE}" = "1" ]; then
            echo "[ERROR] GSM8K data not found at ${GSM8K_DIR} and --offline is set."
            echo "        Provide test.jsonl/train.jsonl there, or drop --offline to auto-download."
            exit 1
        fi
        echo "[setup] GSM8K data not found; downloading openai/gsm8k -> ${GSM8K_DIR}"
        mkdir -p "${GSM8K_DIR}"
        "${PYTHON_BIN}" - "${GSM8K_DIR}" <<'PY'
import json, os, sys
from datasets import load_dataset
out_dir = sys.argv[1]
for split in ("train", "test"):
    ds = load_dataset("openai/gsm8k", "main", split=split)
    path = os.path.join(out_dir, f"{split}.jsonl")
    with open(path, "w") as f:
        for row in ds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[setup] wrote {len(ds)} rows -> {path}")
PY
        if [ ! -s "${GSM8K_DIR}/test.jsonl" ]; then
            echo "[ERROR] GSM8K download failed."
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Output dir
# ---------------------------------------------------------------------------
TS="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/${BENCHMARK}_${TS}}"
mkdir -p "${OUTPUT_DIR}"

echo "================================================================================"
echo " FlowBlock evaluation"
echo "   benchmark     : ${BENCHMARK} (${TASK_NAME}, ${TASK_FAMILY})"
echo "   methods       : flowblock=${RUN_FLOWBLOCK} llada2.1=${RUN_LLADA21} llada2.0=${RUN_LLADA20}"
echo "   model         : ${MODEL_PATH}"
if [ "${RUN_LLADA20}" = "True" ]; then
echo "   llada2.0 model: ${LLADA20_MODEL_PATH_FINAL}"
fi
echo "   gpus          : ${GPUS} (${NUM_GPUS} data-parallel shards)"
echo "   batch size    : ${BATCH_SIZE}   gen len: ${GEN_LENGTH}   block len: ${BLOCK_LENGTH}"
if [ "${RUN_FLOWBLOCK}" = "True" ]; then
echo "   flowblock     : W=${FB_WINDOW}  spawn_th=${FB_SPAWN_TH}"
fi
echo "   output        : ${OUTPUT_DIR}"
echo "================================================================================"

# ---------------------------------------------------------------------------
# Delegate to the comparison harness
# ---------------------------------------------------------------------------
ENV_VARS=(
    "PYTHON_BIN=${PYTHON_BIN}"
    "TASK=${TASK_NAME}"
    "SEED=${SEED}"
    "NUM_GPUS=${NUM_GPUS}"
    "TEST_GPUS=${GPUS}"
    "ALL_GPUS=${ALL_GPUS:-${GPUS}}"
    "BATCH_SIZE=${BATCH_SIZE}"
    "LENGTH=${GEN_LENGTH}"
    "BLOCK_LENGTH=${BLOCK_LENGTH}"
    "FB_JOINT_WINDOW=${FB_WINDOW}"
    "FB_JOINT_SPAWN_TH=${FB_SPAWN_TH}"
    "RUN_LLADA20_CASE=${RUN_LLADA20}"
    "RUN_LLADA21_CASE=${RUN_LLADA21}"
    "RUN_NAIVE_CASE=False"
    "RUN_VIRTUAL_CASE=${RUN_FLOWBLOCK}"
    "LLADA20_MODEL_PATH=${LLADA20_MODEL_PATH_FINAL}"
    "LLADA21_MODEL_PATH=${MODEL_PATH}"
    "FLOWBLOCK_MODEL_PATH=${MODEL_PATH}"
    "TEST_DATASETS_ROOT=${DATASETS_ROOT}"
    "GSM8K_SRC=${DATASETS_ROOT}/gsm8k_llada_mini/main"
    "HF_DATASETS_OFFLINE=${OFFLINE}"
    "RUN_ROOT=${OUTPUT_DIR}"
    "GPU_OCCUPIER=${GPU_OCCUPIER:-}"
)
if [ -n "${NUM_SAMPLES}" ]; then
    ENV_VARS+=("NUM_SAMPLES=${NUM_SAMPLES}")
fi
if [ -n "${DECODE_THRESHOLD}" ]; then
    ENV_VARS+=("LLADA20_THRESHOLD=${DECODE_THRESHOLD}" "LLADA21_THRESHOLD=${DECODE_THRESHOLD}")
fi

env "${ENV_VARS[@]}" bash "${COMPARE_SCRIPT}"
STATUS=$?

echo ""
if [ "${STATUS}" -eq 0 ]; then
    echo "[done] results saved under: ${OUTPUT_DIR}"
    echo "       - per-method summary : ${OUTPUT_DIR}/<method>/summary.json"
    echo "       - comparison table   : ${OUTPUT_DIR}/global_summary.log"
else
    echo "[FAIL] evaluation exited with code ${STATUS}; check logs under ${OUTPUT_DIR}"
fi
exit "${STATUS}"
