#!/bin/bash
###############################################################################
# FlowBlock-Joint batch comparison harness.
#
# Compares:
#   1) LLaDA-2.0 threshold batch
#   2) LLaDA-2.1 JointThreshold batch
#   3) FlowBlock-Joint naive/synchronous batch
#   4) FlowBlock-Joint optimized/adaptive batch
#
# TASK supports both math and code benchmarks:
#   math: gsm8k_llada_mini | minerva_math_algebra | minerva_math500 | asdiv_llada_mini
#   code: humaneval_instruct | humaneval_plus | mbpp_sanitized_llada_mini | mbpp_plus
#
# The optimized mode first tries the fast full-batch FlowBlock-Joint path. If it
# hits CUDA OOM, eval_dinfer_sglang.py clears cache and falls back to micro-batch
# execution (default micro=1), avoiding B x W active-window/KV memory blow-up.
###############################################################################

set -uo pipefail

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
if [ -z "${PYTHON_BIN}" ] || [ ! -x "${PYTHON_BIN}" ]; then
    echo "[ERROR] python interpreter not found (PYTHON_BIN='${PYTHON_BIN:-}')."
    echo "        Activate your environment or set PYTHON_BIN=/path/to/python."
    exit 1
fi
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/dInfer/python:${PYTHONPATH:-}"

TASK="${TASK:-minerva_math500}"
NUM_SAMPLES="${NUM_SAMPLES:-}"
SEED="${SEED:-42}"
SHUFFLE="${SHUFFLE:-True}"
case "${TASK}" in
    humaneval_instruct|humaneval_plus|mbpp_sanitized_llada_mini|mbpp_plus)
        TASK_FAMILY="code"
        ;;
    *)
        TASK_FAMILY="math"
        ;;
esac
NUM_GPUS="${NUM_GPUS:-8}"
TEST_GPUS="${TEST_GPUS:-0,1,2,3,4,5,6,7}"
BATCH_SIZE="${BATCH_SIZE:-4}"
OPT_MICRO_BATCH_SIZE="${OPT_MICRO_BATCH_SIZE:-1}"
# OPT_BATCH_MODE="${OPT_BATCH_MODE:-virtual}"
OPT_BATCH_MODE="${OPT_BATCH_MODE:-async_packed}"
OPT_MAX_BATCH_TOKENS="${OPT_MAX_BATCH_TOKENS:-50000}"
OPT_VIRTUAL_BUCKET="${OPT_VIRTUAL_BUCKET:-True}"
PHASE1_RECORD_BLOCKS="${PHASE1_RECORD_BLOCKS:-False}"
LENGTH="${LENGTH:-2048}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
if [ "${TASK_FAMILY}" = "code" ]; then
    LLADA21_DEFAULT_MODEL_PATH="${LLADA21_DEFAULT_MODEL_PATH:-/model_path/LLaDA2.1-mini}"
    CONT_WEIGHT_DEFAULT="${CONT_WEIGHT_DEFAULT:-0}"
    # [FIX] code tasks: raise decode threshold to ~0.9. async_packed is over-
    # confident at low thresholds (~6pt acc drop vs baseline at th0.4); th~0.9
    # recovers accuracy (packed 68->~82) while staying 2-3x faster than llada21
    # across batch sizes (with compact KV-cache in flowblock_packed.py).
    LLADA21_THRESHOLD_DEFAULT="${LLADA21_THRESHOLD_DEFAULT:-0.9}"
else
    LLADA21_DEFAULT_MODEL_PATH="${LLADA21_DEFAULT_MODEL_PATH:-/model_path/LLaDA2.1-mini}"
    CONT_WEIGHT_DEFAULT="${CONT_WEIGHT_DEFAULT:-0.3}"
    # math tasks: KPM off, threshold left at legacy 0.5 (retune if needed).
    LLADA21_THRESHOLD_DEFAULT="${LLADA21_THRESHOLD_DEFAULT:-0.5}"
fi
LLADA20_MODEL_PATH="${LLADA20_MODEL_PATH:-${LLADA_MODEL_PATH:-/model_path/LLaDA2.0-mini/}}"
LLADA21_MODEL_PATH="${LLADA21_MODEL_PATH:-${LLADA21_DEFAULT_MODEL_PATH}}"
FLOWBLOCK_MODEL_PATH="${FLOWBLOCK_MODEL_PATH:-${LLADA21_MODEL_PATH}}"
CONT_WEIGHT="${CONT_WEIGHT:-${CONT_WEIGHT_DEFAULT}}"
LLADA20_THRESHOLD="${LLADA20_THRESHOLD:-0.95}"
LLADA21_THRESHOLD="${LLADA21_THRESHOLD:-${LLADA21_THRESHOLD_DEFAULT}}"
LLADA21_EDIT_THRESHOLD="${LLADA21_EDIT_THRESHOLD:-0.0}"
LLADA21_MAX_POST_EDIT_STEPS="${LLADA21_MAX_POST_EDIT_STEPS:-16}"
LLADA21_PENALTY_LAMBDA="${LLADA21_PENALTY_LAMBDA:-0}"
FB_JOINT_WINDOW="${FB_JOINT_WINDOW:-2}"
FB_JOINT_SPAWN_SIGNAL="${FB_JOINT_SPAWN_SIGNAL:-acceptance_ratio}"
FB_JOINT_SPAWN_TH="${FB_JOINT_SPAWN_TH:-0.3}"
USE_COMPILE="${USE_COMPILE:-True}"
USE_CUDAGRAPH="${USE_CUDAGRAPH:-False}"
USE_BD=True
CACHE="prefix"
MODEL_TYPE="llada2"
SAVE_SAMPLES=True
WATCH_INTERVAL="${WATCH_INTERVAL:-600}"
# Optional idle-GPU keepalive binary for shared clusters; empty (default) disables it.
GPU_OCCUPIER="${GPU_OCCUPIER:-}"
STAY_ALIVE_SESSION="${STAY_ALIVE_SESSION:-gpu_stay_alive}"
ALL_GPUS="${ALL_GPUS:-0,1,2,3,4,5,6,7}"
KEEPALIVE_DURING_TEST_GPUS="${KEEPALIVE_DURING_TEST_GPUS:-}"
MASTER_PORT_BASE="${MASTER_PORT:-29600}"
RUN_LLADA20_CASE="${RUN_LLADA20_CASE:-True}"
RUN_LLADA21_CASE="${RUN_LLADA21_CASE:-False}"
RUN_NAIVE_CASE="${RUN_NAIVE_CASE:-False}"
RUN_VIRTUAL_CASE="${RUN_VIRTUAL_CASE:-False}"

DEFAULT_TEST_DATASETS_ROOT="${REPO_ROOT}/test_datasets/${TASK_FAMILY}"
TEST_DATASETS_ROOT="${TEST_DATASETS_ROOT:-${DEFAULT_TEST_DATASETS_ROOT}}"
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=1
export TRANSFORMERS_TRUST_REMOTE_CODE=1
export HF_HOME="${HF_HOME:-${TEST_DATASETS_ROOT}/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-${HF_DATASETS_OFFLINE}}"
if [ "${TASK_FAMILY}" = "code" ]; then
    export HF_EVALUATE_OFFLINE="${HF_EVALUATE_OFFLINE:-1}"
    export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
    export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-15}"
    export REQUESTS_CONNECT_TIMEOUT="${REQUESTS_CONNECT_TIMEOUT:-15}"
    export MBPP_SANITIZED_JSON="${MBPP_SANITIZED_JSON:-${TEST_DATASETS_ROOT}/mbpp_sanitized/sanitized-mbpp.json}"
    export HUMANEVALPLUS_PARQUET="${HUMANEVALPLUS_PARQUET:-${TEST_DATASETS_ROOT}/humanevalplus/test.parquet}"
    export MBPPPLUS_PARQUET="${MBPPPLUS_PARQUET:-${TEST_DATASETS_ROOT}/mbppplus/test.parquet}"
fi

case "${TASK}" in
    gsm8k_llada_mini)
        VAL_SCRIPT="${SCRIPT_DIR}/val_gsm8k.py"
        TASK_NAME="gsm8k_llada_mini"
        DEFAULT_NUM_SAMPLES=1319
        TASK_SRC="${GSM8K_SRC:-${TEST_DATASETS_ROOT}/gsm8k_llada_mini/main}"
        ;;
    minerva_math_algebra)
        VAL_SCRIPT="${SCRIPT_DIR}/val_math.py"
        TASK_NAME="minerva_math_algebra"
        DEFAULT_NUM_SAMPLES=1187
        TASK_SRC=""
        ;;
    minerva_math500)
        VAL_SCRIPT="${SCRIPT_DIR}/val_math.py"
        TASK_NAME="minerva_math500"
        DEFAULT_NUM_SAMPLES=500
        TASK_SRC=""
        ;;
    asdiv_llada_mini)
        VAL_SCRIPT="${SCRIPT_DIR}/val_asdiv.py"
        TASK_NAME="asdiv_llada_mini"
        DEFAULT_NUM_SAMPLES=2305
        TASK_SRC=""
        ;;
    humaneval_instruct)
        VAL_SCRIPT="${SCRIPT_DIR}/val_code.py"
        TASK_NAME="humaneval_instruct"
        DEFAULT_NUM_SAMPLES=164
        TASK_SRC=""
        ;;
    humaneval_plus)
        VAL_SCRIPT="${SCRIPT_DIR}/val_code.py"
        TASK_NAME="humaneval_plus"
        DEFAULT_NUM_SAMPLES=164
        TASK_SRC=""
        ;;
    mbpp_sanitized_llada_mini)
        VAL_SCRIPT="${SCRIPT_DIR}/val_code.py"
        TASK_NAME="mbpp_sanitized_llada_mini"
        DEFAULT_NUM_SAMPLES=427
        TASK_SRC=""
        ;;
    mbpp_plus)
        VAL_SCRIPT="${SCRIPT_DIR}/val_code.py"
        TASK_NAME="mbpp_plus"
        DEFAULT_NUM_SAMPLES=378
        TASK_SRC=""
        ;;
    *)
        echo "[ERROR] unknown TASK=${TASK}"
        echo "        math: gsm8k_llada_mini | minerva_math_algebra | minerva_math500 | asdiv_llada_mini"
        echo "        code: humaneval_instruct | humaneval_plus | mbpp_sanitized_llada_mini | mbpp_plus"
        exit 1
        ;;
esac

NUM_SAMPLES="${NUM_SAMPLES:-${DEFAULT_NUM_SAMPLES}}"

if [ "${TASK_FAMILY}" = "code" ]; then
    export CODE_TASK="${TASK_NAME}"
    _missing=()
    case "${TASK}" in
        humaneval_instruct)
            [ -d "${HF_HUB_CACHE}/datasets--openai--openai_humaneval" ]                 || _missing+=("openai/openai_humaneval HF cache: ${HF_HUB_CACHE}/datasets--openai--openai_humaneval")
            ;;
        humaneval_plus)
            [ -s "${HUMANEVALPLUS_PARQUET}" ]                 || _missing+=("humanevalplus parquet: ${HUMANEVALPLUS_PARQUET}")
            ;;
        mbpp_sanitized_llada_mini)
            [ -s "${MBPP_SANITIZED_JSON}" ]                 || _missing+=("sanitized-mbpp.json: ${MBPP_SANITIZED_JSON}")
            ;;
        mbpp_plus)
            [ -s "${MBPPPLUS_PARQUET}" ]                 || _missing+=("mbppplus parquet: ${MBPPPLUS_PARQUET}")
            ;;
    esac
    if [ "${#_missing[@]}" -gt 0 ] && [[ "${HF_DATASETS_OFFLINE}" =~ ^([Tt]rue|1|[Yy]es)$ ]]; then
        echo "[ERROR] Missing local code dataset artifact(s) for TASK=${TASK} (offline mode is on):"
        for m in "${_missing[@]}"; do echo "        - ${m}"; done
        echo ""
        echo "        Please prefetch code datasets first:"
        echo "          TEST_DATASETS_ROOT=${TEST_DATASETS_ROOT} bash ${SCRIPT_DIR}/prefetch_code_datasets.sh"
        echo "        Or set HF_DATASETS_OFFLINE=0 to let this run download on the fly."
        exit 1
    fi
fi

TS="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="${RUN_ROOT:-${SCRIPT_DIR}/benchmark_outputs/fb_joint_batch_compare_${TASK}_${TS}}"
SUBSETS_DIR="${RUN_ROOT}/subsets"
GLOBAL_LOG="${RUN_ROOT}/global_summary.log"
mkdir -p "${RUN_ROOT}" "${SUBSETS_DIR}"

INFERENCE_PIDS=()

normalize_gpu_csv() {
    "${PYTHON_BIN}" - "$1" <<'PY'
import re
import sys
print(",".join([x for x in re.split(r"[,;\s]+", sys.argv[1].strip()) if x]))
PY
}

TEST_GPUS="$(normalize_gpu_csv "${TEST_GPUS}")"
ALL_GPUS="$(normalize_gpu_csv "${ALL_GPUS}")"

validate_gpu_config() {
    local GPU_LIST=()
    IFS=',' read -ra GPU_LIST <<< "${TEST_GPUS}"
    if [ "${#GPU_LIST[@]}" -lt "${NUM_GPUS}" ]; then
        echo "[ERROR] NUM_GPUS=${NUM_GPUS} but TEST_GPUS only has ${#GPU_LIST[@]} entries: ${TEST_GPUS}"
        exit 1
    fi
}

validate_gpu_config

csv_without_test_gpus() {
    "${PYTHON_BIN}" - "$ALL_GPUS" "$TEST_GPUS" <<'PY'
import re
import sys

def split_gpu_csv(value):
    return [x for x in re.split(r"[,;\s]+", value.strip()) if x]

all_gpus = split_gpu_csv(sys.argv[1])
test = set(split_gpu_csv(sys.argv[2]))
print(",".join([g for g in all_gpus if g not in test]))
PY
}

DINFER_PKG_DIR="${REPO_ROOT}/dInfer/python/dinfer"
DECODE_DIR="${DINFER_PKG_DIR}/decoding"
DECODE_ORIGIN_DIR="${DINFER_PKG_DIR}/decoding_llada_origin"
DECODE_BACKUP_DIR="${DINFER_PKG_DIR}/_decoding_batch_compare_backup"
DECODING_SENTINEL_CLASS="FlowBlockDiffusionLLM"

decoding_has_sentinel() {
    local dir="$1"
    local f="${dir}/generate_uniform.py"
    [ -f "${f}" ] && grep -q "class ${DECODING_SENTINEL_CLASS}" "${f}"
}

ensure_decoding_intact() {
    if decoding_has_sentinel "${DECODE_DIR}"; then
        return 0
    fi
    echo "[WARN] decoding/ is not the full FlowBlock-capable version"
    if decoding_has_sentinel "${DECODE_BACKUP_DIR}"; then
        echo "[INFO] restoring decoding/ from ${DECODE_BACKUP_DIR}"
        rm -rf "${DECODE_DIR}"
        mv "${DECODE_BACKUP_DIR}" "${DECODE_DIR}"
        decoding_has_sentinel "${DECODE_DIR}" && return 0
    fi
    echo "[ERROR] decoding/ and backup both lack ${DECODING_SENTINEL_CLASS}; cannot run FlowBlock/LLaDA2.1 safely"
    return 1
}

restore_decoding() {
    if [ -d "${DECODE_BACKUP_DIR}" ]; then
        rm -rf "${DECODE_DIR}"
        mv "${DECODE_BACKUP_DIR}" "${DECODE_DIR}"
        echo "[INFO] restored original decoding/"
    fi
    if [ -d "${DECODE_DIR}" ] && ! decoding_has_sentinel "${DECODE_DIR}"; then
        echo "[ERROR] restore left decoding/ without ${DECODING_SENTINEL_CLASS}; please restore decoding/ before FlowBlock runs"
        return 1
    fi
    return 0
}

swap_to_llada_origin() {
    if [ ! -d "${DECODE_ORIGIN_DIR}" ]; then
        echo "[ERROR] decoding_llada_origin not found: ${DECODE_ORIGIN_DIR}"
        return 1
    fi
    ensure_decoding_intact || return 1
    if [ -d "${DECODE_BACKUP_DIR}" ]; then
        rm -rf "${DECODE_BACKUP_DIR}"
    fi
    mv "${DECODE_DIR}" "${DECODE_BACKUP_DIR}"
    cp -r "${DECODE_ORIGIN_DIR}" "${DECODE_DIR}"
    echo "[INFO] swapped to decoding_llada_origin for LLaDA-2.0"
}

stop_gpu_stay_alive() {
    tmux kill-session -t "${STAY_ALIVE_SESSION}" 2>/dev/null || true
    pkill -9 -f gpu_heavy_load 2>/dev/null || true
}

start_gpu_stay_alive() {
    local GPUS="$1"
    if [ -z "${GPU_OCCUPIER}" ]; then
        return 0
    fi
    if [ -z "${GPUS}" ]; then
        echo "[keepalive] no GPUs requested for stay-alive"
        return 0
    fi
    if [ ! -x "${GPU_OCCUPIER}" ]; then
        echo "[keepalive][WARN] gpu occupier not executable: ${GPU_OCCUPIER}"
        return 0
    fi
    tmux kill-session -t "${STAY_ALIVE_SESSION}" 2>/dev/null || true
    local OCC_DIR
    local OCC_BIN
    OCC_DIR="$(dirname "${GPU_OCCUPIER}")"
    OCC_BIN="$(basename "${GPU_OCCUPIER}")"
    tmux new-session -d -s "${STAY_ALIVE_SESSION}" \
        "cd '${OCC_DIR}' && while true; do CUDA_VISIBLE_DEVICES=${GPUS} ./'${OCC_BIN}'; echo '[keepalive] gpu_heavy_load exited; restarting in 10s'; sleep 10; done"
    echo "[keepalive] started tmux ${STAY_ALIVE_SESSION} loop on CUDA_VISIBLE_DEVICES=${GPUS}"
}

cleanup_inference() {
    if [ "${#INFERENCE_PIDS[@]}" -gt 0 ]; then
        echo "[cleanup] terminating inference pids: ${INFERENCE_PIDS[*]}"
        for pid in "${INFERENCE_PIDS[@]}"; do
            kill -TERM "${pid}" 2>/dev/null || true
        done
        sleep 2
        for pid in "${INFERENCE_PIDS[@]}"; do
            kill -KILL "${pid}" 2>/dev/null || true
        done
        INFERENCE_PIDS=()
    fi
    pkill -9 -f eval_dinfer_sglang.py 2>/dev/null || true
    pkill -9 -f "sglang.srt" 2>/dev/null || true
}

on_exit() {
    local code=$?
    echo "[exit] code=${code}; cleaning inference and restoring GPU stay-alive"
    cleanup_inference
    restore_decoding || true
    stop_gpu_stay_alive
    start_gpu_stay_alive "${ALL_GPUS}"
    exit "${code}"
}
trap on_exit EXIT
trap 'exit 130' INT TERM

echo "[setup] TASK=${TASK} TASK_FAMILY=${TASK_FAMILY} NUM_SAMPLES=${NUM_SAMPLES} VAL_SCRIPT=${VAL_SCRIPT}"
echo "[setup] NUM_GPUS=${NUM_GPUS} TEST_GPUS=${TEST_GPUS} BATCH_SIZE=${BATCH_SIZE} LENGTH=${LENGTH} CONT_WEIGHT=${CONT_WEIGHT} OPT_BATCH_MODE=${OPT_BATCH_MODE} OPT_MAX_BATCH_TOKENS=${OPT_MAX_BATCH_TOKENS} RUN_LLADA20_CASE=${RUN_LLADA20_CASE}"
echo "[setup] stopping previous gpu_heavy_load, then starting stay-alive on non-test GPUs"
stop_gpu_stay_alive
if [ -z "${KEEPALIVE_DURING_TEST_GPUS}" ]; then
    KEEPALIVE_DURING_TEST_GPUS="$(csv_without_test_gpus)"
fi
start_gpu_stay_alive "${KEEPALIVE_DURING_TEST_GPUS}"
sleep 2
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader || true

prepare_subset() {
    local SRC_ARGS=()
    if [ -n "${TASK_SRC}" ]; then
        SRC_ARGS+=(--src "${TASK_SRC}")
    fi
    local SHUFFLE_FLAG="--shuffle"
    if [[ "${SHUFFLE}" =~ ^([Ff]alse|0|[Nn]o|[Oo]ff)$ ]]; then
        SHUFFLE_FLAG="--no-shuffle"
    fi
    local OUT="${SUBSETS_DIR}/${TASK}_seed${SEED}_n${NUM_SAMPLES}"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_task_subset.py" \
        --task "${TASK}" \
        "${SRC_ARGS[@]}" \
        --seed "${SEED}" \
        --num-samples "${NUM_SAMPLES}" \
        --shards "${NUM_GPUS}" \
        ${SHUFFLE_FLAG} \
        --out "${OUT}" >&2
    echo "${OUT}"
}

wait_with_watchdog() {
    local label="$1"
    shift
    local pids=("$@")
    local fail=0
    local last_check=$(date +%s)
    while true; do
        local alive=0
        for pid in "${pids[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                alive=$((alive + 1))
            fi
        done
        local now=$(date +%s)
        if [ $((now - last_check)) -ge "${WATCH_INTERVAL}" ]; then
            echo "[watchdog][${label}] alive=${alive}/${#pids[@]} at $(date)"
            ps -o pid,etime,stat,cmd -p "$(IFS=,; echo "${pids[*]}")" 2>/dev/null || true
            nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
            last_check="${now}"
        fi
        if [ "${alive}" -eq 0 ]; then
            break
        fi
        sleep 15
    done
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            fail=$((fail + 1))
        fi
    done
    return "${fail}"
}

run_case() {
    local LABEL="$1"
    local MODEL_PATH="$2"
    local PHASE1_ENABLE="$3"
    local PHASE1_W="$4"
    local BATCH_MODE="$5"
    local MICRO_BATCH="$6"
    local DECODING_ALGO="${7:-joint_threshold}"
    local THRESHOLD="${8:-${LLADA21_THRESHOLD}}"
    local EDIT_TH="${9:-${LLADA21_EDIT_THRESHOLD}}"
    local MAX_POST_EDIT="${10:-${LLADA21_MAX_POST_EDIT_STEPS}}"
    local PENALTY_LAMBDA="${11:-${LLADA21_PENALTY_LAMBDA}}"
    local OUT_DIR="${RUN_ROOT}/${LABEL}"
    mkdir -p "${OUT_DIR}"
    local START_TIME=$(date +%s)
    local pids=()
    local logs=()

    echo ""
    echo "================================================================================"
    echo "[case] ${LABEL}"
    echo "  model=${MODEL_PATH}"
    echo "  phase1=${PHASE1_ENABLE} W=${PHASE1_W} batch_size=${BATCH_SIZE} decoding=${DECODING_ALGO} threshold=${THRESHOLD} batch_mode=${BATCH_MODE} micro=${MICRO_BATCH}"
    echo "  out=${OUT_DIR}"
    echo "================================================================================"

    local idx=0
    IFS=',' read -ra GPU_LIST <<< "${TEST_GPUS//;/,}"
    for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
        local PHYS_GPU="${GPU_LIST[$SHARD]}"
        if [ -z "${PHYS_GPU}" ]; then
            echo "[ERROR] TEST_GPUS=${TEST_GPUS} does not contain shard ${SHARD}"
            return 1
        fi
        local SHARD_OUT="${OUT_DIR}/shard_${SHARD}"
        local SHARD_INC="${SUBSET_DIR}/shard_${SHARD}"
        local LOG="${SHARD_OUT}/inference.log"
        mkdir -p "${SHARD_OUT}"
        logs+=("${LOG}")
        local PORT=$((MASTER_PORT_BASE + CASE_INDEX * 32 + SHARD))
        CUDA_VISIBLE_DEVICES="${PHYS_GPU}" "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_dinfer_sglang.py" \
            --tasks "${TASK_NAME}" \
            --confirm_run_unsafe_code \
            --model dInfer_eval \
            --batch_size "${BATCH_SIZE}" \
            --model_args model_path="${MODEL_PATH}",gen_length="${LENGTH}",block_length="${BLOCK_LENGTH}",threshold="${THRESHOLD}",edit_threshold="${EDIT_TH}",max_post_edit_steps="${MAX_POST_EDIT}",penalty_lambda="${PENALTY_LAMBDA}",low_threshold=0.0,show_speed=True,save_dir="${SHARD_OUT}",parallel_decoding="${DECODING_ALGO}",cache="${CACHE}",warmup_times=0,use_compile="${USE_COMPILE}",use_cudagraph="${USE_CUDAGRAPH}",tp_size=1,parallel=tp,cont_weight=${CONT_WEIGHT},use_credit=False,prefix_look=0,after_look=0,gpus=0,model_type="${MODEL_TYPE}",use_bd="${USE_BD}",master_port="${PORT}",save_samples="${SAVE_SAMPLES}",phase1_enable="${PHASE1_ENABLE}",phase1_window_size="${PHASE1_W}",phase1_confidence_gated_spawn=False,phase1_spawn_threshold="${FB_JOINT_SPAWN_TH}",phase1_commit_threshold=0,phase1_profile_attention=False,phase1_attention_layers=0,phase1_reference_blocks_path=none,phase1_spawn_signal="${FB_JOINT_SPAWN_SIGNAL}",phase1_joint_batch_mode="${BATCH_MODE}",phase1_joint_micro_batch_size="${MICRO_BATCH}",phase1_joint_max_batch_tokens="${OPT_MAX_BATCH_TOKENS}",phase1_joint_virtual_bucket="${OPT_VIRTUAL_BUCKET}",phase1_record_blocks="${PHASE1_RECORD_BLOCKS}" \
            --output_path "${SHARD_OUT}" \
            --include_path "${SHARD_INC}" \
            --apply_chat_template \
            --seed "${SEED}" \
            > "${LOG}" 2>&1 &
        local pid=$!
        pids+=("${pid}")
        INFERENCE_PIDS+=("${pid}")
        idx=$((idx + 1))
    done

    if ! wait_with_watchdog "${LABEL}" "${pids[@]}"; then
        echo "[case][WARN] ${LABEL} failed. Logs:"
        for log in "${logs[@]}"; do
            echo "---- ${log} ----"
            tail -n 80 "${log}" || true
        done
    fi
    INFERENCE_PIDS=()

    local END_TIME=$(date +%s)
    local ELAPSED=$((END_TIME - START_TIME))
    local MERGED="${OUT_DIR}/merged_predictions.jsonl"
    : > "${MERGED}"
    for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
        local SHARD_PRED="${OUT_DIR}/shard_${SHARD}/rank_0.jsonl"
        if [ -f "${SHARD_PRED}" ]; then
            cat "${SHARD_PRED}" >> "${MERGED}"
        fi
    done

    "${PYTHON_BIN}" "${SCRIPT_DIR}/aggregate_dp8_results.py" \
        --predictions "${MERGED}" \
        --gt-jsonl "${SUBSET_DIR}/full/test.jsonl" \
        --output-summary "${OUT_DIR}/summary.json" \
        --method "${LABEL}" \
        --seed "${SEED}" \
        --spawn "${FB_JOINT_SPAWN_TH}" \
        --commit "0" \
        --elapsed "${ELAPSED}" \
        --num-gpus "${NUM_GPUS}" \
        --val-script "${VAL_SCRIPT}" || true
}

SUBSET_DIR="$(prepare_subset)"
echo "[setup] subset=${SUBSET_DIR}"
echo "[setup] run_root=${RUN_ROOT}"

CASE_INDEX=0
if [[ "${RUN_LLADA20_CASE}" =~ ^([Tt]rue|1|[Yy]es)$ ]]; then
    if swap_to_llada_origin; then
        run_case "LLaDA2.0" "${LLADA20_MODEL_PATH}" \
            "False" "1" "naive" "1" "threshold" "${LLADA20_THRESHOLD}" "0.0" "16" "0"
        restore_decoding || exit 1
    else
        echo "[case][WARN] skipping LLaDA-2.0 because decoding swap failed"
    fi
    CASE_INDEX=$((CASE_INDEX + 1))
fi

if [[ "${RUN_LLADA21_CASE}" =~ ^([Tt]rue|1|[Yy]es)$ ]]; then
    run_case "LLaDA2.1" "${LLADA21_MODEL_PATH}" \
        "False" "1" "naive" "1" "joint_threshold" "${LLADA21_THRESHOLD}" "${LLADA21_EDIT_THRESHOLD}" "${LLADA21_MAX_POST_EDIT_STEPS}" "${LLADA21_PENALTY_LAMBDA}"
    CASE_INDEX=$((CASE_INDEX + 1))
fi

if [[ "${RUN_NAIVE_CASE}" =~ ^([Tt]rue|1|[Yy]es)$ ]]; then
    run_case "FlowBlock-W${FB_JOINT_WINDOW}-sync" \
        "${FLOWBLOCK_MODEL_PATH}" "True" "${FB_JOINT_WINDOW}" "naive" "1" \
        "joint_threshold" "${LLADA21_THRESHOLD}" "${LLADA21_EDIT_THRESHOLD}" "${LLADA21_MAX_POST_EDIT_STEPS}" "${LLADA21_PENALTY_LAMBDA}"
    CASE_INDEX=$((CASE_INDEX + 1))
fi

if [[ "${RUN_VIRTUAL_CASE}" =~ ^([Tt]rue|1|[Yy]es)$ ]]; then
    run_case "FlowBlock-W${FB_JOINT_WINDOW}" \
        "${FLOWBLOCK_MODEL_PATH}" "True" "${FB_JOINT_WINDOW}" "${OPT_BATCH_MODE}" "${OPT_MICRO_BATCH_SIZE}" \
        "joint_threshold" "${LLADA21_THRESHOLD}" "${LLADA21_EDIT_THRESHOLD}" "${LLADA21_MAX_POST_EDIT_STEPS}" "${LLADA21_PENALTY_LAMBDA}"
    CASE_INDEX=$((CASE_INDEX + 1))
fi

echo ""
echo "════════════════════════════════════════════════════════════════════"
echo "  全局汇总 (method comparison)"
echo "════════════════════════════════════════════════════════════════════"

RUN_ROOT_PATH="${RUN_ROOT}" \
GLOBAL_LOG_PATH="${GLOBAL_LOG}" \
"${PYTHON_BIN}" - <<'PY' | tee "${GLOBAL_LOG}"
import collections
import glob
import json
import os
import statistics
import sys

root = os.environ["RUN_ROOT_PATH"]

# Current batch-compare layout is:
#   RUN_ROOT/<method>/summary.json
# Keep seed*/* support as a forward-compatible fallback.
summary_paths = []
summary_paths.extend(glob.glob(os.path.join(root, "*/summary.json")))
summary_paths.extend(glob.glob(os.path.join(root, "seed*/*/summary.json")))
summary_paths = sorted(set(summary_paths))

if not summary_paths:
    print("[WARN] 没找到任何 summary.json")
    sys.exit(0)

groups = collections.defaultdict(list)
for path in summary_paths:
    try:
        with open(path) as f:
            row = json.load(f)
    except Exception as exc:
        print(f"[WARN] failed to read {path}: {exc}")
        continue
    method = row.get("method") or os.path.basename(os.path.dirname(path))
    row["_summary_path"] = path
    groups[method].append(row)

if not groups:
    print("[WARN] summary.json 全部读取失败")
    sys.exit(0)

def values(rows, key):
    return [r.get(key) for r in rows if isinstance(r.get(key), (int, float))]

def mean_std(xs):
    if not xs:
        return None, 0.0
    return float(statistics.mean(xs)), float(statistics.stdev(xs) if len(xs) > 1 else 0.0)

def fmt(xs, width=8, precision=2):
    xs = [x for x in xs if isinstance(x, (int, float))]
    if not xs:
        return "--"
    mean, std = mean_std(xs)
    if len(xs) == 1:
        return f"{mean:{width}.{precision}f}"
    return f"{mean:{width}.{precision}f}±{std:.{precision}f}"

def fmt_int(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    if not xs:
        return "--"
    mean, std = mean_std(xs)
    if len(xs) == 1:
        return f"{mean:.0f}"
    return f"{mean:.0f}±{std:.0f}"

print()
header = (
    f"{'Method':<78} {'n':>3} {'pred/gt':>11} | "
    f"{'Acc(%)':>11} | {'TPS':>11} | {'Lat(s)':>10} | "
    f"{'TPF':>9} | {'GenLen':>9} | {'Wall(s)':>9}"
)
print(header)
print("-" * len(header))

records = []
for method, rows in sorted(groups.items()):
    accs = values(rows, "accuracy")
    tpss = values(rows, "avg_tps")
    lats = values(rows, "avg_request_latency_s")
    tpfs = values(rows, "avg_tpf")
    genlens = values(rows, "avg_gen_length")
    walls = values(rows, "wall_time_s")
    preds = values(rows, "num_predictions")
    gts = values(rows, "num_gt")
    pred_gt = "--"
    if preds and gts:
        pred_gt = f"{sum(int(x) for x in preds)}/{sum(int(x) for x in gts)}"
    elif preds:
        pred_gt = str(sum(int(x) for x in preds))

    print(
        f"{method:<78} {len(rows):>3} {pred_gt:>11} | "
        f"{fmt(accs, 7, 2):>11} | {fmt(tpss, 7, 1):>11} | "
        f"{fmt(lats, 6, 2):>10} | {fmt(tpfs, 6, 2):>9} | "
        f"{fmt(genlens, 6, 1):>9} | {fmt_int(walls):>9}"
    )

    def stats(key):
        xs = values(rows, key)
        m, s = mean_std(xs)
        return m, s

    acc_m, acc_s = stats("accuracy")
    tps_m, tps_s = stats("avg_tps")
    lat_m, lat_s = stats("avg_request_latency_s")
    tpf_m, tpf_s = stats("avg_tpf")
    fps_m, fps_s = stats("avg_fps")
    gen_m, gen_s = stats("avg_gen_length")
    wall_m, wall_s = stats("wall_time_s")

    records.append({
        "method": method,
        "n_runs": len(rows),
        "seeds": sorted({r.get("seed") for r in rows if r.get("seed") is not None}),
        "num_predictions_total": sum(int(x) for x in preds) if preds else 0,
        "num_gt_total": sum(int(x) for x in gts) if gts else 0,
        "accuracy_mean": acc_m,
        "accuracy_std": acc_s,
        "avg_tps_mean": tps_m,
        "avg_tps_std": tps_s,
        "avg_request_latency_s_mean": lat_m,
        "avg_request_latency_s_std": lat_s,
        "avg_tpf_mean": tpf_m,
        "avg_tpf_std": tpf_s,
        "avg_fps_mean": fps_m,
        "avg_fps_std": fps_s,
        "avg_gen_length_mean": gen_m,
        "avg_gen_length_std": gen_s,
        "wall_time_s_mean": wall_m,
        "wall_time_s_std": wall_s,
        "runs": rows,
    })

out_path = os.path.join(root, "global_summary.json")
with open(out_path, "w") as f:
    json.dump(records, f, indent=2)

print(f"\n  saved global_summary.json -> {out_path}")
PY

echo ""
echo "════════════════════════════════════════════════════════════════════"
echo "  Batch compare 完成"
echo "  TASK:           ${TASK}"
echo "  Run root:       ${RUN_ROOT}"
echo "  Global summary: ${GLOBAL_LOG}"
echo "════════════════════════════════════════════════════════════════════"
