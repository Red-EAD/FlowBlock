#!/bin/bash
###############################################################################
# Loop driver for run_flowblock_joint_batch_compare.sh
#
# 每个组合以 "TASK BLOCK_LENGTH BATCH_SIZE FB_JOINT_SPAWN_TH" 四元组的形式定义，
# 通过环境变量传递给 run_flowblock_joint_batch_compare.sh。
#
# 所有方法（llada20 / llada21 / flowblock-naive / flowblock-virtual）的输出、
# 子集数据、global_summary、loop 控制日志都统一保存到：
#   ${BASE_OUTPUT_DIR}
# 默认 = <SCRIPT_DIR>/benchmark_outputs/Flowblock-llada2.1-batch-test
# 每个 combo 在该目录下生成独立子目录：
#   ${BASE_OUTPUT_DIR}/<task>_bl<block>_bs<batch>_th<spawn>_<TS>/
# loop 控制日志/汇总位于：
#   ${BASE_OUTPUT_DIR}/_loop_logs_<TS>/
#
# 如需增删 batch size、spawn threshold 或其它参数，直接在下方 RUN_COMBOS 中调整即可。
###############################################################################

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_SCRIPT="${SCRIPT_DIR}/run_flowblock_joint_batch_compare.sh"

if [ ! -x "${TARGET_SCRIPT}" ]; then
    if [ -f "${TARGET_SCRIPT}" ]; then
        chmod +x "${TARGET_SCRIPT}" || true
    else
        echo "[ERROR] target script not found: ${TARGET_SCRIPT}"
        exit 1
    fi
fi

# -----------------------------------------------------------------------------
# 进程/端口清理工具 (用于 Ctrl+C 后的残留清理 & 每个 combo 启动前的预清理)
# -----------------------------------------------------------------------------
# 每个 combo 实际占用的端口由 run_flowblock_joint_batch_compare.sh 内部按
# (MASTER_PORT_BASE + CASE_INDEX*32 + SHARD) 计算; eval_dinfer_sglang.py 内部
# 默认端口为 23456. 这里把这些端口都纳入"等待释放"的检测.
MASTER_PORT_BASE="${MASTER_PORT:-29600}"

# 用户可通过 SKIP_PREFLIGHT_CLEANUP=1 关闭"每个 combo 启动前的预清理".
SKIP_PREFLIGHT_CLEANUP="${SKIP_PREFLIGHT_CLEANUP:-0}"
# 等待端口释放时, 单端口最大等待秒数.
PORT_WAIT_TIMEOUT="${PORT_WAIT_TIMEOUT:-25}"

cleanup_inference_processes() {
    local stage_msg="${1:-cleanup}"
    echo "[loop][${stage_msg}] terminating residual inference workers ..."
    pkill -INT  -f eval_dinfer_sglang.py 2>/dev/null || true
    pkill -INT  -f "sglang.srt"          2>/dev/null || true
    pkill -TERM -f eval_dinfer_sglang.py 2>/dev/null || true
    pkill -TERM -f "sglang.srt"          2>/dev/null || true
    sleep 2
    pkill -KILL -f eval_dinfer_sglang.py 2>/dev/null || true
    pkill -KILL -f "sglang.srt"          2>/dev/null || true
    sleep 1
}

# 检测某端口是否可被监听(空闲), 用 python 避免依赖 ss/lsof.
_port_in_use() {
    local port="$1"
    python3 - "$port" <<'PY' 2>/dev/null
import socket, sys
port = int(sys.argv[1])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("127.0.0.1", port))
    s.close()
    sys.exit(0)   # 0 -> 可监听(空闲)
except OSError:
    sys.exit(1)   # 1 -> 已被占用
PY
}

wait_for_ports_free() {
    local ports=("$@")
    local start_ts=$(date +%s)
    local last_print=$start_ts
    while true; do
        local busy=()
        for p in "${ports[@]}"; do
            if ! _port_in_use "${p}"; then
                busy+=("${p}")
            fi
        done
        if [ "${#busy[@]}" -eq 0 ]; then
            return 0
        fi
        local now=$(date +%s)
        if [ $((now - start_ts)) -ge "${PORT_WAIT_TIMEOUT}" ]; then
            echo "[loop][warn] still busy after ${PORT_WAIT_TIMEOUT}s: ${busy[*]}"
            return 1
        fi
        if [ $((now - last_print)) -ge 5 ]; then
            echo "[loop][wait] waiting busy ports: ${busy[*]}"
            last_print=$now
        fi
        sleep 1
    done
}

# 检测一组关键端口: eval_dinfer_sglang 默认 23456 + MASTER_PORT_BASE 前 16 个
_key_ports() {
    echo 23456
    for i in $(seq 0 15); do
        echo "$((MASTER_PORT_BASE + i))"
    done
}

preflight_cleanup() {
    if [ "${SKIP_PREFLIGHT_CLEANUP}" = "1" ]; then
        return 0
    fi
    cleanup_inference_processes "preflight"
    # shellcheck disable=SC2046
    wait_for_ports_free $(_key_ports) || true
}

# loop 自己的 INT/TERM 处理: 第一次 Ctrl+C 给清理机会, 第二次直接退.
_INTERRUPT_COUNT=0
on_loop_interrupt() {
    _INTERRUPT_COUNT=$((_INTERRUPT_COUNT + 1))
    echo ""
    echo "[loop][trap] caught SIGINT/SIGTERM (count=${_INTERRUPT_COUNT})"
    if [ "${_INTERRUPT_COUNT}" -ge 2 ]; then
        echo "[loop][trap] second interrupt, forcing exit ..."
        cleanup_inference_processes "force-exit"
        exit 130
    fi
    cleanup_inference_processes "graceful-exit"
    # shellcheck disable=SC2046
    wait_for_ports_free $(_key_ports) || true
    exit 130
}
trap on_loop_interrupt INT TERM

# 待运行的 (TASK, BLOCK_LENGTH, BATCH_SIZE, FB_JOINT_SPAWN_TH, LENGTH,
# FB_JOINT_WINDOW) 组合，按顺序依次执行。
#   第三列 BATCH_SIZE        若省略，默认采用 DEFAULT_BATCH_SIZE；
#   第四列 FB_JOINT_SPAWN_TH 若省略，默认采用 DEFAULT_FB_JOINT_SPAWN_TH；
#   第五列 LENGTH            若省略，默认采用 DEFAULT_LENGTH (对应被调脚本中的
#                            LENGTH="${LENGTH:-512}", 即 gen_length).
#   第六列 FB_JOINT_WINDOW   若省略，默认采用 DEFAULT_FB_JOINT_WINDOW (对应被调
#                            脚本中的 FB_JOINT_WINDOW="${FB_JOINT_WINDOW:-2}").
DEFAULT_BATCH_SIZE="${DEFAULT_BATCH_SIZE:-1}"
DEFAULT_FB_JOINT_SPAWN_TH="${DEFAULT_FB_JOINT_SPAWN_TH:-0.6}"
DEFAULT_LENGTH="${DEFAULT_LENGTH:-2048}"
DEFAULT_FB_JOINT_WINDOW="${DEFAULT_FB_JOINT_WINDOW:-2}"
RUN_COMBOS=(
    # TASK                     BLOCK BATCH SPAWN_TH LENGTH WINDOW
    "gsm8k_llada_mini           32 4 0.6 2048 2"
    # "minerva_math500          32 4 0.6 2048 2"
    # "humaneval_instruct       32 4 0.8 2048 2"
    # "mbpp_plus                32 4 0.8 2048 2"
)

# 所有方法的结果（包括 4 种 case 子目录、subsets、global_summary 等）
# 都统一保存到 BASE_OUTPUT_DIR 下，可通过环境变量覆盖。
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-${SCRIPT_DIR}/benchmark_outputs/sweep_results}"
mkdir -p "${BASE_OUTPUT_DIR}"

LOOP_TS="$(date +%Y%m%d_%H%M%S)"
LOOP_LOG_DIR="${BASE_OUTPUT_DIR}/_loop_logs_${LOOP_TS}"
mkdir -p "${LOOP_LOG_DIR}"
LOOP_SUMMARY="${LOOP_LOG_DIR}/loop_summary.log"

echo "[loop] target script  : ${TARGET_SCRIPT}"
echo "[loop] base output dir: ${BASE_OUTPUT_DIR}"
echo "[loop] log directory  : ${LOOP_LOG_DIR}"
echo "[loop] summary file   : ${LOOP_SUMMARY}"
echo "[loop] combos:"
for combo in "${RUN_COMBOS[@]}"; do
    echo "         - ${combo}"
done

{
    echo "loop started at $(date)"
    echo "target script  : ${TARGET_SCRIPT}"
    echo "base output dir: ${BASE_OUTPUT_DIR}"
} > "${LOOP_SUMMARY}"

TOTAL_FAIL=0

for combo in "${RUN_COMBOS[@]}"; do
    # 把每行 combo 解析为最多 6 个字段:
    #   TASK / BLOCK_LENGTH / BATCH_SIZE / FB_JOINT_SPAWN_TH / LENGTH / FB_JOINT_WINDOW
    read -r TASK_NAME BLOCK_LEN BATCH_VAL SPAWN_TH GEN_LEN FB_WINDOW _rest <<< "${combo}"
    if [ -z "${TASK_NAME}" ] || [ -z "${BLOCK_LEN}" ]; then
        echo "[loop][WARN] skip malformed combo: '${combo}'"
        continue
    fi
    if [ -z "${BATCH_VAL}" ]; then
        BATCH_VAL="${DEFAULT_BATCH_SIZE}"
    fi
    if [ -z "${SPAWN_TH}" ]; then
        SPAWN_TH="${DEFAULT_FB_JOINT_SPAWN_TH}"
    fi
    if [ -z "${GEN_LEN}" ]; then
        GEN_LEN="${DEFAULT_LENGTH}"
    fi
    if [ -z "${FB_WINDOW}" ]; then
        FB_WINDOW="${DEFAULT_FB_JOINT_WINDOW}"
    fi
    # 把 spawn threshold 中的小数点替换为 'p'，避免在文件名中出现 '.' 干扰
    SPAWN_TH_TAG="${SPAWN_TH//./p}"
    RUN_TAG="${TASK_NAME}_bl${BLOCK_LEN}_bs${BATCH_VAL}_th${SPAWN_TH_TAG}_len${GEN_LEN}_w${FB_WINDOW}"
    RUN_TS="$(date +%Y%m%d_%H%M%S)"
    RUN_LOG="${LOOP_LOG_DIR}/${RUN_TAG}_${RUN_TS}.log"
    # 该 combo 的所有 case 子目录、subsets、global_summary 都会落在 RUN_ROOT 下，
    # 由 run_flowblock_joint_batch_compare.sh 读取 RUN_ROOT 环境变量决定输出位置。
    RUN_ROOT_DIR="${BASE_OUTPUT_DIR}/${RUN_TAG}_${RUN_TS}"
    mkdir -p "${RUN_ROOT_DIR}"

    echo ""
    echo "================================================================================"
    echo "[loop] >>> TASK=${TASK_NAME}  BLOCK_LENGTH=${BLOCK_LEN}  BATCH_SIZE=${BATCH_VAL}  FB_JOINT_SPAWN_TH=${SPAWN_TH}  LENGTH=${GEN_LEN}  FB_JOINT_WINDOW=${FB_WINDOW}"
    echo "[loop] run_root : ${RUN_ROOT_DIR}"
    echo "[loop] log file : ${RUN_LOG}"
    echo "[loop] start at : $(date)"
    echo "================================================================================"

    # 启动前预清理: 杀掉上一轮可能残留的 inference 进程并等待关键端口释放,
    # 避免在 Ctrl+C 之后立刻重跑时撞到 torch.distributed EADDRINUSE.
    preflight_cleanup

    START_TIME=$(date +%s)

    # 用 env -i 隔离循环驱动进程的环境是过度的，这里只显式覆盖关心的几个变量，
    # 让被调用脚本继续读取调用者已经设置的其它配置（如 NUM_GPUS、TEST_GPUS 等）。
    # RUN_ROOT          强制每个 combo 的所有方法结果都落到 BASE_OUTPUT_DIR 下的子目录里.
    # LENGTH            对应被调脚本中的 LENGTH="${LENGTH:-512}", 即生成长度 gen_length.
    # FB_JOINT_WINDOW   对应被调脚本中的 FB_JOINT_WINDOW="${FB_JOINT_WINDOW:-2}".
    TASK="${TASK_NAME}" BLOCK_LENGTH="${BLOCK_LEN}" BATCH_SIZE="${BATCH_VAL}" \
        FB_JOINT_SPAWN_TH="${SPAWN_TH}" \
        LENGTH="${GEN_LEN}" \
        FB_JOINT_WINDOW="${FB_WINDOW}" \
        RUN_ROOT="${RUN_ROOT_DIR}" \
        bash "${TARGET_SCRIPT}" 2>&1 | tee "${RUN_LOG}"
    RUN_STATUS="${PIPESTATUS[0]}"

    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    if [ "${RUN_STATUS}" -eq 0 ]; then
        STATUS_STR="OK"
    else
        STATUS_STR="FAIL(code=${RUN_STATUS})"
        TOTAL_FAIL=$((TOTAL_FAIL + 1))
    fi

    echo "[loop] <<< TASK=${TASK_NAME}  BLOCK_LENGTH=${BLOCK_LEN}  BATCH_SIZE=${BATCH_VAL}  FB_JOINT_SPAWN_TH=${SPAWN_TH}  LENGTH=${GEN_LEN}  FB_JOINT_WINDOW=${FB_WINDOW}  status=${STATUS_STR}  elapsed=${ELAPSED}s"
    printf "%s  TASK=%-24s BLOCK_LENGTH=%-4s BATCH_SIZE=%-4s FB_JOINT_SPAWN_TH=%-5s LENGTH=%-5s FB_JOINT_WINDOW=%-3s  status=%-16s  elapsed=%ss  run_root=%s  log=%s\n" \
        "$(date '+%Y-%m-%d %H:%M:%S')" "${TASK_NAME}" "${BLOCK_LEN}" "${BATCH_VAL}" "${SPAWN_TH}" "${GEN_LEN}" "${FB_WINDOW}" "${STATUS_STR}" "${ELAPSED}" "${RUN_ROOT_DIR}" "${RUN_LOG}" \
        >> "${LOOP_SUMMARY}"
done

echo ""
echo "================================================================================"
echo "[loop] all combos finished. failures=${TOTAL_FAIL}/${#RUN_COMBOS[@]}"
echo "[loop] summary -> ${LOOP_SUMMARY}"
echo "================================================================================"
cat "${LOOP_SUMMARY}"

# ----------------------------------------------------------------------------
# 全局汇总: 跑完后扫描 BASE_OUTPUT_DIR 下所有 combo, 聚合成单个总表.
# aggregate_global_results.py 可独立运行 (python aggregate_global_results.py
# --base-dir <dir>); 这里在 loop 末尾自动跑一次.
# ----------------------------------------------------------------------------
AGGREGATE_SCRIPT="${SCRIPT_DIR}/aggregate_global_results.py"
PYTHON_BIN_AGG="${PYTHON_BIN_AGG:-${PYTHON_BIN:-python3}}"
if [ -f "${AGGREGATE_SCRIPT}" ]; then
    echo ""
    echo "================================================================================"
    echo "[loop] building global summary -> ${BASE_OUTPUT_DIR}/global_summary.{log,json,csv}"
    echo "================================================================================"
    "${PYTHON_BIN_AGG}" "${AGGREGATE_SCRIPT}" \
        --base-dir "${BASE_OUTPUT_DIR}" \
        --out-dir "${BASE_OUTPUT_DIR}" \
        --tag "global_summary" \
        || echo "[loop][WARN] aggregate 失败, 可手动重跑: python ${AGGREGATE_SCRIPT} --base-dir ${BASE_OUTPUT_DIR}"
else
    echo "[loop][WARN] aggregate 脚本不存在: ${AGGREGATE_SCRIPT}; 跳过总表"
fi

exit "${TOTAL_FAIL}"
