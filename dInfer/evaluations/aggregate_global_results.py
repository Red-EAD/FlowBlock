#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
聚合 run_flowblock_joint_batch_compare_loop.sh 的全部 run_root 结果, 生成
单文件全局汇总 (log + json + csv).

支持两种数据源:
  1) 通过 --manifest 指向 _loop_logs_<TS>/runs_manifest.jsonl. 此时按 manifest
     中每行的 run_root 收集.
  2) 通过 --base-dir 指向 BASE_OUTPUT_DIR (例如
     dInfer/evaluations/benchmark_outputs/Results-new). 此时自动扫描该目录下
     形如 ``<task>_bl<bl>_bs<bs>_th<th>_len<len>_w<w>_<TS>`` 的子目录,
     并从目录名解析参数.

两种来源也可以同时给出: manifest 优先, 不在 manifest 里的目录会被附加进来.

输出文件 (默认到 <base-dir>/, 文件名由 --tag 指定, 默认 global_summary):
  - <tag>.log  : 等宽对齐表格, 便于终端/编辑器查看.
  - <tag>.json : 结构化记录列表, 便于程序读取.
  - <tag>.csv  : 逗号分隔, 便于 Excel/Pandas.

如果同时提供 manifest 且 manifest 所在目录就在 BASE_OUTPUT_DIR 下, 会顺便在
manifest 所在目录写一份相同内容(保持向后兼容).

Examples
--------
# 1) 直接对一个 BASE_OUTPUT_DIR 汇总 (从目录名解析参数, 不依赖 manifest):
python3 aggregate_global_results.py \\
    --base-dir dInfer/evaluations/benchmark_outputs/Results-new

# 2) 同时给 manifest + base-dir, manifest 缺失的目录也会被纳入:
python3 aggregate_global_results.py \\
    --manifest .../Results-new/_loop_logs_20260622_233241/runs_manifest.jsonl \\
    --base-dir .../Results-new
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

# 形如 gsm8k_llada_mini_bl32_bs1_th0p3_len2048_w2_20260623_001934 的目录名解析.
# task 部分允许下划线, 使用非贪婪匹配, 后续锚定参数化的后缀.
RUN_DIR_RE = re.compile(
    r"^(?P<task>.+?)_bl(?P<block_length>\d+)_bs(?P<batch_size>\d+)"
    r"_th(?P<spawn_th>[0-9p]+)_len(?P<length>\d+)_w(?P<window>\d+)"
    r"_(?P<ts>\d{8}_\d{6})$"
)


def _to_float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("inf")


def _spawn_th_str(raw: str) -> str:
    """目录名里 spawn_th 是把 . 替换成了 p, 还原成数字字符串."""
    return raw.replace("p", ".") if raw else raw


def parse_dir_name(dir_name: str) -> Optional[Dict[str, str]]:
    m = RUN_DIR_RE.match(dir_name)
    if not m:
        return None
    g = m.groupdict()
    return {
        "task": g["task"],
        "block_length": g["block_length"],
        "batch_size": g["batch_size"],
        "spawn_th": _spawn_th_str(g["spawn_th"]),
        "length": g["length"],
        "window": g["window"],
        "ts": g["ts"],
    }


def load_manifest(manifest_path: str) -> List[Dict[str, Any]]:
    combos: List[Dict[str, Any]] = []
    if not os.path.isfile(manifest_path):
        print(f"[WARN] manifest 不存在: {manifest_path}")
        return combos
    with open(manifest_path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                combos.append(json.loads(line))
            except Exception as exc:
                print(f"[WARN] manifest 第 {line_no} 行解析失败: {exc}")
    return combos


def discover_run_roots(base_dir: str) -> List[Dict[str, Any]]:
    """扫描 BASE_OUTPUT_DIR 下符合命名规约的子目录, 返回 combo 描述列表."""
    combos: List[Dict[str, Any]] = []
    if not os.path.isdir(base_dir):
        print(f"[WARN] base-dir 不存在: {base_dir}")
        return combos
    for name in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, name)
        if not os.path.isdir(full):
            continue
        if name.startswith("_"):
            continue  # 跳过 _loop_logs_* 等控制目录.
        parsed = parse_dir_name(name)
        if not parsed:
            continue
        parsed["run_root"] = full
        combos.append(parsed)
    return combos


def merge_combos(
    primary: List[Dict[str, Any]],
    extra: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """以 run_root 为键合并两组 combo, primary 优先."""
    seen = {os.path.realpath(c["run_root"]): c for c in primary if c.get("run_root")}
    for c in extra:
        rr = c.get("run_root")
        if not rr:
            continue
        key = os.path.realpath(rr)
        if key not in seen:
            seen[key] = c
    return list(seen.values())


def collect_records(combos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for combo in combos:
        run_root = combo.get("run_root", "")
        if not run_root or not os.path.isdir(run_root):
            print(f"[WARN] run_root 不存在, 跳过: {run_root}")
            continue
        summary_paths = sorted(glob.glob(os.path.join(run_root, "*/summary.json")))
        if not summary_paths:
            print(f"[WARN] {run_root} 下没有 summary.json")
            continue
        for path in summary_paths:
            try:
                with open(path) as f:
                    row = json.load(f)
            except Exception as exc:
                print(f"[WARN] 读取失败 {path}: {exc}")
                continue
            method = row.get("method") or os.path.basename(os.path.dirname(path))
            records.append({
                "task": combo.get("task"),
                "block_length": combo.get("block_length"),
                "batch_size": combo.get("batch_size"),
                "spawn_th": combo.get("spawn_th"),
                "length": combo.get("length"),
                "window": combo.get("window"),
                "method": method,
                "accuracy": row.get("accuracy"),
                "avg_tps": row.get("avg_tps"),
                "avg_request_latency_s": row.get("avg_request_latency_s"),
                "avg_tpf": row.get("avg_tpf"),
                "avg_fps": row.get("avg_fps"),
                "avg_gen_length": row.get("avg_gen_length"),
                "wall_time_s": row.get("wall_time_s"),
                "num_predictions": row.get("num_predictions"),
                "num_gt": row.get("num_gt"),
                "seed": row.get("seed"),
                "run_root": run_root,
                "summary_path": path,
            })
    return records


def sort_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def key(r: Dict[str, Any]) -> Tuple:
        return (
            str(r.get("task")),
            _to_float(r.get("block_length")),
            _to_float(r.get("length")),
            _to_float(r.get("window")),
            _to_float(r.get("batch_size")),
            _to_float(r.get("spawn_th")),
            str(r.get("method")),
        )
    return sorted(records, key=key)


def _fnum(x: Any, width: int, precision: int) -> str:
    if isinstance(x, (int, float)):
        return f"{x:{width}.{precision}f}"
    return f"{'--':>{width}}"


def _fint(x: Any) -> str:
    if isinstance(x, (int, float)):
        return f"{x:.0f}"
    return "--"


def _pred_gt(r: Dict[str, Any]) -> str:
    preds = r.get("num_predictions")
    gts = r.get("num_gt")
    if isinstance(preds, (int, float)) and isinstance(gts, (int, float)):
        return f"{int(preds)}/{int(gts)}"
    if isinstance(preds, (int, float)):
        return str(int(preds))
    return "--"


def render_table(records: List[Dict[str, Any]]) -> str:
    """生成主表 (与历史 global_summary.log 格式保持一致)."""
    lines: List[str] = []
    header = (
        f"{'Task':<26} {'BL':>4} {'BS':>4} {'Th':>5} {'Len':>5} {'W':>3} "
        f"{'Method':<70} {'pred/gt':>11} | "
        f"{'Acc(%)':>8} | {'TPS':>9} | {'Lat(s)':>8} | "
        f"{'TPF':>7} | {'GenLen':>8} | {'Wall(s)':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in records:
        lines.append(
            f"{str(r.get('task')):<26} {str(r.get('block_length')):>4} "
            f"{str(r.get('batch_size')):>4} {str(r.get('spawn_th')):>5} "
            f"{str(r.get('length')):>5} {str(r.get('window')):>3} "
            f"{str(r.get('method')):<70} {_pred_gt(r):>11} | "
            f"{_fnum(r.get('accuracy'), 8, 2)} | {_fnum(r.get('avg_tps'), 9, 1)} | "
            f"{_fnum(r.get('avg_request_latency_s'), 8, 2)} | {_fnum(r.get('avg_tpf'), 7, 2)} | "
            f"{_fnum(r.get('avg_gen_length'), 8, 1)} | {_fint(r.get('wall_time_s')):>8}"
        )
    return "\n".join(lines)


def render_best_per_task(records: List[Dict[str, Any]]) -> str:
    """对每个 task 输出最高 Acc / 最高 TPS 两行, 便于一眼看最优配置."""
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_task.setdefault(str(r.get("task")), []).append(r)

    sections: List[str] = []
    if not by_task:
        return ""
    sections.append("")
    sections.append("=" * 80)
    sections.append("  Best-per-task highlights (single-source max picks)")
    sections.append("=" * 80)

    def fmt(r: Dict[str, Any], tag: str) -> str:
        return (
            f"  [{tag:<7}] task={str(r.get('task')):<24} "
            f"th={str(r.get('spawn_th')):>4} bl={str(r.get('block_length')):>3} "
            f"bs={str(r.get('batch_size')):>3} w={str(r.get('window')):>2} "
            f"len={str(r.get('length')):>5} "
            f"Acc={_fnum(r.get('accuracy'), 6, 2)} "
            f"TPS={_fnum(r.get('avg_tps'), 7, 1)} "
            f"TPF={_fnum(r.get('avg_tpf'), 6, 2)} "
            f"Lat={_fnum(r.get('avg_request_latency_s'), 6, 2)}s "
            f"GenLen={_fnum(r.get('avg_gen_length'), 6, 1)}"
        )

    for task in sorted(by_task.keys()):
        rows = by_task[task]
        rows_with_acc = [r for r in rows if isinstance(r.get("accuracy"), (int, float))]
        rows_with_tps = [r for r in rows if isinstance(r.get("avg_tps"), (int, float))]
        if rows_with_acc:
            best_acc = max(rows_with_acc, key=lambda r: r["accuracy"])
            sections.append(fmt(best_acc, "MaxAcc"))
        if rows_with_tps:
            best_tps = max(rows_with_tps, key=lambda r: r["avg_tps"])
            sections.append(fmt(best_tps, "MaxTPS"))
    return "\n".join(sections)


CSV_FIELDS = [
    "task", "block_length", "batch_size", "spawn_th", "length", "window",
    "method", "num_predictions", "num_gt", "accuracy", "avg_tps",
    "avg_request_latency_s", "avg_tpf", "avg_fps", "avg_gen_length",
    "wall_time_s", "seed", "summary_path",
]


def write_outputs(
    records: List[Dict[str, Any]],
    out_dir: str,
    tag: str,
    table_text: str,
    best_text: str,
) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"{tag}.log")
    json_path = os.path.join(out_dir, f"{tag}.json")
    csv_path = os.path.join(out_dir, f"{tag}.csv")

    with open(log_path, "w") as f:
        f.write(table_text)
        if best_text:
            f.write("\n")
            f.write(best_text)
        f.write(f"\n\n  共汇总 {len(records)} 条方法结果\n")
        f.write(f"  saved {tag}.json -> {json_path}\n")
        f.write(f"  saved {tag}.csv  -> {csv_path}\n")

    with open(json_path, "w") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    return {"log": log_path, "json": json_path, "csv": csv_path}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="", help="runs_manifest.jsonl 路径 (来自 _loop_logs_<TS>/)")
    parser.add_argument("--base-dir", default="", help="BASE_OUTPUT_DIR, 自动扫描子目录作为补充/主源")
    parser.add_argument("--out-dir", default="", help="输出目录, 默认 = base-dir; 若仅给了 manifest 则默认 = manifest 所在目录")
    parser.add_argument("--tag", default="global_summary", help="输出文件名前缀, 默认 global_summary")
    parser.add_argument("--mirror-to-manifest-dir", action="store_true",
                        help="同时把汇总写一份到 manifest 所在目录 (与 loop 脚本里历史行为一致)")
    args = parser.parse_args()

    if not args.manifest and not args.base_dir:
        parser.error("必须至少指定 --manifest 或 --base-dir 之一")

    combos_from_manifest = load_manifest(args.manifest) if args.manifest else []
    combos_from_scan = discover_run_roots(args.base_dir) if args.base_dir else []

    if combos_from_manifest and combos_from_scan:
        combos = merge_combos(combos_from_manifest, combos_from_scan)
        src_desc = f"manifest({len(combos_from_manifest)}) + scan({len(combos_from_scan)}) -> {len(combos)} unique"
    elif combos_from_manifest:
        combos = combos_from_manifest
        src_desc = f"manifest only ({len(combos)})"
    else:
        combos = combos_from_scan
        src_desc = f"scan only ({len(combos)})"

    print(f"[aggregate] data source: {src_desc}")
    if not combos:
        print("[WARN] 没有可汇总的 combo, 退出")
        return 0

    records = collect_records(combos)
    if not records:
        print("[WARN] 没有读取到任何方法的 summary.json")
        return 0

    records = sort_records(records)
    table_text = render_table(records)
    best_text = render_best_per_task(records)
    print()
    print(table_text)
    if best_text:
        print(best_text)
    print(f"\n  共汇总 {len(records)} 条方法结果, 来自 {len(combos)} 个 combo")

    out_dir = args.out_dir
    if not out_dir:
        if args.base_dir:
            out_dir = args.base_dir
        else:
            out_dir = os.path.dirname(os.path.abspath(args.manifest))

    paths = write_outputs(records, out_dir, args.tag, table_text, best_text)
    print(f"  saved {args.tag}.log -> {paths['log']}")
    print(f"  saved {args.tag}.json -> {paths['json']}")
    print(f"  saved {args.tag}.csv  -> {paths['csv']}")

    if args.mirror_to_manifest_dir and args.manifest:
        mdir = os.path.dirname(os.path.abspath(args.manifest))
        if os.path.realpath(mdir) != os.path.realpath(out_dir):
            mpaths = write_outputs(records, mdir, args.tag, table_text, best_text)
            print(f"  mirrored -> {mpaths['log']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
