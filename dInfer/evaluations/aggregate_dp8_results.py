"""Aggregate per-sample predictions from N parallel shards into a method summary.

Pipeline:
  1. Load merged predictions (concat of all shards' rank_0.jsonl)
  2. Compute aggregate avg metrics from per-sample fields (lat, tpf, tps, fps)
  3. Run val_gsm8k.py to compute accuracy against the full GT subset
  4. Write a single summary.json for this (seed, method)

Used at the end of each method's 8-GPU parallel run by run_gsm8k_full_sweep_dp8.sh.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True,
                   help="merged predictions jsonl (concat of all shard rank_0.jsonl)")
    p.add_argument("--gt-jsonl", required=True,
                   help="full GT subset jsonl (in same order as predictions)")
    p.add_argument("--output-summary", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--spawn", default="")
    p.add_argument("--commit", default="")
    p.add_argument("--elapsed", type=int, default=0,
                   help="wall clock seconds for the parallel method run")
    p.add_argument("--num-gpus", type=int, default=8)
    p.add_argument("--val-script", default=None,
                   help="path to val_gsm8k.py; default = sibling of this script")
    return p.parse_args()


def avg(samples, key):
    vals = [s.get(key) for s in samples
            if isinstance(s.get(key), (int, float))]
    return float(statistics.mean(vals)) if vals else 0.0


def main():
    args = parse_args()

    if not os.path.exists(args.predictions):
        sys.exit(f"[ERROR] predictions not found: {args.predictions}")

    preds = []
    with open(args.predictions) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            preds.append(json.loads(line))

    gts = []
    with open(args.gt_jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                gts.append(json.loads(line))

    if not preds:
        sys.exit(f"[ERROR] empty predictions file: {args.predictions}")

    # Aggregate per-sample metrics
    avg_lat = avg(preds, "request_latency_s")
    avg_tpf = avg(preds, "tpf")
    avg_tps = avg(preds, "tps")
    avg_fps = avg(preds, "fps")
    avg_genlen = avg(preds, "generated_length")

    # Run val_gsm8k.py against the full GT subset
    val_script = args.val_script or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "val_gsm8k.py"
    )
    if not os.path.exists(val_script):
        sys.exit(f"[ERROR] val_gsm8k.py not found: {val_script}")

    details_path = args.predictions.replace(".jsonl", "_eval_details.jsonl")
    val_log = args.predictions.replace(".jsonl", "_accuracy.log")

    proc = subprocess.run(
        [
            sys.executable, val_script,
            "--pred-path", args.predictions,
            "--gt-jsonl-path", args.gt_jsonl,
            "--details-path", details_path,
        ],
        capture_output=True, text=True, timeout=900,
    )

    with open(val_log, "w") as f:
        f.write("STDOUT\n" + proc.stdout + "\nSTDERR\n" + proc.stderr)

    # Parse acc + correct/total from val output. val_gsm8k.py prints e.g.:
    #   Total: 80
    #   Correct: 74
    #   Accuracy: 92.5000%
    acc, correct, total = None, None, len(preds)
    acc_match = re.search(r"Accuracy[:\s]+(\d+\.?\d*)\s*%", proc.stdout)
    if acc_match:
        acc = float(acc_match.group(1))
    total_match = re.search(r"^\s*Total:\s*(\d+)", proc.stdout, re.MULTILINE)
    if total_match:
        total = int(total_match.group(1))
    correct_match = re.search(r"^\s*Correct:\s*(\d+)", proc.stdout, re.MULTILINE)
    if correct_match:
        correct = int(correct_match.group(1))

    summary = {
        "method": args.method,
        "seed": args.seed,
        "spawn_threshold": args.spawn,
        "commit_threshold": args.commit,
        "num_predictions": len(preds),
        "num_gt": len(gts),
        "num_gpus": args.num_gpus,
        "wall_time_s": args.elapsed,
        "avg_request_latency_s": avg_lat,
        "avg_tpf": avg_tpf,
        "avg_tps": avg_tps,
        "avg_fps": avg_fps,
        "avg_gen_length": avg_genlen,
        "accuracy": acc,
        "correct": correct,
        "total": total,
    }

    os.makedirs(os.path.dirname(args.output_summary), exist_ok=True)
    with open(args.output_summary, "w") as f:
        json.dump(summary, f, indent=2)

    acc_str = f"{acc:.2f}%" if acc is not None else "N/A"
    print(
        f"  ✓ {args.method:32s} seed={args.seed} "
        f"acc={acc_str} ({correct}/{total}) "
        f"wall={args.elapsed}s lat={avg_lat:.2f} tps={avg_tps:.1f} tpf={avg_tpf:.2f}"
    )


if __name__ == "__main__":
    main()
