"""Aggregate pass@1 (and any code-eval metric) from per-shard lm-eval results.

Use case
========
This script is the code-task counterpart of :mod:`val_gsm8k` / :mod:`val_math`
used by ``aggregate_dp8_results.py`` inside ``run_code_full_sweep_dp8.sh``.

Why not re-run code execution
-----------------------------
For code benchmarks (HumanEval / MBPP variants) the per-sample metric
``pass@1`` is computed by HF ``code_eval`` which *executes* model
predictions inside a sandbox. Re-running that aggregation step here would
(a) re-execute every model prediction, (b) be slow, and (c) require keeping
the original task references in sync. Each shard already produced an
lm-eval-harness ``results_*.json`` containing the per-shard pass@1; we
simply load all shard result jsons under the method directory and compute
the sample-count-weighted mean. This is mathematically equivalent to
``code_eval`` over the full subset because ``pass_at_1`` aggregation in
lm-eval is ``mean`` (per-sample 0/1).

CLI surface
-----------
The script reuses the same argument names as ``val_gsm8k.py`` so it can be
dropped into :func:`aggregate_dp8_results.main` via ``--val-script``::

    python val_code.py \\
        --pred-path .../merged_predictions.jsonl \\
        --gt-jsonl-path .../subsets/.../full/test.jsonl \\
        --details-path .../merged_predictions_eval_details.jsonl

Optional knobs
~~~~~~~~~~~~~~
* ``--task``  Force a specific lm-eval task block when results carry more
  than one task. Defaults to env ``CODE_TASK`` then to the first task in
  the result.
* ``--metric-pattern`` Override the regex used to pick a metric from the
  task block (default matches ``pass_at_1`` / ``pass@1`` / ``pass_1``).

Output format mirrors val_gsm8k.py so that aggregate_dp8_results.py can
parse ``Total:``/``Correct:``/``Accuracy:`` lines without changes.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate code-task pass@1 from per-shard lm-eval results.")
    p.add_argument("--pred-path", required=True,
                   help="merged predictions jsonl (only used to locate the method directory, "
                        "i.e. dirname(pred_path) is treated as the per-method root containing shard_*).")
    p.add_argument("--gt-jsonl-path", default=None,
                   help="(unused; accepted for CLI compatibility with val_gsm8k.py)")
    p.add_argument("--details-path", default=None,
                   help="optional per-shard breakdown jsonl.")
    p.add_argument("--task", default=os.environ.get("CODE_TASK", ""),
                   help="lm-eval task name to read inside results.json; "
                        "default = $CODE_TASK or first task in the file.")
    p.add_argument("--metric-pattern",
                   default=r"^(pass_?@?_?1)(,|$)",
                   help="regex (case-insensitive) used to select the metric key inside a task block. "
                        "stderr metrics and 'sample_len' are always filtered out.")
    return p.parse_args()


def find_shard_results(pred_path: str) -> list[tuple[str, str]]:
    """Locate ``shard_*/<run_id>/results_*.json`` (or ``shard_*/results_*.json``)
    under the method dir. Returns list of ``(shard_dir, results_json_path)``
    sorted by shard index when present.
    """
    method_dir = os.path.dirname(os.path.abspath(pred_path))
    shard_dirs = sorted(
        glob.glob(os.path.join(method_dir, "shard_*")),
        key=lambda d: _shard_idx(d),
    )
    out: list[tuple[str, str]] = []
    for sd in shard_dirs:
        if not os.path.isdir(sd):
            continue
        # lm-eval writes to shard_X/<run_id>/results_<ts>.json
        candidates = sorted(glob.glob(os.path.join(sd, "*", "results_*.json")))
        if not candidates:
            # very old layouts dropped it directly under shard_X/
            candidates = sorted(glob.glob(os.path.join(sd, "results_*.json")))
        if candidates:
            # last one wins if multiple runs were retried
            out.append((sd, candidates[-1]))
    return out


def _shard_idx(path: str) -> int:
    m = re.search(r"shard_(\d+)$", path)
    return int(m.group(1)) if m else 0


def pick_metric(task_block: dict, metric_re: re.Pattern) -> tuple[str | None, float | None]:
    """Choose a numeric metric from a task block, preferring pass@1-style keys.

    Falls back to the first numeric, non-stderr field if no pass@1 key is
    present (e.g. tasks reporting only exact_match etc.).
    """
    # primary pass: regex match (pass@1 family)
    for k, v in task_block.items():
        if not isinstance(v, (int, float)):
            continue
        if "stderr" in k.lower():
            continue
        if metric_re.search(k):
            return k, float(v)
    # fallback: any non-stderr numeric metric, skipping bookkeeping fields
    skip = {"sample_len", "samples", "n_samples"}
    for k, v in task_block.items():
        if not isinstance(v, (int, float)):
            continue
        if k in skip or "stderr" in k.lower():
            continue
        return k, float(v)
    return None, None


def main() -> int:
    args = parse_args()
    metric_re = re.compile(args.metric_pattern, re.IGNORECASE)

    shard_results = find_shard_results(args.pred_path)
    if not shard_results:
        method_dir = os.path.dirname(os.path.abspath(args.pred_path))
        print(f"[ERROR] No lm-eval results_*.json found under {method_dir}/shard_*/",
              file=sys.stderr)
        return 1

    total_n = 0
    weighted_metric_sum = 0.0
    chosen_metric_name: str | None = None
    chosen_task_name: str | None = None
    per_shard: list[dict] = []

    for shard_dir, rp in shard_results:
        try:
            data = json.load(open(rp))
        except Exception as exc:
            print(f"[WARN] failed to read {rp}: {exc}", file=sys.stderr)
            continue
        results = data.get("results") or {}
        if not results:
            print(f"[WARN] {rp} has no 'results' section", file=sys.stderr)
            continue
        if args.task and args.task in results:
            task_name = args.task
        else:
            # When --task is empty: pick the first non-grouping task block.
            task_name = next(iter(results.keys()))
        chosen_task_name = chosen_task_name or task_name
        block = results[task_name]
        n = int(block.get("sample_len") or 0)
        m_name, m_val = pick_metric(block, metric_re)
        if m_name is None or n == 0:
            print(f"[WARN] {rp}: no usable metric for task '{task_name}' "
                  f"(sample_len={n})", file=sys.stderr)
            continue
        chosen_metric_name = chosen_metric_name or m_name
        weighted_metric_sum += m_val * n
        total_n += n
        per_shard.append({
            "shard": os.path.basename(shard_dir),
            "results_json": os.path.relpath(rp, os.path.dirname(args.pred_path)),
            "task": task_name,
            "metric": m_name,
            "value": m_val,
            "sample_len": n,
        })

    if total_n == 0:
        print("[ERROR] No valid shard metric to aggregate.", file=sys.stderr)
        return 1

    overall = weighted_metric_sum / total_n
    # lm-eval pass@1 is in [0, 1]; mirror val_gsm8k.py format which prints
    # accuracy as percent and integer correct count.
    correct = int(round(overall * total_n))

    if args.details_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.details_path)), exist_ok=True)
        with open(args.details_path, "w", encoding="utf-8") as f:
            for r in per_shard:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Task: {chosen_task_name}; metric: {chosen_metric_name}")
    print(f"Total: {total_n}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {overall * 100:.4f}%")
    print("Per-shard breakdown:")
    for r in per_shard:
        print(f"  {r['shard']}: n={r['sample_len']:>4d}  "
              f"{r['metric']}={r['value']:.4f}  ({r['results_json']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
