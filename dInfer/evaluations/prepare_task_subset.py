"""Generate a seed-shuffled task subset and shard it across N GPUs.

通用版（支持 math + code 双类任务，HF / 本地 jsonl / json-url 三种 loader）。

支持的任务（--task）：
    # math (走 run_math_full_sweep_dp8.sh)
    gsm8k_llada_mini           —— 本地 jsonl (data dir 默认 /root/datasets/gsm8k_hf/main)
    minerva_math_algebra       —— HF EleutherAI/hendrycks_math (algebra) + process_docs
    minerva_math500            —— HF HuggingFaceH4/MATH-500 + process_docs
    asdiv_llada_mini           —— HF EleutherAI/asdiv (validation)

    # code (走 run_code_full_sweep_dp8.sh)
    humaneval_instruct         —— HF openai/openai_humaneval  (include humaneval.yaml)
    humaneval_plus             —— HF evalplus/humanevalplus    (include humaneval.yaml)
    mbpp_sanitized_llada_mini  —— JSON URL (Muennighoff/mbpp sanitized json)
    mbpp_plus                  —— HF evalplus/mbppplus

Code 任务约定 (`keep_process_docs=True`):
  process_docs 不在 prepare 时执行；保留在 shard yaml 中由 lm-eval 自行调用，
  并把对应的 utils.py 复制到 shard 目录以供 ``!function utils.X`` 引用。

Layout produced under ``--out``::

    <out>/full/test.jsonl            # N samples (concat of all shards in shard order)
    <out>/full/train.jsonl           # symlink (only for gsm8k local_jsonl)
    <out>/shard_0/test.jsonl         # samples [0 : N/shards]
    <out>/shard_0/train.jsonl        # symlink (only for gsm8k local_jsonl)
    <out>/shard_0/task.yaml          # lm_eval task yaml pointing at this shard
    <out>/shard_0/utils.py           # task utils (only when yaml uses !function utils.X)
    <out>/shard_1/...
    ...

Sampling rules:
  * ``random.Random(seed).shuffle(indices_of_full_split)`` then take first N.
  * Same SEED -> identical subset across methods.
  * Different SEED -> different subset.
  * --no-shuffle -> 按文件/HF 原始顺序取前 N（等同 lm_eval --limit N）

Usage:
    python prepare_task_subset.py \\
        --task minerva_math500 \\
        --seed 42 --num-samples 200 --shards 8 \\
        --out _dp8_subsets/minerva_math500_seed42_n200
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import shutil
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────────────────────────────────────
# 任务元数据。
#   loader='local_jsonl'  : 从 src 目录读取 test.jsonl (gsm8k 风格)
#   loader='hf'           : 从 HF datasets load_dataset
#   process_docs_module   : 相对脚本目录的 utils.py 路径，会被 import 后调用
#   utils_path            : 需要随 shard yaml 一同复制的 utils.py（用于 !function utils.X 引用）
#   yaml_template         : shard yaml 的基础模板路径
#   task_field_override   : 若不为空，则把生成的 shard yaml 中的 task: ... 替换为它
# ─────────────────────────────────────────────────────────────────────────────
TASK_REGISTRY = {
    # ─── math ───────────────────────────────────────────────────────────
    "gsm8k_llada_mini": {
        "yaml_template": "tasks/gsm8k/gsm8k-llada-mini.yaml",
        "loader": "local_jsonl",
        "default_src": "/root/datasets/gsm8k_hf/main",
        "process_docs_module": None,
        "process_docs_func": None,
        "utils_path": None,
        "task_field_override": None,
    },
    "minerva_math_algebra": {
        "yaml_template": "tasks/math/minerva_math_algebra.yaml",
        "loader": "hf",
        "dataset_path": "EleutherAI/hendrycks_math",
        "dataset_name": "algebra",
        "split": "test",
        "process_docs_module": "tasks/math/utils.py",
        "process_docs_func": "process_docs",
        "utils_path": "tasks/math/utils.py",
        "task_field_override": None,
    },
    "minerva_math500": {
        # 用 algebra.yaml 做基础（minerva_math500.yaml 本来 include 它），
        # 因为 include 在我们改写后无法使用。
        "yaml_template": "tasks/math/minerva_math_algebra.yaml",
        "loader": "hf",
        "dataset_path": "HuggingFaceH4/MATH-500",
        "dataset_name": "default",
        "split": "test",
        "process_docs_module": "tasks/math/utils.py",
        "process_docs_func": "process_docs",
        "utils_path": "tasks/math/utils.py",
        "task_field_override": "minerva_math500",
    },
    "asdiv_llada_mini": {
        "yaml_template": "tasks/asdiv/asdiv_llada_mini.yaml",
        "loader": "hf",
        "dataset_path": "EleutherAI/asdiv",
        "dataset_name": None,
        "split": "validation",
        "process_docs_module": None,
        "process_docs_func": None,
        "utils_path": None,
        "task_field_override": None,
    },
    # ─── code ───────────────────────────────────────────────────────────
    # Code 任务保留 process_docs（keep_process_docs=True），让 lm-eval 在
    # shard 加载时自己调用 utils.process_docs；utils.py 会被复制到 shard
    # 目录以供 ``!function utils.X`` 解析。
    "humaneval_instruct": {
        # child yaml 用 include: humaneval.yaml；prepare 时会把 parent
        # 一并复制到 shard 目录并改写其 dataset/split。
        "yaml_template": "tasks/humaneval/humaneval_instruct.yaml",
        "parent_yaml": "tasks/humaneval/humaneval.yaml",
        "loader": "hf",
        "dataset_path": "openai/openai_humaneval",
        "dataset_name": None,
        "split": "test",
        "process_docs_module": None,
        "process_docs_func": None,
        "utils_path": "tasks/humaneval/utils.py",
        "task_field_override": "humaneval_instruct",
        "keep_process_docs": True,
    },
    "humaneval_plus": {
        "yaml_template": "tasks/humaneval/humaneval_plus.yaml",
        "parent_yaml": "tasks/humaneval/humaneval.yaml",
        "loader": "hf",
        "dataset_path": "evalplus/humanevalplus",
        "dataset_name": None,
        "split": "test",
        "process_docs_module": None,
        "process_docs_func": None,
        "utils_path": "tasks/humaneval/utils.py",
        "task_field_override": "humaneval_plus",
        "keep_process_docs": True,
    },
    "mbpp_sanitized_llada_mini": {
        # 原 yaml 已经是 dataset_path: json + dataset_kwargs.data_files
        # (URL)；prepare 把 data_files 改成 data_dir 指向本地 shard。
        #
        # data_files 在 main() 里通过 _resolve_mbpp_sanitized_data_files()
        # 动态求值，优先级：
        #   1) env MBPP_SANITIZED_JSON 指向的本地 json 文件路径（推荐，离线最稳）
        #   2) ${HF_ENDPOINT}/datasets/Muennighoff/mbpp/.../sanitized-mbpp.json
        #      （走 hf-mirror 等国内镜像，需要 HF_DATASETS_OFFLINE=0 + 联网）
        #   3) 默认 https://huggingface.co/...（原始上游，HF 直连）
        "yaml_template": "tasks/mbpp_sanitized/mbpp_sanitized_llada_mini.yaml",
        "loader": "hf",
        "dataset_path": "json",
        "dataset_name": None,
        "data_files": None,   # 见上：在 main 里动态解析
        "split": "train",     # yaml 里 test_split: train（数据集自身只有 train split）
        "process_docs_module": None,
        "process_docs_func": None,
        "utils_path": "tasks/mbpp_sanitized/utils.py",
        "task_field_override": None,
        "keep_process_docs": True,
    },
    "mbpp_plus": {
        "yaml_template": "tasks/mbpp_sanitized/mbpp_plus.yaml",
        "loader": "hf",
        "dataset_path": "evalplus/mbppplus",
        "dataset_name": None,
        "split": "test",
        "process_docs_module": None,
        "process_docs_func": None,
        "utils_path": "tasks/mbpp_sanitized/utils.py",
        "task_field_override": None,
        "keep_process_docs": True,
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=sorted(TASK_REGISTRY.keys()))
    p.add_argument("--src", default=None,
                   help="for loader=local_jsonl: dir containing test.jsonl + train.jsonl. "
                        "Ignored for hf loader. If empty, uses default_src in registry.")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-samples", type=int, required=True)
    p.add_argument("--shards", type=int, default=8)
    p.add_argument("--out", required=True)
    p.add_argument("--force", action="store_true",
                   help="rebuild even if output already exists")
    shuf = p.add_mutually_exclusive_group()
    shuf.add_argument(
        "--shuffle", dest="shuffle", action="store_true", default=True,
        help="按 seed 洗牌后取前 N（默认；不同 seed 得不同子集）",
    )
    shuf.add_argument(
        "--no-shuffle", dest="shuffle", action="store_false",
        help="按数据集原始顺序取前 N（等同 lm_eval --limit N；"
             "seed 此时不影响子集，只用作进程 RNG）",
    )
    return p.parse_args()


def import_func_from_file(path: str, func_name: str):
    spec = importlib.util.spec_from_file_location("_dyn_task_utils", path)
    mod = importlib.util.module_from_spec(spec)
    # 注入到 sys.modules 才能让 utils.py 里的相对/绝对 import 工作
    sys.modules["_dyn_task_utils"] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, func_name)


def load_samples_local_jsonl(src: str):
    src_test = os.path.join(src, "test.jsonl")
    if not os.path.exists(src_test):
        raise FileNotFoundError(src_test)
    with open(src_test) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_samples_hf(dataset_path: str, dataset_name, split: str, data_files=None):
    from datasets import load_dataset
    kwargs = {"split": split}
    if data_files:
        kwargs["data_files"] = data_files
    if dataset_name:
        kwargs["name"] = dataset_name
    return list(load_dataset(dataset_path, **kwargs))


_MBPP_SANITIZED_PATH_DEFAULT = (
    "datasets/Muennighoff/mbpp/resolve/main/data/sanitized-mbpp.json"
)


def _resolve_mbpp_sanitized_data_files() -> str:
    """Return the URL/path used to load Muennighoff sanitized-mbpp.json.

    Priority:
      1) ``$MBPP_SANITIZED_JSON`` (absolute local path; recommended for
         fully-offline runs after running ``prefetch_code_datasets.sh``).
      2) ``${HF_ENDPOINT}/`` + standard mbpp path (e.g.
         ``https://hf-mirror.com/`` for the public mirror).
      3) ``https://huggingface.co/`` upstream (default).
    """
    local = os.environ.get("MBPP_SANITIZED_JSON")
    if local and os.path.exists(local):
        return local
    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return f"{endpoint}/{_MBPP_SANITIZED_PATH_DEFAULT}"


# Mapping: task name -> env var for offline-friendly local parquet override.
# When the env var points at an existing parquet file, prepare bypasses the
# HF Hub lookup (which 'datasets>=3' refuses to do offline for repos
# containing a loading script even if parquet is cached) by loading directly
# from the parquet file via ``load_dataset('parquet', data_files=...)``.
_LOCAL_PARQUET_OVERRIDES = {
    "humaneval_plus":  "HUMANEVALPLUS_PARQUET",
    "mbpp_plus":       "MBPPPLUS_PARQUET",
}


def _maybe_local_parquet_override(task: str):
    """Return (dataset_path='parquet', data_files=<local path>) tuple iff the
    env override for this task points at an existing file; else None."""
    env_key = _LOCAL_PARQUET_OVERRIDES.get(task)
    if not env_key:
        return None
    path = os.environ.get(env_key)
    if path and os.path.exists(path):
        return ("parquet", path)
    return None


def _rewrite_hf_dataset_block(text: str, shard_data_dir: str, keep_process_docs: bool) -> str:
    """Common rewrite for any HF-loader yaml so that lm-eval loads the local
    shard jsonl instead of going back to HF.

    Steps (all string-level so we keep ``!function`` tags intact)：
        * 去掉 ``include:`` 行（若 caller 通过 parent_yaml 单独展开则这一步是 no-op）
        * ``dataset_path`` 改为 ``json``
        * 删除 ``dataset_name``
        * 删除已有的 ``dataset_kwargs`` 整块（覆盖 data_files: URL 这类情况）
        * 在 ``dataset_path: json`` 后插入 ``dataset_kwargs.data_dir``
        * 可选删除 ``process_docs``（math：prepare 阶段已 apply；code：保留让 lm-eval 自己跑）
        * ``training_split`` 设 null，``validation_split / test_split / fewshot_split`` 映射到 'test'
    """
    new = re.sub(r"^include:.*\n", "", text, flags=re.MULTILINE)
    new = re.sub(r"(?m)^dataset_path:.*$", "dataset_path: json", new, count=1)
    new = re.sub(r"(?m)^dataset_name:.*\n", "", new)
    # 删除整个 dataset_kwargs 块（包含若干缩进行），避免 data_files URL 残留。
    # 关键：用 (?m) 而非 (?ms) —— DOTALL 模式下 .* 会吞掉换行符把后续
    # 所有字段（process_docs / metric_list / ...）都误删。
    # 这里强制每个续行只匹配单行：以 \n 收尾，且行内不含 \n。
    new = re.sub(
        r"(?m)^dataset_kwargs:[ \t]*\n(?:[ \t]+[^\n]*\n)+",
        "",
        new,
    )
    new = re.sub(
        r"(dataset_path: json\n)",
        f"\\1dataset_kwargs:\n  data_dir: {shard_data_dir}\n",
        new,
        count=1,
    )
    if not keep_process_docs:
        new = re.sub(r"(?m)^process_docs:.*\n", "", new)
    new = re.sub(r"(?m)^training_split:.*$", "training_split: null", new, count=1)
    for field in ("validation_split", "test_split", "fewshot_split"):
        if re.search(rf"(?m)^{field}:", new):
            new = re.sub(
                rf"(?m)^{field}:.*$",
                f"{field}: test",
                new,
                count=1,
            )
    return new


def write_shard_yaml(meta, shard_data_dir, dst_path, task_template_path):
    """Generate a shard-specific lm-eval task yaml.

    For local_jsonl tasks (gsm8k): the original yaml already uses
    ``dataset_path: json`` + ``data_dir``, so we just rewrite data_dir.

    For HF tasks the work depends on whether the original yaml uses
    ``include`` (parent/child split):

    * No ``parent_yaml`` (single-file task, e.g. minerva / asdiv / mbpp_plus
      / mbpp_sanitized_llada_mini): rewrite the template in-place via
      :func:`_rewrite_hf_dataset_block`.

    * With ``parent_yaml`` (humaneval_instruct / humaneval_plus): copy the
      parent yaml next to ``task.yaml`` (so the child's ``include:`` keeps
      resolving), apply the dataset rewrite to the parent (where the
      dataset fields actually live), and write the child yaml almost
      verbatim — only overriding the ``task:`` line if needed.

    Code tasks set ``keep_process_docs=True`` so the ``!function utils.X``
    process_docs hook stays in the yaml; :func:`main` then copies the
    matching ``utils.py`` into the shard dir.
    """
    keep_pd = bool(meta.get("keep_process_docs"))
    shard_dir = os.path.dirname(dst_path)

    if meta["loader"] == "local_jsonl":
        with open(task_template_path) as f:
            text = f.read()
        # GSM8K-style: 原 yaml 已经是 dataset_path: json + dataset_kwargs.data_dir
        new_yaml = re.sub(
            r"(data_dir:\s*)\S+",
            lambda m: f"{m.group(1)}{shard_data_dir}",
            text,
            count=1,
        )
        with open(dst_path, "w") as f:
            f.write(new_yaml)
        return

    # ─── HF: include 展开（仅当 meta 指定 parent_yaml 时） ────────────
    if meta.get("parent_yaml"):
        parent_template = os.path.join(SCRIPT_DIR, meta["parent_yaml"])
        parent_basename = os.path.basename(parent_template)
        with open(parent_template) as f:
            parent_text = f.read()
        parent_out = _rewrite_hf_dataset_block(parent_text, shard_data_dir, keep_pd)
        with open(os.path.join(shard_dir, parent_basename), "w") as f:
            f.write(parent_out)

        # child yaml: 保留 child 的 task / doc_to_text 等 override，但要把
        # child 自带的 dataset 相关字段全部剥掉 —— 否则它们会反向覆盖我们
        # 在 parent 里改好的 `dataset_path: json + data_dir`。例：
        #   humaneval_plus.yaml 自己写了 `dataset_path: evalplus/humanevalplus`，
        #   若保留，lm-eval 会试图加载该 HF repo 而忽略我们的 shard parquet。
        # 同时清掉 child 的 process_docs（统一以 parent 的为准，
        # 保证 keep_process_docs 行为一致）。
        with open(task_template_path) as f:
            child_text = f.read()
        # strip dataset_* lines + 整个 dataset_kwargs block + process_docs
        # 同 _rewrite_hf_dataset_block：用 (?m) 而非 (?ms) 避免 .* 吞换行。
        child_text = re.sub(r"(?m)^dataset_path:.*\n", "", child_text)
        child_text = re.sub(r"(?m)^dataset_name:.*\n", "", child_text)
        child_text = re.sub(
            r"(?m)^dataset_kwargs:[ \t]*\n(?:[ \t]+[^\n]*\n)+",
            "",
            child_text,
        )
        if not keep_pd:
            child_text = re.sub(r"(?m)^process_docs:.*\n", "", child_text)
        if meta.get("task_field_override"):
            child_text = re.sub(
                r"(?m)^task:.*$",
                f"task: {meta['task_field_override']}",
                child_text,
                count=1,
            )
        with open(dst_path, "w") as f:
            f.write(child_text)
        return

    # ─── HF: 无 include，直接在模板上改写 ────────────────────────────
    with open(task_template_path) as f:
        text = f.read()
    new_yaml = _rewrite_hf_dataset_block(text, shard_data_dir, keep_pd)
    if meta.get("task_field_override"):
        new_yaml = re.sub(
            r"(?m)^task:.*$",
            f"task: {meta['task_field_override']}",
            new_yaml,
            count=1,
        )
    with open(dst_path, "w") as f:
        f.write(new_yaml)


def main():
    args = parse_args()
    meta = TASK_REGISTRY[args.task]

    # Skip if already exists (idempotent across same seed/N invocations)
    full_test = os.path.join(args.out, "full", "test.jsonl")
    if os.path.exists(full_test) and not args.force:
        n_existing = sum(1 for _ in open(full_test))
        if n_existing == args.num_samples:
            print(f"[prepare] subset already exists at {args.out} "
                  f"(n={n_existing}); skipping")
            return

    # ── 加载原始数据 ────────────────────────────────────────────────────
    src_train = None
    if meta["loader"] == "local_jsonl":
        src = args.src or meta["default_src"]
        all_samples = load_samples_local_jsonl(src)
        train_path = os.path.join(src, "train.jsonl")
        if os.path.exists(train_path):
            src_train = os.path.abspath(train_path)
    else:
        data_files = meta.get("data_files")
        dataset_path = meta["dataset_path"]
        dataset_name = meta.get("dataset_name")
        split = meta["split"]
        # mbpp_sanitized_llada_mini 在 registry 里 data_files=None；运行时
        # 通过 HF_ENDPOINT / MBPP_SANITIZED_JSON 动态求值（详见 registry 注释）。
        if data_files is None and args.task == "mbpp_sanitized_llada_mini":
            data_files = _resolve_mbpp_sanitized_data_files()
            print(f"[prepare] mbpp_sanitized data_files -> {data_files}")
        # For evalplus tasks containing loading scripts in their HF repo,
        # datasets>=3 won't fall back to cached parquet under offline mode.
        # Prefer a local parquet file when its env override is set.
        override = _maybe_local_parquet_override(args.task)
        if override is not None:
            dataset_path, data_files = override
            dataset_name = None
            # 直接加载 parquet 时 datasets 把唯一 split 命名为 'train'，
            # 即便上游 HF dataset 用 'test'。把 split 强制改成 'train'
            # 仅影响下载读取，不影响 lm-eval 端（write_shard_yaml 会把
            # test_split 字段重写为 'test'）。
            print(f"[prepare] {args.task}: loading from local parquet -> {data_files}"
                  f" (split forced to 'train')")
            split = "train"
        all_samples = load_samples_hf(
            dataset_path,
            dataset_name,
            split,
            data_files=data_files,
        )

    # ── process_docs（仅 HF + 需要预处理的任务） ───────────────────────
    if meta.get("process_docs_module"):
        utils_path = os.path.join(SCRIPT_DIR, meta["process_docs_module"])
        process_docs = import_func_from_file(utils_path, meta["process_docs_func"])
        from datasets import Dataset
        ds = Dataset.from_list(all_samples)
        ds = process_docs(ds)
        all_samples = list(ds)

    if args.num_samples > len(all_samples):
        raise ValueError(
            f"--num-samples={args.num_samples} > task '{args.task}' "
            f"available samples ({len(all_samples)})"
        )

    indices = list(range(len(all_samples)))
    if args.shuffle:
        random.Random(args.seed).shuffle(indices)
    selected_idx = indices[:args.num_samples]
    selected = [all_samples[i] for i in selected_idx]

    n = args.num_samples
    s = args.shards
    chunk_sizes = [n // s + (1 if i < n % s else 0) for i in range(s)]
    offsets = [0]
    for c in chunk_sizes:
        offsets.append(offsets[-1] + c)
    assert offsets[-1] == n

    os.makedirs(args.out, exist_ok=True)
    yaml_template_path = os.path.join(SCRIPT_DIR, meta["yaml_template"])

    # ── Full subset (for val script GT + concat-order verification) ─────
    full_dir = os.path.join(args.out, "full")
    os.makedirs(full_dir, exist_ok=True)
    with open(os.path.join(full_dir, "test.jsonl"), "w") as f:
        for sample in selected:
            f.write(json.dumps(sample, ensure_ascii=False, default=str) + "\n")
    if src_train:
        train_link = os.path.join(full_dir, "train.jsonl")
        if not (os.path.exists(train_link) or os.path.islink(train_link)):
            os.symlink(src_train, train_link)

    # ── Per-shard ───────────────────────────────────────────────────────
    summary = []
    for i in range(s):
        shard_dir = os.path.join(args.out, f"shard_{i}")
        os.makedirs(shard_dir, exist_ok=True)

        shard_samples = selected[offsets[i]:offsets[i + 1]]
        with open(os.path.join(shard_dir, "test.jsonl"), "w") as f:
            for sample in shard_samples:
                f.write(json.dumps(sample, ensure_ascii=False, default=str) + "\n")

        if src_train:
            train_link = os.path.join(shard_dir, "train.jsonl")
            if os.path.exists(train_link) or os.path.islink(train_link):
                os.unlink(train_link)
            os.symlink(src_train, train_link)

        # 复制 utils.py 给 yaml 里 !function utils.X 引用使用
        if meta.get("utils_path"):
            shutil.copy(
                os.path.join(SCRIPT_DIR, meta["utils_path"]),
                os.path.join(shard_dir, "utils.py"),
            )

        # 生成 shard yaml
        shard_data_dir = os.path.abspath(shard_dir)
        write_shard_yaml(
            meta,
            shard_data_dir,
            os.path.join(shard_dir, "task.yaml"),
            yaml_template_path,
        )

        summary.append((i, len(shard_samples)))

    mode = "shuffled" if args.shuffle else "sequential (no-shuffle)"
    print(f"[prepare] task={args.task} seed={args.seed} N={args.num_samples} "
          f"shards={s} mode={mode}")
    print(f"  out={args.out}")
    for i, k in summary:
        print(f"  shard_{i}: {k} samples")
    print(f"  full: {n} samples (concatenation of all shards in order)")


if __name__ == "__main__":
    main()
