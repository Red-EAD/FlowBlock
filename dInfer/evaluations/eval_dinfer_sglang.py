'''
This file is inspired by the code from https://github.com/NVlabs/Fast-dLLM
'''
import accelerate
import torch
import random
import torch.nn.functional as F
from datasets import Dataset
from tqdm import tqdm, trange
import accelerate
import random
import numpy as np
import json
import time
import datasets
import json
import time
import datasets
import os
import gc
from transformers import AutoTokenizer, AutoConfig
import torch.multiprocessing as mp
from multiprocessing import Process
from lm_eval.api.model import LM
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from dinfer.model.modeling_llada2_moe_sglang import LLaDA2SGLangLM
from dinfer.decoding.diffusion_runner import ModelRunner
from dinfer.model import LLaDAMoeModelLM, LLaDAModelLM, LLaDA2MoeModelLM
from dinfer import BlockIteratorFactory, KVCacheFactory
from dinfer import ThresholdParallelDecoder,CreditThresholdParallelDecoder, HierarchyDecoder, BlockWiseDiffusionLLM, IterSmoothDiffusionLLM, VicinityCacheDiffusionLLM, IterSmoothWithVicinityCacheDiffusionLLM, BlockDiffusionLLM, FlowBlockDiffusionLLM, JointThresholdParallelDecoder, JointThresholdBlockDiffusionLLM
try:
    from dinfer.decoding import FlowBlockJointDiffusionLLM
    from dinfer.decoding import flowblock_packed  # noqa: F401  monkey-patches async_packed wavefront onto the class
except ImportError:
    FlowBlockJointDiffusionLLM = None
from sglang.srt.server_args import ServerArgs
from sglang.srt.layers.moe import initialize_moe_config
from dataclasses import dataclass


datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
datasets.config.DOWNLOAD_TIMEOUT = 180 
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


bucket_size = 32
used_buckets = []

def as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() in ("1", "true", "yes", "y")

def parse_int_list(value):
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    return [int(x) for x in str(value).replace(",", ";").split(";") if str(x).strip()]

def load_reference_blocks(path):
    if not path or str(path).lower() == "none":
        return {}
    if not os.path.exists(path):
        print(f"[WARNING] phase1 reference blocks not found: {path}")
        return {}
    refs = {}
    with open(path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            refs[int(item["sample_index"])] = {
                int(block["block_id"]): block for block in item.get("blocks", [])
            }
    return refs

def add_cross_w_drift(trace, sample_index, reference_blocks):
    refs = reference_blocks.get(int(sample_index), {})
    for block in trace.get("blocks", []):
        ref = refs.get(int(block["block_id"]))
        if ref is None:
            block["cross_w_drift"] = None
            continue
        cur_tokens = block.get("committed_tokens", [])
        ref_tokens = ref.get("committed_tokens", [])
        n = min(len(cur_tokens), len(ref_tokens))
        if n == 0:
            block["cross_w_drift"] = 0.0
            continue
        same = sum(1 for a, b in zip(cur_tokens[:n], ref_tokens[:n]) if a == b)
        block["cross_w_drift"] = 1.0 - same / n

def cut_eos(data, eos_id=156892):
    eos_indices = (data[0] == eos_id).nonzero(as_tuple=True)[0]
    if eos_indices.numel() > 0:
        first_eos_idx = eos_indices[0].item()
        return data[:, :first_eos_idx]
    else:
        return data

def _pad_generated_batch(out, batch_rows, target_len, eos_id, device):
    """Normalize dllm.generate output to [batch_rows, target_len].

    TokenArray.get_generated_tokens() trims EOS only when batch_size == 1, while
    batch_size > 1 returns the full rectangular tensor. Virtual batching mixes
    both cases, so the eval loop needs a rectangular output again.
    """
    if out.dim() == 1:
        out = out.unsqueeze(0)
    out = out.to(device)
    if out.shape[0] != batch_rows:
        raise RuntimeError(f"expected {batch_rows} generated rows, got {out.shape[0]}")
    if out.shape[1] < target_len:
        pad = torch.full(
            (out.shape[0], target_len - out.shape[1]),
            eos_id,
            dtype=out.dtype,
            device=device,
        )
        out = torch.cat([out, pad], dim=1)
    elif out.shape[1] > target_len:
        out = out[:, :target_len]
    return out


def _generate_flowblock_joint_micro(dllm, input_ids, gen_length, block_length, eos_id, mode, micro):
    target_len = input_ids.shape[1] + gen_length
    chunks = []
    traces = []
    for start in range(0, input_ids.shape[0], micro):
        end = min(start + micro, input_ids.shape[0])
        sub_input = input_ids[start:end]
        sub_out = dllm.generate(sub_input, gen_length=gen_length, block_length=block_length)
        sub_out = _pad_generated_batch(sub_out, end - start, target_len, eos_id, input_ids.device)
        chunks.append(sub_out)
        for local_idx, trace in enumerate(getattr(dllm, "last_generation_metrics", []) or []):
            item = dict(trace)
            item["batch_mode"] = mode
            item["virtual_batch_size"] = int(input_ids.shape[0])
            item["micro_batch_size"] = int(micro)
            item["micro_batch_start"] = int(start)
            item["micro_batch_rows"] = int(end - start)
            item["sample_offset_in_eval_batch"] = int(start + local_idx)
            traces.append(item)
    if traces:
        dllm.last_generation_metrics = traces
    return torch.cat(chunks, dim=0)


def generate_with_batch_mode(dllm, input_ids, gen_length, block_length, args, eos_id):
    """Run generation with optional FlowBlock-Joint batch optimization.

    Modes:
      * naive/sync: current batch-synchronous FlowBlock-Joint.
      * micro: always split into micro-batches; useful as an OOM escape hatch
        but it sacrifices batch throughput.
      * virtual/optimized/adaptive: keep the fast full-batch path first; if the
        physical batch OOMs, clear cache and fall back to micro-batching. The
        eval loop handles virtual length bucketing before this call.
    """
    mode = str(getattr(args, "phase1_joint_batch_mode", "naive")).lower()
    is_flowblock_joint = bool(args.phase1_enable) and args.parallel_decoding == "joint_threshold"
    # async_packed = Milestone-1 per-sequence packed wavefront. It runs the WHOLE
    # physical batch in one asynchronous wavefront (no micro-split); dllm.generate
    # was routed to flowblock_joint_generate_packed at construction time.
    if (not is_flowblock_joint) or mode in ("", "naive", "sync", "async_packed"):
        out = dllm.generate(input_ids, gen_length=gen_length, block_length=block_length)
        return _pad_generated_batch(out, input_ids.shape[0], input_ids.shape[1] + gen_length, eos_id, input_ids.device)

    if mode not in ("virtual", "micro", "optimized", "adaptive"):
        raise ValueError(
            "phase1_joint_batch_mode must be one of naive|virtual|micro|optimized|adaptive; "
            f"got {mode}"
        )

    micro = max(int(getattr(args, "phase1_joint_micro_batch_size", 1)), 1)
    if mode == "micro":
        return _generate_flowblock_joint_micro(
            dllm, input_ids, gen_length, block_length, eos_id, mode, micro
        )

    max_batch_tokens = int(getattr(args, "phase1_joint_max_batch_tokens", 0) or 0)
    if max_batch_tokens > 0:
        target_total_len = int(input_ids.shape[1] + gen_length)
        # For virtual mode, micro=1 means "auto"; a value >1 caps the planned
        # physical batch. This avoids deliberately probing unsafe full batches.
        configured_cap = int(getattr(args, "phase1_joint_micro_batch_size", 1) or 1)
        micro_cap = input_ids.shape[0] if configured_cap <= 1 else min(configured_cap, input_ids.shape[0])
        planned_micro = max(1, min(micro_cap, max_batch_tokens // max(target_total_len, 1)))
        if planned_micro < input_ids.shape[0]:
            print(
                f"[FlowBlockJointBatch] planned virtual split: B={input_ids.shape[0]} "
                f"target_len={target_total_len} max_batch_tokens={max_batch_tokens} "
                f"micro_batch_size={planned_micro}",
                flush=True,
            )
            return _generate_flowblock_joint_micro(
                dllm, input_ids, gen_length, block_length, eos_id, f"{mode}_planned", planned_micro
            )

    if input_ids.shape[0] <= micro:
        out = dllm.generate(input_ids, gen_length=gen_length, block_length=block_length)
        return _pad_generated_batch(out, input_ids.shape[0], input_ids.shape[1] + gen_length, eos_id, input_ids.device)

    try:
        out = dllm.generate(input_ids, gen_length=gen_length, block_length=block_length)
        out = _pad_generated_batch(out, input_ids.shape[0], input_ids.shape[1] + gen_length, eos_id, input_ids.device)
        for trace in getattr(dllm, "last_generation_metrics", []) or []:
            trace["batch_mode"] = f"{mode}_full"
            trace["micro_batch_size"] = int(micro)
        return out
    except RuntimeError as exc:
        message = str(exc).lower()
        if "out of memory" not in message and "cuda error: out of memory" not in message:
            raise
        print(
            f"[FlowBlockJointBatch] full batch OOM at B={input_ids.shape[0]}; "
            f"falling back to micro_batch_size={micro}",
            flush=True,
        )
        torch.cuda.empty_cache()
        if hasattr(dllm, "last_generation_metrics"):
            dllm.last_generation_metrics = []
        return _generate_flowblock_joint_micro(
            dllm, input_ids, gen_length, block_length, eos_id, f"{mode}_fallback", micro
        )

@ torch.no_grad()
def run_benchmark(world_size, rank, gpu_id, tokenizer, args):
    print('started', world_size, rank, gpu_id)
    torch.cuda.set_device(gpu_id)
    device = torch.device(gpu_id)

    all_input_ids, padded_gen_lens = args.all_input_ids, args.padded_gen_lens

    block_length=args.block_length
    mask_id = 156895
    eos_id = 156892

    from sglang.srt import distributed
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(args.master_port)
    distributed.init_distributed_environment(world_size, rank, 'env://', rank, 'nccl')
    distributed.initialize_model_parallel(args.tp_size, args.tp_size, 1, backend='nccl')
    print("[Loading model]")

    from sglang.srt.layers.dp_attention import initialize_dp_attention
    model_config = AutoConfig.from_pretrained(args.model_name, trust_remote_code=True)
    server_args = ServerArgs(model_path=args.model_name, enable_dp_attention=True, trust_remote_code=True, tp_size=args.tp_size, dp_size = 1, pp_size = 1)
    try:
        from sglang.srt.server_args import set_global_server_args_for_scheduler
    except ImportError:
        pass
    else:
        set_global_server_args_for_scheduler(server_args)
    initialize_dp_attention(
        server_args=server_args,
        model_config=model_config,
    )
    initialize_moe_config(server_args)
    model = LLaDA2SGLangLM(config=model_config, expert_map_path='.').eval()
    torch.set_default_dtype(torch.bfloat16)
    model.load_weights(args.model_name, device=device)
    initialize_moe_config(server_args)

    model = model.to(device)
    input_lengths = [inp.size(-1) for inp in all_input_ids]
    max_length = max(input_lengths)+args.gen_len
    model = ModelRunner(
        model,
        device,
        server_args=server_args,
        max_length=max_length,
        block_length=args.block_length,
        enable_cuda_graph=as_bool(args.use_cudagraph),
        enable_compile=as_bool(args.use_compile),
    )
    
    batch_size = args.batch_size

    if args.parallel_decoding == 'joint_threshold':
        if JointThresholdParallelDecoder is None:
            raise RuntimeError('JointThresholdParallelDecoder is unavailable; make sure dinfer/decoding is not swapped to decoding_llada_origin.')
        decoder = JointThresholdParallelDecoder(
            temperature=0,
            threshold=args.threshold,
            edit_threshold=args.edit_threshold,
            max_post_edit_steps=args.max_post_edit_steps,
            penalty_lambda=args.penalty_lambda,
            mask_id=mask_id,
            eos_id=eos_id,
        )
    elif args.parallel_decoding == 'threshold':
        if args.use_credit:
            decoder = CreditThresholdParallelDecoder(temperature=0, threshold=args.threshold, mask_id=mask_id, eos_id=eos_id)
        else:
            decoder = ThresholdParallelDecoder(temperature=0, threshold=args.threshold, mask_id=mask_id, eos_id=eos_id)

    else:
        decoder = HierarchyDecoder(temperature=0, threshold=args.threshold, low_threshold=args.low_threshold, mask_id=mask_id, eos_id=eos_id)

    use_sw = args.prefix_look > 0 or args.after_look > 0 or args.warmup_times > 0

    if args.cache == 'prefix' or args.cache == 'dual':
        cache_factory=KVCacheFactory(args.cache, is_bd_model=args.use_bd, backend='sglang', max_length=max_length)
        # cache_factory=KVCacheFactory(args.cache, is_bd_model=args.use_bd)

    else:
        cache_factory=None

    if not args.use_bd:
        if args.cont_weight>0:
            if use_sw:
                print("IterSmoothWithVicinityCacheDiffusionLLM")
                dllm = IterSmoothWithVicinityCacheDiffusionLLM(model, decoder, BlockIteratorFactory(start_block_align=True), cache_factory=cache_factory, early_stop=True,
                    cont_weight=args.cont_weight, prefix_look=args.prefix_look, after_look=args.after_look, warmup_steps=args.warmup_times)
            else:
                print("IterSmoothDiffusionLLM")
                dllm = IterSmoothDiffusionLLM(model, decoder, BlockIteratorFactory(start_block_align=True), cache_factory=cache_factory, early_stop=True, cont_weight=args.cont_weight)
        else:
            if use_sw:
                print("VicinityCacheDiffusionLLM")
                dllm = VicinityCacheDiffusionLLM(model, decoder, BlockIteratorFactory(start_block_align=True), cache_factory=cache_factory, early_stop=True,prefix_look=args.prefix_look, after_look=args.after_look, warmup_steps=args.warmup_times)
            else:
                print("BlockWiseDiffusionLLM")
                dllm = BlockWiseDiffusionLLM(model, decoder, BlockIteratorFactory(start_block_align=True), cache_factory=cache_factory, early_stop=True, use_shift=args.use_shift)
    else:
        print("BlockDiffusionLLM")
        if args.phase1_enable and args.parallel_decoding == 'joint_threshold':
            if FlowBlockJointDiffusionLLM is None:
                raise RuntimeError('FlowBlockJointDiffusionLLM is unavailable; check dinfer.decoding exports.')
            print(
                "FlowBlockJointDiffusionLLM",
                "W=", args.phase1_window_size,
                "spawn_signal=", getattr(args, 'phase1_spawn_signal', 'fixed'),
                "spawn_threshold=", args.phase1_spawn_threshold,
                "profile_attention=", args.phase1_profile_attention,
                "batch_mode=", getattr(args, "phase1_joint_batch_mode", "naive"),
                "micro_batch=", getattr(args, "phase1_joint_micro_batch_size", 1),
                "virtual_bucket=", getattr(args, "phase1_joint_virtual_bucket", False),
                "record_blocks=", getattr(args, "phase1_record_blocks", True),
            )
            dllm = FlowBlockJointDiffusionLLM(
                model,
                decoder,
                BlockIteratorFactory(start_block_align=True, use_block_diffusion=True),
                cache_factory=cache_factory,
                early_stop=True,
                maximum_unroll=4,
                expected_tpf=4,
                backend='sglang',
                phase1_window_size=args.phase1_window_size,
                phase1_spawn_signal=getattr(args, 'phase1_spawn_signal', 'fixed'),
                phase1_spawn_threshold=args.phase1_spawn_threshold,
                phase1_profile_attention=args.phase1_profile_attention,
                phase1_attention_layers=parse_int_list(args.phase1_attention_layers),
                phase1_record_blocks=as_bool(getattr(args, "phase1_record_blocks", True)),
            )
            if str(getattr(args, "phase1_joint_batch_mode", "naive")).lower() == "async_packed":
                dllm.generate = dllm.flowblock_joint_generate_packed
                print("[FlowBlockJointBatch] async_packed -> per-sequence packed wavefront", flush=True)
        elif args.phase1_enable:
            print(
                "FlowBlockDiffusionLLM",
                "W=", args.phase1_window_size,
                "gated=", args.phase1_confidence_gated_spawn,
                "profile_attention=", args.phase1_profile_attention,
            )
            dllm = FlowBlockDiffusionLLM(
                model,
                decoder,
                BlockIteratorFactory(start_block_align=True, use_block_diffusion=True),
                cache_factory=cache_factory,
                early_stop=True,
                maximum_unroll=4,
                expected_tpf=4,
                backend='sglang',
                phase1_window_size=args.phase1_window_size,
                phase1_confidence_gated_spawn=args.phase1_confidence_gated_spawn,
                phase1_spawn_threshold=args.phase1_spawn_threshold,
                phase1_commit_threshold=args.phase1_commit_threshold,
                phase1_profile_attention=args.phase1_profile_attention,
                phase1_attention_layers=parse_int_list(args.phase1_attention_layers),
                phase1_da_wave_enabled=args.phase1_da_wave_enabled,
                phase1_da_wave_spawn_low=args.phase1_da_wave_spawn_low,
                phase1_da_wave_spawn_high=args.phase1_da_wave_spawn_high,
                phase1_da_wave_commit_low=args.phase1_da_wave_commit_low,
                phase1_da_wave_commit_high=args.phase1_da_wave_commit_high,
                phase1_da_wave_alpha=args.phase1_da_wave_alpha,
                phase1_da_wave_weight_r=args.phase1_da_wave_weight_r,
                phase1_da_wave_weight_c=args.phase1_da_wave_weight_c,
                phase1_da_wave_weight_g=args.phase1_da_wave_weight_g,
                phase1_da_wave_update_k=args.phase1_da_wave_update_k,
                phase1_da_wave_warmup_steps=args.phase1_da_wave_warmup_steps,
                phase1_da_wave_d_init=args.phase1_da_wave_d_init,
                phase1_da_wave_max_delta_spawn=args.phase1_da_wave_max_delta_spawn,
                phase1_da_wave_max_delta_commit=args.phase1_da_wave_max_delta_commit,
                phase1_da_wave_record_trajectory=args.phase1_da_wave_record_trajectory,
                phase1_da_wave_position_beta=args.phase1_da_wave_position_beta,
                phase1_da_wave_alpha_down=args.phase1_da_wave_alpha_down,
            )
        elif args.parallel_decoding == 'joint_threshold':
            if JointThresholdBlockDiffusionLLM is None:
                raise RuntimeError('JointThresholdBlockDiffusionLLM is unavailable; make sure dinfer/decoding is not swapped to decoding_llada_origin.')
            print(
                "JointThresholdBlockDiffusionLLM",
                "threshold=", args.threshold,
                "edit_threshold=", args.edit_threshold,
                "max_post_edit_steps=", args.max_post_edit_steps,
            )
            dllm = JointThresholdBlockDiffusionLLM(model, decoder, BlockIteratorFactory(start_block_align=True, use_block_diffusion=True), cache_factory=cache_factory, early_stop=True, maximum_unroll=4, expected_tpf=4, backend='sglang')
        else:
            dllm = BlockDiffusionLLM(model, decoder, BlockIteratorFactory(start_block_align=True, use_block_diffusion=True), cache_factory=cache_factory, early_stop=True, maximum_unroll=4, expected_tpf=4, backend='sglang')
        # dllm = BlockDiffusionLLM(model, decoder, BlockIteratorFactory(start_block_align=True), cache_factory=cache_factory, early_stop=True)

    
            
    input_lengths = [inp.size(-1) for inp in all_input_ids]
    phase1_joint_mode = str(getattr(args, "phase1_joint_batch_mode", "naive")).lower()
    use_virtual_length_bucket = (
        bool(args.phase1_enable)
        and args.parallel_decoding == "joint_threshold"
        and phase1_joint_mode in ("virtual", "optimized", "adaptive")
        and as_bool(getattr(args, "phase1_joint_virtual_bucket", False))
        and batch_size > 1
    )
    if use_virtual_length_bucket:
        # Virtual batching keeps the external batch size but forms physical
        # batches from similarly shaped prompts. This reduces FlowBlock-Joint's
        # batch-wide min(acceptance_ratio) and finished.all() stalls.
        sorted_indices = sorted(
            range(len(input_lengths)),
            key=lambda k: (
                input_lengths[k] // block_length,
                padded_gen_lens[k] // block_length,
                input_lengths[k],
                k,
            ),
        )
        if rank == 0:
            print(
                f"[FlowBlockJointBatch] virtual length bucketing enabled "
                f"(B={batch_size}, mode={phase1_joint_mode})",
                flush=True,
            )
    else:
        sorted_indices = list(range(len(input_lengths)))

    sorted_input_ids = [all_input_ids[i] for i in sorted_indices]
    sorted_padded_gen_lens = [padded_gen_lens[i] for i in sorted_indices]
    phase1_traces = []
    reference_blocks = load_reference_blocks(args.phase1_reference_blocks_path) if args.phase1_enable else {}

    for wi in range(1):
        outputs = []
        sample_tpfs = []
        sample_tpss = []
        sample_fpss = []
        total_forward = 0
        if rank==0:
            iterator = trange(0, len(sorted_input_ids), batch_size)
        else:
            iterator = range(0, len(sorted_input_ids), batch_size)
        start = time.time()
        tpfs = []
        tpss = []
        fpss = []
        total_token = 0
        token_numbers = []
        sample_times = []
        total_time = 0
        for i in iterator:   
            input_ids = sorted_input_ids[i:i+batch_size]

            max_length = max(inp.shape[1] for inp in input_ids)
            min_padded_length = max(sorted_padded_gen_lens[i+j] for j in range(len(input_ids)))
            prefill_blocks = max_length // block_length
            prefill_length = prefill_blocks * block_length

            batch_input_ids= torch.zeros((len(input_ids), max_length), dtype=torch.long, device=device).fill_(156895)
            for j in range(len(input_ids)):
                batch_input_ids[j, :input_ids[j].shape[1]] = input_ids[j].to(device)
            input_ids = batch_input_ids
            inner_start = time.time()
            prev_forwards = dllm.num_forwards
            out = generate_with_batch_mode(dllm, input_ids, min_padded_length, block_length, args, eos_id)
            nfe = dllm.num_forwards - prev_forwards
            inner_stop = time.time()
            sample_time = inner_stop - inner_start
            if args.phase1_enable and rank == 0:
                traces = getattr(dllm, "last_generation_metrics", [])
                for j, trace in enumerate(traces[:input_ids.shape[0]]):
                    sorted_sample_index = i + j
                    original_sample_index = sorted_indices[sorted_sample_index]
                    trace = dict(trace)
                    trace["sample_index"] = int(original_sample_index)
                    trace["sorted_sample_index"] = int(sorted_sample_index)
                    trace["nfe"] = int(nfe)
                    add_cross_w_drift(trace, original_sample_index, reference_blocks)
                    phase1_traces.append(trace)
                if hasattr(dllm, "last_generation_metrics"):
                    dllm.last_generation_metrics = []
            for j in range(input_ids.shape[0]):
                outputs.append(out[j].detach().cpu().unsqueeze(0))
            total_forward += nfe
            total_time += sample_time
            batch_token_number = 0
            for j in range(input_ids.shape[0]):
                token_number = int((out[j]!=156892).sum() - sorted_input_ids[i+j].shape[1])
                batch_token_number += token_number
                token_numbers.append(token_number)
                sample_times.append(sample_time)
            effective_batch = max(input_ids.shape[0], 1)
            tpf = batch_token_number / max(nfe, 1) / effective_batch
            tps = batch_token_number / max(sample_time, 1e-12)
            fps = nfe / max(sample_time, 1e-12)
            tpfs.append(tpf)
            tpss.append(tps)
            fpss.append(fps)
            for _ in range(input_ids.shape[0]):
                sample_tpfs.append(tpf)
                sample_tpss.append(tps)
                sample_fpss.append(fps)
            if rank == 0:
                print(f'[iter {i:4d}]nfe={nfe:4d}, token number={batch_token_number:4d}, sample_time={sample_time:2.4f}, fps={fps:4.2f}({np.mean(fpss):4.2f}),tpf={tpf:2.2f}({np.mean(tpfs):4.2f}), tps={tps:4.2f}({np.mean(tpss):4.2f})')
                if wi==0 and i<5:
                    for j in range(min(input_ids.shape[0], 4)):
                        answer = cut_eos(out[j, sorted_input_ids[i+j].shape[1]:].unsqueeze(0))[0]
                        # print(answer)
                        print(f'generated text {j}: {tokenizer.decode(answer, skip_special_tokens=False)}')
            total_token += batch_token_number

            # Keep long full-test runs from retaining generation batch tensors on
            # GPU. Outputs are already copied to CPU above.
            del out
            del input_ids
            del batch_input_ids
            gc.collect()
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

        total_token = total_token

        stop = time.time()


    original_order_outputs = [None] * len(all_input_ids)
    original_order_tpfs = [None] * len(all_input_ids)
    original_order_tpss = [None] * len(all_input_ids)
    original_order_fpss = [None] * len(all_input_ids)
    original_order_token_numbers = [None] * len(all_input_ids)
    original_order_sample_times = [None] * len(all_input_ids)

    for sorted_pos, original_pos in enumerate(sorted_indices):
        original_order_outputs[original_pos] = outputs[sorted_pos]
        original_order_tpfs[original_pos] = sample_tpfs[sorted_pos]
        original_order_tpss[original_pos] = sample_tpss[sorted_pos]
        original_order_fpss[original_pos] = sample_fpss[sorted_pos]
        original_order_token_numbers[original_pos] = token_numbers[sorted_pos]
        original_order_sample_times[original_pos] = sample_times[sorted_pos]

    outputs = original_order_outputs
    token_numbers = original_order_token_numbers
    sample_times = original_order_sample_times
    sample_tpfs = original_order_tpfs
    sample_tpss = original_order_tpss
    sample_fpss = original_order_fpss

    if rank==0:
        answers = []
        for i in trange(len(outputs)):
            out = outputs[i]
            answer = (tokenizer.decode(out[0, all_input_ids[i].shape[1]:], skip_special_tokens=True))
            answers.append(answer)
        print(f'Forward: {total_forward}, Time: {stop-start}, FPS: {np.mean(fpss)}, TPS: {np.mean(tpss)}, TPF: {np.mean(tpfs)}')
        # print(f'Forward: {total_forward}, Time: {stop-start}, FPS: {total_forward/total_time}({np.mean(fpss)}), TPS: {total_token/total_time}({np.mean(tpss)}), TPF: {total_token/total_forward}({np.mean(tpfs)})')
        filename = args.save_path
        with open (filename, 'w') as f:
            for i in range(len(answers)):
                answer = answers[i]
                json.dump({
                    'answer': answer,
                    'generated_length': token_numbers[i],
                    'request_latency_s': sample_times[i],
                    'sample_time': sample_times[i],
                    'tpf': sample_tpfs[i],
                    'tps': sample_tpss[i],
                    'fps': sample_fpss[i],
                }, f)
                f.write('\n')
        with open(args.speed_path, 'a+') as f:
            print( args.config, args.parallel_decoding, args.threshold, args.prefix_look, args.batch_size, args.block_length, total_forward, stop-start, total_token / len(all_input_ids), total_forward/total_time, total_token/total_time, total_token/total_forward, sum(padded_gen_lens)/total_forward, np.mean(fpss), np.mean(tpss), np.mean(tpfs), file=f)
        if args.phase1_enable:
            trace_path = os.path.join(os.path.dirname(args.save_path), "flowblock_blocks_rank_0.jsonl")
            with open(trace_path, "w") as f:
                for item in phase1_traces:
                    json.dump(item, f)
                    f.write("\n")
            print(f"phase1_trace_path: {trace_path}")


@dataclass
class EvalConfig:
    model_name: str = ''
    gpu: str = '0;1;2;3'
    batch_size: int = 1
    gen_len: int = 1024
    prefix_look: int = 0
    after_look: int = 0
    block_length: int = 64
    threshold: float = 0.9
    edit_threshold: float = 0.0
    max_post_edit_steps: int = 16
    penalty_lambda: float = 0.0
    warmup_times: int = 0
    low_threshold: float = 0.3
    cont_weight: float = 0
    parallel_decoding: str = 'threshold'
    use_credit: bool = False
    cache: str = ''
    use_tp: bool = False
    save_path: str = ''
    config: int = 0
    tp_size: int = 1
    port_offset: int = 0
    all_input_ids = None
    padded_gen_lens = None
    use_cudagraph: bool = False
    use_compile: bool = True
    use_bd: bool = False
    use_shift: bool = False
    model_type: str = 'llada'
    vocab_size: int = 156896
    master_port: int = 23456
    batch_size: int = 1
    save_samples: bool = False
    speed_path: str = ''
    phase1_enable: bool = False
    phase1_window_size: int = 1
    phase1_confidence_gated_spawn: bool = False
    phase1_spawn_threshold: float = 0.7
    phase1_commit_threshold: float = 0.9
    phase1_profile_attention: bool = False
    phase1_attention_layers: str = '0;24;55'
    phase1_reference_blocks_path: str = ''
    phase1_spawn_signal: str = 'fixed'  # fixed | acceptance_ratio | max_prob | max_prob_ever (FlowBlockJoint only)
    phase1_joint_batch_mode: str = 'naive'  # naive | virtual/micro/optimized (FlowBlockJoint only)
    phase1_joint_micro_batch_size: int = 1
    phase1_joint_max_batch_tokens: int = 0
    phase1_joint_virtual_bucket: bool = False
    phase1_record_blocks: bool = True
    # DA-Wave (Difficulty-Adaptive Wavefront) -- per-sequence dynamic spawn/commit thresholds.
    phase1_da_wave_enabled: bool = False
    phase1_da_wave_spawn_low: float = 0.40
    phase1_da_wave_spawn_high: float = 0.70
    phase1_da_wave_commit_low: float = 0.70
    phase1_da_wave_commit_high: float = 0.90
    phase1_da_wave_alpha: float = 0.85
    phase1_da_wave_weight_r: float = 0.5
    phase1_da_wave_weight_c: float = 0.3
    phase1_da_wave_weight_g: float = 0.2
    phase1_da_wave_update_k: int = 2
    phase1_da_wave_warmup_steps: int = 4
    phase1_da_wave_d_init: float = 0.3
    phase1_da_wave_max_delta_spawn: float = 0.05
    phase1_da_wave_max_delta_commit: float = 0.03
    phase1_da_wave_record_trajectory: bool = False
    phase1_da_wave_position_beta: float = 0.0
    phase1_da_wave_alpha_down: float = -1.0

def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

@register_model("dInfer_eval")
class DInferEvalHarness(LM):
    def __init__(
        self,
        model_path='',
        device="cuda",
        mask_id=126336,
        eos_id=126081,
        max_length=4096,
        batch_size=2,
        mc_num=128,
        is_check_greedy=True,
        gen_length=1024,
        block_length=1024,
        save_dir=None,
        show_speed=False,
        parallel_decoding="threshold",
        threshold: float=0.9,
        edit_threshold: float=0.0,
        max_post_edit_steps: int=16,
        penalty_lambda: float=0.0,
        cache: str="",
        warmup_times: int=0,
        low_threshold: float=0.3,
        cont_weight: float=0,
        use_credit: bool=False,
        tp_size: int=1,
        parallel = 'dp',
        use_compile = True,
        master_port = 23456,
        use_cudagraph = True,
        gpus = '0;1;2;3',
        use_bd = False,
        prefix_look = 0,
        after_look = 0,
        use_shift = False,
        model_type = 'llada2',
        save_samples = False,
        phase1_enable = False,
        phase1_window_size = 1,
        phase1_confidence_gated_spawn = False,
        phase1_spawn_threshold = 0.7,
        phase1_commit_threshold = 0.9,
        phase1_profile_attention = False,
        phase1_attention_layers = '0;24;55',
        phase1_reference_blocks_path = '',
        phase1_spawn_signal = 'fixed',
        phase1_joint_batch_mode = 'naive',
        phase1_joint_micro_batch_size = 1,
        phase1_joint_max_batch_tokens = 0,
        phase1_joint_virtual_bucket = False,
        phase1_record_blocks = True,
        phase1_da_wave_enabled = False,
        phase1_da_wave_spawn_low = 0.40,
        phase1_da_wave_spawn_high = 0.70,
        phase1_da_wave_commit_low = 0.70,
        phase1_da_wave_commit_high = 0.90,
        phase1_da_wave_alpha = 0.85,
        phase1_da_wave_weight_r = 0.5,
        phase1_da_wave_weight_c = 0.3,
        phase1_da_wave_weight_g = 0.2,
        phase1_da_wave_update_k = 2,
        phase1_da_wave_warmup_steps = 4,
        phase1_da_wave_d_init = 0.3,
        phase1_da_wave_max_delta_spawn = 0.05,
        phase1_da_wave_max_delta_commit = 0.03,
        phase1_da_wave_record_trajectory = False,
        phase1_da_wave_position_beta = 0.0,
        phase1_da_wave_alpha_down = -1.0,
        **kwargs
    ):

        super().__init__()
        
        self.model_path = model_path
        self.mask_id = mask_id
        self.eos_id = eos_id
        self.mc_num = mc_num
        self.batch_size = int(batch_size)
        assert mc_num % self.batch_size == 0
        self.sampling_eps = 0.
        self.max_length = max_length
        self.is_check_greedy = is_check_greedy
        self.gen_length = gen_length
        self.block_length = block_length
        self.save_dir = save_dir
        self.show_speed = show_speed
        self.parallel_decoding = parallel_decoding
        self.threshold = threshold
        self.edit_threshold = float(edit_threshold)
        self.max_post_edit_steps = int(max_post_edit_steps)
        self.penalty_lambda = float(penalty_lambda)
        self.cache = cache
        self.warmup_times = warmup_times
        self.low_threshold = low_threshold
        self.cont_weight = cont_weight
        self.use_credit = use_credit
        self.master_port = master_port
        self.tp_size = tp_size
        self.use_compile = use_compile
        self.parallel = parallel
        self.use_cudagraph = use_cudagraph
        self.gpus = gpus
        self.prefix_look = prefix_look
        self.after_look = after_look
        self.use_bd = use_bd
        self.kwargs = kwargs
        self.use_shift = use_shift
        self.model_type = model_type
        self.save_samples = save_samples
        self.phase1_enable = as_bool(phase1_enable)
        self.phase1_window_size = int(phase1_window_size)
        self.phase1_confidence_gated_spawn = as_bool(phase1_confidence_gated_spawn)
        self.phase1_spawn_threshold = float(phase1_spawn_threshold)
        self.phase1_commit_threshold = float(phase1_commit_threshold)
        self.phase1_profile_attention = as_bool(phase1_profile_attention)
        self.phase1_attention_layers = phase1_attention_layers
        self.phase1_reference_blocks_path = phase1_reference_blocks_path
        self.phase1_spawn_signal = str(phase1_spawn_signal)
        self.phase1_joint_batch_mode = str(phase1_joint_batch_mode)
        self.phase1_joint_micro_batch_size = int(phase1_joint_micro_batch_size)
        self.phase1_joint_max_batch_tokens = int(phase1_joint_max_batch_tokens)
        self.phase1_joint_virtual_bucket = as_bool(phase1_joint_virtual_bucket)
        self.phase1_record_blocks = as_bool(phase1_record_blocks)
        self.phase1_da_wave_enabled = as_bool(phase1_da_wave_enabled)
        self.phase1_da_wave_spawn_low = float(phase1_da_wave_spawn_low)
        self.phase1_da_wave_spawn_high = float(phase1_da_wave_spawn_high)
        self.phase1_da_wave_commit_low = float(phase1_da_wave_commit_low)
        self.phase1_da_wave_commit_high = float(phase1_da_wave_commit_high)
        self.phase1_da_wave_alpha = float(phase1_da_wave_alpha)
        self.phase1_da_wave_weight_r = float(phase1_da_wave_weight_r)
        self.phase1_da_wave_weight_c = float(phase1_da_wave_weight_c)
        self.phase1_da_wave_weight_g = float(phase1_da_wave_weight_g)
        self.phase1_da_wave_update_k = int(phase1_da_wave_update_k)
        self.phase1_da_wave_warmup_steps = int(phase1_da_wave_warmup_steps)
        self.phase1_da_wave_d_init = float(phase1_da_wave_d_init)
        self.phase1_da_wave_max_delta_spawn = float(phase1_da_wave_max_delta_spawn)
        self.phase1_da_wave_max_delta_commit = float(phase1_da_wave_max_delta_commit)
        self.phase1_da_wave_record_trajectory = as_bool(phase1_da_wave_record_trajectory)
        self.phase1_da_wave_position_beta = float(phase1_da_wave_position_beta)
        self.phase1_da_wave_alpha_down = float(phase1_da_wave_alpha_down)

        if self.model_type == 'llada2': 
            self.mask_id = 156895
            self.eos_id = 156892
            self.vocab_size = 156896
            self.is_moe = True
        else:
            raise ValueError('model type not supported')

        accelerator = accelerate.Accelerator()
        if accelerator.num_processes > 1:
            self.accelerator = accelerate.Accelerator()
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self.accelerator = None
        
        model_kwargs = {}
        if self.accelerator is not None:
            model_kwargs.update({'device_map': {'': f'{self.accelerator.device}'}})  
        
            
        if parallel == 'tp':
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        else:
            raise NotImplementedError(parallel)
        
        

    @property
    def rank(self):
        return self._rank
    
    @property
    def world_size(self):
        return self._world_size
    
    @property
    def tokenizer_name(self) -> str:
        return self.model_path
    
    def apply_chat_template(self, chat_history, **kwargs) -> str:
        if "tokenize" not in kwargs:
            kwargs["tokenize"] = False
        return self.tokenizer.apply_chat_template(chat_history, **kwargs)

    def _forward_process(self, batch, prompt_index):
        b, l = batch.shape

        target_len = (l - prompt_index.sum()).item()
        k = torch.randint(1, target_len + 1, (), device=batch.device)

        x = torch.round(torch.linspace(float(k), k + (b - 1) * (target_len / b), steps=b, device=batch.device)).long()
        x = ((x - 1) % target_len) + 1
        assert x.min() >= 1 and x.max() <= target_len

        indices = torch.arange(target_len, device=batch.device).repeat(b, 1)
        is_mask = indices < x.unsqueeze(1)

        for i in range(b):
            is_mask[i] = is_mask[i][torch.randperm(target_len)]

        is_mask = torch.cat((torch.zeros(b, prompt_index.sum(), dtype=torch.bool, device=batch.device), is_mask), dim=1)

        noisy_batch = torch.where(is_mask, self.mask_id, batch)

        return noisy_batch, (x / target_len).unsqueeze(1).repeat(1, l)

    @torch.no_grad()
    def get_logits(self, batch, prompt_index):
        if self.cfg > 0.:
            assert len(prompt_index) == batch.shape[1]
            prompt_index = prompt_index.unsqueeze(0).repeat(batch.shape[0], 1)
            un_batch = batch.clone()
            un_batch[prompt_index] = self.mask_id
            batch = torch.cat([batch, un_batch])

        logits = self.model(batch).logits

        if self.cfg > 0.:
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (self.cfg + 1) * (logits - un_logits)
        return logits[:, :batch.shape[1]]

    @torch.no_grad()
    def get_loglikelihood(self, prefix, target):
        seq = torch.concatenate([prefix, target])[None, :]
        seq = seq.repeat((self.batch_size, 1)).to(self.device)

        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)

        loss_acc = []
        for _ in range(self.mc_num // self.batch_size):
            perturbed_seq, p_mask = self._forward_process(seq, prompt_index)

            mask_indices = perturbed_seq == self.mask_id

            logits = self.get_logits(perturbed_seq, prompt_index)

            loss = F.cross_entropy(logits[mask_indices], seq[mask_indices], reduction='none') / p_mask[mask_indices]
            loss = loss.sum() / self.batch_size
            loss_acc.append(loss.item())

        return - sum(loss_acc) / len(loss_acc)

    @torch.no_grad()
    def suffix_greedy_prediction(self, prefix, target):
        if not self.is_check_greedy:
            return False

        seq = torch.full((1, len(prefix) + len(target)), self.mask_id, device=self.device)
        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)
        prefix, target = prefix.to(self.device), target.to(self.device)
        seq[0, :len(prefix)] = prefix

        for i in range(len(target)):
            mask_index = (seq == self.mask_id)
            logits = self.get_logits(seq, prompt_index)[mask_index]
            x0 = torch.argmax(logits, dim=-1)

            p = torch.softmax(logits.to(torch.float32), dim=-1)
            confidence = torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)).squeeze(dim=-1)
            _, index = torch.sort(confidence, descending=True)
            x0[index[1:]] = self.mask_id
            seq[mask_index] = x0.clone()
        correct = target == seq[0, len(prefix):]
        correct = torch.all(correct)
        return correct

    def _encode_pair(self, context, continuation):
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = self.tokenizer(context + continuation)["input_ids"]
        context_enc = self.tokenizer(context)["input_ids"]

        context_enc_len = len(context_enc)
        continuation_enc = whole_enc[context_enc_len:]

        return context_enc, continuation_enc

    def loglikelihood(self, requests):
        def _tokenize(e):
            prefix, target = self._encode_pair(e["prefix"], e["target"])
            return {
                "prefix_text": e["prefix"],
                "target_text": e["target"],
                "prefix": prefix,
                "target": target,
            }

        ds = []
        ds = [{"prefix": req.args[0], "target": req.args[1]} for req in requests]
        ds = Dataset.from_list(ds)
        ds = ds.map(_tokenize)
        ds = ds.with_format("torch")
        prompt_len = [len(x["prefix"]) + len(x["target"]) for x in ds]

        assert max(prompt_len) <= 4096

        out = []
        with torch.no_grad():
            for elem in tqdm(ds, desc="Computing likelihood..."):
                prefix = elem["prefix"]
                target = elem["target"]

                ll = self.get_loglikelihood(prefix, target)

                is_target_greedy_dec = self.suffix_greedy_prediction(prefix, target)

                out.append((ll, 1.0 if is_target_greedy_dec else 0.0))
        torch.cuda.empty_cache()
        return out

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError
    
    
    def generate_until(self, requests):
        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)
            self.save_path = os.path.join(self.save_dir, f'rank_{self.rank}.jsonl')
            print(f"save_path: {self.save_path}")
            self.speed_path = os.path.join(self.save_dir, f'results.txt')

        

        def get_bucket_length(length):
            bucket_length = bucket_size*(length//bucket_size)
            if bucket_length not in used_buckets:
                used_buckets.append(bucket_length)
            return bucket_length

        def load_inputs(prompts, tokenizer):
            all_input_ids = []
            for id, prompt in enumerate(prompts):
                input_ids = tokenizer(prompt.args[0])['input_ids']
                input_ids = torch.tensor(input_ids).unsqueeze(0)
                all_input_ids.append(input_ids)
            return all_input_ids

        def cal_bucket_len(gen_len, all_input_ids):
            max_prompt_length = 0
            padded_gen_lens = []

            for i in range(len(all_input_ids)):
                input_ids = all_input_ids[i]
                if input_ids.shape[1] > max_prompt_length:
                    max_prompt_length = input_ids.shape[1]
                padded_length = get_bucket_length(input_ids.shape[1]+gen_len)
                padded_gen_lens.append(padded_length - input_ids.shape[1])
            return padded_gen_lens

        all_input_ids = load_inputs(requests, self.tokenizer)
        padded_gen_lens = cal_bucket_len(self.gen_length, all_input_ids)
    
        procs = []
        answers = []
        gpus = [int(gpu) for gpu in str(self.gpus).split(';')]
        args = {"gpu": gpus, "batch_size": self.batch_size, "model_name": self.model_path, "gen_len": self.gen_length, "block_length": self.block_length, "prefix_look": self.prefix_look, "after_look": self.after_look, "warmup_times": self.warmup_times, "low_threshold": self.low_threshold, "threshold": self.threshold, "edit_threshold": self.edit_threshold, "max_post_edit_steps": self.max_post_edit_steps, "penalty_lambda": self.penalty_lambda, "cont_weight": self.cont_weight, "use_credit": self.use_credit, "cache": self.cache, "parallel_decoding": self.parallel_decoding, "tp_size": self.tp_size, "save_path": self.save_path, "use_cudagraph": self.use_cudagraph, "use_compile": self.use_compile,"use_bd": self.use_bd, "use_shift": self.use_shift, "model_type": self.model_type, "vocab_size": self.vocab_size, "batch_size": self.batch_size, "speed_path": self.speed_path, "phase1_enable": self.phase1_enable, "phase1_window_size": self.phase1_window_size, "phase1_confidence_gated_spawn": self.phase1_confidence_gated_spawn, "phase1_spawn_threshold": self.phase1_spawn_threshold, "phase1_commit_threshold": self.phase1_commit_threshold, "phase1_profile_attention": self.phase1_profile_attention, "phase1_attention_layers": self.phase1_attention_layers, "phase1_reference_blocks_path": self.phase1_reference_blocks_path, "phase1_spawn_signal": self.phase1_spawn_signal, "phase1_joint_batch_mode": self.phase1_joint_batch_mode, "phase1_joint_micro_batch_size": self.phase1_joint_micro_batch_size, "phase1_joint_max_batch_tokens": self.phase1_joint_max_batch_tokens, "phase1_joint_virtual_bucket": self.phase1_joint_virtual_bucket, "phase1_record_blocks": self.phase1_record_blocks,
                "phase1_da_wave_enabled": self.phase1_da_wave_enabled,
                "phase1_da_wave_spawn_low": self.phase1_da_wave_spawn_low,
                "phase1_da_wave_spawn_high": self.phase1_da_wave_spawn_high,
                "phase1_da_wave_commit_low": self.phase1_da_wave_commit_low,
                "phase1_da_wave_commit_high": self.phase1_da_wave_commit_high,
                "phase1_da_wave_alpha": self.phase1_da_wave_alpha,
                "phase1_da_wave_weight_r": self.phase1_da_wave_weight_r,
                "phase1_da_wave_weight_c": self.phase1_da_wave_weight_c,
                "phase1_da_wave_weight_g": self.phase1_da_wave_weight_g,
                "phase1_da_wave_update_k": self.phase1_da_wave_update_k,
                "phase1_da_wave_warmup_steps": self.phase1_da_wave_warmup_steps,
                "phase1_da_wave_d_init": self.phase1_da_wave_d_init,
                "phase1_da_wave_max_delta_spawn": self.phase1_da_wave_max_delta_spawn,
                "phase1_da_wave_max_delta_commit": self.phase1_da_wave_max_delta_commit,
                "phase1_da_wave_record_trajectory": self.phase1_da_wave_record_trajectory,
                "phase1_da_wave_position_beta": self.phase1_da_wave_position_beta,
                "phase1_da_wave_alpha_down": self.phase1_da_wave_alpha_down,
        }
        args = EvalConfig(**args)
        args.tp_size = len(gpus)
        args.master_port = self.master_port
        args.use_tp = args.tp_size > 1
        args.port_offset = gpus[0]
        args.all_input_ids = all_input_ids
        args.padded_gen_lens = padded_gen_lens

        if len(gpus) == 1:
            run_benchmark(1, 0, gpus[0], self.tokenizer, args)
        else:
            for i, gpu in enumerate(gpus):
                ctx = mp.get_context('spawn')
                p = ctx.Process(target=run_benchmark, args=(len(gpus), i, gpu, self.tokenizer, args))
                # p.daemon = True
                procs.append(p)
                p.start()
            for p in procs:
                p.join()
        answers = []
        with open(self.save_path, 'r') as f:
            for line in f :
                answers.append(json.loads(line)["answer"])
        # if not self.save_samples is None:
        #     os.remove(self.save_path)
        return answers


if __name__ == "__main__":
    set_seed(1234)
    cli_evaluate()
