# -*- coding: utf-8 -*-
"""
FlowBlock-Joint *Asynchronous Per-Sequence Packed Wavefront* (Milestone 1).

This module is an **opt-in, additive** extension of FlowBlockJointDiffusionLLM.
It implements IP1 (per-sequence asynchronous wavefront) + IP2 (packed
block-diagonal wavefront attention) WITHOUT modifying the default
``flowblock_joint_generate`` path, the model, the decoder, or the LLaDA-2.0 /
LLaDA-2.1 baselines.

Activated only when ``phase1_joint_batch_mode == 'async_packed'`` (wired in the
eval harness, which routes ``dllm.generate`` to
``flowblock_joint_generate_packed``).

Key design (see CODE_FRAMEWORK / PAPER_PROPOSAL challenge II):

  * Each sequence b keeps its OWN window pointers (``commit_ptr[b]`` /
    ``right_ptr[b]``) and its OWN per-block state. Sequences advance
    asynchronously; within a sequence commit is strictly in-order.
  * ``local_finished`` (a block's decode_joint ``finished`` flag) is tracked
    separately from ``final_committed`` (commit_ptr crossing the block). Block
    k+1 may reach local_finished early, but is only finally committed after
    block k is committed.
  * One dense forward per step packs all sequences' active windows into a
    ``[B, W*block_length, hidden]`` query tensor. A per-row block-diagonal mask
    restricts every sequence to its own frozen prefix + its own active window
    (no cross-sequence attention). RoPE uses per-row absolute position ids, so
    the same tail-aligned attention kernel stays correct.
  * Per-sequence KV is kept in the shared ``_data`` tensor at absolute
    positions; after each forward the freshly computed window K/V is scattered
    back per row. Committed blocks are therefore frozen with their final-token
    K/V (a block only commits while it is the left-most active block, i.e. it
    attends exactly [committed prefix + itself] -- identical to the naive
    refresh semantics).

Correctness anchors (verified separately):
  * bs=1 packed  ==  bs=1 naive flowblock_joint_generate  (token-exact parity)
  * bs=N packed row b  ==  bs=1 packed row b               (batch-invariance)
"""

import torch

from .generate_uniform import FlowBlockJointDiffusionLLM, _contiguous
from .utils import TokenArray


# ---------------------------------------------------------------------------
# Vectorised joint M2T/T2T decode for one window slot (mirrors
# JointThresholdParallelDecoder.decode_joint, but on *gathered* per-row tokens
# and without the per-row python loop / .item() syncs).
# ---------------------------------------------------------------------------
def _joint_decode_slot_packed(self, block_logits, slot_tokens, prompt_mask,
                              post_edit, finished, active):
    """One joint update for a window slot.

    Args (all batched over B rows, the slot is one block of width ``bl``):
        block_logits : [B, bl, V]
        slot_tokens  : [B, bl]   current tokens at this slot (per-row gathered)
        prompt_mask  : [B, bl]   immutable (prompt) positions in this block
        post_edit    : [B]       post-edit step counters
        finished     : [B]       local_finished flags (sticky)
        active       : [B]       rows for which this slot is a real active block

    Returns new_tokens [B,bl], finished [B], post_edit [B], frontier [B].
    """
    dec = self.decoder
    mask_id = dec.mask_id
    tau_mask = float(dec.threshold)
    tau_edit = float(dec.edit_threshold)
    max_pe = int(dec.max_post_edit_steps)

    used_logits = block_logits
    if dec.penalty_lambda > 0:
        used_logits = block_logits.clone()
        prev_ids = slot_tokens[:, :-1]
        penalty = torch.full((*prev_ids.shape, 1), -dec.penalty_lambda,
                             dtype=used_logits.dtype, device=used_logits.device)
        used_logits[:, 1:, :].scatter_add_(2, prev_ids.unsqueeze(-1), penalty)

    x0, x0_p = dec._top1_and_confidence(used_logits)        # [B,bl], [B,bl]
    B, bl = slot_tokens.shape

    finished = finished.clone()
    post_edit = post_edit.clone()

    mask_index = slot_tokens == mask_id                     # [B,bl]
    has_mask = mask_index.any(dim=1)                        # [B]
    proc = active & (~finished)                             # rows we actually update

    # ---- M2T: unmask masked positions above tau_mask ----
    neg_inf = torch.finfo(x0_p.dtype).min
    confidence = torch.where(mask_index, x0_p, torch.full_like(x0_p, neg_inf))
    mask_transfer = (confidence > tau_mask) & mask_index    # [B,bl]
    # if a row has masks but none cleared the bar, force its single best masked pos
    none_above = has_mask & (~mask_transfer.any(dim=1))     # [B]
    firsthot_best = torch.zeros_like(mask_transfer)
    best_idx = confidence.argmax(dim=1)                     # masked positions only (others -inf)
    firsthot_best[torch.arange(B, device=slot_tokens.device), best_idx] = True
    mask_transfer = mask_transfer | (firsthot_best & none_above.unsqueeze(1))

    # ---- post-edit accounting for mask-free rows ----
    no_mask_proc = proc & (~has_mask)
    post_edit = post_edit + no_mask_proc.to(post_edit.dtype)
    exhausted = no_mask_proc & (post_edit > max_pe)         # [B]

    # ---- T2T: edit revealed (non-prompt) positions ----
    edit_mask = (~mask_index) & (~prompt_mask)
    edit_transfer = (x0_p > tau_edit) & (slot_tokens != x0) & edit_mask   # [B,bl]

    # combine: rows with mask -> M2T|T2T ; mask-free rows -> T2T only
    transfer = torch.where(has_mask.unsqueeze(1), mask_transfer | edit_transfer, edit_transfer)
    transfer = transfer & proc.unsqueeze(1) & (~exhausted.unsqueeze(1))

    any_transfer = transfer.any(dim=1)                      # [B]
    newly_finished = proc & (exhausted | (~any_transfer))
    finished = finished | newly_finished

    new_tokens = slot_tokens.clone()
    new_tokens = torch.where(transfer, x0, new_tokens)

    # ---- spawn frontier signal (per row) ----
    frontier = self._spawn_signal_per_row_packed(x0_p, mask_index, has_mask)
    return new_tokens, finished, post_edit, frontier


def _spawn_signal_per_row_packed(self, x0_p, mask_index, has_mask):
    """Per-row scalar in [0,1] used by the (per-row) spawn gate."""
    sig = self.phase1_spawn_signal
    B = x0_p.shape[0]
    if sig == 'fixed':
        return torch.ones(B, device=x0_p.device)
    if sig == 'acceptance_ratio':
        tau = float(self.decoder.threshold)
        acceptable = ((x0_p >= tau) & mask_index).sum(dim=1).float()
        n_mask = mask_index.sum(dim=1).clamp(min=1).float()
        return acceptable / n_mask
    # 'max_prob' / 'max_prob_ever' : frontmost masked position's confidence
    firsthot = (mask_index.cumsum(dim=1) == 1) & mask_index
    fm = (x0_p * firsthot).sum(dim=1)                       # x0_p at first mask (0 if none)
    no_mask_val = x0_p.min(dim=1).values
    return torch.where(has_mask, fm, no_mask_val)


def _packed_kv_writeback(self, data, present, dst_idx, tail_start, q_len):
    """Scatter the freshly computed window K/V (tail of ``present``) back into
    the persistent cache ``data`` ([L,2,B,H,C,dim]) at per-row abs positions.

    present : flat list [k0, v0, k1, v1, ...], each [B, H, C, dim]
    dst_idx : [B, q_len] absolute cache positions for each row's window
    """
    num_layers = data.shape[0]
    B, H, C, dim = present[0].shape
    idx = dst_idx.view(B, 1, q_len, 1).expand(B, H, q_len, dim)   # [B,H,q_len,dim]
    for l in range(num_layers):
        k_src = present[2 * l][:, :, tail_start:tail_start + q_len, :]
        v_src = present[2 * l + 1][:, :, tail_start:tail_start + q_len, :]
        data[l, 0].scatter_(2, idx, k_src)
        data[l, 1].scatter_(2, idx, v_src)


@torch.no_grad()
def flowblock_joint_generate_packed(self, prompt, gen_length=128, block_length=128):
    """Asynchronous per-sequence packed wavefront generation (Milestone 1)."""
    device = self.model.device
    W = int(self.phase1_window_size)
    bl = int(block_length)
    mask_id = self.decoder.mask_id
    eos_id = self.decoder.eos_id
    spawn_signal = self.phase1_spawn_signal
    spawn_threshold = float(self.phase1_spawn_threshold)

    batch_size = prompt.shape[0]
    prompt_length = prompt.shape[1]
    num_blocks_total = (prompt_length + gen_length + bl - 1) // bl
    total_length = num_blocks_total * bl
    new_gen_length = total_length - prompt_length

    mask_length = (max(self.cache_factory.max_length, prompt_length + gen_length) + bl - 1) // bl * bl
    attn_mask_num_blocks = mask_length // bl
    bd_attn_mask = self._get_bd_attn_mask(batch_size, attn_mask_num_blocks, bl)
    pos_ids = self._get_pos_ids(batch_size, total_length, device)

    x = TokenArray(prompt, new_gen_length, mask_id, eos_id, device)
    it = self.iterator_factory.create(x, bl)
    first_block_start = it._get_first_block_start()
    block_locs = self._make_block_locs(first_block_start, total_length, bl)
    num_blocks = len(block_locs)

    kv_cache = self.cache_factory.create()
    prefill_length = max((first_block_start // bl) * bl, bl)
    self.block_runner.prefill(
        self.model,
        x[:, :prefill_length],
        kv_cache,
        pos_ids[:, :prefill_length],
        bd_attn_mask[:, :prefill_length, :prefill_length],
        self.prefilling_limit,
        bl,
    )

    # Size the cache. Default (legacy): pre-allocate the FULL gen_length up front
    # -> every forward computes QK^T over the whole (mostly-padding) cache, so
    # cost scales with gen_length, not the actual output length. _compact grows
    # the cache incrementally to just past the current window (like the llada21
    # baseline), so cost scales with actual output instead.
    _compact = __import__('os').environ.get("PACKED_FULL_CACHE", "0") != "1"
    if _compact:
        kv_cache.extend_cache(first_block_start + (W + 1) * bl)
    else:
        kv_cache.extend_cache(total_length + W * bl)
    data = kv_cache.past_key_values._data            # [L,2,B,H,C,dim]
    cache_length = data.shape[4]

    embedding_layer = self._get_embedding_layer()
    q_len = W * bl
    arangeq = torch.arange(q_len, device=device)
    arange_bl = torch.arange(bl, device=device)
    rows = torch.arange(batch_size, device=device)
    slot_of_q = (arangeq // bl).view(1, q_len, 1)
    tail_start = cache_length - q_len
    kvpos = torch.arange(cache_length, device=device).view(1, 1, cache_length)
    tail_hi = tail_start + (slot_of_q + 1) * bl          # [1,q_len,1]

    # ---- per-sequence wavefront state ----
    commit_ptr = torch.zeros(batch_size, dtype=torch.long, device=device)   # next block to FINAL-commit
    right_ptr = torch.zeros(batch_size, dtype=torch.long, device=device)    # one-past last spawned
    done = torch.zeros(batch_size, dtype=torch.bool, device=device)
    # per (block, row)
    blk_finished = torch.zeros(num_blocks, batch_size, dtype=torch.bool, device=device)   # local_finished
    blk_post_edit = torch.zeros(num_blocks, batch_size, dtype=torch.long, device=device)
    blk_steps = torch.zeros(num_blocks, batch_size, dtype=torch.long, device=device)
    blk_frontier = torch.zeros(num_blocks, batch_size, dtype=torch.float32, device=device)
    prompt_mask_all = torch.zeros(num_blocks, batch_size, bl, dtype=torch.bool, device=device)
    for g, loc in enumerate(block_locs):
        prompt_mask_all[g] = (x[:, loc.start:loc.end] != mask_id)

    max_block_steps = bl + int(self.decoder.max_post_edit_steps) + 1

    def spawn_all():
        # per-row spawn until window full / gate defers (vectorised over rows is
        # awkward because of the per-row while; B is small so loop rows).
        cp = commit_ptr.tolist()
        rp = right_ptr.tolist()
        dn = done.tolist()
        for b in range(batch_size):
            if dn[b]:
                continue
            while (rp[b] - cp[b] < W) and (rp[b] < num_blocks):
                if rp[b] > cp[b] and spawn_signal != 'fixed':
                    rightmost = rp[b] - 1
                    if float(blk_frontier[rightmost, b].item()) < spawn_threshold:
                        break
                rp[b] += 1
        right_ptr.copy_(torch.tensor(rp, dtype=torch.long, device=device))

    spawn_all()

    start_forwards = self.diff_iteration.num_forwards
    self.diff_iteration.iter_no = 0
    step = 0
    max_total_steps = num_blocks * max_block_steps + 16

    while (not bool(done.all().item())) and step < max_total_steps:
        step += 1
        o_blk = commit_ptr.clamp(max=num_blocks - 1)                 # [B]
        o_start = first_block_start + o_blk * bl                     # [B] abs window start

        if _compact:
            # grow the cache just enough to cover the furthest active window;
            # keeps QK^T cost ~ current decode position instead of gen_length.
            kv_cache.extend_cache(int(o_start.max().item()) + (W + 1) * bl)
            data = kv_cache.past_key_values._data
            if data.shape[4] != cache_length:
                cache_length = data.shape[4]
                tail_start = cache_length - q_len
                kvpos = torch.arange(cache_length, device=device).view(1, 1, cache_length)
                tail_hi = tail_start + (slot_of_q + 1) * bl

        # ---- gather per-row window query tokens / positions ----
        seq_idx = (o_start.unsqueeze(1) + arangeq.unsqueeze(0)).clamp(max=total_length - 1)   # [B,q_len]
        q_tokens = torch.gather(x.data, 1, seq_idx)                  # [B,q_len]
        position_ids = seq_idx                                       # absolute positions
        embeds = embedding_layer(q_tokens)                          # [B,q_len,hid]

        # ---- per-row block-diagonal mask [B,q_len,cache_length] ----
        ob = o_start.view(batch_size, 1, 1)
        prefix_mask = kvpos < ob                                     # own committed prefix [0,o_b)
        tail_mask = (kvpos >= tail_start) & (kvpos < tail_hi)        # own window, block-causal
        attn_mask = prefix_mask | tail_mask

        output = self.model(
            None,
            inputs_embeds=_contiguous(embeds),
            position_ids=_contiguous(position_ids),
            use_cache=True,
            past_key_values=kv_cache.past_key_values,
            attention_mask=attn_mask,
            replace_position=(0, 0),
        )
        logits = output.logits                                      # [B,q_len,V]
        present = output.past_key_values                            # flat list, each [B,H,C,dim]
        self.diff_iteration.num_forwards += 1
        self.diff_iteration.iter_no += 1

        # ---- persist window K/V per row (committed prefix becomes frozen) ----
        dst_idx = (o_start.unsqueeze(1) + arangeq.unsqueeze(0)).clamp(max=cache_length - 1)
        self._packed_kv_writeback(data, present, dst_idx, tail_start, q_len)

        # ---- joint decode each window slot (per-row block differs by slot) ----
        active_count = (right_ptr - commit_ptr)                     # [B] active blocks in window
        for s in range(W):
            active_s = (~done) & (s < active_count)                 # [B]
            if not bool(active_s.any().item()):
                continue
            g_s = (commit_ptr + s).clamp(max=num_blocks - 1)        # [B] global block idx
            block_logits = logits[:, s * bl:(s + 1) * bl, :]
            slot_tokens = q_tokens[:, s * bl:(s + 1) * bl]
            pm = prompt_mask_all[g_s, rows]                         # [B,bl]
            fin = blk_finished[g_s, rows]                           # [B]
            pe = blk_post_edit[g_s, rows]                           # [B]

            new_tokens, fin2, pe2, frontier = self._joint_decode_slot_packed(
                block_logits, slot_tokens, pm, pe, fin, active_s)

            # scatter updated tokens back to x at per-row abs positions (active rows only)
            slot_pos = (o_start.unsqueeze(1) + s * bl + arange_bl.unsqueeze(0)).clamp(max=total_length - 1)
            cur = torch.gather(x.data, 1, slot_pos)
            merged = torch.where(active_s.unsqueeze(1), new_tokens, cur)
            x.data.scatter_(1, slot_pos, merged)

            # commit per-row block state (active rows only)
            gg = g_s[active_s]
            rr = rows[active_s]
            blk_steps[gg, rr] = blk_steps[gg, rr] + 1
            over = blk_steps[gg, rr] >= max_block_steps
            blk_finished[gg, rr] = fin2[active_s] | over
            blk_post_edit[gg, rr] = pe2[active_s]
            blk_frontier[gg, rr] = frontier[active_s].to(torch.float32)

        # ---- per-row in-order final commit + EOS early stop ----
        fin_list = blk_finished
        cp = commit_ptr.tolist()
        dn = done.tolist()
        changed = False
        for b in range(batch_size):
            if dn[b]:
                continue
            while cp[b] < num_blocks and bool(fin_list[cp[b], b].item()):
                loc = block_locs[cp[b]]
                has_eos = bool((x.data[b, loc.start:loc.end] == eos_id).any().item())
                cp[b] += 1
                changed = True
                if self.early_stop and has_eos:
                    x.data[b, loc.end:] = eos_id
                    dn[b] = True
                    break
                if cp[b] >= num_blocks:
                    dn[b] = True
                    break
        if changed:
            commit_ptr.copy_(torch.tensor(cp, dtype=torch.long, device=device))
            done.copy_(torch.tensor(dn, dtype=torch.bool, device=device))

        # ---- per-row spawn ----
        spawn_all()

    total_forwards = self.diff_iteration.num_forwards - start_forwards
    generated_tokens = int((x.data[0] != eos_id).sum().item() - prompt_length)
    self.last_generation_metrics = [{
        "mode": "flowblock_joint_packed",
        "window_size": int(W),
        "spawn_signal": spawn_signal,
        "spawn_threshold": float(spawn_threshold),
        "block_length": int(bl),
        "total_forward_calls": int(total_forwards),
        "generated_tokens": int(max(generated_tokens, 0)),
        "tpf_system": float(max(generated_tokens, 0) / total_forwards) if total_forwards > 0 else 0.0,
        "steps": int(step),
        "blocks": [],
        "attention_entropy": [],
    }]
    return x.get_generated_tokens()


# ---------------------------------------------------------------------------
# Monkey-patch onto the class (additive; default path untouched).
# ---------------------------------------------------------------------------
FlowBlockJointDiffusionLLM.flowblock_joint_generate_packed = flowblock_joint_generate_packed
FlowBlockJointDiffusionLLM._joint_decode_slot_packed = _joint_decode_slot_packed
FlowBlockJointDiffusionLLM._spawn_signal_per_row_packed = _spawn_signal_per_row_packed
FlowBlockJointDiffusionLLM._packed_kv_writeback = _packed_kv_writeback
