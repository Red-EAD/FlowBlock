import torch
import numpy as np
import logging
import math

from transformers.models.layoutlmv2.modeling_layoutlmv2 import relative_position_bucket

from .utils import TokenArray, DistAlignedTokenArray, gather_sequence_block
from .utils import calculate_op_num, BlockLoc

logger = logging.getLogger(__name__)


def _contiguous(x: torch.Tensor):
    return x if x.is_contiguous() else x.contiguous()


def _device_key(device):
    dev = torch.device(device)
    return dev.type, dev.index


def align_exp2(x: torch.Tensor):
    assert x.ndim == 0 and x.item() >= 0
    shift = 0 if x == 0 else int(torch.floor(torch.log2(x.to(torch.float64)))) + 1
    return 1 << shift


class FlowBlockAttentionProfiler:
    """Collect coarse attention entropy for FlowBlock Phase 1 profiling."""
    def __init__(self, layer_ids, block_length):
        self.layer_ids = set(int(x) for x in layer_ids)
        self.block_length = int(block_length)
        self.records = []
        self._context = None

    def begin_step(self, active_left, active_right, x_data, mask_id, forward_left=None):
        active_left = int(active_left)
        active_right = int(active_right)
        forward_left = active_left if forward_left is None else int(forward_left)
        active_tokens = x_data[:, active_left:active_right]
        active_mask = active_tokens == mask_id

        q_positions = torch.arange(forward_left, active_right, device=x_data.device)
        if active_right - active_left > self.block_length:
            q_select = q_positions >= active_left + self.block_length
        else:
            q_select = q_positions >= active_left
        if not q_select.any():
            q_select = q_positions >= active_left

        self._context = {
            "forward_left": forward_left,
            "active_left": active_left,
            "active_right": active_right,
            "q_select": q_select,
            "active_mask": active_mask[0].detach().clone(),
        }

    def record(self, layer_id, q, k, attention_mask):
        if layer_id not in self.layer_ids or self._context is None:
            return
        with torch.no_grad():
            q_select = self._context["q_select"]
            if q_select.numel() != q.shape[2]:
                return
            q_sub = q[:1, :, q_select, :].detach().to(torch.float32)
            k_sub = k[:1].detach().to(torch.float32)
            scores = torch.matmul(q_sub, k_sub.transpose(-2, -1)) / math.sqrt(q_sub.shape[-1])

            if attention_mask is not None:
                mask = attention_mask[:1, :, q_select, :].bool()
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

            attn = torch.softmax(scores, dim=-1)
            key_len = attn.shape[-1]
            forward_left = self._context["forward_left"]
            active_left = self._context["active_left"]
            active_right = self._context["active_right"]
            active_mask = self._context["active_mask"].to(attn.device)
            active_len = active_mask.numel()
            forward_len = active_right - forward_left
            active_offset = active_left - forward_left
            tail_start = max(key_len - forward_len, 0)
            active_tail_start = tail_start + active_offset
            active_key = torch.zeros(key_len, dtype=torch.bool, device=attn.device)
            active_key[active_tail_start:active_tail_start + active_len] = True
            active_window_mask = torch.zeros(key_len, dtype=torch.bool, device=attn.device)
            visible_active_len = max(min(active_len, key_len - active_tail_start), 0)
            if visible_active_len > 0:
                active_window_mask[active_tail_start:active_tail_start + visible_active_len] = active_mask[:visible_active_len]
            frozen_key = torch.zeros(key_len, dtype=torch.bool, device=attn.device)
            frozen_key[:min(active_left, key_len)] = True
            if active_offset > 0:
                frozen_key[tail_start:tail_start + active_offset] = True
            categories = {
                "frozen": frozen_key,
                "active_soft": active_key & (~active_window_mask),
                "mask": active_key & active_window_mask,
            }
            record = {
                "layer": int(layer_id),
                "active_left": active_left,
                "active_right": self._context["active_right"],
            }
            category_masses = []
            for name, key_mask in categories.items():
                key_mask = key_mask.to(attn.device)
                count = int(key_mask.sum().item())
                if count == 0:
                    record[f"{name}_mass"] = 0.0
                    record[f"{name}_entropy"] = 0.0
                    continue
                weights = attn[..., key_mask]
                mass_per_query = weights.sum(dim=-1)
                mass = mass_per_query.mean()
                probs = weights / (mass_per_query.unsqueeze(-1) + 1e-12)
                entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)
                if count > 1:
                    entropy = entropy / math.log(count)
                record[f"{name}_mass"] = float(mass.item())
                record[f"{name}_entropy"] = float(entropy.mean().item())
                category_masses.append(mass)

            if category_masses:
                masses = torch.stack(category_masses)
                masses = masses / (masses.sum() + 1e-12)
                category_entropy = -(masses * torch.log(masses + 1e-12)).sum()
                if len(category_masses) > 1:
                    category_entropy = category_entropy / math.log(len(category_masses))
                record["category_entropy"] = float(category_entropy.item())
            else:
                record["category_entropy"] = 0.0
            self.records.append(record)

class DiffusionLLM:
    """ Diffusion LLM inference
    """

    @ torch.no_grad()
    def generate(self, prompt, gen_length=128, block_length=128):
        ''' Generate tokens with diffusion iterations.

        Parameters:
        ----------
        prompt: Torch.Tensor
            A tensor of shape (1, L) that contains the input prompt.
        gen_length: int
            Generated answer length.
        block_length: int
            Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.

        Returns
        -------
        Torch.Tensor: A tensor of shape (1, L') that contains the prompt tokens and the generated tokens.
            EOS and any tokens after EOS have been removed.
        '''

def select_undecoded(seq_idx, orig_x, x, block, block_loc, mask_id, writeback=False):
    if x.batch_size == 1:
        return seq_idx, x
    bool_idx = torch.all(block != mask_id, dim=1)

    if writeback:
        # Write the decoded tokens back
        finished_idx = seq_idx[bool_idx]
        orig_x[finished_idx, block_loc.start:block_loc.end] = block[bool_idx]

    # Select the undecoded sequences
    return seq_idx, x

class BlockRunner:
    """ The class decodes all tokens in a block

    Parameters
    ----------
    diff_iteration : DiffusionIteration
        Run forward computation on a block to decode tokens
    early_stop : bool
        Whether or not to have early stop
    maximum_unroll : int
        The max number of iterations to unroll
    expected_tpf : int
        The expected TPF for loop unrolling.
    """
    def __init__(self, diff_iteration, early_stop, maximum_unroll, expected_tpf):
        self.diff_iteration = diff_iteration
        self.early_stop = early_stop
        self.maximum_unroll = maximum_unroll
        self.expected_tpf = expected_tpf

    def decode(self, model, decoder, x, kv_cache, block, block_loc, block_id):
        """ Decode all tokens in a block.

        Parameters
        ----------
        model : pytorch model
            The diffusion LLM
        decoder : ParallelDecoder
            The decoder
        x : TokenArray
            The input tokens. The decoded tokens are also stored in this array.
        kv_cache: KVCache
            The KV-cache
        block : torch.Tensor
            The input tokens in the block.
        block_loc : BlockLoc
            The start and the end of the location of the decoding block.
        block_id : int
            The block ID

        Returns
        -------
        torch.Tensor : a bool tensor that indicates whether the sequences have finished decoding.
        """
        orig_x = x
        seq_idx = torch.arange(x.batch_size, device=block.device)
        seq_idx, x = select_undecoded(seq_idx, orig_x, x, block, block_loc, decoder.mask_id, writeback=False)
        block = x[:, block_loc.start:block_loc.end]
        batch_size = x.batch_size
        while (block == decoder.mask_id).sum() > 0:
            unroll_k = int(max(min((block == decoder.mask_id).sum()//self.expected_tpf, self.maximum_unroll), 1))
            for unroll_i in range(unroll_k):
                self.diff_iteration.forward(model, decoder, x, kv_cache, block, block_loc, block_id)

            # If there are more than one sequence, we should filter the sequences and only decode
            # on the sequences that still have masked tokens.
            if batch_size > 1:
                seq_idx, x = select_undecoded(seq_idx, orig_x, x, block, block_loc, decoder.mask_id, writeback=True)
                block = x[:, block_loc.start:block_loc.end]
                # If all blocks have been decoded, we can jumpt out.
                if len(seq_idx) == 0:
                    break
            batch_size = x.batch_size

        eos_idx = torch.any(orig_x[:, block_loc.start:block_loc.end] == decoder.eos_id, dim=1)
        if self.early_stop:
            # Find the first location of EOS and set all tokens after the location to EOS.
            # Here we assume that don't perform remasking.
            orig_x[eos_idx, block_loc.end:] = decoder.eos_id
        return eos_idx

class BlockDiffusionRunner(BlockRunner):
    """ The class decodes all tokens in a block

    Parameters
    ----------
    diff_iteration : BlockDiffusionIteration
        Run forward computation on a block to decode tokens
    early_stop : bool
        Whether or not to have early stop
    maximum_unroll : int
        The max number of iterations to unroll
    expected_tpf : int
        The expected TPF for loop unrolling.
    """
    def __init__(self, diff_iteration, early_stop, maximum_unroll, expected_tpf, backend):
        super().__init__(diff_iteration, early_stop, maximum_unroll, expected_tpf)
        self.backend = backend
        self.cache_update_count = 0
        self.hidden_cache_update_count = 0
        self.need_cross_block_update = False
        self._embedding_layer = None

    def prefill(self, model, prefilling_x, kv_cache, pos_ids, attn_mask, prefilling_limit, block_length):
        """ Prefill for KV Cache
        Parameters
        ----------
        model : pytorch model
            The diffusion LLM
        prefilling_x : torch.Tensor
            The input IDs of the tokens in the prefilling range.
        kv_cache: KVCache
            The KV-cache
        pos_ids: torch.Tensor
            The position IDs of the tokens in the prefilling range.
        attn_mask: torch.Tensor
            The attention mask of the tokens in the prefilling range.
        prefilling_limit: int
            The limit of the first prefilling step.
        block_length: int
            The block length, used for the following prefilling steps if needed.
        """
        if kv_cache is None:
            return
        else:
            if prefilling_limit > prefilling_x.shape[1]:
                output = model(
                    _contiguous(prefilling_x),
                    use_cache=True,
                    attention_mask=attn_mask,
                    position_ids=_contiguous(pos_ids),
                )
                if self.backend == 'vllm':
                    kv_cache.update(output.past_key_values)
                else:
                    kv_cache.range_update(output.past_key_values, 0, prefilling_x.size(1), 0)
            else:
                # limit prefilling length to avoid OOM
                # first prefill partial prompt
                output = model(
                    _contiguous(prefilling_x[:, :prefilling_limit]),
                    use_cache=True,
                    attention_mask=attn_mask[:, :prefilling_limit, :prefilling_limit],
                    position_ids=_contiguous(pos_ids[:, :prefilling_limit]),
                )
                if self.backend == 'vllm':
                    kv_cache.update(output.past_key_values)
                else:
                    kv_cache.range_update(output.past_key_values, 0, prefilling_limit, 0)
                # continue prefilling other parts, using block length to be able to replay already captured cuda graph
                for block_start in range(prefilling_limit, prefilling_x.shape[1], block_length):
                    block_end = block_start+block_length
                    kv_cache.extend_cache(block_end)
                    past_key_values, replace_position = kv_cache.get_key_values(block_start, block_end)
                    output = model(
                        _contiguous(prefilling_x[:, block_start:block_end]),
                        use_cache=True,
                        past_key_values=past_key_values,
                        position_ids=_contiguous(pos_ids[:, block_start:block_end]),
                    )
                    if self.backend == 'vllm':
                        kv_cache.update(output.past_key_values)
                    else:
                        kv_cache.range_update(output.past_key_values, 0, block_end, block_length)     

            self.diff_iteration.num_forwards +=1
            self.diff_iteration.iter_no +=1
        self.need_cross_block_update = False

    def decode(self, model, decoder, x, kv_cache, block, block_loc, block_id, pos_ids, attn_mask, block_length=32, cross_block_attn_mask=None):
        """ Decode all tokens in a block.

        Parameters
        ----------
        model : pytorch model
            The diffusion LLM
        decoder : ParallelDecoder
            The decoder
        x : TokenArray
            The input tokens. The decoded tokens are also stored in this array.
        kv_cache: KVCache
            The KV-cache
        block : torch.Tensor
            The input IDs of the tokens in the current decoding block.
        block_loc : BlockLoc
            The start and the end of the location of the decoding block.
        block_id : int
            The block ID
        pos_ids: torch.Tensor
            The position IDs of all the tokens.
        attn_mask: torch.Tensor
            The attention mask of all the tokens. 
        Returns
        -------
        torch.Tensor : a bool tensor that indicates whether the sequences have finished decoding.
        """
        orig_x = x
        seq_idx = torch.arange(x.batch_size, device=block.device)
        seq_idx, x = select_undecoded(seq_idx, orig_x, x, block, block_loc, decoder.mask_id, writeback=False)
        block = x[:, block_loc.start:block_loc.end]
        batch_size = x.batch_size

        if kv_cache is not None:
            kv_cache.extend_cache(block_loc.end)
            past_key_values, replace_position = kv_cache.get_key_values(block_loc.start, block_loc.end)
        else:
            past_key_values, replace_position = None, None

        input_block_mask_number = 0
        output = None
        while (block == decoder.mask_id).sum() > 0:
            unroll_k = int(max(min((block == decoder.mask_id).sum()//self.expected_tpf, self.maximum_unroll), 1))
            for unroll_i in range(unroll_k):
                input_block_mask_number = (block == decoder.mask_id).sum()
                if self.need_cross_block_update:
                    cross_block_loc = BlockLoc(block_loc.start-block_length, block_loc.end)
                    cross_block_x = x[:, block_loc.start-block_length:block_loc.end]
                    cross_block_replace_positions = (block_loc.start-block_length, block_loc.end)
                    output = self.diff_iteration.forward(model, decoder, x, kv_cache, cross_block_x, cross_block_loc, 
                                block_id, pos_ids, cross_block_attn_mask, past_key_values, cross_block_replace_positions, 
                                self.backend, is_cross_block=True, block_length=block_length)
                    if self.backend=='vllm':
                        if isinstance(output.past_key_values, list):
                            kv_cache.update([past_key_value[:, :, :block_loc.start] for past_key_value in output.past_key_values])
                        else:
                            kv_cache.update(output.past_key_values._data[:, :, :, :, :block_loc.start])
                        kv_cache.extend_cache(block_loc.end)
                    else:
                        last_block_past_key_values = [past_key_value[:, :, :block_loc.start-block_loc.end] for past_key_value in output.past_key_values]
                        kv_cache.range_update(last_block_past_key_values, 0, block_loc.start, block_length)
                    past_key_values, replace_position = kv_cache.get_key_values(block_loc.start, block_loc.end)
                    self.need_cross_block_update = False
                else:
                    output = self.diff_iteration.forward(model, decoder, x, kv_cache, block, block_loc, block_id, pos_ids, attn_mask, past_key_values, replace_position, self.backend)
            if batch_size > 1:
                seq_idx, x = select_undecoded(seq_idx, orig_x, x, block, block_loc, decoder.mask_id, writeback=True)
                block = x[:, block_loc.start:block_loc.end]
                # If all blocks have been decoded, we can jumpt out.
                if len(seq_idx) == 0:
                    break

        if output==None:
            # force update if output is None
            output = self.diff_iteration.forward(model, decoder, x, kv_cache, block, block_loc, block_id, pos_ids, attn_mask, past_key_values, replace_position, self.backend)

        if kv_cache is not None:
            self.cache_update_count += 1
            if input_block_mask_number > 0:
                self.need_cross_block_update = True
            else:
                self.need_cross_block_update = False
                self.hidden_cache_update_count += 1
                if self.backend=='vllm':
                    kv_cache.update(output.past_key_values)
                else:
                    kv_cache.range_update(output.past_key_values, 0, block_loc.end, block_loc.end - block_loc.start)


        eos_idx = torch.any(orig_x[:, block_loc.start:block_loc.end] == decoder.eos_id, dim=1)
        if self.early_stop:
            orig_x[eos_idx, block_loc.end:] = decoder.eos_id

        return eos_idx
    
    

    def decode_uniform(self, model, decoder, x, kv_cache, block, block_loc, block_id, pos_ids, attn_mask, block_length=32, cross_block_attn_mask=None):
        """ Decode all tokens in a block.

        Parameters
        ----------
        model : pytorch model
            The diffusion LLM
        decoder : ParallelDecoder
            The decoder
        x : TokenArray
            The input tokens. The decoded tokens are also stored in this array.
        kv_cache: KVCache
            The KV-cache
        block : torch.Tensor
            The input IDs of the tokens in the current decoding block.
        block_loc : BlockLoc
            The start and the end of the location of the decoding block.
        block_id : int
            The block ID
        pos_ids: torch.Tensor
            The position IDs of all the tokens.
        attn_mask: torch.Tensor
            The attention mask of all the tokens. 
        Returns
        -------
        torch.Tensor : a bool tensor that indicates whether the sequences have finished decoding.
        """
        orig_x = x
        seq_idx = torch.arange(x.batch_size, device=block.device)
        seq_idx, x = select_undecoded(seq_idx, orig_x, x, block, block_loc, decoder.mask_id, writeback=False)
        block = x[:, block_loc.start:block_loc.end]
        batch_size = x.batch_size

        if kv_cache is not None:
            kv_cache.extend_cache(block_loc.end)
            past_key_values, replace_position = kv_cache.get_key_values(block_loc.start, block_loc.end)
        else:
            past_key_values, replace_position = None, None


        step=0
        Breakflag = False
        embeddings = None
        if self._embedding_layer is None:
            self._embedding_layer = model.model.model.word_embeddings
        embedding_layer = self._embedding_layer
        active_index = (x[:, block_loc.start:block_loc.end] ==  decoder.mask_id)

        while step<block_length:
            step+=1

            if self.need_cross_block_update:
                cross_block_loc = BlockLoc(block_loc.start-block_length, block_loc.end)
                cross_block_x = x[:, block_loc.start-block_length:block_loc.end]
                cross_block_replace_positions = (block_loc.start-block_length, block_loc.end) 
                output, Breakflag, embeddings = self.diff_iteration.forward_uniform(
                model, decoder, x, kv_cache, cross_block_x, cross_block_loc, block_id, 
                pos_ids, cross_block_attn_mask, past_key_values, cross_block_replace_positions, self.backend, is_cross_block=True, active_index=active_index, embeddings=embeddings, embedding_layer=embedding_layer
            )   

                if self.backend=='vllm':
                    if isinstance(output.past_key_values, list):
                        kv_cache.update([past_key_value[:, :, :block_loc.start] for past_key_value in output.past_key_values])
                    else:
                        kv_cache.update(output.past_key_values._data[:, :, :, :, :block_loc.start])
                    kv_cache.extend_cache(block_loc.end)
                else:
                    last_block_past_key_values = [past_key_value[:, :, :block_loc.start-block_loc.end] for past_key_value in output.past_key_values]
                    kv_cache.range_update(last_block_past_key_values, 0, block_loc.start, block_length)
                past_key_values, replace_position = kv_cache.get_key_values(block_loc.start, block_loc.end)
                self.need_cross_block_update = False
            else:
                # 执行 Forward (这一步会更新 x，从而更新 block 的内容)
                output, Breakflag, embeddings = self.diff_iteration.forward_uniform(
                    model, decoder, x, kv_cache, block, block_loc, block_id, 
                    pos_ids, attn_mask, past_key_values, replace_position, self.backend, active_index=active_index, embeddings=embeddings, embedding_layer=embedding_layer
                )

            if Breakflag:
                break

        self.need_cross_block_update = True

        eos_idx = torch.any(orig_x[:, block_loc.start:block_loc.end] == decoder.eos_id, dim=1)
        if self.early_stop:
            orig_x[eos_idx, block_loc.end:] = decoder.eos_id

        return eos_idx


    def decode_joint(self, model, decoder, x, kv_cache, block, block_loc, block_id, pos_ids, attn_mask, block_length=32, cross_block_attn_mask=None):
        """Decode one block with LLaDA2.1 M2T/T2T joint threshold editing."""
        orig_x = x
        block = x[:, block_loc.start:block_loc.end]
        prompt_mask = (block != decoder.mask_id).detach().clone()

        if kv_cache is not None:
            kv_cache.extend_cache(block_loc.end)
            past_key_values, replace_position = kv_cache.get_key_values(block_loc.start, block_loc.end)
        else:
            past_key_values, replace_position = None, None

        post_edit_steps = torch.zeros(x.batch_size, dtype=torch.int32, device=block.device)
        finished = torch.zeros(x.batch_size, dtype=torch.bool, device=block.device)
        output = None
        any_changed_in_last_step = False

        max_iterations = block_length + decoder.max_post_edit_steps + 1
        for _ in range(max_iterations):
            if bool(finished.all().item()):
                break
            block = x[:, block_loc.start:block_loc.end]
            output, changed, finished, post_edit_steps, _ = self.diff_iteration.forward_joint(
                model,
                decoder,
                x,
                kv_cache,
                block,
                block_loc,
                block_id,
                pos_ids,
                attn_mask,
                past_key_values,
                replace_position,
                self.backend,
                prompt_mask,
                post_edit_steps,
                finished,
            )
            any_changed_in_last_step = changed

        if output is None or any_changed_in_last_step:
            block = x[:, block_loc.start:block_loc.end]
            output = self.diff_iteration.forward_cache(
                model,
                x,
                kv_cache,
                block,
                block_loc,
                pos_ids,
                attn_mask,
                past_key_values,
                replace_position,
                self.backend,
            )

        if kv_cache is not None:
            self.cache_update_count += 1
            self.hidden_cache_update_count += 1
            self.need_cross_block_update = False
            if self.backend == 'vllm':
                kv_cache.update(output.past_key_values)
            else:
                kv_cache.range_update(output.past_key_values, 0, block_loc.end, block_loc.end - block_loc.start)

        eos_idx = torch.any(orig_x[:, block_loc.start:block_loc.end] == decoder.eos_id, dim=1)
        if self.early_stop:
            orig_x[eos_idx, block_loc.end:] = decoder.eos_id
        return eos_idx


class DiffusionIteration:
    """ A diffusion iteration to decode tokens
    """
    def __init__(self):
        self.num_forwards = 0
        self.cache_updates = 0

    def forward(self, model, x, kv_cache, block, block_loc, block_id):
        """ The forward computation to decode tokens.
        """
        pass

class BaseDiffusionIteration(DiffusionIteration):
    """ A base implementation of diffusion iteration to decode.
    """
    def __init__(self):
        super().__init__()
        self.iter_no = 0

    def forward(self, model, decoder, x, kv_cache, block, block_loc, block_id):
        """ Decode tokens in a forward run on a block.

        The forward run decodes tokens in the input array.

        Parameters
        ----------
        model : pytorch model
            The diffusion LLM
        decoder : ParallelDecoder
            The decoder
        x : TokenArray
            The input tokens. The decoded tokens are also stored in this array.
        kv_cache: KVCache
            The KV-cache
        block : torch.Tensor
            The input IDs of the tokens in the current decoding block.
        block_loc : BlockLoc
            The start and the end of the location of the decoding block.
        block_id : int
            The block ID
        """
        cache_update_kv = None
        # Update KV-cache
        if kv_cache is not None and kv_cache.require_update(self.iter_no, block_loc.start, block_loc.end):
            output = model(x.data, use_cache=True)
            cache_update_kv = output.past_key_values
            self.num_forwards += 1
            # use the generated output to decode.
            decoder.decode(output.logits[:, block_loc.start:block_loc.end], block_loc.start, block_loc.end, x)
            # update KV-cache
            kv_cache.update(output.past_key_values)
            self.cache_updates += 1

        if kv_cache is None:
            logits = model(x.data).logits[:, block_loc.start:block_loc.end]
        elif kv_cache.cache_type == 'prefix':
            past_key_values, replace_position = kv_cache.get_key_values(block_loc.start, block_loc.end)
            logits = model(x[:, block_loc.start:], past_key_values=past_key_values, use_cache=True,
                    replace_position=replace_position).logits
            block_length = block_loc.end - block_loc.start
            logits = logits[:, :block_length]
        else:
            past_key_values, replace_position = kv_cache.get_key_values(block_loc.start, block_loc.end)
            # cache position is the position between current_block_start and current_block_end
            logits = model(block, past_key_values=past_key_values, use_cache=True,
                    replace_position=replace_position).logits

        decoder.decode(logits, block_loc.start, block_loc.end, x)
        self.num_forwards += 1
        self.iter_no += 1
        return cache_update_kv, logits

class BlockDiffusionIteration:
    """ An implementation of block diffusion iteration to decode.
    """
    def __init__(self):
        self.num_forwards = 0
        self.cache_updates = 0
        self.iter_no = 0

    def forward(self, model, decoder, x, kv_cache, block, block_loc, block_id, pos_ids, attn_mask, past_key_values, replace_position, backend, is_cross_block=False, block_length=32):
        """ Decode tokens in a forward run on a block.

        The forward run decodes tokens in the input array.

        Parameters
        ----------
        model : pytorch model
            The diffusion LLM
        decoder : ParallelDecoder
            The decoder
        x : TokenArray
            The input tokens. The decoded tokens are also stored in this array.
        kv_cache: KVCache
            The KV-cache
        block : torch.Tensor
            The input IDs of the tokens in the current decoding block.
        block_loc : BlockLoc
            The start and the end of the location of the decoding block.
        block_id : int
            The block ID
        pos_ids: torch.Tensor
            The position IDs of all the tokens.
        attn_mask: torch.Tensor
            The attention mask of all the tokens. 
        past_key_values: List[List[torch.Tensor]]
            The key-values required to decode the specified block.
        replace_position: torch.Tensor 
            The tensor indicates the valid locations in the returned key-values.
        """
        if kv_cache is None:
            output = model(x.data[:, :block_loc.end], 
                attention_mask=attn_mask[:,:block_loc.end,:block_loc.end],
                position_ids=pos_ids[:, :block_loc.end])
            logits = output.logits[:, block_loc.start:block_loc.end]
        else:
            block_input = _contiguous(block)
            pos_block = _contiguous(pos_ids[:, block_loc.start:block_loc.end])
            if is_cross_block:
                output = model(block_input,
                    position_ids=pos_block,
                    use_cache=True,
                    past_key_values=past_key_values,
                    attention_mask=attn_mask,
                    replace_position=(0,0) if backend=='sglang' else replace_position)
            else:
                output = model(block_input,
                    position_ids=pos_block,
                    use_cache=True,
                    past_key_values=past_key_values,
                    replace_position=(0,0) if backend=='sglang' else replace_position)
            logits = output.logits
            # TODO(dulun): we don't need update kv cache for every step.
            if backend == 'vllm':
                kv_cache.update(output.past_key_values)
        if is_cross_block:
            decoder.decode(logits[:, block_length:], block_loc.start+block_length, block_loc.end, x)
        else: 
            decoder.decode(logits, block_loc.start, block_loc.end, x)
        self.num_forwards += 1
        self.iter_no += 1
        return output
    


    def forward_cache(self, model, x, kv_cache, block, block_loc, pos_ids, attn_mask, past_key_values, replace_position, backend, is_cross_block=False, block_length=32):
        """Run a block forward without mutating token state, for final KV persistence."""
        if kv_cache is None:
            output = model(
                x.data[:, :block_loc.end],
                attention_mask=attn_mask[:, :block_loc.end, :block_loc.end],
                position_ids=pos_ids[:, :block_loc.end],
            )
        else:
            block_input = _contiguous(block)
            pos_block = _contiguous(pos_ids[:, block_loc.start:block_loc.end])
            output = model(
                block_input,
                position_ids=pos_block,
                use_cache=True,
                past_key_values=past_key_values,
                attention_mask=attn_mask if is_cross_block else None,
                replace_position=(0, 0) if backend == 'sglang' else replace_position,
            )
            if backend == 'vllm':
                kv_cache.update(output.past_key_values)
        self.num_forwards += 1
        self.iter_no += 1
        return output

    def forward_joint(self, model, decoder, x, kv_cache, block, block_loc, block_id, pos_ids, attn_mask, past_key_values, replace_position, backend, prompt_mask, post_edit_steps, finished, is_cross_block=False, block_length=32):
        """Run one LLaDA2.1 joint-threshold diffusion step on a block."""
        if kv_cache is None:
            output = model(
                x.data[:, :block_loc.end],
                attention_mask=attn_mask[:, :block_loc.end, :block_loc.end],
                position_ids=pos_ids[:, :block_loc.end],
            )
            logits = output.logits[:, block_loc.start:block_loc.end]
        else:
            block_input = _contiguous(block)
            pos_block = _contiguous(pos_ids[:, block_loc.start:block_loc.end])
            output = model(
                block_input,
                position_ids=pos_block,
                use_cache=True,
                past_key_values=past_key_values,
                attention_mask=attn_mask if is_cross_block else None,
                replace_position=(0, 0) if backend == 'sglang' else replace_position,
            )
            logits = output.logits
            if backend == 'vllm':
                kv_cache.update(output.past_key_values)

        if is_cross_block:
            decode_logits = logits[:, block_length:]
            decode_start = block_loc.start + block_length
        else:
            decode_logits = logits
            decode_start = block_loc.start

        changed, finished, post_edit_steps, transfer_index = decoder.decode_joint(
            decode_logits,
            decode_start,
            block_loc.end,
            x,
            prompt_mask,
            post_edit_steps,
            finished,
        )
        self.num_forwards += 1
        self.iter_no += 1
        return output, changed, finished, post_edit_steps, transfer_index


    def forward_uniform(self, model, decoder, x, kv_cache, block, block_loc, block_id, pos_ids, attn_mask, past_key_values, replace_position, backend, active_index, embeddings, embedding_layer, is_cross_block=False, block_length=32):
        """ Decode tokens in a forward run on a block.

        The forward run decodes tokens in the input array.

        Parameters
        ----------
        model : pytorch model
            The diffusion LLM
        decoder : ParallelDecoder
            The decoder
        x : TokenArray
            The input tokens. The decoded tokens are also stored in this array.
        kv_cache: KVCache
            The KV-cache
        block : torch.Tensor
            The input IDs of the tokens in the current decoding block.
        block_loc : BlockLoc
            The start and the end of the location of the decoding block.
        block_id : int
            The block ID
        pos_ids: torch.Tensor
            The position IDs of all the tokens.
        attn_mask: torch.Tensor
            The attention mask of all the tokens. 
        past_key_values: List[List[torch.Tensor]]
            The key-values required to decode the specified block.
        replace_position: torch.Tensor 
            The tensor indicates the valid locations in the returned key-values.
        """
        if kv_cache is None:
            full_input_ids = x.data[:, :block_loc.end] if embeddings is None else None
            output = model(
                full_input_ids,
                inputs_embeds=embeddings,
                attention_mask=attn_mask[:,:block_loc.end,:block_loc.end],
                position_ids=pos_ids[:, :block_loc.end],
            )

            logits = output.logits[:, block_loc.start:block_loc.end]
        else:
            block_input = _contiguous(block)
            pos_block = _contiguous(pos_ids[:, block_loc.start:block_loc.end])
            if is_cross_block:
                output = model(
                    block_input if embeddings is None else None,
                    inputs_embeds=embeddings,
                    position_ids=pos_block,
                    use_cache=True,
                    past_key_values=past_key_values,
                    attention_mask=attn_mask,
                    replace_position=(0,0) if backend=='sglang' else replace_position,
                )
            else:
                output = model(
                    block_input if embeddings is None else None,
                    inputs_embeds=embeddings,
                    position_ids=pos_block,
                    use_cache=True,
                    past_key_values=past_key_values,
                    replace_position=(0,0) if backend=='sglang' else replace_position,
                )


                    
            logits = output.logits
            # TODO(dulun): we don't need update kv cache for every step.
            if backend == 'vllm':
                kv_cache.update(output.past_key_values)
        if is_cross_block:
            Breakflag, embeddings = decoder.decode_uniform(
                logits[:, block_length:],
                block_loc.start+block_length,
                block_loc.end,
                x,
                active_index,
                embedding_layer,
                prev_embeddings=embeddings,
            )
        else: 
            Breakflag, embeddings = decoder.decode_uniform(
                logits,
                block_loc.start,
                block_loc.end,
                x,
                active_index,
                embedding_layer,
                prev_embeddings=embeddings,
            )

        self.num_forwards += 1
        self.iter_no += 1
        return output, Breakflag, embeddings


class ShiftDiffusionIteration(DiffusionIteration):
    """ A shift implementation of diffusion iteration to decode.
    """
    def __init__(self, use_shift = False):
        super().__init__()
        self.iter_no = 0

    def forward(self, model, decoder, x, kv_cache, block, block_loc, block_id):
        """ Decode tokens in a forward run on a block.

        The forward run decodes tokens in the input array.

        Parameters
        ----------
        model : pytorch model
            The diffusion LLM
        decoder : ParallelDecoder
            The decoder
        x : TokenArray
            The input tokens. The decoded tokens are also stored in this array.
        kv_cache: KVCache
            The KV-cache
        block : torch.Tensor
            The input IDs of the tokens in the current decoding block.
        block_loc : BlockLoc
            The start and the end of the location of the decoding block.
        block_id : int
            The block ID
        """
        block_start, block_end = block_loc.start-1, block_loc.end-1
        # Update KV-cache
        if kv_cache is not None and kv_cache.require_update(self.iter_no, block_start, block_end):
            output = model(x.data, use_cache=True)
            self.num_forwards += 1
            # use the generated output to decode.
            # TODO(dulun): need to improve efficiency
            x_shifted = TokenArray(x.data[:, 1:], 0, decoder.mask_id, decoder.eos_id, model.device)
            decoder.decode(output.logits[:, block_start:block_end], block_start, block_end, x_shifted)
            x.data[:, 1:] = x_shifted.data
            # update KV-cache
            kv_cache.update(output.past_key_values)
            self.cache_updates += 1

        if kv_cache is None:
            logits = model(x.data).logits[:, block_start:block_end]
        elif kv_cache.cache_type == 'prefix':
            past_key_values, replace_position = kv_cache.get_key_values(block_start, block_end)
            logits = model(x[:, block_start:], past_key_values=past_key_values, use_cache=True,
                    replace_position=replace_position).logits
            block_length = block_end - block_start
            logits = logits[:, :block_length]
        else:
            # cache position is the position between current_block_start and current_block_end
            past_key_values, replace_position = kv_cache.get_key_values(block_start, block_end)
            logits = model(x[:, block_start:block_end], past_key_values=past_key_values, use_cache=True,
                    replace_position=replace_position).logits
        # TODO(dulun): need to improve efficiency
        x_shifted = TokenArray(x.data[:, 1:], 0, decoder.mask_id, decoder.eos_id, model.device)
        decoder.decode(logits, block_start, block_end, x_shifted)
        x.data[:, 1:] = x_shifted.data
        self.num_forwards += 1
        self.iter_no += 1

class BlockWiseDiffusionLLM(DiffusionLLM):
    """ Diffusion LLM inference

    This diffusion LLM inference generates tokens block by block.

    The decoding algorithm break the generation sequence into blocks.
    It runs diffusion iterations on the first block and decodes all tokens
    in the block before moving to the next block.
    This is a classifical dLLM decoding algorithm.

    Parameters
    ----------
    model : Torch.Module
        The LLM model
    decoder : ParallelDecoder
        The decoder that decodes the tokens from the logits computed by the Transformer model
    iterator_facotry : IteratorFactory
        The factory class that generates the iterator on the input token array.
    cache_factory : KVCacheFactory (optional)
        The KV-cache factory that generates a kv-cache for LLM.
    """
    def __init__(self, model, decoder, iterator_factory, early_stop=True, cache_factory=None, maximum_unroll=4, expected_tpf=8, use_shift=False):
        self.model = model
        self.cache_factory = cache_factory
        self.decoder = decoder
        self.iterator_factory = iterator_factory
        if use_shift:
            self.diff_iteration = ShiftDiffusionIteration()
        else:
            self.diff_iteration = BaseDiffusionIteration()
        self.block_decoder = BlockRunner(self.diff_iteration, early_stop, maximum_unroll, expected_tpf)
        

    @property
    def num_forwards(self):
        return self.diff_iteration.num_forwards

    @property
    def cache_updates(self):
        return self.diff_iteration.cache_updates

    @ torch.no_grad()
    def generate(self, prompt, gen_length=128, block_length=128):
        ''' Generate tokens with diffusion iterations block by block.
        '''
        x = TokenArray(prompt, gen_length, self.decoder.mask_id, self.decoder.eos_id, self.model.device)
        it = self.iterator_factory.create(x, block_length)

        # We need to reset iter_no at the beginning of generating a sequence.
        self.diff_iteration.iter_no = 0
        kv_cache = self.cache_factory.create() if self.cache_factory is not None else None
        for block_id, (block_loc, block) in enumerate(it):
            self.decoder.block_init(block, block_id)
            decode_compl = self.block_decoder.decode(self.model, self.decoder, x, kv_cache, block, block_loc, block_id)
            # If all sequences have EOS, we have finished decoding.
            if torch.all(decode_compl):
                break
        logger.info(f'The number of diffusion iterations: {self.num_forwards}')
        return x.get_generated_tokens()

class IterationSmooth(DiffusionIteration):
    """ A diffusion iteration to decode tokens
    """
    def __init__(self, model, cont_weight=0.3, cont_weight_init=0.15, cont_weight_growth=0.02, threshold_decay=0.02):
        super().__init__()
        self.cont_weight = cont_weight
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            self.h2e = model.module.h2e
        else:
            self.h2e = model.h2e
        self.cont_weight_init = cont_weight_init
        self.cont_weight_growth = cont_weight_growth
        self.threshold_decay = threshold_decay
        self.inputs_embeds = None
        self.iter_no = 0

    def reset_input_embeds(self, x):
        """ Reset input embedding with new input sequence
        """
        self.inputs_embeds = self.h2e(x.data)

    def forward(self, model, decoder, x, kv_cache, block, block_loc, block_id):
        """ The forward computation to decode tokens.
        """
        iter_cont_weight = min(self.cont_weight_init+self.cont_weight_growth*self.iter_no, self.cont_weight)
        iter_threshold = max(1-self.iter_no*self.threshold_decay, decoder.threshold)
        # Update KV-cache
        if kv_cache is not None and kv_cache.require_update(self.iter_no, block_loc.start, block_loc.end):
            output = model(inputs_embeds=self.inputs_embeds, use_cache=True)
            self.num_forwards += 1
            # use the generated output to decode.
            decoder.decode(output.logits[:, block_loc.start:block_loc.end], block_loc.start, block_loc.end, x, iter_threshold)
            # update KV-cache
            mask_index = (x.data == decoder.mask_id)
            self.inputs_embeds = self.h2e(x.data, mask_index, output.logits, iter_cont_weight)
            kv_cache.update(output.past_key_values)
            self.cache_updates += 1
            self.iter_no += 1

        iter_cont_weight = min(self.cont_weight_init+self.cont_weight_growth*self.iter_no, self.cont_weight)
        iter_threshold = max(1-self.iter_no*self.threshold_decay, decoder.threshold)
        if kv_cache is None:
            logits = model(inputs_embeds=self.inputs_embeds).logits
            decoder.decode(logits[:, block_loc.start:block_loc.end], block_loc.start, block_loc.end, x, iter_threshold)
            mask_index = (x.data == decoder.mask_id)
            self.inputs_embeds = self.h2e(x.data, mask_index, logits, iter_cont_weight)
        elif kv_cache.cache_type == 'prefix':
            past_key_values, replace_position = kv_cache.get_key_values(block_loc.start, block_loc.end)
            logits = model(inputs_embeds=self.inputs_embeds[:, block_loc.start:], past_key_values=past_key_values, use_cache=True,
                    replace_position=replace_position).logits
            block_length = block_loc.end - block_loc.start
            decoder.decode(logits[:, :block_length], block_loc.start, block_loc.end, x, iter_threshold)
            mask_index = (x.data[:, block_loc.start:] == decoder.mask_id)
            self.inputs_embeds[:, block_loc.start:] = self.h2e(x.data[:, block_loc.start:], mask_index, logits, iter_cont_weight)
        else:
            past_key_values, replace_position = kv_cache.get_key_values(block_loc.start, block_loc.end)
            # cache position is the position between current_block_start and current_block_end
            logits = model(inputs_embeds=self.inputs_embeds[:, block_loc.start:block_loc.end], past_key_values=past_key_values, use_cache=True,
                    replace_position=replace_position).logits
            decoder.decode(logits, block_loc.start, block_loc.end, x, iter_threshold)
            mask_index = (x.data[:, block_loc.start:block_loc.end] == decoder.mask_id)
            self.inputs_embeds[:, block_loc.start:block_loc.end] = self.h2e(x.data[:, block_loc.start:block_loc.end], mask_index, logits, iter_cont_weight)
        self.num_forwards += 1
        self.iter_no += 1

class IterSmoothDiffusionLLM(BlockWiseDiffusionLLM):
    """ This diffusion LLM inference generates tokens block by block.

    The decoding algorithm break the generation sequence into blocks.
    It runs diffusion iterations on the first block and decodes all tokens
    in the block before moving to the next block.
    This is a classifical dLLM decoding algorithm.
    """
    def __init__(self, model, decoder, iterator_factory, early_stop=True, cache_factory=None, maximum_unroll=4, expected_tpf=8,
                cont_weight=0.3, cont_weight_init=0.15, cont_weight_growth=0.02, threshold_decay=0.02):
        self.model = model
        self.cache_factory = cache_factory
        self.decoder = decoder
        self.iterator_factory = iterator_factory
        self.early_stop = early_stop
        self.maximum_unroll = maximum_unroll
        self.expected_tpf = expected_tpf
        self.diff_iteration = IterationSmooth(self.model, cont_weight, cont_weight_init, cont_weight_growth, threshold_decay)
        self.block_decoder = BlockRunner(self.diff_iteration, early_stop, maximum_unroll, expected_tpf)

    @property
    def num_forwards(self):
        return self.diff_iteration.num_forwards

    @property
    def cache_updates(self):
        return self.diff_iteration.cache_updates
    
    @ torch.no_grad()
    def generate(self, prompt, gen_length=128, block_length=128):
        ''' Generate tokens with diffusion iterations block by block.
        '''
        x = TokenArray(prompt, gen_length, self.decoder.mask_id, self.decoder.eos_id, self.model.device)
        it = self.iterator_factory.create(x, block_length)

        # We need to reset iter_no at the beginning of generating a sequence.
        self.diff_iteration.iter_no = 0
        self.diff_iteration.reset_input_embeds(x)
        kv_cache = self.cache_factory.create() if self.cache_factory is not None else None
        for block_id, (block_loc, block) in enumerate(it):
            self.decoder.block_init(block, block_id)
            decode_compl = self.block_decoder.decode(self.model, self.decoder, x, kv_cache, block, block_loc, block_id)
            # If all sequences have EOS, we have finished decoding.
            if torch.all(decode_compl):
                break
        logger.info(f'The number of diffusion iterations: {self.num_forwards}')
        return x.get_generated_tokens()

class VicinityCacheIteration(DiffusionIteration):
    """ A diffusion iteration to decode tokens
    """
    def __init__(self, prefix_look, after_look, warmup_steps):
        super().__init__()
        self.prefix_look = int(prefix_look)
        self.after_look = int(after_look)
        self.warmup_steps = int(warmup_steps)
        self.iter_no = 0

    def forward(self, model, decoder, x, kv_cache, block, block_loc, block_id):
        """ The forward computation to decode tokens.
        """
        total_len = x.total_length
        block_start, block_end = block_loc.start, block_loc.end
        left_start = max(0, block_start - self.prefix_look)
        right_end = min(total_len, block_end + self.after_look)

        if self.iter_no < self.warmup_steps:
            out_full = model(x.data)
            self.num_forwards += 1
            decoder.decode(out_full.logits[:, block_start:block_end], block_start, block_end, x)
            self.iter_no += 1
            return

        if kv_cache.past_key_values is None or (kv_cache.require_update(self.iter_no, block_start, block_end) and block_id > 0):
            out_full = model(x.data, use_cache=True)
            self.num_forwards += 1
            decoder.decode(out_full.logits[:, block_start:block_end], block_start, block_end, x)
            kv_cache.update(out_full.past_key_values)
            self.cache_updates += 1
            self.iter_no += 1

        window_input = x.data[:, left_start:right_end]
        past_key_values, replace_position = kv_cache.get_key_values(left_start, right_end)
        out_step = model(window_input, past_key_values=past_key_values, use_cache=True, replace_position=replace_position)
        self.num_forwards += 1
        offset = block_start - left_start
        logits_block = out_step.logits[:, offset:offset + (block_end - block_start)]
        decoder.decode(logits_block, block_start, block_end, x)
        self.iter_no += 1

class VicinityCacheDiffusionLLM(BlockWiseDiffusionLLM):
    """ This diffusion LLM inference generates tokens with Vicinity Cache Update.

    The decoding algorithm defines a window to update KV-cache in each diffusion iteration.
    The window can be larger than the decoding block.
    """
    def __init__(self, model, decoder, iterator_factory, cache_factory, maximum_unroll=4, expected_tpf=8,
                 prefix_look=0, after_look=0, warmup_steps=0, early_stop=True):
        self.model = model
        self.cache_factory = cache_factory
        self.decoder = decoder
        self.iterator_factory = iterator_factory
        assert cache_factory is not None, "This class requires a KV-cache."
        self.diff_iteration = VicinityCacheIteration(prefix_look, after_look, warmup_steps)
        self.block_decoder = BlockRunner(self.diff_iteration, early_stop, maximum_unroll, expected_tpf)

    @property
    def num_forwards(self):
        return self.diff_iteration.num_forwards

    @property
    def cache_updates(self):
        return self.diff_iteration.cache_updates

class IterSmoothWithVicinityCache(DiffusionIteration):
    """ A diffusion iteration to decode tokens
    """
    def __init__(self, model, prefix_look, after_look, warmup_steps,
            cont_weight=0.3, cont_weight_init=0.15, cont_weight_growth=0.02, threshold_decay=0.02):
        super().__init__()
        self.prefix_look = int(prefix_look)
        self.after_look = int(after_look)
        self.warmup_steps = int(warmup_steps)

        self.cont_weight = cont_weight
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            self.h2e = model.module.h2e
        else:
            self.h2e = model.h2e
        self.cont_weight_init = cont_weight_init
        self.cont_weight_growth = cont_weight_growth
        self.threshold_decay = threshold_decay
        self.inputs_embeds = None
        self.iter_no = 0
    
    def reset_input_embeds(self, x):
        """ Reset input embedding with new input sequence
        """
        self.inputs_embeds = self.h2e(x.data)

    def forward(self, model, decoder, x, kv_cache, block, block_loc, block_id):
        """ The forward computation to decode tokens.
        """
        total_len = x.total_length
        block_start, block_end = block_loc.start, block_loc.end
        left_start = max(0, block_start - self.prefix_look)
        right_end = min(total_len, block_end + self.after_look)

        iter_cont_weight = min(self.cont_weight_init+self.cont_weight_growth*self.iter_no, self.cont_weight)
        iter_threshold = max(1-self.iter_no*self.threshold_decay, decoder.threshold)
        if self.iter_no < self.warmup_steps:
            out_full = model(inputs_embeds=self.inputs_embeds)
            self.num_forwards += 1
            decoder.decode(out_full.logits[:, block_start:block_end], block_start, block_end, x, iter_threshold)
            mask_index = (x.data == decoder.mask_id)
            self.inputs_embeds = self.h2e(x.data, mask_index, out_full.logits, iter_cont_weight)
            self.iter_no += 1
            return

        if kv_cache.past_key_values is None or (kv_cache.require_update(self.iter_no, block_start, block_end) and block_id > 0):
            out_full = model(inputs_embeds=self.inputs_embeds, use_cache=True)
            self.num_forwards += 1
            decoder.decode(out_full.logits[:, block_start:block_end], block_start, block_end, x, iter_threshold)
            mask_index = (x.data == decoder.mask_id)
            self.inputs_embeds = self.h2e(x.data, mask_index, out_full.logits, iter_cont_weight)
            kv_cache.update(out_full.past_key_values)
            self.cache_updates += 1
            self.iter_no += 1

        iter_cont_weight = min(self.cont_weight_init+self.cont_weight_growth*self.iter_no, self.cont_weight)
        iter_threshold = max(1-self.iter_no*self.threshold_decay, decoder.threshold)
        past_key_values, replace_position = kv_cache.get_key_values(left_start, right_end)
        out_step = model(
                inputs_embeds=self.inputs_embeds[:, left_start:right_end],
                past_key_values=past_key_values,
                use_cache=True,
                replace_position=replace_position
        )

        self.num_forwards += 1
        self.iter_no += 1
        offset = block_start - left_start
        logits_block = out_step.logits[:, offset:offset + (block_end - block_start)]
        decoder.decode(logits_block, block_start, block_end, x, iter_threshold)
        mask_index = (x.data[:, left_start:right_end] == decoder.mask_id)
        self.inputs_embeds[:, left_start:right_end] = self.h2e(x.data[:, left_start:right_end], mask_index, out_step.logits, iter_cont_weight)

class IterSmoothWithVicinityCacheDiffusionLLM(IterSmoothDiffusionLLM):
    """ This diffusion LLM inference generates tokens with vicinity cache and iteration smoothing.
    """
    def __init__(self, model, decoder, iterator_factory, cache_factory, maximum_unroll=4, expected_tpf=8,
                 prefix_look=0, after_look=0, warmup_steps=0, early_stop=True, cont_weight=0.3,
                 cont_weight_init=0.15, cont_weight_growth=0.02, threshold_decay=0.02):
        self.model = model
        self.cache_factory = cache_factory
        self.decoder = decoder
        self.iterator_factory = iterator_factory
        assert cache_factory is not None, "This class requires a KV-cache."
        self.diff_iteration = IterSmoothWithVicinityCache(model, prefix_look, after_look, warmup_steps,
                cont_weight=cont_weight, cont_weight_init=cont_weight_init, cont_weight_growth=cont_weight_growth,
                threshold_decay=threshold_decay)
        self.block_decoder = BlockRunner(self.diff_iteration, early_stop, maximum_unroll, expected_tpf)

    @property
    def num_forwards(self):
        return self.diff_iteration.num_forwards

    @property
    def cache_updates(self):
        return self.diff_iteration.cache_updates


class BlockWiseDiffusionLLMWithSP(DiffusionLLM):
    """ Diffusion LLM inference with sequence parallel.

    This class performs diffusion LLM inference with sequence parallel.

    Parameters
    ----------
    rank : int
        The rank of the process
    world_size : int
        The number of processes to perform diffusion LLM inference with sequence parallel.
    model : Torch.Module
        The diffusion LLM model
    decoder : ParallelDecoder
        The decoder that decodes the tokens from the logits computed by the Transformer model
    iterator_facotry : IteratorFactory
        The factory class that generates the iterator on the input token array.
    """
    def __init__(self, rank, world_size, model, decoder, iterator_factory):
        self.model = model
        self.decoder = decoder
        self.iterator_factory = iterator_factory
        self.rank = rank
        self.world_size = world_size
        self.num_forwards = 0

    @ torch.no_grad()
    def generate(self, prompt, gen_length=128, block_length=128):
        '''
        Args:
            prompt: A tensor of shape (1, L).
            gen_length: Generated answer length.
            block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        '''
        op_num = 0
        x = DistAlignedTokenArray(prompt, gen_length, self.decoder.mask_id, self.decoder.eos_id, self.model.device, self.rank, self.world_size)
        it = self.iterator_factory.create(x, block_length)

        for block_id, (block_loc, block) in enumerate(it):
            self.decoder.block_init(block, block_id)
            while (block == self.decoder.mask_id).sum()>0:
                part = x.total_length // self.world_size
                # TODO(zhengda) How does the model collect KV from other processes.
                partial_logits = self.model(x[:, (self.rank * part):((self.rank + 1) * part)].clone()).logits
                op_num += calculate_op_num(x[:, self.rank*part:(self.rank+1)*part])

                logits = gather_sequence_block(partial_logits, self.rank * part, (self.rank + 1) * part, block_loc.start, block_loc.end,
                        self.rank, self.world_size)
                self.decoder.decode(logits, block_loc.start, block_loc.end, x)
                self.num_forwards += 1
        return x.get_generated_tokens()

class BlockDiffusionLLMAttnmask(DiffusionLLM):
    """ Diffusion LLM inference

    This diffusion LLM inference generates tokens block by block with the implementation of Attention Mask.

    Comparing to the BlockWiseDiffusionLLM, this one does not feed the subsequent blocks 
    (which consist only of mask tokens) into the transformer when generating the earlier blocks, 
    thereby reducing overhead.

    Parameters
    ----------
    model : Torch.Module
        The LLM model
    decoder : ParallelDecoder
        The decoder that decodes the tokens from the logits computed by the Transformer model
    iterator_facotry : IteratorFactory
        The factory class that generates the iterator on the input token array.

    """
    def __init__(self, model, decoder, iterator_factory, early_stop=True, maximum_unroll=4, expected_tpf=8, backend='vllm'):
        self.model = model
        self.decoder = decoder
        self.iterator_factory = iterator_factory
        self.diff_iteration = BlockDiffusionIteration()
        self.block_runner = BlockDiffusionRunner(self.diff_iteration, early_stop, maximum_unroll, expected_tpf, backend)
        

    @property
    def num_forwards(self):
        return self.diff_iteration.num_forwards

    @property
    def cache_updates(self):
        return 0

    @ torch.no_grad()
    def generate(self, prompt, gen_length=128, block_length=128):
        ''' Generate tokens with diffusion iterations block by block.
        '''
        assert prompt.shape[0] == 1, "We currently only support batch size = 1."
        # recalculate gen length and init iteratory
        # TODO(dulun): the implementation align with original bd decoder implementation.
        # We may need to refine to let users control the gen_length.
        prompt_length=prompt.shape[1]
        num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        new_gen_length=total_length-prompt_length
        
        
        # prepare block_mask and position IDs
        block_mask = torch.tril(torch.ones(num_blocks, num_blocks, device=self.model.device))
        bd_attn_mask = block_mask.repeat_interleave(block_length, dim=0)\
                                        .repeat_interleave(block_length, dim=1).unsqueeze(0)
        pos_ids = torch.arange(total_length, device=self.model.device).unsqueeze(0)


        x = TokenArray(prompt, new_gen_length, self.decoder.mask_id, self.decoder.eos_id, self.model.device)
        it = self.iterator_factory.create(x, block_length)

        # We need to reset iter_no at the beginning of generating a sequence.
        self.diff_iteration.iter_no = 0
        # We don't need kv_cache for the implementation of attention mask
        kv_cache = None
        for block_id, (block_loc, block) in enumerate(it):
            self.decoder.block_init(block, block_id)
            decode_compl = self.block_runner.decode(self.model, self.decoder, x, kv_cache, block, block_loc, block_id, 
                pos_ids, bd_attn_mask)
            if decode_compl:
                break
        logger.info(f'The number of diffusion iterations: {self.num_forwards}')
        return x.get_generated_tokens()


def gather_blocks(x: torch.Tensor, idx: torch.Tensor, block_length: int) -> torch.Tensor:
    # Gather blocks from a batch to form a mini-batch input ids, select on block from each sequence,
    # idx is a 1-d tensor indicating the block start position of each sequence, block length indecates the length of a block
    n, L = x.shape
    offsets = torch.arange(block_length, device=x.device).unsqueeze(0)          # (1, block_length)
    indices = idx.unsqueeze(1) + offsets                                       # (n, block_length)
    blocks = torch.gather(x, dim=1, index=indices)
    return blocks

def select_batch_sequences_by_mask_number(x, valid_flag, mask_id, batch_size):
    # Select sequences to build a mini-batch, using sequences with most mask tokens
    cand_idx = torch.nonzero(valid_flag, as_tuple=False).squeeze(1)  # shape (N,)
    _, sorted_order = torch.sort(-(x.data[cand_idx]==mask_id).sum(dim=1), stable=True)  
    top_order = sorted_order[:batch_size] 
    return cand_idx[top_order]

def select_batch_sequences_by_order(x, valid_flag, mask_id, batch_size):
    # Select sequences to build a mini-batch, selecting simply by sequence order
    return torch.nonzero(valid_flag, as_tuple=True)[0][:batch_size]

select_prefilling_batch_sequences = select_batch_sequences_by_mask_number
select_decoding_batch_sequences = select_batch_sequences_by_mask_number

class BlockDiffusionLLM(DiffusionLLM):
    """ Diffusion LLM inference

    This diffusion LLM inference generates tokens block by block with the implementation of KV-Cache

    Comparing to the BlockWiseDiffusionLLM, this one does not feed the subsequent blocks 
    (which consist only of mask tokens) into the transformer when generating the earlier blocks, 
    thereby reducing overhead.

    Parameters
    ----------
    model : Torch.Module
        The LLM model
    decoder : ParallelDecoder
        The decoder that decodes the tokens from the logits computed by the Transformer model
    iterator_facotry : IteratorFactory
        The factory class that generates the iterator on the input token array.
    cache_factory : CacheFactory
        The factory class that creates the KV-cache.
    early_stop : bool, default=True
        If True, generation of each sequence stops as soon as it has generated the EOS token.
    maximum_unroll : int, default=1
        Maximum number of forwards to unroll at a time, to reduce cuda graph overhead.
    expected_tpf : int, default=15
        Expected tokens per forward pass, used for controling unrolling).
    backend : str, default='vllm'
        Inference backend. Options include 'vllm', 'sglang'
    mini_batch_size : int, default=4
        Size of mini-batches used in dynamic batching.
    prefilling_limit : int, default=128
        Maximum length for prefilling the KV-cache, rest of the input prompt will be prefilled block by block.
    use_naive_batching : bool, default=True
        If True, uses naive batching; otherwise, uses dynamic batching.
    """
    def __init__(self, model, decoder, iterator_factory, cache_factory, early_stop=True, maximum_unroll=1, expected_tpf=15, backend='vllm', 
                 mini_batch_size=4, prefilling_limit=128, use_naive_batching=True):
        self.model = model
        self.decoder = decoder
        self.iterator_factory = iterator_factory
        self.cache_factory = cache_factory
        self.diff_iteration = BlockDiffusionIteration()
        self.block_runner = BlockDiffusionRunner(self.diff_iteration, early_stop, maximum_unroll, expected_tpf, backend)
        self.early_stop = early_stop
        self.backend = backend
        self.mini_batch_size = mini_batch_size
        self.prefilling_limit = prefilling_limit
        self.use_naive_batching = use_naive_batching
        self._bd_mask_cache = {}
        self._pos_ids_cache = {}
        self._cross_block_mask_cache = {}
        if self.use_naive_batching or self.backend != 'sglang':
            self.generate = self.naive_batching_generate_uniform
        else:
            raise RuntimeError("dynamic_batching_generate is not supported in this configuration.")

    def _get_bd_attn_mask(self, batch_size, attn_mask_num_blocks, block_length):
        key = (batch_size, attn_mask_num_blocks, block_length, *_device_key(self.model.device))
        bd_attn_mask = self._bd_mask_cache.get(key)
        if bd_attn_mask is None:
            block_mask = torch.tril(
                torch.ones(
                    attn_mask_num_blocks,
                    attn_mask_num_blocks,
                    device=self.model.device,
                    dtype=torch.bool,
                )
            )
            bd_attn_mask = block_mask.repeat_interleave(block_length, dim=0).repeat_interleave(
                block_length, dim=1
            ).unsqueeze(0).repeat(batch_size, 1, 1)
            self._bd_mask_cache[key] = bd_attn_mask
        return bd_attn_mask

    def _get_pos_ids(self, batch_size, total_length, device):
        key = (batch_size, total_length, *_device_key(device))
        pos_ids = self._pos_ids_cache.get(key)
        if pos_ids is None:
            pos_ids = torch.arange(total_length, device=device).unsqueeze(0).repeat(batch_size, 1)
            self._pos_ids_cache[key] = pos_ids
        return pos_ids

    def _get_cross_block_attn_mask(self, batch_size, block_length, cache_length, device):
        key = (batch_size, block_length, cache_length, *_device_key(device))
        cross_block_attn_mask = self._cross_block_mask_cache.get(key)
        if cross_block_attn_mask is None:
            cross_block_attn_mask = torch.ones(
                batch_size,
                2 * block_length,
                cache_length,
                device=device,
                dtype=torch.bool,
            )
            cross_block_attn_mask[:, :block_length, -block_length:].fill_(False)
            self._cross_block_mask_cache[key] = cross_block_attn_mask
        return cross_block_attn_mask

    @property
    def num_forwards(self):
        return self.diff_iteration.num_forwards

    @property
    def cache_updates(self):
        return self.diff_iteration.cache_updates

    @ torch.no_grad()
    def naive_batching_generate(self, prompt, gen_length=128, block_length=128):
        ''' Generate tokens with diffusion iterations block by block.
        '''
        # recalculate gen length and init iteratory
        # TODO(dulun): the implementation align with original bd decoder implementation.
        # We may need to refine to let users control the gen_length.
        batch_size = prompt.shape[0]
        prompt_length = prompt.shape[1]
        num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        new_gen_length = total_length-prompt_length
        
        mask_length = (max(self.cache_factory.max_length, prompt_length + gen_length)+block_length-1)//block_length*block_length
        attn_mask_num_blocks = mask_length // block_length

        # prepare block_mask and position IDs
        bd_attn_mask = self._get_bd_attn_mask(batch_size, attn_mask_num_blocks, block_length)
        pos_ids = self._get_pos_ids(batch_size, total_length, self.model.device)

        x = TokenArray(prompt, new_gen_length, self.decoder.mask_id, self.decoder.eos_id, self.model.device)
        it = self.iterator_factory.create(x, block_length)
        prompt_length = it._get_first_block_start()
        kv_cache = self.cache_factory.create()

        # prefill for kv_cache
        prefill_blocks = prompt_length // block_length
        prefill_length = prefill_blocks * block_length
        prefill_length = max(prefill_length, block_length)
        self.block_runner.prefill(self.model, x[:, :prefill_length], kv_cache, pos_ids[:, :prefill_length], bd_attn_mask[:,:prefill_length,:prefill_length], self.prefilling_limit, block_length)
        
        # We need to reset iter_no at the beginning of generating a sequence.
        self.diff_iteration.iter_no = 0
        for block_id, (block_loc, block) in enumerate(it):
            self.decoder.block_init(block, block_id)
            if self.backend == 'vllm':
                cross_block_attn_mask = bd_attn_mask[:,block_loc.start-block_length:block_loc.end, :block_loc.end]
            else:
                cross_block_attn_mask = self._get_cross_block_attn_mask(
                    batch_size,
                    block_length,
                    kv_cache.past_key_values._data.shape[4],
                    prompt.device,
                )
            decode_compl = self.block_runner.decode(self.model, self.decoder, x, kv_cache, block, block_loc, block_id, pos_ids, bd_attn_mask, block_length, cross_block_attn_mask)
            if torch.all(decode_compl) and self.early_stop:
                break
        logger.info(f'The number of diffusion iterations: {self.num_forwards}')
        return x.get_generated_tokens()
    

    @ torch.no_grad()
    def naive_batching_generate_uniform(self, prompt, gen_length=128, block_length=128):
        ''' Generate tokens with diffusion iterations block by block.
        '''
        # recalculate gen length and init iteratory
        # TODO(dulun): the implementation align with original bd decoder implementation.
        # We may need to refine to let users control the gen_length.
        batch_size = prompt.shape[0]
        prompt_length = prompt.shape[1]
        num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        new_gen_length = total_length-prompt_length
        
        mask_length = (max(self.cache_factory.max_length, prompt_length + gen_length)+block_length-1)//block_length*block_length
        attn_mask_num_blocks = mask_length // block_length

        # prepare block_mask and position IDs
        bd_attn_mask = self._get_bd_attn_mask(batch_size, attn_mask_num_blocks, block_length)

        pos_ids = self._get_pos_ids(batch_size, total_length, self.model.device)

        x = TokenArray(prompt, new_gen_length, self.decoder.mask_id, self.decoder.eos_id, self.model.device)
        it = self.iterator_factory.create(x, block_length)
        prompt_length = it._get_first_block_start()
        kv_cache = self.cache_factory.create()

        # prefill for kv_cache
        prefill_blocks = prompt_length // block_length
        prefill_length = prefill_blocks * block_length
        prefill_length = max(prefill_length, block_length)
        self.block_runner.prefill(self.model, x[:, :prefill_length], kv_cache, pos_ids[:, :prefill_length], bd_attn_mask[:,:prefill_length,:prefill_length], self.prefilling_limit, block_length)
        
        # We need to reset iter_no at the beginning of generating a sequence.
        self.diff_iteration.iter_no = 0
        for block_id, (block_loc, block) in enumerate(it):
            self.decoder.block_init(block, block_id)
            if self.backend == 'vllm':
                cross_block_attn_mask = bd_attn_mask[:,block_loc.start-block_length:block_loc.end, :block_loc.end]
            else:
                cross_block_attn_mask = self._get_cross_block_attn_mask(
                    batch_size,
                    block_length,
                    kv_cache.past_key_values._data.shape[4],
                    prompt.device,
                )
            decode_compl = self.block_runner.decode_uniform(self.model, self.decoder, x, kv_cache, block, block_loc, block_id, pos_ids, bd_attn_mask, block_length, cross_block_attn_mask)
            if torch.all(decode_compl) and self.early_stop:
                break
        logger.info(f'The number of diffusion iterations: {self.num_forwards}')
        return x.get_generated_tokens()



class JointThresholdBlockDiffusionLLM(BlockDiffusionLLM):
    """Block diffusion runner for LLaDA2.1 joint-threshold inference."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.generate = self.joint_threshold_generate

    @torch.no_grad()
    def joint_threshold_generate(self, prompt, gen_length=128, block_length=128):
        batch_size = prompt.shape[0]
        prompt_length = prompt.shape[1]
        num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        new_gen_length = total_length - prompt_length

        mask_length = (max(self.cache_factory.max_length, prompt_length + gen_length) + block_length - 1) // block_length * block_length
        attn_mask_num_blocks = mask_length // block_length
        bd_attn_mask = self._get_bd_attn_mask(batch_size, attn_mask_num_blocks, block_length)
        pos_ids = self._get_pos_ids(batch_size, total_length, self.model.device)

        x = TokenArray(prompt, new_gen_length, self.decoder.mask_id, self.decoder.eos_id, self.model.device)
        it = self.iterator_factory.create(x, block_length)
        prompt_length = it._get_first_block_start()
        kv_cache = self.cache_factory.create()

        prefill_length = (prompt_length // block_length) * block_length
        prefill_length = max(prefill_length, block_length)
        self.block_runner.prefill(
            self.model,
            x[:, :prefill_length],
            kv_cache,
            pos_ids[:, :prefill_length],
            bd_attn_mask[:, :prefill_length, :prefill_length],
            self.prefilling_limit,
            block_length,
        )

        self.diff_iteration.iter_no = 0
        for block_id, (block_loc, block) in enumerate(it):
            self.decoder.block_init(block, block_id)
            decode_compl = self.block_runner.decode_joint(
                self.model,
                self.decoder,
                x,
                kv_cache,
                block,
                block_loc,
                block_id,
                pos_ids,
                bd_attn_mask,
                block_length,
            )
            if torch.all(decode_compl) and self.early_stop:
                break
        logger.info(f'The number of diffusion iterations: {self.num_forwards}')
        return x.get_generated_tokens()


class FlowBlockDiffusionLLM(BlockDiffusionLLM):
    """Phase 1 soft-state wavefront decoder for DMax block diffusion.

    The cache contract is explicit: tokens before active_left are frozen, the
    active window is recomputed every step, and tokens to the right of the
    active window are not admitted into the cache.
    """
    def __init__(
        self,
        model,
        decoder,
        iterator_factory,
        cache_factory,
        early_stop=True,
        maximum_unroll=1,
        expected_tpf=15,
        backend='vllm',
        mini_batch_size=4,
        prefilling_limit=128,
        use_naive_batching=True,
        phase1_window_size=2,
        phase1_confidence_gated_spawn=False,
        phase1_spawn_threshold=0.7,
        phase1_commit_threshold=0.9,
        phase1_profile_attention=False,
        phase1_attention_layers=None,
        phase1_da_wave_enabled=False,
        phase1_da_wave_spawn_low=0.40,
        phase1_da_wave_spawn_high=0.70,
        phase1_da_wave_commit_low=0.70,
        phase1_da_wave_commit_high=0.90,
        phase1_da_wave_alpha=0.85,
        phase1_da_wave_weight_r=0.5,
        phase1_da_wave_weight_c=0.3,
        phase1_da_wave_weight_g=0.2,
        phase1_da_wave_update_k=2,
        phase1_da_wave_warmup_steps=4,
        phase1_da_wave_d_init=0.3,
        phase1_da_wave_max_delta_spawn=0.05,
        phase1_da_wave_max_delta_commit=0.03,
        phase1_da_wave_record_trajectory=False,
        phase1_da_wave_position_beta=0.0,
        phase1_da_wave_alpha_down=-1.0,
    ):
        super().__init__(
            model,
            decoder,
            iterator_factory,
            cache_factory,
            early_stop=early_stop,
            maximum_unroll=maximum_unroll,
            expected_tpf=expected_tpf,
            backend=backend,
            mini_batch_size=mini_batch_size,
            prefilling_limit=prefilling_limit,
            use_naive_batching=use_naive_batching,
        )
        self.phase1_window_size = max(int(phase1_window_size), 1)
        self.phase1_confidence_gated_spawn = bool(phase1_confidence_gated_spawn)
        self.phase1_spawn_threshold = float(phase1_spawn_threshold)
        self.phase1_commit_threshold = float(phase1_commit_threshold)
        self.phase1_profile_attention = bool(phase1_profile_attention)
        if phase1_attention_layers is None:
            phase1_attention_layers = (0, 24, 55)
        self.phase1_attention_layers = tuple(int(x) for x in phase1_attention_layers)

        # DA-Wave (Difficulty-Adaptive Wavefront) configuration. When enabled,
        # per-sequence spawn/commit thresholds are EMA-updated from in-loop
        # difficulty signals (residual, churn, frontier gap). When disabled,
        # behavior is identical to the scalar phase1_*_threshold path.
        self.da_wave_enabled = bool(phase1_da_wave_enabled)
        self.da_wave_spawn_low = float(phase1_da_wave_spawn_low)
        self.da_wave_spawn_high = float(phase1_da_wave_spawn_high)
        self.da_wave_commit_low = float(phase1_da_wave_commit_low)
        self.da_wave_commit_high = float(phase1_da_wave_commit_high)
        self.da_wave_alpha = float(phase1_da_wave_alpha)
        self.da_wave_weights = (
            float(phase1_da_wave_weight_r),
            float(phase1_da_wave_weight_c),
            float(phase1_da_wave_weight_g),
        )
        self.da_wave_update_k = max(int(phase1_da_wave_update_k), 1)
        self.da_wave_warmup_steps = max(int(phase1_da_wave_warmup_steps), 0)
        self.da_wave_d_init = float(phase1_da_wave_d_init)
        self.da_wave_max_delta_spawn = float(phase1_da_wave_max_delta_spawn)
        self.da_wave_max_delta_commit = float(phase1_da_wave_max_delta_commit)
        self.da_wave_record_trajectory = bool(phase1_da_wave_record_trajectory)
        # Position bias: spawn/commit thresholds get an additional offset
        # `-position_beta * block_id / num_blocks`. Late blocks have more context
        # (the upstream prefix is longer), so the model is typically more
        # confident there; relaxing the threshold cuts unnecessary iterations on
        # late-position trivial blocks (like "####123" answer tail in GSM8K).
        # position_beta=0 disables this and is the default (backward compat).
        self.da_wave_position_beta = float(phase1_da_wave_position_beta)
        # Asymmetric EMA: when alpha_down >= 0, difficulty rises slowly
        # (alpha=alpha_up=self.da_wave_alpha) but falls fast (alpha=alpha_down).
        # This counteracts EMA lag — after a hard block, simple blocks can
        # relax thresholds quickly instead of waiting for the moving average to
        # decay. alpha_down=-1 disables (symmetric EMA), the default.
        self.da_wave_alpha_down = float(phase1_da_wave_alpha_down)
        # Per-run state, populated by _da_wave_reset() at flowblock_generate entry.
        self._da_d = None
        self._spawn_thr_per_seq = None
        self._commit_thr_per_seq = None
        self._da_step_count = 0
        self._da_wave_d_trajectory = []
        self._da_num_blocks = 1
        self._da_current_block_id = 0

        self.last_generation_metrics = []
        self.generate = self.flowblock_generate

    def _get_embedding_layer(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "model"):
            return self.model.model.model.word_embeddings
        return self.model.model.word_embeddings

    def _make_block_locs(self, first_block_start, total_length, block_length):
        locs = []
        for start in range(first_block_start, total_length, block_length):
            locs.append(BlockLoc(start, min(start + block_length, total_length)))
        return locs

    def _new_block_state(self, x, loc):
        return {
            "active_index": (x[:, loc.start:loc.end] == self.decoder.mask_id).clone(),
            "embeddings": None,
            "steps": 0,
            "first_exposed_top1": None,
            "first_exposed_confidence": None,
            "latest_info": None,
            "breakflag": False,
            "frontier_confidence": 0.0,
            "frontier_confidence_per_seq": None,
            "prev_max_indices": None,
        }

    def _frontier_confidence(self, info):
        active_index = info["active_index"]
        mask_after = info["mask_index_after"] & active_index
        max_probs = info["max_probs"]
        values = []
        for row in range(mask_after.shape[0]):
            open_positions = torch.nonzero(mask_after[row], as_tuple=False)
            if open_positions.numel() > 0:
                values.append(max_probs[row, open_positions[0].item()])
            else:
                active_probs = max_probs[row][active_index[row]]
                if active_probs.numel() > 0:
                    values.append(active_probs.min())
        if not values:
            return 1.0
        return float(torch.stack(values).min().item())

    def _frontier_confidence_per_seq(self, info):
        """Per-sequence variant of _frontier_confidence, returns float tensor [B].

        Picks each row's leftmost still-masked active position's max_prob; falls
        back to min(max_prob over active) when no masked-after positions remain;
        defaults to 1.0 when a row has no active positions.
        """
        active_index = info["active_index"]
        mask_after = info["mask_index_after"] & active_index
        max_probs = info["max_probs"]
        B = max_probs.shape[0]
        has_masked = mask_after.any(dim=1)
        first_idx = mask_after.to(torch.int64).argmax(dim=1)
        first_prob = torch.gather(max_probs, 1, first_idx.unsqueeze(1)).squeeze(1)
        active_for_min = torch.where(
            active_index, max_probs, max_probs.new_full((), float("inf"))
        )
        has_active = active_index.any(dim=1)
        active_min = active_for_min.min(dim=1).values
        ones = max_probs.new_ones((B,))
        fallback = torch.where(has_active, active_min, ones)
        return torch.where(has_masked, first_prob, fallback)

    def _da_wave_reset(self, batch_size, device, num_blocks=1, dtype=torch.float32):
        """Initialize per-run DA-Wave state (called at flowblock_generate entry)."""
        self._da_d = torch.full((batch_size,), self.da_wave_d_init, device=device, dtype=dtype)
        init_spawn = self.da_wave_spawn_low + self.da_wave_d_init * (
            self.da_wave_spawn_high - self.da_wave_spawn_low
        )
        init_commit = self.da_wave_commit_low + self.da_wave_d_init * (
            self.da_wave_commit_high - self.da_wave_commit_low
        )
        self._spawn_thr_per_seq = torch.full(
            (batch_size,), init_spawn, device=device, dtype=dtype
        )
        self._commit_thr_per_seq = torch.full(
            (batch_size,), init_commit, device=device, dtype=dtype
        )
        self._da_step_count = 0
        self._da_wave_d_trajectory = []
        self._da_num_blocks = max(int(num_blocks), 1)
        self._da_current_block_id = 0

    def _da_wave_observe(self, active_block_states):
        """Aggregate (residual, churn, frontier_gap) across all active blocks,
        update EMA-smoothed per-sequence difficulty d[b].
        """
        if self._da_d is None or not active_block_states:
            return
        device = self._da_d.device
        dtype = self._da_d.dtype
        B = self._da_d.shape[0]
        residual_sum = torch.zeros(B, device=device, dtype=dtype)
        residual_count = torch.zeros(B, device=device, dtype=dtype)
        churn_sum = torch.zeros(B, device=device, dtype=dtype)
        churn_count = torch.zeros(B, device=device, dtype=dtype)
        fgap = torch.zeros(B, device=device, dtype=dtype)
        for state in active_block_states:
            info = state.get("latest_info")
            if info is None:
                continue
            active = info["active_index"]
            mask_after = info["mask_index_after"]
            max_probs = info["max_probs"].to(dtype)
            max_indices = info["max_indices"]
            resid_mask = (active & mask_after).to(dtype)
            residual_sum += ((1.0 - max_probs) * resid_mask).sum(dim=1)
            residual_count += resid_mask.sum(dim=1)
            prev = state.get("prev_max_indices")
            if prev is not None:
                ch_mask = (active & (max_indices != prev)).to(dtype)
                active_f = active.to(dtype)
                churn_sum += ch_mask.sum(dim=1)
                churn_count += active_f.sum(dim=1)
            state["prev_max_indices"] = max_indices.detach()
            frontier_per_seq = state.get("frontier_confidence_per_seq")
            if frontier_per_seq is not None:
                gap_block = (self._spawn_thr_per_seq - frontier_per_seq.to(dtype)).clamp(min=0.0) / 0.5
                gap_block = gap_block.clamp(max=1.0)
                fgap = torch.maximum(fgap, gap_block)
        r = torch.where(
            residual_count > 0,
            residual_sum / residual_count.clamp(min=1.0),
            torch.zeros_like(residual_sum),
        ).clamp(0.0, 1.0)
        c = torch.where(
            churn_count > 0,
            churn_sum / churn_count.clamp(min=1.0),
            torch.zeros_like(churn_sum),
        ).clamp(0.0, 1.0)
        g = fgap.clamp(0.0, 1.0)
        w_r, w_c, w_g = self.da_wave_weights
        raw_d = w_r * r + w_c * c + w_g * g
        if self.da_wave_alpha_down >= 0.0:
            # Asymmetric EMA: rises slowly (alpha_up), falls fast (alpha_down).
            alpha_up = self.da_wave_alpha
            alpha_down = self.da_wave_alpha_down
            is_rising = raw_d > self._da_d
            alpha_per_seq = torch.where(
                is_rising,
                torch.full_like(self._da_d, alpha_up),
                torch.full_like(self._da_d, alpha_down),
            )
            self._da_d = (alpha_per_seq * self._da_d + (1.0 - alpha_per_seq) * raw_d).clamp(0.0, 1.0)
        else:
            self._da_d = (self.da_wave_alpha * self._da_d + (1.0 - self.da_wave_alpha) * raw_d).clamp(0.0, 1.0)
        if self.da_wave_record_trajectory:
            self._da_wave_d_trajectory.append(self._da_d.detach().to(torch.float32).cpu().tolist())

    def _da_wave_update_thresholds(self):
        """Map EMA difficulty d[b] to per-seq spawn/commit thresholds with per-step max-delta clip.

        When position_beta > 0, subtract `position_beta * block_id_norm` from
        both targets to relax thresholds on late-position blocks (more context).
        """
        if self._da_d is None or self._spawn_thr_per_seq is None or self._commit_thr_per_seq is None:
            return
        position_norm = float(self._da_current_block_id) / float(max(self._da_num_blocks, 1))
        position_offset = self.da_wave_position_beta * position_norm
        target_spawn = self.da_wave_spawn_low + self._da_d * (
            self.da_wave_spawn_high - self.da_wave_spawn_low
        ) - position_offset
        target_commit = self.da_wave_commit_low + self._da_d * (
            self.da_wave_commit_high - self.da_wave_commit_low
        ) - position_offset
        dspawn = (target_spawn - self._spawn_thr_per_seq).clamp(
            -self.da_wave_max_delta_spawn, self.da_wave_max_delta_spawn
        )
        dcommit = (target_commit - self._commit_thr_per_seq).clamp(
            -self.da_wave_max_delta_commit, self.da_wave_max_delta_commit
        )
        # Clamp final thresholds to a safe range. The lower bound 0.1 prevents
        # position bias + high alpha_down from collapsing thresholds to ~0.
        self._spawn_thr_per_seq = (self._spawn_thr_per_seq + dspawn).clamp(0.1, 1.0)
        self._commit_thr_per_seq = (self._commit_thr_per_seq + dcommit).clamp(0.1, 1.0)

    def _commit_metric(self, block_id, loc, state, x):
        committed = x[:, loc.start:loc.end].detach().clone()
        active_index = state["active_index"]
        first_top1 = state["first_exposed_top1"]
        first_conf = state["first_exposed_confidence"]
        if first_top1 is not None and active_index.any():
            same = (first_top1[active_index] == committed[active_index]).to(torch.float32)
            self_stabilization_rate = float(same.mean().item())
        else:
            self_stabilization_rate = 1.0

        active_tokens = committed[active_index].detach().cpu().tolist()
        first_tokens = first_top1[active_index].detach().cpu().tolist() if first_top1 is not None and active_index.any() else []
        first_conf_values = first_conf[active_index].detach().to(torch.float32).cpu().tolist() if first_conf is not None and active_index.any() else []
        return {
            "block_id": int(block_id),
            "start": int(loc.start),
            "end": int(loc.end),
            "steps_to_commit": int(state["steps"]),
            "self_stabilization_rate": self_stabilization_rate,
            "committed_tokens": active_tokens,
            "first_exposed_top1": first_tokens,
            "first_exposed_confidence": first_conf_values,
            "frontier_confidence_at_commit": float(state["frontier_confidence"]),
        }

    def _install_attention_profiler(self, profiler):
        try:
            from dinfer.model import modeling_llada2_moe_sglang
            modeling_llada2_moe_sglang.FLOWBLOCK_ATTENTION_PROFILER = profiler
        except Exception:
            pass

    def _get_flowblock_active_attn_mask(
        self,
        batch_size,
        active_left,
        active_right,
        block_length,
        cache_length,
        device,
    ):
        """SGLang tail-aligned block-causal mask for an active FlowBlock window."""
        window_len = active_right - active_left
        tail_start = cache_length - window_len
        attn_mask = torch.ones(
            batch_size,
            window_len,
            cache_length,
            device=device,
            dtype=torch.bool,
        )
        for rel_start in range(0, window_len, block_length):
            rel_end = min(rel_start + block_length, window_len)
            allowed_tail_end = tail_start + rel_end
            attn_mask[:, rel_start:rel_end, allowed_tail_end:cache_length] = False
        return attn_mask

    def _drop_downstream_kv(self, past_key_values, downstream_length):
        if downstream_length <= 0:
            return past_key_values
        if isinstance(past_key_values, (list, tuple)):
            return [past_key_value[:, :, :-downstream_length] for past_key_value in past_key_values]
        if hasattr(past_key_values, "_data"):
            past_key_values._data = past_key_values._data[:, :, :, :, :-downstream_length]
            return past_key_values
        return past_key_values

    def _spawn_until_ready(self, active_states, block_locs, left_idx, right_idx, x, fixed_fill=False):
        while right_idx < len(block_locs) and right_idx - left_idx < self.phase1_window_size:
            use_gating = (
                (self.phase1_confidence_gated_spawn or self.da_wave_enabled)
                and not fixed_fill
                and active_states
            )
            if use_gating:
                rightmost = active_states[right_idx - 1]
                if (
                    self.da_wave_enabled
                    and rightmost.get("frontier_confidence_per_seq") is not None
                    and self._spawn_thr_per_seq is not None
                ):
                    frontier_per_seq = rightmost["frontier_confidence_per_seq"]
                    if (frontier_per_seq < self._spawn_thr_per_seq).any():
                        break
                elif rightmost["frontier_confidence"] < self.phase1_spawn_threshold:
                    break
            loc = block_locs[right_idx]
            self.decoder.block_init(x[:, loc.start:loc.end], right_idx)
            active_states[right_idx] = self._new_block_state(x, loc)
            right_idx += 1
        return right_idx

    @torch.no_grad()
    def flowblock_generate(self, prompt, gen_length=128, block_length=128):
        if self.phase1_window_size == 1 and not self.phase1_confidence_gated_spawn:
            start_forwards = self.diff_iteration.num_forwards
            out = super().naive_batching_generate_uniform(prompt, gen_length, block_length)
            total_forwards = self.diff_iteration.num_forwards - start_forwards

            prompt_non_mask = int((prompt != self.decoder.mask_id).sum(dim=-1).min().item())
            first_block_start = (prompt_non_mask // block_length) * block_length
            ref_x = torch.full(
                (prompt.shape[0], out.shape[1]),
                self.decoder.mask_id,
                dtype=torch.long,
                device=out.device,
            )
            copy_len = min(prompt.shape[1], out.shape[1])
            ref_x[:, :copy_len] = prompt[:, :copy_len].to(out.device)
            block_metrics = []
            for block_id, start in enumerate(range(first_block_start, out.shape[1], block_length)):
                end = min(start + block_length, out.shape[1])
                active_index = ref_x[:, start:end] == self.decoder.mask_id
                committed = out[:, start:end]
                committed_tokens = committed[active_index].detach().cpu().tolist()
                block_metrics.append({
                    "block_id": int(block_id),
                    "start": int(start),
                    "end": int(end),
                    "steps_to_commit": None,
                    "self_stabilization_rate": None,
                    "committed_tokens": committed_tokens,
                    "first_exposed_top1": [],
                    "first_exposed_confidence": [],
                    "frontier_confidence_at_commit": None,
                })
            generated_tokens = int((out[0] != self.decoder.eos_id).sum().item() - prompt.shape[1])
            self.last_generation_metrics = [{
                "mode": "flowblock_phase1_w1_dmax_reference",
                "window_size": 1,
                "gated_spawn": False,
                "spawn_threshold": float(self.phase1_spawn_threshold),
                "commit_threshold": float(self.phase1_commit_threshold),
                "block_length": int(block_length),
                "total_forward_calls": int(total_forwards),
                "generated_tokens": int(max(generated_tokens, 0)),
                "tpf_system": float(max(generated_tokens, 0) / total_forwards) if total_forwards > 0 else 0.0,
                "blocks": block_metrics if getattr(self, "phase1_record_blocks", True) else [],
                "attention_entropy": [],
            }]
            return out

        batch_size = prompt.shape[0]
        prompt_length = prompt.shape[1]
        num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        new_gen_length = total_length - prompt_length

        mask_length = (max(self.cache_factory.max_length, prompt_length + gen_length) + block_length - 1) // block_length * block_length
        attn_mask_num_blocks = mask_length // block_length
        bd_attn_mask = self._get_bd_attn_mask(batch_size, attn_mask_num_blocks, block_length)
        pos_ids = self._get_pos_ids(batch_size, total_length, self.model.device)

        x = TokenArray(prompt, new_gen_length, self.decoder.mask_id, self.decoder.eos_id, self.model.device)
        it = self.iterator_factory.create(x, block_length)
        first_block_start = it._get_first_block_start()
        block_locs = self._make_block_locs(first_block_start, total_length, block_length)
        kv_cache = self.cache_factory.create()

        prefill_length = max((first_block_start // block_length) * block_length, block_length)
        self.block_runner.prefill(
            self.model,
            x[:, :prefill_length],
            kv_cache,
            pos_ids[:, :prefill_length],
            bd_attn_mask[:, :prefill_length, :prefill_length],
            self.prefilling_limit,
            block_length,
        )

        embedding_layer = self._get_embedding_layer()
        start_forwards = self.diff_iteration.num_forwards
        self.diff_iteration.iter_no = 0
        left_idx = 0
        right_idx = 0
        active_states = {}
        block_metrics = []
        terminated = False
        kv_refresh_forwards = 0
        kv_refresh_piggyback_blocks = 0
        pending_refresh_locs = []
        profiler = None
        if self.phase1_profile_attention:
            profiler = FlowBlockAttentionProfiler(self.phase1_attention_layers, block_length)
        self._install_attention_profiler(profiler)

        if self.da_wave_enabled:
            self._da_wave_reset(
                batch_size=batch_size,
                device=self.model.device,
                num_blocks=len(block_locs),
            )

        try:
            right_idx = self._spawn_until_ready(
                active_states,
                block_locs,
                left_idx,
                right_idx,
                x,
                fixed_fill=not self.phase1_confidence_gated_spawn,
            )
            while left_idx < len(block_locs) and active_states and not terminated:
                active_left = block_locs[left_idx].start
                active_right = block_locs[right_idx - 1].end
                # Match DMax cross_block_update: carry committed blocks in the
                # next main forward, use only active-block logits, and then
                # write the committed tail KV back into the frozen prefix.
                refresh_left = pending_refresh_locs[0].start if pending_refresh_locs else active_left
                refresh_length = active_left - refresh_left
                forward_left = refresh_left
                forward_right = active_right
                window_len = active_right - active_left
                forward_len = forward_right - forward_left

                kv_cache.extend_cache(forward_right)
                past_key_values, replace_position = kv_cache.get_key_values(forward_left, forward_right)

                embed_chunks = []
                for loc in pending_refresh_locs:
                    embed_chunks.append(embedding_layer(x[:, loc.start:loc.end]))
                for idx in range(left_idx, right_idx):
                    loc = block_locs[idx]
                    state = active_states[idx]
                    if state["embeddings"] is None:
                        embed_chunks.append(embedding_layer(x[:, loc.start:loc.end]))
                    else:
                        embed_chunks.append(state["embeddings"])
                window_embeddings = _contiguous(torch.cat(embed_chunks, dim=1))

                if profiler is not None:
                    profiler.begin_step(active_left, active_right, x.data, self.decoder.mask_id, forward_left=forward_left)

                if self.backend == "sglang":
                    active_attn_mask = self._get_flowblock_active_attn_mask(
                        batch_size,
                        forward_left,
                        forward_right,
                        block_length,
                        kv_cache.past_key_values._data.shape[4],
                        x.data.device,
                    )
                else:
                    active_attn_mask = bd_attn_mask[:, forward_left:forward_right, :forward_right]

                output = self.model(
                    None,
                    inputs_embeds=window_embeddings,
                    position_ids=_contiguous(pos_ids[:, forward_left:forward_right]),
                    use_cache=True,
                    past_key_values=past_key_values,
                    attention_mask=active_attn_mask,
                    replace_position=(0, 0) if self.backend == 'sglang' else replace_position,
                )
                logits = output.logits
                self.diff_iteration.num_forwards += 1
                self.diff_iteration.iter_no += 1

                if refresh_length > 0:
                    refreshed_past_key_values = self._drop_downstream_kv(output.past_key_values, window_len)
                    kv_cache.range_update(refreshed_past_key_values, 0, active_left, refresh_length)
                    kv_refresh_piggyback_blocks += len(pending_refresh_locs)
                    pending_refresh_locs = []

                acceptance_threshold_arg = (
                    self._commit_thr_per_seq
                    if self.da_wave_enabled and self._commit_thr_per_seq is not None
                    else self.phase1_commit_threshold
                )
                for idx in range(left_idx, right_idx):
                    loc = block_locs[idx]
                    offset = loc.start - forward_left
                    state = active_states[idx]
                    breakflag, embeddings, info = self.decoder.decode_uniform(
                        logits[:, offset:offset + (loc.end - loc.start)],
                        loc.start,
                        loc.end,
                        x,
                        state["active_index"],
                        embedding_layer,
                        prev_embeddings=state["embeddings"],
                        iter_threshold=self.decoder.threshold,
                        return_info=True,
                        acceptance_threshold=acceptance_threshold_arg,
                    )
                    state["embeddings"] = embeddings
                    state["steps"] += 1
                    state["latest_info"] = info
                    state["breakflag"] = bool(breakflag)
                    if state["steps"] >= block_length:
                        state["breakflag"] = True
                    state["frontier_confidence"] = self._frontier_confidence(info)
                    if self.da_wave_enabled:
                        state["frontier_confidence_per_seq"] = self._frontier_confidence_per_seq(info)
                    if state["first_exposed_top1"] is None:
                        state["first_exposed_top1"] = info["max_indices"].detach().clone()
                        state["first_exposed_confidence"] = info["max_probs"].detach().clone()

                if self.da_wave_enabled:
                    active_states_list = [active_states[idx] for idx in range(left_idx, right_idx)]
                    if self._da_step_count >= self.da_wave_warmup_steps:
                        self._da_wave_observe(active_states_list)
                    else:
                        # During warmup, still cache prev_max_indices so churn can warm up.
                        for st in active_states_list:
                            info_w = st.get("latest_info")
                            if info_w is not None:
                                st["prev_max_indices"] = info_w["max_indices"].detach()
                    self._da_step_count += 1

                committed_any = False
                committed_blocks = []
                while left_idx in active_states and active_states[left_idx]["breakflag"]:
                    loc = block_locs[left_idx]
                    state = active_states[left_idx]
                    block_metrics.append(self._commit_metric(left_idx, loc, state, x))
                    committed_blocks.append((left_idx, loc))
                    committed_any = True
                    eos_idx = torch.any(x[:, loc.start:loc.end] == self.decoder.eos_id, dim=1)
                    if self.early_stop:
                        x[eos_idx, loc.end:] = self.decoder.eos_id
                    del active_states[left_idx]
                    left_idx += 1
                    if self.early_stop and torch.all(eos_idx):
                        terminated = True
                        break

                if committed_any:
                    pending_refresh_locs.extend(committed_loc for _, committed_loc in committed_blocks)

                if self.da_wave_enabled and (
                    committed_any
                    or self._da_step_count % self.da_wave_update_k == 0
                ):
                    # Use leftmost active block as the position anchor; that's
                    # the block currently being held up by the commit threshold,
                    # so its position is what should drive the bias.
                    self._da_current_block_id = left_idx
                    self._da_wave_update_thresholds()

                if not terminated:
                    right_idx = self._spawn_until_ready(active_states, block_locs, left_idx, right_idx, x)

        finally:
            self._install_attention_profiler(None)

        total_forwards = self.diff_iteration.num_forwards - start_forwards
        generated_tokens = int((x.data[0] != self.decoder.eos_id).sum().item() - prompt.shape[1])
        metrics_entry = {
            "mode": "flowblock_phase1",
            "window_size": int(self.phase1_window_size),
            "gated_spawn": bool(self.phase1_confidence_gated_spawn),
            "spawn_threshold": float(self.phase1_spawn_threshold),
            "commit_threshold": float(self.phase1_commit_threshold),
            "block_length": int(block_length),
            "total_forward_calls": int(total_forwards),
            "kv_refresh_forwards": int(kv_refresh_forwards),
            "kv_refresh_piggyback_blocks": int(kv_refresh_piggyback_blocks),
            "generated_tokens": int(max(generated_tokens, 0)),
            "tpf_system": float(max(generated_tokens, 0) / total_forwards) if total_forwards > 0 else 0.0,
            "blocks": block_metrics if getattr(self, "phase1_record_blocks", True) else [],
            "attention_entropy": profiler.records if profiler is not None else [],
        }
        if self.da_wave_enabled:
            metrics_entry["da_wave_enabled"] = True
            metrics_entry["da_wave_spawn_low"] = float(self.da_wave_spawn_low)
            metrics_entry["da_wave_spawn_high"] = float(self.da_wave_spawn_high)
            metrics_entry["da_wave_commit_low"] = float(self.da_wave_commit_low)
            metrics_entry["da_wave_commit_high"] = float(self.da_wave_commit_high)
            metrics_entry["da_wave_alpha"] = float(self.da_wave_alpha)
            metrics_entry["da_wave_alpha_down"] = float(self.da_wave_alpha_down)
            metrics_entry["da_wave_position_beta"] = float(self.da_wave_position_beta)
            metrics_entry["da_wave_num_blocks"] = int(self._da_num_blocks)
            metrics_entry["da_wave_weights"] = list(self.da_wave_weights)
            metrics_entry["da_wave_update_k"] = int(self.da_wave_update_k)
            metrics_entry["da_wave_warmup_steps"] = int(self.da_wave_warmup_steps)
            metrics_entry["da_wave_d_final"] = (
                self._da_d.detach().to(torch.float32).cpu().tolist()
                if self._da_d is not None else None
            )
            metrics_entry["da_wave_spawn_final"] = (
                self._spawn_thr_per_seq.detach().to(torch.float32).cpu().tolist()
                if self._spawn_thr_per_seq is not None else None
            )
            metrics_entry["da_wave_commit_final"] = (
                self._commit_thr_per_seq.detach().to(torch.float32).cpu().tolist()
                if self._commit_thr_per_seq is not None else None
            )
            metrics_entry["da_wave_step_count"] = int(self._da_step_count)
            if self.da_wave_record_trajectory:
                metrics_entry["da_wave_d_trajectory"] = list(self._da_wave_d_trajectory)
        self.last_generation_metrics = [metrics_entry]
        logger.info(f'The number of diffusion iterations: {self.num_forwards}')
        return x.get_generated_tokens()


class FlowBlockJointDiffusionLLM(JointThresholdBlockDiffusionLLM):
    """Wavefront-parallel decoder that drives multiple active blocks under a
    W-shaped attention window while keeping LLaDA2.1's native joint M2T/T2T
    edit decoding as the per-block commit mechanism.

    This is the LLaDA2.1 counterpart of FlowBlockDiffusionLLM. Differences:
      * No hybrid soft-embedding state. Upstream block "soft state" is the
        in-place token-id draft, fed to the model via word_embeddings.
      * Per-block commit signal is decoder.decode_joint's ``finished`` flag
        (M2T saturation + T2T post-edit budget exhaustion), NOT a confidence
        acceptance threshold.
      * Per-step model forward covers all active blocks; logits are sliced
        per block and routed to decoder.decode_joint individually.

    Spawn gating supports four strategies via ``phase1_spawn_signal``:
      * "fixed"             : always spawn while window has room
      * "acceptance_ratio"  : fraction of in-block mask positions whose
                              max_prob >= decoder.threshold (LLaDA2.1 native)
      * "max_prob"          : DMax-style frontier max_prob of leftmost masked
                              position (direct adaptation, may be non-monotonic)
      * "max_prob_ever"     : running max of the above (monotone proxy)
    """
    def __init__(
        self,
        model,
        decoder,
        iterator_factory,
        cache_factory,
        early_stop=True,
        maximum_unroll=1,
        expected_tpf=15,
        backend='vllm',
        mini_batch_size=4,
        prefilling_limit=128,
        use_naive_batching=True,
        phase1_window_size=2,
        phase1_spawn_signal='fixed',
        phase1_spawn_threshold=0.5,
        phase1_profile_attention=False,
        phase1_attention_layers=None,
        phase1_record_blocks=True,
    ):
        super().__init__(
            model,
            decoder,
            iterator_factory,
            cache_factory,
            early_stop=early_stop,
            maximum_unroll=maximum_unroll,
            expected_tpf=expected_tpf,
            backend=backend,
            mini_batch_size=mini_batch_size,
            prefilling_limit=prefilling_limit,
            use_naive_batching=use_naive_batching,
        )
        self.phase1_window_size = max(int(phase1_window_size), 1)
        signal = str(phase1_spawn_signal).lower()
        if signal not in ('fixed', 'acceptance_ratio', 'max_prob', 'max_prob_ever'):
            raise ValueError(
                f"phase1_spawn_signal must be one of "
                f"['fixed', 'acceptance_ratio', 'max_prob', 'max_prob_ever']; got {signal}"
            )
        self.phase1_spawn_signal = signal
        self.phase1_spawn_threshold = float(phase1_spawn_threshold)
        self.phase1_profile_attention = bool(phase1_profile_attention)
        self.phase1_record_blocks = bool(phase1_record_blocks)
        if phase1_attention_layers is None:
            phase1_attention_layers = (0, 24, 55)
        self.phase1_attention_layers = tuple(int(x) for x in phase1_attention_layers)
        self.last_generation_metrics = []
        self.generate = self.flowblock_joint_generate

    # ------------------------------------------------------------------
    # Helpers copied from FlowBlockDiffusionLLM (kept inline to avoid
    # restructuring the existing class hierarchy in this baseline drop).
    # ------------------------------------------------------------------
    def _get_embedding_layer(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "model"):
            return self.model.model.model.word_embeddings
        return self.model.model.word_embeddings

    def _make_block_locs(self, first_block_start, total_length, block_length):
        locs = []
        for start in range(first_block_start, total_length, block_length):
            locs.append(BlockLoc(start, min(start + block_length, total_length)))
        return locs

    def _get_flowblock_active_attn_mask(
        self,
        batch_size,
        active_left,
        active_right,
        block_length,
        cache_length,
        device,
    ):
        """SGLang tail-aligned block-causal mask for an active FlowBlock window."""
        window_len = active_right - active_left
        tail_start = cache_length - window_len
        attn_mask = torch.ones(
            batch_size,
            window_len,
            cache_length,
            device=device,
            dtype=torch.bool,
        )
        for rel_start in range(0, window_len, block_length):
            rel_end = min(rel_start + block_length, window_len)
            allowed_tail_end = tail_start + rel_end
            attn_mask[:, rel_start:rel_end, allowed_tail_end:cache_length] = False
        return attn_mask

    def _drop_downstream_kv(self, past_key_values, downstream_length):
        if downstream_length <= 0:
            return past_key_values
        if isinstance(past_key_values, (list, tuple)):
            return [past_key_value[:, :, :-downstream_length] for past_key_value in past_key_values]
        if hasattr(past_key_values, "_data"):
            past_key_values._data = past_key_values._data[:, :, :, :, :-downstream_length]
            return past_key_values
        return past_key_values

    def _install_attention_profiler(self, profiler):
        try:
            from dinfer.model import modeling_llada2_moe_sglang
            modeling_llada2_moe_sglang.FLOWBLOCK_ATTENTION_PROFILER = profiler
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Joint-specific helpers
    # ------------------------------------------------------------------
    def _new_joint_block_state(self, x, loc):
        block_tokens = x[:, loc.start:loc.end]
        return {
            "prompt_mask": (block_tokens != self.decoder.mask_id).detach().clone(),
            "post_edit_steps": torch.zeros(x.batch_size, dtype=torch.int32, device=block_tokens.device),
            "finished": torch.zeros(x.batch_size, dtype=torch.bool, device=block_tokens.device),
            "steps": 0,
            "breakflag": False,
            "first_exposed_top1": None,
            "first_exposed_confidence": None,
            "frontier_signal": 0.0,
            "frontier_signal_ever": 0.0,
        }

    def _compute_spawn_signal(self, state, logits, block_tokens):
        """Return scalar in [0, 1] that gating compares against spawn_threshold.

        For "fixed", returns 1.0 (always allow spawn upstream).
        For other modes, computes a per-block signal then aggregates across batch.
        """
        if self.phase1_spawn_signal == 'fixed':
            return 1.0

        with torch.no_grad():
            probs = torch.softmax(logits.float(), dim=-1)
            max_probs = probs.max(dim=-1).values  # [B, block_len]
            mask_index = (block_tokens == self.decoder.mask_id)  # [B, block_len]

            if self.phase1_spawn_signal == 'acceptance_ratio':
                tau_mask = float(self.decoder.threshold)
                acceptable = (max_probs >= tau_mask) & mask_index
                n_mask = mask_index.sum(dim=-1).clamp(min=1).float()
                ratio = (acceptable.sum(dim=-1).float() / n_mask)
                return float(ratio.min().item())

            # "max_prob": frontier leftmost still-masked position's max_prob
            values = []
            for row in range(max_probs.shape[0]):
                row_mask = mask_index[row]
                if bool(row_mask.any().item()):
                    open_positions = torch.nonzero(row_mask, as_tuple=False)
                    values.append(max_probs[row, open_positions[0].item()])
                else:
                    # block has no masks left; use min over previously-unmasked positions
                    values.append(max_probs[row].min())
            current = float(torch.stack(values).min().item()) if values else 1.0

            if self.phase1_spawn_signal == 'max_prob_ever':
                state["frontier_signal_ever"] = max(state.get("frontier_signal_ever", 0.0), current)
                return state["frontier_signal_ever"]
            return current

    def _spawn_until_ready(self, active_states, block_locs, left_idx, right_idx, x):
        """Spawn blocks until active window is full or gating defers.

        Spawn is permitted when either:
          * phase1_spawn_signal == "fixed"  (always spawn while room)
          * rightmost active block's frontier_signal >= phase1_spawn_threshold
        On the very first spawn (no active state yet) we always allow it,
        otherwise generation cannot start.
        """
        while right_idx < len(block_locs) and right_idx - left_idx < self.phase1_window_size:
            if self.phase1_spawn_signal != 'fixed' and active_states:
                rightmost_state = active_states.get(right_idx - 1)
                if rightmost_state is not None and rightmost_state["frontier_signal"] < self.phase1_spawn_threshold:
                    break
            loc = block_locs[right_idx]
            self.decoder.block_init(x[:, loc.start:loc.end], right_idx)
            active_states[right_idx] = self._new_joint_block_state(x, loc)
            right_idx += 1
        return right_idx

    def _commit_metric_joint(self, block_id, loc, state, x):
        committed = x[:, loc.start:loc.end].detach().clone()
        active_index = (~state["prompt_mask"])
        first_top1 = state["first_exposed_top1"]
        first_conf = state["first_exposed_confidence"]
        if first_top1 is not None and active_index.any():
            same = (first_top1[active_index] == committed[active_index]).to(torch.float32)
            self_stabilization_rate = float(same.mean().item())
        else:
            self_stabilization_rate = 1.0

        active_tokens = committed[active_index].detach().cpu().tolist()
        first_tokens = first_top1[active_index].detach().cpu().tolist() if first_top1 is not None and active_index.any() else []
        first_conf_values = first_conf[active_index].detach().to(torch.float32).cpu().tolist() if first_conf is not None and active_index.any() else []
        return {
            "block_id": int(block_id),
            "start": int(loc.start),
            "end": int(loc.end),
            "steps_to_commit": int(state["steps"]),
            "self_stabilization_rate": self_stabilization_rate,
            "committed_tokens": active_tokens,
            "first_exposed_top1": first_tokens,
            "first_exposed_confidence": first_conf_values,
            "frontier_signal_at_commit": float(state["frontier_signal"]),
            "post_edit_steps_at_commit": state["post_edit_steps"].detach().cpu().tolist(),
        }

    # ------------------------------------------------------------------
    # Main generation entry
    # ------------------------------------------------------------------
    @torch.no_grad()
    def flowblock_joint_generate(self, prompt, gen_length=128, block_length=128):
        # W=1 + fixed spawn -> degenerate to JointThresholdBlockDiffusionLLM
        if self.phase1_window_size == 1 and self.phase1_spawn_signal == 'fixed':
            start_forwards = self.diff_iteration.num_forwards
            out = super().joint_threshold_generate(prompt, gen_length, block_length)
            total_forwards = self.diff_iteration.num_forwards - start_forwards

            prompt_non_mask = int((prompt != self.decoder.mask_id).sum(dim=-1).min().item())
            first_block_start = (prompt_non_mask // block_length) * block_length
            ref_x = torch.full(
                (prompt.shape[0], out.shape[1]),
                self.decoder.mask_id,
                dtype=torch.long,
                device=out.device,
            )
            copy_len = min(prompt.shape[1], out.shape[1])
            ref_x[:, :copy_len] = prompt[:, :copy_len].to(out.device)
            block_metrics = []
            for block_id, start in enumerate(range(first_block_start, out.shape[1], block_length)):
                end = min(start + block_length, out.shape[1])
                active_index = ref_x[:, start:end] == self.decoder.mask_id
                committed = out[:, start:end]
                committed_tokens = committed[active_index].detach().cpu().tolist()
                block_metrics.append({
                    "block_id": int(block_id),
                    "start": int(start),
                    "end": int(end),
                    "steps_to_commit": None,
                    "self_stabilization_rate": None,
                    "committed_tokens": committed_tokens,
                    "first_exposed_top1": [],
                    "first_exposed_confidence": [],
                    "frontier_signal_at_commit": None,
                    "post_edit_steps_at_commit": None,
                })
            generated_tokens = int((out[0] != self.decoder.eos_id).sum().item() - prompt.shape[1])
            self.last_generation_metrics = [{
                "mode": "flowblock_joint_w1_llada21_reference",
                "window_size": 1,
                "spawn_signal": self.phase1_spawn_signal,
                "spawn_threshold": float(self.phase1_spawn_threshold),
                "block_length": int(block_length),
                "total_forward_calls": int(total_forwards),
                "generated_tokens": int(max(generated_tokens, 0)),
                "tpf_system": float(max(generated_tokens, 0) / total_forwards) if total_forwards > 0 else 0.0,
                "blocks": block_metrics if getattr(self, "phase1_record_blocks", True) else [],
                "attention_entropy": [],
            }]
            return out

        batch_size = prompt.shape[0]
        prompt_length = prompt.shape[1]
        num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        new_gen_length = total_length - prompt_length

        mask_length = (max(self.cache_factory.max_length, prompt_length + gen_length) + block_length - 1) // block_length * block_length
        attn_mask_num_blocks = mask_length // block_length
        bd_attn_mask = self._get_bd_attn_mask(batch_size, attn_mask_num_blocks, block_length)
        pos_ids = self._get_pos_ids(batch_size, total_length, self.model.device)

        x = TokenArray(prompt, new_gen_length, self.decoder.mask_id, self.decoder.eos_id, self.model.device)
        it = self.iterator_factory.create(x, block_length)
        first_block_start = it._get_first_block_start()
        block_locs = self._make_block_locs(first_block_start, total_length, block_length)
        kv_cache = self.cache_factory.create()

        prefill_length = max((first_block_start // block_length) * block_length, block_length)
        self.block_runner.prefill(
            self.model,
            x[:, :prefill_length],
            kv_cache,
            pos_ids[:, :prefill_length],
            bd_attn_mask[:, :prefill_length, :prefill_length],
            self.prefilling_limit,
            block_length,
        )

        embedding_layer = self._get_embedding_layer()
        start_forwards = self.diff_iteration.num_forwards
        self.diff_iteration.iter_no = 0
        left_idx = 0
        right_idx = 0
        active_states = {}
        block_metrics = []
        terminated = False
        kv_refresh_piggyback_blocks = 0
        pending_refresh_locs = []
        profiler = None
        if self.phase1_profile_attention:
            profiler = FlowBlockAttentionProfiler(self.phase1_attention_layers, block_length)
        self._install_attention_profiler(profiler)

        # Per-block step cap (mirrors decode_joint's max_iterations safety net)
        max_block_steps = block_length + int(self.decoder.max_post_edit_steps) + 1

        try:
            right_idx = self._spawn_until_ready(active_states, block_locs, left_idx, right_idx, x)
            while left_idx < len(block_locs) and active_states and not terminated:
                active_left = block_locs[left_idx].start
                active_right = block_locs[right_idx - 1].end

                # Forward window includes any blocks committed but whose KV
                # has not yet been written back into the frozen prefix.
                refresh_left = pending_refresh_locs[0].start if pending_refresh_locs else active_left
                refresh_length = active_left - refresh_left
                forward_left = refresh_left
                forward_right = active_right
                window_len = active_right - active_left
                forward_len = forward_right - forward_left

                kv_cache.extend_cache(forward_right)
                past_key_values, replace_position = kv_cache.get_key_values(forward_left, forward_right)

                # Build embeddings from current token-id draft (no hybrid state)
                embed_chunks = []
                for loc in pending_refresh_locs:
                    embed_chunks.append(embedding_layer(x[:, loc.start:loc.end]))
                for idx in range(left_idx, right_idx):
                    loc = block_locs[idx]
                    embed_chunks.append(embedding_layer(x[:, loc.start:loc.end]))
                window_embeddings = _contiguous(torch.cat(embed_chunks, dim=1))

                if profiler is not None:
                    profiler.begin_step(active_left, active_right, x.data, self.decoder.mask_id, forward_left=forward_left)

                if self.backend == "sglang":
                    active_attn_mask = self._get_flowblock_active_attn_mask(
                        batch_size,
                        forward_left,
                        forward_right,
                        block_length,
                        kv_cache.past_key_values._data.shape[4],
                        x.data.device,
                    )
                else:
                    active_attn_mask = bd_attn_mask[:, forward_left:forward_right, :forward_right]

                output = self.model(
                    None,
                    inputs_embeds=window_embeddings,
                    position_ids=_contiguous(pos_ids[:, forward_left:forward_right]),
                    use_cache=True,
                    past_key_values=past_key_values,
                    attention_mask=active_attn_mask,
                    replace_position=(0, 0) if self.backend == 'sglang' else replace_position,
                )
                logits = output.logits
                self.diff_iteration.num_forwards += 1
                self.diff_iteration.iter_no += 1

                if refresh_length > 0:
                    refreshed_past_key_values = self._drop_downstream_kv(output.past_key_values, window_len)
                    kv_cache.range_update(refreshed_past_key_values, 0, active_left, refresh_length)
                    kv_refresh_piggyback_blocks += len(pending_refresh_locs)
                    pending_refresh_locs = []

                # Apply LLaDA2.1 joint M2T/T2T decode per active block
                for idx in range(left_idx, right_idx):
                    loc = block_locs[idx]
                    offset = loc.start - forward_left
                    state = active_states[idx]
                    block_logits = logits[:, offset:offset + (loc.end - loc.start)]

                    # Record first-exposure stats before mutation
                    if state["first_exposed_top1"] is None:
                        with torch.no_grad():
                            probs = torch.softmax(block_logits.float(), dim=-1)
                            mp, mi = probs.max(dim=-1)
                            state["first_exposed_top1"] = mi.detach().clone()
                            state["first_exposed_confidence"] = mp.detach().clone()

                    # Spawn signal computed BEFORE in-place token mutation
                    state["frontier_signal"] = self._compute_spawn_signal(
                        state, block_logits, x[:, loc.start:loc.end]
                    )

                    block_tokens_before = x[:, loc.start:loc.end].clone()
                    changed, finished, post_edit_steps, transfer_index = self.decoder.decode_joint(
                        block_logits,
                        loc.start,
                        loc.end,
                        x,
                        state["prompt_mask"],
                        state["post_edit_steps"],
                        state["finished"],
                    )
                    state["post_edit_steps"] = post_edit_steps
                    state["finished"] = finished
                    state["steps"] += 1
                    # Safety net: bound per-block iteration count
                    if state["steps"] >= max_block_steps:
                        state["finished"][:] = True
                    state["breakflag"] = bool(state["finished"].all().item())

                # Commit leftmost finished blocks
                committed_any = False
                committed_blocks = []
                while left_idx in active_states and active_states[left_idx]["breakflag"]:
                    loc = block_locs[left_idx]
                    state = active_states[left_idx]
                    if getattr(self, "phase1_record_blocks", True):
                        block_metrics.append(self._commit_metric_joint(left_idx, loc, state, x))
                    committed_blocks.append((left_idx, loc))
                    committed_any = True
                    eos_idx = torch.any(x[:, loc.start:loc.end] == self.decoder.eos_id, dim=1)
                    if self.early_stop:
                        x[eos_idx, loc.end:] = self.decoder.eos_id
                    del active_states[left_idx]
                    left_idx += 1
                    if self.early_stop and torch.all(eos_idx):
                        terminated = True
                        break

                if committed_any:
                    pending_refresh_locs.extend(committed_loc for _, committed_loc in committed_blocks)

                if not terminated:
                    right_idx = self._spawn_until_ready(active_states, block_locs, left_idx, right_idx, x)

        finally:
            self._install_attention_profiler(None)

        total_forwards = self.diff_iteration.num_forwards - start_forwards
        generated_tokens = int((x.data[0] != self.decoder.eos_id).sum().item() - prompt.shape[1])
        self.last_generation_metrics = [{
            "mode": "flowblock_joint",
            "window_size": int(self.phase1_window_size),
            "spawn_signal": self.phase1_spawn_signal,
            "spawn_threshold": float(self.phase1_spawn_threshold),
            "block_length": int(block_length),
            "total_forward_calls": int(total_forwards),
            "kv_refresh_piggyback_blocks": int(kv_refresh_piggyback_blocks),
            "generated_tokens": int(max(generated_tokens, 0)),
            "tpf_system": float(max(generated_tokens, 0) / total_forwards) if total_forwards > 0 else 0.0,
            "blocks": block_metrics if getattr(self, "phase1_record_blocks", True) else [],
            "attention_entropy": profiler.records if profiler is not None else [],
        }]
        logger.info(f'The number of diffusion iterations: {self.num_forwards}')
        return x.get_generated_tokens()
