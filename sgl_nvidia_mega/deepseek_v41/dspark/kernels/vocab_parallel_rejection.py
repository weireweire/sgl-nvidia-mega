# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Vocab-parallel block-wise rejection of a DSpark verify chain
(SGLANG_OPT_DSV41_DSPARK_VOCAB_PARALLEL_VERIFY).

Each TP rank holds its vocab shard of the target verify logits (pre-softcap, the LM
head's output before the gather) and runs ``blockwise_rejection_triton(shards=TP)``'s
algorithm on it, so the full-vocab logits all-gather is never needed:

1. per shard-aligned stats block: the softcap, the block's max / sum-exp, and the
   target logit at every draft token the rank owns, pushed to every rank;
2. on every rank, the same one-warp accept over the gathered block stats;
3. the rank's blocks of the rejected row's residual Gumbel-max, pushed to every rank;
4. on every rank, the same insert over the gathered block maxima;
5. under a simulated acceptance, after the accept as the gathered path draws it, the
   simulated row's Gumbel-max bonus: per split of the rank's columns, then selected.

Every value, its block and its reduction order are those of the gathered call with
``shards=TP``, so the outputs (and the simulated bonus) match it bit for bit.

The pushes are one-shot ``multimem.st`` into a symmetric buffer, data as its own flag
(Lamport): a word is ready when it is no longer the sentinel, its reader resets it,
and three buffer sets rotate on the rejection noise's step counter.
"""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl
from sglang.kernels.arch import current_arch
from triton.language.extra import libdevice

from sgl_nvidia_mega.deepseek_v41.dspark.kernels.blockwise_rejection import (
    _RESAMPLE_BLOCK,
    _STATS_BLOCK,
    _STEP_SEED_MULT,
    _TL_RAND_MIN,
    RejectionNoise,
    _global_lse,
    _log1p_neg_stable,
    _murmur3_uniform32,
    _step_seed,
    shard_aligned_spans,
)
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.sampled_accept_tail import CommitTail

# Bit pattern of a word not yet pushed; a pushed word never has it.
_SENTINEL = tl.constexpr(-1)
# Canonical NaN that replaces a pushed value whose bits equal the sentinel.
_CANONICAL_NAN = tl.constexpr(0x7FFFFFFF)
_SIM_BLOCK = 4096
_PARITIES = 3
# The fused accept's bound on any cross-rank wait; past it the kernel traps. Above the
# first call's per-rank Triton compile skew.
FUSED_WAIT_TIMEOUT_S = 300.0


@triton.jit
def _push_b32(mc_ptr, value):
    """Thread 0 of the program stores the int32 ``value`` at ``mc_ptr`` of every rank."""
    value = tl.where(value == _SENTINEL, _CANONICAL_NAN, value)
    tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            .reg .u32 %t0;
            mov.u32 %t0, %tid.x;
            setp.eq.u32 %p0, %t0, 0;
            @%p0 multimem.st.relaxed.sys.global.b32 [$1], $2;
            mov.u32 $0, 0;
        }
        """,
        "=r,l,r",
        args=[mc_ptr, value],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _push_f32(mc_ptr, value):
    _push_b32(mc_ptr, value.to(tl.int32, bitcast=True))


@triton.jit
def _wait_words(ptr, offs, mask):
    pending = tl.full((), 1, tl.int32)
    while pending > 0:
        words = tl.load(ptr + offs, mask=mask, other=0, volatile=True)
        pending = tl.sum(tl.where(mask & (words == _SENTINEL), 1, 0), axis=0)


@triton.jit
def _globaltimer():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;",
        "=l,r",
        args=[tl.full((), 0, tl.int32)],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _trap():
    tl.inline_asm_elementwise(
        "trap; mov.u32 $0, 0;",
        "=r,r",
        args=[tl.full((), 0, tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _gathered_value(x, mask, softcap, HAS_SOFTCAP: tl.constexpr):
    """The gathered logits' fp32 value of a shard element: the cast, or the softcap of
    gathered_softcap_logits op for op; masked lanes keep -inf."""
    x = x.to(tl.float32)
    if HAS_SOFTCAP:
        capped = libdevice.tanh(x / softcap) * softcap
        x = tl.where(mask, capped, x)
    return x


@triton.jit
def _vp_stats_kernel(
    mc_ptr,
    shard_logits_ptr,
    shard_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    candidates_ptr,
    candidates_stride,
    target_temp_ptr,
    draft_temp_ptr,
    counter_ptr,
    softcap,
    col0,
    shard_width,
    vocab,
    RANK: tl.constexpr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    SPAN: tl.constexpr,
    ROWS_MAX: tl.constexpr,
    PARITY_WORDS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    req = row // STRIDE
    step = row % STRIDE
    base = (tl.load(counter_ptr) % 3) * PARITY_WORDS
    stats = base
    tok = base + 4 * ROWS_MAX * NUM_BLOCKS
    if step < STRIDE - 1:
        if j < LOCAL_BLOCKS:
            b = RANK * LOCAL_BLOCKS + j
            lane = tl.arange(0, BLOCK)
            local = j * SPAN + lane
            offs = col0 + local
            in_span = lane < SPAN
            t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
            x = tl.load(
                # Four lanes per thread as the gathered fp32 load: the sum-exp's order.
                shard_logits_ptr + row * shard_stride + tl.max_contiguous(local, 4),
                mask=in_span & (offs < vocab),
                other=float("-inf"),
            )
            t = (
                _gathered_value(x, in_span & (offs < vocab), softcap, HAS_SOFTCAP)
                / t_temp
            )
            t_max = tl.max(t, axis=0)
            slot = row * NUM_BLOCKS + b
            _push_f32(mc_ptr + 4 * (stats + slot), t_max)
            _push_f32(
                mc_ptr + 4 * (stats + ROWS_MAX * NUM_BLOCKS + slot),
                tl.where(t_max > float("-inf"), tl.sum(tl.exp(t - t_max)), 0.0),
            )
            if HAS_DRAFT_LOGITS:
                d_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
                d = (
                    tl.load(
                        draft_logits_ptr
                        + req * draft_stride_0
                        + step * draft_stride_1
                        + offs,
                        mask=in_span & (offs < vocab),
                        other=float("-inf"),
                    ).to(tl.float32)
                    / d_temp
                )
                d_max = tl.max(d, axis=0)
                _push_f32(
                    mc_ptr + 4 * (stats + 2 * ROWS_MAX * NUM_BLOCKS + slot), d_max
                )
                _push_f32(
                    mc_ptr + 4 * (stats + 3 * ROWS_MAX * NUM_BLOCKS + slot),
                    tl.where(d_max > float("-inf"), tl.sum(tl.exp(d - d_max)), 0.0),
                )
            if j == 0:
                token = tl.load(candidates_ptr + req * candidates_stride + step + 1).to(
                    tl.int64
                )
                token = tl.minimum(tl.maximum(token, 0), vocab - 1)
                if (token >= col0) & (token < col0 + shard_width):
                    x_tok = tl.load(
                        shard_logits_ptr + row * shard_stride + token - col0
                    )
                    _push_f32(
                        mc_ptr + 4 * (tok + row),
                        _gathered_value(x_tok, True, softcap, HAS_SOFTCAP),
                    )


@triton.jit
def _vp_rejection_kernel(
    correct_len_ptr,
    raw_len_ptr,
    trim_ptr,
    rej_lse_ptr,
    local_ptr,
    candidates_ptr,
    candidates_stride,
    verify_lens_ptr,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    vocab,
    bs,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    ROWS_MAX: tl.constexpr,
    PARITY_WORDS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    seed = _step_seed(key, counter_ptr)
    base = (tl.load(counter_ptr) % 3) * PARITY_WORDS
    plane: tl.constexpr = ROWS_MAX * NUM_BLOCKS
    tok = base + 4 * plane
    # Every word this request reads arrives before any is read or reset.
    cells = tl.arange(0, PADDED_ROWS * NUM_BLOCKS)
    rows_mask = cells < (STRIDE - 1) * NUM_BLOCKS
    row0 = req * STRIDE
    planes = 4 if HAS_DRAFT_LOGITS else 2
    for p in range(planes):
        _wait_words(local_ptr, base + p * plane + row0 * NUM_BLOCKS + cells, rows_mask)
    steps = tl.arange(0, PADDED_ROWS)
    steps_mask = steps < STRIDE - 1
    _wait_words(local_ptr, tok + row0 + steps, steps_mask)
    stats_f = local_ptr.to(tl.pointer_type(tl.float32))
    t_max_ptr = stats_f + base
    t_sumexp_ptr = stats_f + base + plane
    d_max_ptr = stats_f + base + 2 * plane
    d_sumexp_ptr = stats_f + base + 3 * plane
    t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
    d_temp = 1.0
    if HAS_DRAFT_LOGITS:
        d_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
    accepted = tl.zeros((), tl.int32)
    verifying = True
    for i in range(STRIDE - 1):
        if verifying:
            row = req * STRIDE + i
            token = tl.load(candidates_ptr + req * candidates_stride + i + 1).to(
                tl.int64
            )
            valid = (token >= 0) & (token < vocab)
            token = tl.minimum(tl.maximum(token, 0), vocab - 1)
            t_lse = _global_lse(t_max_ptr, t_sumexp_ptr, row, NUM_BLOCKS, PADDED_BLOCKS)
            log_p = tl.load(stats_f + tok + row) / t_temp - t_lse
            log_q = 0.0
            if HAS_DRAFT_LOGITS:
                d_lse = _global_lse(
                    d_max_ptr, d_sumexp_ptr, row, NUM_BLOCKS, PADDED_BLOCKS
                )
                log_q = (
                    tl.load(
                        draft_logits_ptr
                        + req * draft_stride_0
                        + i * draft_stride_1
                        + token,
                        mask=token < vocab,
                        other=float("-inf"),
                    ).to(tl.float32)
                    / d_temp
                    - d_lse
                )
            u = tl.maximum(tl.rand(seed, (req * STRIDE + i).to(tl.int32)), _TL_RAND_MIN)
            ok = valid & (log_q > float("-inf")) & (log_p > tl.log(u) + log_q)
            verifying = ok
            accepted += ok.to(tl.int32)
    tl.store(raw_len_ptr + req, accepted)
    capped = accepted
    if HAS_CUTOFF:
        cap = tl.load(verify_lens_ptr + req).to(tl.int32) - 1
        capped = tl.minimum(accepted, cap)
    tl.store(correct_len_ptr + req, capped)
    tl.store(trim_ptr + req, accepted - capped)
    t_lse_rej = 0.0
    d_lse_rej = 0.0
    if accepted < STRIDE - 1:
        rej_row = req * STRIDE + accepted
        t_lse_rej = _global_lse(
            t_max_ptr, t_sumexp_ptr, rej_row, NUM_BLOCKS, PADDED_BLOCKS
        )
        if HAS_DRAFT_LOGITS:
            d_lse_rej = _global_lse(
                d_max_ptr, d_sumexp_ptr, rej_row, NUM_BLOCKS, PADDED_BLOCKS
            )
    tl.store(rej_lse_ptr + req, t_lse_rej)
    tl.store(rej_lse_ptr + bs + req, d_lse_rej)
    tl.debug_barrier()
    for p in range(planes):
        tl.store(
            local_ptr + base + p * plane + row0 * NUM_BLOCKS + cells,
            tl.full(cells.shape, _SENTINEL, tl.int32),
            mask=rows_mask,
        )
    tl.store(
        local_ptr + tok + row0 + steps,
        tl.full(steps.shape, _SENTINEL, tl.int32),
        mask=steps_mask,
    )


@triton.jit
def _vp_resample_kernel(
    mc_ptr,
    parity_ptr,
    raw_len_ptr,
    rej_lse_ptr,
    candidates_ptr,
    candidates_stride,
    shard_logits_ptr,
    shard_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    softcap,
    col0,
    vocab,
    bs,
    key,
    counter_ptr,
    RANK: tl.constexpr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    SPAN: tl.constexpr,
    RES_OFFSET: tl.constexpr,
    PARITY_WORDS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    block_idx = RANK * LOCAL_BLOCKS + j
    seed = _step_seed(key, counter_ptr)
    parity = tl.load(counter_ptr) % 3
    if (req == 0) & (j == 0):
        # The insert reads the parity here: its program 0 advances the counter.
        tl.store(parity_ptr, parity)
    res = parity * PARITY_WORDS + RES_OFFSET
    r = tl.load(raw_len_ptr + req).to(tl.int64)
    row = req * STRIDE + r
    is_bonus = r == STRIDE - 1
    lane = tl.arange(0, BLOCK)
    local = j * SPAN + lane
    offs = col0 + local
    mask = (lane < SPAN) & (offs < vocab)
    t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
    x = tl.load(
        shard_logits_ptr + row * shard_stride + local,
        mask=mask,
        other=float("-inf"),
    )
    t = _gathered_value(x, mask, softcap, HAS_SOFTCAP) / t_temp
    if is_bonus:
        residual = t
    else:
        rejected = tl.load(candidates_ptr + req * candidates_stride + r + 1)
        if HAS_DRAFT_LOGITS:
            d_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
            log_p = t - tl.load(rej_lse_ptr + req)
            log_q = tl.load(
                draft_logits_ptr + req * draft_stride_0 + r * draft_stride_1 + offs,
                mask=offs < vocab,
                other=float("-inf"),
            ).to(tl.float32) / d_temp - tl.load(rej_lse_ptr + bs + req)
            ratio = tl.exp(log_q - log_p)
            residual = tl.where(
                ratio < 1.0, log_p + libdevice.log1p(-ratio), float("-inf")
            ).to(tl.float32)
        else:
            residual = tl.where(offs != rejected, t, float("-inf"))
    u = _murmur3_uniform32(seed, req, offs)
    noised = tl.where(mask, residual - tl.log(-_log1p_neg_stable(u)), float("-inf"))
    value, idx = tl.max(noised, axis=0, return_indices=True)
    _push_f32(mc_ptr + 4 * (res + req * 2 * NUM_BLOCKS + block_idx), value)
    _push_b32(
        mc_ptr + 4 * (res + req * 2 * NUM_BLOCKS + NUM_BLOCKS + block_idx),
        (block_idx * SPAN + idx).to(tl.int32),
    )


@triton.jit
def _vp_insert_kernel(
    bonus_ptr,
    correct_len_ptr,
    raw_len_ptr,
    local_ptr,
    parity_ptr,
    candidates_ptr,
    candidates_stride,
    counter_ptr,
    RES_OFFSET: tl.constexpr,
    PARITY_WORDS: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    res = tl.load(parity_ptr) * PARITY_WORDS + RES_OFFSET + req * 2 * NUM_BLOCKS
    words = tl.arange(0, 2 * PADDED_BLOCKS)
    words_mask = (words % PADDED_BLOCKS) < NUM_BLOCKS
    cells = (words // PADDED_BLOCKS) * NUM_BLOCKS + words % PADDED_BLOCKS
    _wait_words(local_ptr, res + cells, words_mask)
    res_max_ptr = local_ptr.to(tl.pointer_type(tl.float32)) + res
    res_arg_ptr = local_ptr + res + NUM_BLOCKS
    capped = tl.load(correct_len_ptr + req)
    raw = tl.load(raw_len_ptr + req)
    if capped < raw:
        bonus = tl.load(candidates_ptr + req * candidates_stride + capped + 1).to(
            tl.int64
        )
    else:
        blocks = tl.arange(0, PADDED_BLOCKS)
        local_max = tl.load(
            res_max_ptr + blocks, mask=blocks < NUM_BLOCKS, other=float("-inf")
        )
        local_max = tl.where(local_max != local_max, float("-inf"), local_max)
        best = tl.argmax(local_max, axis=0)
        bonus = tl.load(res_arg_ptr + best).to(tl.int64)
    tl.store(bonus_ptr + req, bonus)
    tl.debug_barrier()
    tl.store(
        local_ptr + res + cells,
        tl.full(words.shape, _SENTINEL, tl.int32),
        mask=words_mask,
    )
    if req == 0:
        tl.store(counter_ptr, tl.load(counter_ptr) + 1)


@triton.jit
def _vp_sim_partial_kernel(
    mc_ptr,
    parity_ptr,
    shard_logits_ptr,
    shard_stride,
    sim_len_ptr,
    sim_len_stride,
    sim_temp_ptr,
    sim_seed_ptr,
    softcap,
    col0,
    shard_width,
    vocab,
    RANK: tl.constexpr,
    STRIDE: tl.constexpr,
    SIM_SPLITS: tl.constexpr,
    SIM_BLOCK: tl.constexpr,
    NSPLIT: tl.constexpr,
    SIM_OFFSET: tl.constexpr,
    PARITY_WORDS: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    """simulated_bonus_sample_graph's row partial over this rank's columns."""
    req = tl.program_id(0)
    j = tl.program_id(1)
    sim = tl.load(parity_ptr) * PARITY_WORDS + SIM_OFFSET + req * 2 * NSPLIT
    sim_row = req * STRIDE + tl.load(sim_len_ptr + req * sim_len_stride)
    t = tl.load(sim_temp_ptr + req).to(tl.float32)
    local = j * SIM_BLOCK + tl.arange(0, SIM_BLOCK)
    offs = col0 + local
    mask = (local < shard_width) & (offs < vocab)
    x = tl.load(
        shard_logits_ptr + sim_row.to(tl.int64) * shard_stride + local,
        mask=mask,
        other=float("-inf"),
    )
    x = _gathered_value(x, mask, softcap, HAS_SOFTCAP)
    seed = tl.load(sim_seed_ptr)
    u = tl.rand(seed, req * vocab + offs)
    noisy = x / tl.maximum(t, 1e-5) - tl.log(-tl.log(u))
    v = tl.where(mask, tl.where(t > 0.0, noisy, x), float("-inf"))
    top = tl.max(v, axis=0)
    idx = tl.min(tl.where(v == top, offs, vocab), axis=0)
    split = RANK * SIM_SPLITS + j
    _push_f32(mc_ptr + 4 * (sim + split), top)
    _push_b32(mc_ptr + 4 * (sim + NSPLIT + split), idx)


@triton.jit
def _vp_sim_select_kernel(
    out_ptr,
    local_ptr,
    parity_ptr,
    vocab,
    NSPLIT: tl.constexpr,
    SIM_OFFSET: tl.constexpr,
    PARITY_WORDS: tl.constexpr,
):
    """_simulated_bonus_row_select_kernel over every rank's partials."""
    req = tl.program_id(0)
    sim = tl.load(parity_ptr) * PARITY_WORDS + SIM_OFFSET + req * 2 * NSPLIT
    words = tl.arange(0, 2 * NSPLIT)
    _wait_words(local_ptr, sim + words, words < 2 * NSPLIT)
    val = tl.load(
        local_ptr.to(tl.pointer_type(tl.float32)) + sim + tl.arange(0, NSPLIT)
    )
    idx = tl.load(local_ptr + sim + NSPLIT + tl.arange(0, NSPLIT))
    top = tl.max(val, axis=0)
    tl.store(
        out_ptr + req, tl.min(tl.where(val == top, idx, vocab), axis=0).to(tl.int64)
    )
    tl.debug_barrier()
    tl.store(local_ptr + sim + words, tl.full(words.shape, _SENTINEL, tl.int32))


@triton.jit
def _fused_stats_half(
    mc_ptr,
    shard_logits_ptr,
    shard_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    candidates_ptr,
    candidates_stride,
    target_temp_ptr,
    draft_temp_ptr,
    base,
    row,
    j,
    draft_half,
    softcap,
    col0,
    shard_width,
    vocab,
    RANK: tl.constexpr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    SPAN: tl.constexpr,
    ROWS_MAX: tl.constexpr,
    DTOK_OFFSET: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    DRAFT_SHARDED: tl.constexpr,
):
    """One half of _vp_stats_kernel's program (row, j), op for op; the draft half
    also pushes the draft logit at the row's token from the rank that owns it."""
    req = row // STRIDE
    step = row % STRIDE
    stats = base
    tok = base + 4 * ROWS_MAX * NUM_BLOCKS
    b = RANK * LOCAL_BLOCKS + j
    lane = tl.arange(0, BLOCK)
    local = j * SPAN + lane
    offs = col0 + local
    in_span = lane < SPAN
    slot = row * NUM_BLOCKS + b
    token = tl.load(candidates_ptr + req * candidates_stride + step + 1).to(tl.int64)
    token = tl.minimum(tl.maximum(token, 0), vocab - 1)
    owns = (j == 0) & (token >= col0) & (token < col0 + shard_width)
    if draft_half:
        d_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
        d_col = local if DRAFT_SHARDED else offs
        d = (
            tl.load(
                draft_logits_ptr + req * draft_stride_0 + step * draft_stride_1 + d_col,
                mask=in_span & (offs < vocab),
                other=float("-inf"),
            ).to(tl.float32)
            / d_temp
        )
        d_max = tl.max(d, axis=0)
        _push_f32(mc_ptr + 4 * (stats + 2 * ROWS_MAX * NUM_BLOCKS + slot), d_max)
        _push_f32(
            mc_ptr + 4 * (stats + 3 * ROWS_MAX * NUM_BLOCKS + slot),
            tl.where(d_max > float("-inf"), tl.sum(tl.exp(d - d_max)), 0.0),
        )
        if owns:
            d_tok_col = (token - col0) if DRAFT_SHARDED else token
            d_tok = tl.load(
                draft_logits_ptr
                + req * draft_stride_0
                + step * draft_stride_1
                + d_tok_col
            ).to(tl.float32)
            _push_f32(mc_ptr + 4 * (base + DTOK_OFFSET + row), d_tok)
    else:
        t_temp = tl.load(target_temp_ptr + req).to(tl.float32)
        x = tl.load(
            # Four lanes per thread as the gathered fp32 load: the sum-exp's order.
            shard_logits_ptr + row * shard_stride + tl.max_contiguous(local, 4),
            mask=in_span & (offs < vocab),
            other=float("-inf"),
        )
        t = _gathered_value(x, in_span & (offs < vocab), softcap, HAS_SOFTCAP) / t_temp
        t_max = tl.max(t, axis=0)
        _push_f32(mc_ptr + 4 * (stats + slot), t_max)
        _push_f32(
            mc_ptr + 4 * (stats + ROWS_MAX * NUM_BLOCKS + slot),
            tl.where(t_max > float("-inf"), tl.sum(tl.exp(t - t_max)), 0.0),
        )
        if owns:
            x_tok = tl.load(shard_logits_ptr + row * shard_stride + token - col0)
            _push_f32(
                mc_ptr + 4 * (tok + row),
                _gathered_value(x_tok, True, softcap, HAS_SOFTCAP),
            )


@triton.jit
def _fused_await_stats(
    local_ptr,
    base,
    req,
    timeout_ns,
    STRIDE: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    ROWS_MAX: tl.constexpr,
    DTOK_OFFSET: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    """Poll every round-1 word of request ``req`` in one pass with zero loop-carried
    tensor state so register pressure stays low at large batch sizes."""
    plane: tl.constexpr = ROWS_MAX * NUM_BLOCKS
    cells = tl.arange(0, PADDED_ROWS * NUM_BLOCKS)
    n_steps: tl.constexpr = STRIDE - 1
    rows_mask = cells < n_steps * NUM_BLOCKS
    tok_mask = cells < n_steps
    row0 = req * STRIDE
    cell_off = base + row0 * NUM_BLOCKS + cells
    tok_off = base + 4 * plane + row0 + cells
    dtok_off = base + DTOK_OFFSET + row0 + cells
    start = _globaltimer()
    iters = tl.full((), 0, tl.int32)
    pending = tl.full((), 1, tl.int32)
    while pending > 0:
        w0 = tl.load(local_ptr + cell_off, mask=rows_mask, other=0, volatile=True)
        w1 = tl.load(
            local_ptr + cell_off + plane, mask=rows_mask, other=0, volatile=True
        )
        wt = tl.load(local_ptr + tok_off, mask=tok_mask, other=0, volatile=True)
        miss = (rows_mask & ((w0 == _SENTINEL) | (w1 == _SENTINEL))) | (
            tok_mask & (wt == _SENTINEL)
        )
        if HAS_DRAFT_LOGITS:
            w2 = tl.load(
                local_ptr + cell_off + 2 * plane, mask=rows_mask, other=0, volatile=True
            )
            w3 = tl.load(
                local_ptr + cell_off + 3 * plane, mask=rows_mask, other=0, volatile=True
            )
            wd = tl.load(local_ptr + dtok_off, mask=tok_mask, other=0, volatile=True)
            miss = (
                miss
                | (rows_mask & ((w2 == _SENTINEL) | (w3 == _SENTINEL)))
                | (tok_mask & (wd == _SENTINEL))
            )
        pending = tl.sum(miss.to(tl.int32), axis=0)
        if pending > 0:
            iters += 1
            if (iters & 15) == 0:
                if _globaltimer() - start > timeout_ns:
                    _trap()


@triton.jit
def _fused_prep_reject(
    req,
    candidates_ptr,
    candidates_stride,
    vocab,
    seed,
    STRIDE: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
):
    """Precompute round-1-independent candidate validity and log-uniform draws while
    waiting for round 1 to arrive."""
    n_steps: tl.constexpr = STRIDE - 1
    steps = tl.arange(0, PADDED_ROWS)
    step_mask = steps < n_steps
    rows = req * STRIDE + steps
    tokens = tl.load(
        candidates_ptr + req * candidates_stride + steps + 1, mask=step_mask, other=-1
    ).to(tl.int64)
    valid = (tokens >= 0) & (tokens < vocab)
    u = tl.maximum(tl.rand(seed, rows.to(tl.int32)), _TL_RAND_MIN)
    log_u = tl.log(u)
    return valid, log_u


@triton.jit
def _fused_reject(
    local_ptr,
    base,
    req,
    t_temp,
    d_temp,
    valid,
    log_u,
    STRIDE: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    ROWS_MAX: tl.constexpr,
    DTOK_OFFSET: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    """_vp_rejection_kernel's accept over the gathered block stats, op for op, vectorized
    across all verify rows in one pass."""
    plane: tl.constexpr = ROWS_MAX * NUM_BLOCKS
    stats_f = local_ptr.to(tl.pointer_type(tl.float32))
    t_max_ptr = stats_f + base
    t_sumexp_ptr = stats_f + base + plane
    d_max_ptr = stats_f + base + 2 * plane
    d_sumexp_ptr = stats_f + base + 3 * plane
    tok = base + 4 * plane

    n_steps: tl.constexpr = STRIDE - 1
    steps = tl.arange(0, PADDED_ROWS)
    step_mask = steps < n_steps
    blocks = tl.arange(0, PADDED_BLOCKS)
    block_mask = blocks < NUM_BLOCKS
    rows = req * STRIDE + steps
    grid_mask = step_mask[:, None] & block_mask[None, :]
    offs = rows[:, None] * NUM_BLOCKS + blocks[None, :]

    t_maxes = tl.load(t_max_ptr + offs, mask=grid_mask, other=float("-inf"))
    t_sumexps = tl.load(t_sumexp_ptr + offs, mask=grid_mask, other=0.0)
    t_gmax = tl.max(t_maxes, axis=1)
    t_lse = t_gmax + tl.log(
        tl.sum(t_sumexps * tl.exp(t_maxes - t_gmax[:, None]), axis=1)
    )
    tok_vals = tl.load(stats_f + tok + rows, mask=step_mask, other=0.0)
    log_p = tok_vals / t_temp - t_lse

    d_lse = tl.zeros([PADDED_ROWS], dtype=tl.float32)
    log_q = tl.zeros([PADDED_ROWS], dtype=tl.float32)
    if HAS_DRAFT_LOGITS:
        d_maxes = tl.load(d_max_ptr + offs, mask=grid_mask, other=float("-inf"))
        d_sumexps = tl.load(d_sumexp_ptr + offs, mask=grid_mask, other=0.0)
        d_gmax = tl.max(d_maxes, axis=1)
        d_lse = d_gmax + tl.log(
            tl.sum(d_sumexps * tl.exp(d_maxes - d_gmax[:, None]), axis=1)
        )
        dtok_vals = tl.load(
            stats_f + base + DTOK_OFFSET + rows, mask=step_mask, other=0.0
        )
        log_q = dtok_vals / d_temp - d_lse

    ok = step_mask & valid & (log_q > float("-inf")) & (log_p > log_u + log_q)
    first_fail = tl.min(tl.where(step_mask & (~ok), steps, n_steps), axis=0)
    accepted = first_fail.to(tl.int32)
    is_rej = steps == accepted
    t_lse_rej = tl.sum(tl.where(is_rej & step_mask, t_lse, 0.0), axis=0)
    d_lse_rej = tl.sum(tl.where(is_rej & step_mask, d_lse, 0.0), axis=0)
    return accepted, t_lse_rej, d_lse_rej


@triton.jit
def _wait_pair_bounded(
    local_ptr,
    base_off,
    n_items: tl.constexpr,
    padded: tl.constexpr,
    timeout_ns,
):
    """Poll two contiguous ``n_items`` arrays with zero loop-carried tensor state."""
    idx = tl.arange(0, padded)
    mask = idx < n_items
    start = _globaltimer()
    iters = tl.full((), 0, tl.int32)
    pending = tl.full((), 1, tl.int32)
    while pending > 0:
        vals = tl.load(local_ptr + base_off + idx, mask=mask, other=0, volatile=True)
        idxs = tl.load(
            local_ptr + base_off + n_items + idx, mask=mask, other=0, volatile=True
        )
        miss = mask & ((vals == _SENTINEL) | (idxs == _SENTINEL))
        pending = tl.sum(miss.to(tl.int32), axis=0)
        if pending > 0:
            iters += 1
            if (iters & 15) == 0:
                if _globaltimer() - start > timeout_ns:
                    _trap()


@triton.jit
def _wait_meta_bounded(
    local_ptr,
    base_off,
    n_words: tl.constexpr,
    padded: tl.constexpr,
    timeout_ns,
):
    """Poll ``n_words`` contiguous metadata words with a bounded timeout."""
    idx = tl.arange(0, padded)
    mask = idx < n_words
    start = _globaltimer()
    iters = tl.full((), 0, tl.int32)
    pending = tl.full((), 1, tl.int32)
    while pending > 0:
        words = tl.load(local_ptr + base_off + idx, mask=mask, other=0, volatile=True)
        miss = mask & (words == _SENTINEL)
        pending = tl.sum(miss.to(tl.int32), axis=0)
        if pending > 0:
            iters += 1
            if (iters & 15) == 0:
                if _globaltimer() - start > timeout_ns:
                    _trap()


@triton.jit
def _vp_gather_meta_kernel(
    mc_ptr,
    local_ptr,
    candidates_ptr,
    candidates_stride,
    target_temp_ptr,
    draft_temp_ptr,
    sim_len_ptr,
    sim_len_stride,
    sim_temp_ptr,
    out_candidates_ptr,
    out_target_temp_ptr,
    out_draft_temp_ptr,
    out_sim_len_ptr,
    out_sim_temp_ptr,
    vocab,
    local_bs,
    counter_ptr,
    timeout_ns,
    RANK: tl.constexpr,
    STRIDE: tl.constexpr,
    PARITY_WORDS: tl.constexpr,
    META_OFFSET: tl.constexpr,
    META_STRIDE: tl.constexpr,
    HAS_SIM: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Pure-Triton NVLink multicast metadata gather for cross-replica DP-Attention VP.

    Pushes this rank's local candidates and sampling temperatures (plus optional
    simulated-bonus metadata) into the 3-parity Lamport symmetric buffer via
    ``multimem.st`` without NCCL or CUDA Graph host nodes, then materializes the
    stacked ``[world * local_bs, ...]`` rank-major inputs and resets the parity slot."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    count = tl.load(counter_ptr)
    base = (count % 3) * PARITY_WORDS + META_OFFSET
    if pid < local_bs:
        l_req = pid.to(tl.int64)
        g_req = RANK * local_bs + l_req
        slot = base + g_req * META_STRIDE
        for s in tl.static_range(STRIDE):
            tok = tl.load(candidates_ptr + l_req * candidates_stride + s).to(tl.int64)
            # Map out-of-range tokens to ``vocab`` (never _SENTINEL = -1) while
            # keeping ``(tok >= 0) & (tok < vocab)`` False in _fused_prep_reject.
            tok_wire = tl.where((tok >= 0) & (tok < vocab), tok, vocab).to(tl.int32)
            _push_b32(mc_ptr + 4 * (slot + s), tok_wire)
        t_raw = tl.load(target_temp_ptr + l_req).to(tl.float32)
        t_temp = tl.where(t_raw == t_raw, tl.maximum(t_raw, 1e-5), 1.0)
        _push_f32(mc_ptr + 4 * (slot + STRIDE), t_temp)
        d_raw = tl.load(draft_temp_ptr + l_req).to(tl.float32)
        d_temp = tl.where(d_raw == d_raw, tl.maximum(d_raw, 1e-5), 1.0)
        _push_f32(mc_ptr + 4 * (slot + STRIDE + 1), d_temp)
        if HAS_SIM:
            s_len = tl.load(sim_len_ptr + l_req * sim_len_stride).to(tl.int64)
            s_len = tl.minimum(tl.maximum(s_len, 0), STRIDE - 1).to(tl.int32)
            _push_b32(mc_ptr + 4 * (slot + STRIDE + 2), s_len)
            s_raw = tl.load(sim_temp_ptr + l_req).to(tl.float32)
            s_temp = tl.where(s_raw == s_raw, tl.maximum(s_raw, 0.0), 0.0)
            _push_f32(mc_ptr + 4 * (slot + STRIDE + 3), s_temp)
    else:
        r = (pid - local_bs).to(tl.int64)
        slot = base + r * META_STRIDE
        n_words: tl.constexpr = STRIDE + (4 if HAS_SIM else 2)
        _wait_meta_bounded(local_ptr, slot, n_words, META_STRIDE, timeout_ns)
        idx = tl.arange(0, META_STRIDE)
        tok_mask = idx < STRIDE
        toks = tl.load(local_ptr + slot + idx, mask=tok_mask, other=0).to(tl.int64)
        tl.store(out_candidates_ptr + r * STRIDE + idx, toks, mask=tok_mask)
        local_f = local_ptr.to(tl.pointer_type(tl.float32))
        tl.store(out_target_temp_ptr + r, tl.load(local_f + slot + STRIDE))
        tl.store(out_draft_temp_ptr + r, tl.load(local_f + slot + STRIDE + 1))
        if HAS_SIM:
            tl.store(
                out_sim_len_ptr + r,
                tl.load(local_ptr + slot + STRIDE + 2).to(tl.int64),
            )
            tl.store(out_sim_temp_ptr + r, tl.load(local_f + slot + STRIDE + 3))
        tl.debug_barrier()
        tl.store(
            local_ptr + slot + idx,
            tl.full(idx.shape, _SENTINEL, tl.int32),
            mask=idx < n_words,
        )


@triton.jit
def _vp_fused_accept_kernel(
    mc_ptr,
    local_ptr,
    arrivals_ptr,
    shard_logits_ptr,
    shard_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    candidates_ptr,
    candidates_stride,
    target_temp_ptr,
    draft_temp_ptr,
    verify_lens_ptr,
    lens_ptr,
    rej_lse_ptr,
    bonus_ptr,
    sim_len_ptr,
    sim_len_stride,
    sim_temp_ptr,
    sim_seed_ptr,
    sim_bonus_ptr,
    accept_bonus_ptr,
    tail_seq_lens_ptr,
    tail_verify_lens_ptr,
    tail_gate_ptr,
    tail_rows_ptr,
    tail_correct_out_ptr,
    tail_bonus_out_ptr,
    tail_cap_trim_out_ptr,
    tail_commit_out_ptr,
    tail_new_seq_out_ptr,
    tail_out_tokens_ptr,
    tail_block_out_ptr,
    tail_gated_out_ptr,
    tail_relay_seq_ptr,
    tail_relay_tok_ptr,
    tail_history_ptr,
    tail_loc_src_ptr,
    tail_loc_dst_ptr,
    tail_pos_src_ptr,
    tail_pos_dst_ptr,
    tail_slot_dst_ptr,
    tail_lens_dst_ptr,
    tail_max_bs,
    tail_out_tokens_stride,
    softcap,
    col0,
    shard_width,
    vocab,
    bs,
    key,
    counter_ptr,
    timeout_ns,
    RANK: tl.constexpr,
    STRIDE: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    STATS_BLOCK: tl.constexpr,
    STATS_SPAN: tl.constexpr,
    RES_BLOCKS: tl.constexpr,
    RES_PADDED: tl.constexpr,
    RES_LOCAL_BLOCKS: tl.constexpr,
    RES_BLOCK: tl.constexpr,
    RES_SPAN: tl.constexpr,
    SIM_SPLITS: tl.constexpr,
    SIM_BLOCK: tl.constexpr,
    NSPLIT: tl.constexpr,
    N_STATS: tl.constexpr,
    N_SIM: tl.constexpr,
    N_RES: tl.constexpr,
    ROWS_MAX: tl.constexpr,
    PARITY_WORDS: tl.constexpr,
    SIM_OFFSET: tl.constexpr,
    RES_OFFSET: tl.constexpr,
    DTOK_OFFSET: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    HAS_SIM: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    TAIL_BLOCK_T: tl.constexpr,
    TAIL_HAS_BLOCK: tl.constexpr,
    TAIL_HAS_RELAY: tl.constexpr,
    TAIL_HISTORY_STRIDE: tl.constexpr,
    TAIL_HISTORY_WIDTH: tl.constexpr,
    TAIL_HISTORY_BLOCK: tl.constexpr,
    TAIL_HAS_HISTORY: tl.constexpr,
    TAIL_HAS_STAGE: tl.constexpr,
    TAIL_HAS_SLOT: tl.constexpr,
    TAIL_LENS_BLOCK: tl.constexpr,
    TAIL_GATE_RELAY: tl.constexpr,
    DRAFT_SHARDED: tl.constexpr,
    CROSS_REPLICA: tl.constexpr,
    LOCAL_BS: tl.constexpr,
    SINGLE_BS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """The vocab-parallel rejection in one launch and two exchange rounds.

    Programs, in launch order: the block stats (target and draft halves apart, round
    1); the simulated bonus's partials (no stats needed; round 2's buffer); per request
    and residual block, the accept recomputed from round 1, then the rejected row's
    residual Gumbel-max block (round 2); per request the final program: the accept,
    the insert over round 2, the simulated bonus's select, the resets. Every value is
    the six-launch path's, op for op."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    count = tl.load(counter_ptr)
    seed = key + count * _STEP_SEED_MULT
    parity = count % 3
    base = parity * PARITY_WORDS
    n_programs: tl.constexpr = N_STATS + N_SIM + N_RES
    if pid < N_STATS:
        halves: tl.constexpr = 2 if HAS_DRAFT_LOGITS else 1
        row_j = pid // halves
        draft_half = (pid % halves) == 1
        row_l = row_j // LOCAL_BLOCKS
        j = row_j % LOCAL_BLOCKS
        s_req = row_l // (STRIDE - 1)
        s_row = s_req * STRIDE + row_l % (STRIDE - 1)
        _fused_stats_half(
            mc_ptr, shard_logits_ptr, shard_stride,
            draft_logits_ptr, draft_stride_0, draft_stride_1,
            candidates_ptr, candidates_stride, target_temp_ptr, draft_temp_ptr,
            base, s_row.to(tl.int64), j, draft_half, softcap, col0, shard_width, vocab,
            RANK, STRIDE, NUM_BLOCKS, LOCAL_BLOCKS, STATS_BLOCK, STATS_SPAN, ROWS_MAX,
            DTOK_OFFSET, HAS_SOFTCAP, DRAFT_SHARDED,
        )  # fmt: skip
    elif pid < N_STATS + N_SIM:
        # _vp_sim_partial_kernel's program (req, j): max / arg-min only, so the
        # launch shape leaves it bit for bit.
        m_q = pid - N_STATS
        m_req = m_q // SIM_SPLITS
        m_j = m_q % SIM_SPLITS
        sim = base + SIM_OFFSET + m_req * 2 * NSPLIT
        sim_row = m_req * STRIDE + tl.load(sim_len_ptr + m_req * sim_len_stride)
        temp = tl.load(sim_temp_ptr + m_req).to(tl.float32)
        m_local = m_j * SIM_BLOCK + tl.arange(0, SIM_BLOCK)
        m_offs = col0 + m_local
        m_mask = (m_local < shard_width) & (m_offs < vocab)
        m_x = tl.load(
            shard_logits_ptr + sim_row.to(tl.int64) * shard_stride + m_local,
            mask=m_mask,
            other=float("-inf"),
        )
        m_x = _gathered_value(m_x, m_mask, softcap, HAS_SOFTCAP)
        sim_seed = tl.load(sim_seed_ptr)
        m_u = tl.rand(sim_seed, m_req * vocab + m_offs)
        noisy = m_x / tl.maximum(temp, 1e-5) - tl.log(-tl.log(m_u))
        m_v = tl.where(m_mask, tl.where(temp > 0.0, noisy, m_x), float("-inf"))
        m_top = tl.max(m_v, axis=0)
        m_idx = tl.min(tl.where(m_v == m_top, m_offs, vocab), axis=0)
        split = RANK * SIM_SPLITS + m_j
        _push_f32(mc_ptr + 4 * (sim + split), m_top)
        _push_b32(mc_ptr + 4 * (sim + NSPLIT + split), m_idx)
    elif pid < n_programs:
        # _vp_resample_kernel's program (req, j), its accept recomputed from round 1.
        r_q = pid - N_STATS - N_SIM
        r_req = (r_q // RES_LOCAL_BLOCKS).to(tl.int64)
        r_j = r_q % RES_LOCAL_BLOCKS
        r_block_idx = RANK * RES_LOCAL_BLOCKS + r_j
        # Precompute round-1-independent draws and Gumbel noise while stats are in flight.
        r_t_temp = tl.load(target_temp_ptr + r_req).to(tl.float32)
        r_d_temp = 1.0
        if HAS_DRAFT_LOGITS:
            r_d_temp = tl.load(draft_temp_ptr + r_req).to(tl.float32)
        r_valid, r_log_u = _fused_prep_reject(
            r_req, candidates_ptr, candidates_stride, vocab, seed, STRIDE, PADDED_ROWS
        )
        r_lane = tl.arange(0, RES_BLOCK)
        r_local = r_j * RES_SPAN + r_lane
        r_offs = col0 + r_local
        r_mask = (r_lane < RES_SPAN) & (r_offs < vocab)
        r_u = _murmur3_uniform32(seed, r_req, r_offs)
        r_gumbel = tl.log(-_log1p_neg_stable(r_u))
        _fused_await_stats(
            local_ptr, base, r_req, timeout_ns, STRIDE, PADDED_ROWS, NUM_BLOCKS, ROWS_MAX,
            DTOK_OFFSET, HAS_DRAFT_LOGITS,
        )  # fmt: skip
        r_r32, r_t_lse_rej, r_d_lse_rej = _fused_reject(
            local_ptr, base, r_req, r_t_temp, r_d_temp, r_valid, r_log_u,
            STRIDE, PADDED_ROWS, NUM_BLOCKS, PADDED_BLOCKS, ROWS_MAX,
            DTOK_OFFSET, HAS_DRAFT_LOGITS,
        )  # fmt: skip
        r_res = base + RES_OFFSET
        r_r = r_r32.to(tl.int64)
        r_row = r_req * STRIDE + r_r
        r_is_bonus = r_r == STRIDE - 1
        r_x = tl.load(
            shard_logits_ptr + r_row * shard_stride + r_local,
            mask=r_mask,
            other=float("-inf"),
        )
        r_t = _gathered_value(r_x, r_mask, softcap, HAS_SOFTCAP) / r_t_temp
        if r_is_bonus:
            r_residual = r_t
        else:
            r_rejected = tl.load(candidates_ptr + r_req * candidates_stride + r_r + 1)
            if HAS_DRAFT_LOGITS:
                r_log_p = r_t - r_t_lse_rej
                r_d_col = r_local if DRAFT_SHARDED else r_offs
                r_log_q = (
                    tl.load(
                        draft_logits_ptr
                        + r_req * draft_stride_0
                        + r_r * draft_stride_1
                        + r_d_col,
                        mask=r_mask,
                        other=float("-inf"),
                    ).to(tl.float32)
                    / r_d_temp
                    - r_d_lse_rej
                )
                r_ratio = tl.exp(r_log_q - r_log_p)
                r_residual = tl.where(
                    r_ratio < 1.0, r_log_p + libdevice.log1p(-r_ratio), float("-inf")
                ).to(tl.float32)
            else:
                r_residual = tl.where(r_offs != r_rejected, r_t, float("-inf"))
        r_noised = tl.where(r_mask, r_residual - r_gumbel, float("-inf"))
        r_value, r_idx = tl.max(r_noised, axis=0, return_indices=True)
        _push_f32(mc_ptr + 4 * (r_res + r_req * 2 * RES_BLOCKS + r_block_idx), r_value)
        _push_b32(
            mc_ptr + 4 * (r_res + r_req * 2 * RES_BLOCKS + RES_BLOCKS + r_block_idx),
            (r_block_idx * RES_SPAN + r_idx).to(tl.int32),
        )
    else:
        # Per request: _vp_rejection_kernel's outputs, _vp_insert_kernel's bonus and
        # _vp_sim_select_kernel's simulated bonus; then every word of the request is
        # reset (its readers on this rank all pushed or read before round 2 landed).
        f_req = (pid - n_programs).to(tl.int64)
        f_t_temp = tl.load(target_temp_ptr + f_req).to(tl.float32)
        f_d_temp = 1.0
        if HAS_DRAFT_LOGITS:
            f_d_temp = tl.load(draft_temp_ptr + f_req).to(tl.float32)
        f_valid, f_log_u = _fused_prep_reject(
            f_req, candidates_ptr, candidates_stride, vocab, seed, STRIDE, PADDED_ROWS
        )
        _fused_await_stats(
            local_ptr, base, f_req, timeout_ns, STRIDE, PADDED_ROWS, NUM_BLOCKS, ROWS_MAX,
            DTOK_OFFSET, HAS_DRAFT_LOGITS,
        )  # fmt: skip
        f_accepted, f_t_lse_rej, f_d_lse_rej = _fused_reject(
            local_ptr, base, f_req, f_t_temp, f_d_temp, f_valid, f_log_u,
            STRIDE, PADDED_ROWS, NUM_BLOCKS, PADDED_BLOCKS, ROWS_MAX,
            DTOK_OFFSET, HAS_DRAFT_LOGITS,
        )  # fmt: skip
        f_capped = f_accepted
        if HAS_CUTOFF:
            f_cap = tl.load(verify_lens_ptr + f_req).to(tl.int32) - 1
            f_capped = tl.minimum(f_accepted, f_cap)
        # lens [4, bs]: correct_len, raw_len, trim, accept_len (simulated or correct)
        f_trim = f_accepted - f_capped
        tl.store(lens_ptr + f_req, f_capped)
        tl.store(lens_ptr + bs + f_req, f_accepted)
        tl.store(lens_ptr + 2 * bs + f_req, f_trim)
        tl.store(rej_lse_ptr + f_req, f_t_lse_rej)
        tl.store(rej_lse_ptr + bs + f_req, f_d_lse_rej)

        # Overlap sim select and bonus-independent tail work with round-2 resample wait.
        f_accept_len = f_capped
        sim_bonus = tl.full((), 0, tl.int64)
        if HAS_SIM:
            f_sim = base + SIM_OFFSET + f_req * 2 * NSPLIT
            _wait_pair_bounded(local_ptr, f_sim, NSPLIT, NSPLIT, timeout_ns)
            f_val = tl.load(
                local_ptr.to(tl.pointer_type(tl.float32)) + f_sim + tl.arange(0, NSPLIT)
            )
            f_sidx = tl.load(local_ptr + f_sim + NSPLIT + tl.arange(0, NSPLIT))
            f_top = tl.max(f_val, axis=0)
            sim_bonus = tl.min(tl.where(f_val == f_top, f_sidx, vocab), axis=0).to(
                tl.int64
            )
            tl.store(sim_bonus_ptr + f_req, sim_bonus)
            f_accept_len = tl.load(sim_len_ptr + f_req * sim_len_stride).to(tl.int32)
            tl.store(accept_bonus_ptr + f_req, sim_bonus)
        tl.store(lens_ptr + 3 * bs + f_req, f_accept_len)

        t_offs = tl.arange(0, TAIL_BLOCK_T)
        t_in_t = t_offs < STRIDE
        t_in_draft = t_offs < STRIDE - 1
        t_slot = tl.full((), 0, tl.int64)
        t_drafts = tl.zeros([TAIL_BLOCK_T], dtype=tl.int64)
        t_live = tl.full((), 0, tl.int1)
        if CROSS_REPLICA:
            f_owner = f_req // LOCAL_BS
            t_req_idx = f_req - f_owner * LOCAL_BS
            t_is_owner = f_owner == RANK
        else:
            t_req_idx = f_req
            t_is_owner = tl.full((), 1, tl.int1)
        if HAS_TAIL:
            if t_is_owner:
                t_commit = f_accept_len.to(tl.int32) + 1
                t_seq = tl.load(tail_seq_lens_ptr + t_req_idx)
                t_new_seq = t_seq + t_commit.to(t_seq.dtype)
                tl.store(tail_correct_out_ptr + t_req_idx, f_accept_len)
                tl.store(tail_cap_trim_out_ptr + t_req_idx, f_trim)
                tl.store(tail_commit_out_ptr + t_req_idx, t_commit)
                tl.store(tail_new_seq_out_ptr + t_req_idx, t_new_seq)
                t_drafts = tl.load(
                    candidates_ptr + f_req * candidates_stride + 1 + t_offs,
                    mask=t_in_draft,
                    other=0,
                ).to(tl.int64)
                if TAIL_HAS_BLOCK:
                    tl.store(tail_block_out_ptr + t_req_idx, t_commit + f_trim)
                t_vlen = tl.load(tail_verify_lens_ptr + t_req_idx).to(tl.int32)
                t_gate = tl.load(tail_gate_ptr)
                t_gated = tl.minimum(t_commit, t_vlen) * t_gate
                tl.store(tail_gated_out_ptr + t_req_idx, t_gated)
                t_live = (t_vlen != 0) & (t_gate != 0)
                if TAIL_HAS_RELAY:
                    t_slot = tl.load(tail_rows_ptr + t_req_idx).to(tl.int64)
                    if TAIL_GATE_RELAY:
                        if t_live:
                            tl.store(tail_relay_seq_ptr + t_slot, t_new_seq)
                    else:
                        tl.store(tail_relay_seq_ptr + t_slot, t_new_seq)
                if HAS_SIM:
                    tl.store(tail_bonus_out_ptr + t_req_idx, sim_bonus)
                    t_accept_i32 = f_accept_len.to(tl.int32)
                    t_token = tl.where(
                        t_offs == t_accept_i32,
                        sim_bonus,
                        tl.where(t_offs < t_accept_i32, t_drafts, 0),
                    )
                    tl.store(
                        tail_out_tokens_ptr
                        + t_req_idx * tail_out_tokens_stride
                        + t_offs,
                        t_token,
                        mask=t_in_t,
                    )
                    if TAIL_HAS_RELAY:
                        if TAIL_GATE_RELAY:
                            if t_live:
                                tl.store(tail_relay_tok_ptr + t_slot, sim_bonus)
                        else:
                            tl.store(tail_relay_tok_ptr + t_slot, sim_bonus)
                if TAIL_HAS_HISTORY:
                    t_req = tl.load(tail_rows_ptr + t_req_idx).to(tl.int64)
                    t_col = tl.arange(0, TAIL_HISTORY_BLOCK)
                    t_src_col = t_commit + t_col
                    t_valid = (t_col < TAIL_HISTORY_WIDTH) & t_live
                    t_old = tl.load(
                        tail_history_ptr + t_req * TAIL_HISTORY_STRIDE + t_src_col,
                        mask=t_valid & (t_src_col < TAIL_HISTORY_WIDTH),
                        other=0,
                    )
                    t_new = tl.load(
                        candidates_ptr
                        + f_req * candidates_stride
                        + t_src_col
                        - TAIL_HISTORY_WIDTH,
                        mask=t_valid & (t_src_col >= TAIL_HISTORY_WIDTH),
                        other=0,
                    )
                    t_vals = tl.where(t_src_col < TAIL_HISTORY_WIDTH, t_old, t_new)
                    tl.debug_barrier()
                    tl.store(
                        tail_history_ptr + t_req * TAIL_HISTORY_STRIDE + t_col,
                        t_vals,
                        mask=t_valid,
                    )
                if TAIL_HAS_STAGE:
                    t_r = t_req_idx * STRIDE + t_offs
                    tl.store(
                        tail_loc_dst_ptr + t_r,
                        tl.load(tail_loc_src_ptr + t_r, mask=t_in_t),
                        mask=t_in_t,
                    )
                    tl.store(
                        tail_pos_dst_ptr + t_r,
                        tl.load(tail_pos_src_ptr + t_r, mask=t_in_t),
                        mask=t_in_t,
                    )
                    if TAIL_HAS_SLOT:
                        t_rslot = tl.load(tail_rows_ptr + t_req_idx).to(tl.int64)
                        tl.store(
                            tail_slot_dst_ptr + t_r,
                            tl.zeros([TAIL_BLOCK_T], tl.int64) + t_rslot,
                            mask=t_in_t,
                        )
                    tl.store(tail_lens_dst_ptr + t_req_idx, t_gated)
                    if t_req_idx == 0:
                        t_stage_bs = LOCAL_BS if CROSS_REPLICA else bs
                        t_q = tl.arange(0, TAIL_LENS_BLOCK)
                        t_pad = (t_q >= t_stage_bs) & (t_q < tail_max_bs)
                        tl.store(
                            tail_lens_dst_ptr + t_q,
                            tl.zeros([TAIL_LENS_BLOCK], tl.int32),
                            mask=t_pad,
                        )

        f_res = base + RES_OFFSET + f_req * 2 * RES_BLOCKS
        _wait_pair_bounded(local_ptr, f_res, RES_BLOCKS, RES_PADDED, timeout_ns)
        if f_capped < f_accepted:
            f_bonus = tl.load(
                candidates_ptr + f_req * candidates_stride + f_capped + 1
            ).to(tl.int64)
        else:
            f_blocks = tl.arange(0, RES_PADDED)
            f_local_max = tl.load(
                local_ptr.to(tl.pointer_type(tl.float32)) + f_res + f_blocks,
                mask=f_blocks < RES_BLOCKS,
                other=float("-inf"),
            )
            f_local_max = tl.where(
                f_local_max != f_local_max, float("-inf"), f_local_max
            )
            f_best = tl.argmax(f_local_max, axis=0)
            f_bonus = tl.load(local_ptr + f_res + RES_BLOCKS + f_best).to(tl.int64)
        tl.store(bonus_ptr + f_req, f_bonus)
        if not HAS_SIM:
            tl.store(accept_bonus_ptr + f_req, f_bonus)
            if HAS_TAIL:
                if t_is_owner:
                    tl.store(tail_bonus_out_ptr + t_req_idx, f_bonus)
                    t_accept_i32 = f_accept_len.to(tl.int32)
                    t_token = tl.where(
                        t_offs == t_accept_i32,
                        f_bonus,
                        tl.where(t_offs < t_accept_i32, t_drafts, 0),
                    )
                    tl.store(
                        tail_out_tokens_ptr
                        + t_req_idx * tail_out_tokens_stride
                        + t_offs,
                        t_token,
                        mask=t_in_t,
                    )
                    if TAIL_HAS_RELAY:
                        if TAIL_GATE_RELAY:
                            if t_live:
                                tl.store(tail_relay_tok_ptr + t_slot, f_bonus)
                        else:
                            tl.store(tail_relay_tok_ptr + t_slot, f_bonus)

        tl.debug_barrier()
        f_plane: tl.constexpr = ROWS_MAX * NUM_BLOCKS
        f_stat_cells = tl.arange(0, PADDED_ROWS * NUM_BLOCKS)
        f_rows_mask = f_stat_cells < (STRIDE - 1) * NUM_BLOCKS
        f_row0 = f_req * STRIDE
        f_planes: tl.constexpr = 4 if HAS_DRAFT_LOGITS else 2
        for f_p in tl.static_range(f_planes):
            tl.store(
                local_ptr + base + f_p * f_plane + f_row0 * NUM_BLOCKS + f_stat_cells,
                tl.full(f_stat_cells.shape, _SENTINEL, tl.int32),
                mask=f_rows_mask,
            )
        f_steps = tl.arange(0, PADDED_ROWS)
        f_steps_mask = f_steps < STRIDE - 1
        tl.store(
            local_ptr + base + 4 * f_plane + f_row0 + f_steps,
            tl.full(f_steps.shape, _SENTINEL, tl.int32),
            mask=f_steps_mask,
        )
        if HAS_DRAFT_LOGITS:
            tl.store(
                local_ptr + base + DTOK_OFFSET + f_row0 + f_steps,
                tl.full(f_steps.shape, _SENTINEL, tl.int32),
                mask=f_steps_mask,
            )
        f_res_idx = tl.arange(0, RES_PADDED)
        f_res_mask = f_res_idx < RES_BLOCKS
        tl.store(
            local_ptr + f_res + f_res_idx,
            tl.full(f_res_idx.shape, _SENTINEL, tl.int32),
            mask=f_res_mask,
        )
        tl.store(
            local_ptr + f_res + RES_BLOCKS + f_res_idx,
            tl.full(f_res_idx.shape, _SENTINEL, tl.int32),
            mask=f_res_mask,
        )
        if HAS_SIM:
            f_sim_reset = base + SIM_OFFSET + f_req * 2 * NSPLIT
            f_reset_words = tl.arange(0, 2 * NSPLIT)
            tl.store(
                local_ptr + f_sim_reset + f_reset_words,
                tl.full(f_reset_words.shape, _SENTINEL, tl.int32),
            )
        if SINGLE_BS:
            tl.store(counter_ptr, count + 1)
        else:
            # Every stats/sim/res CTA for f_req already read counter_ptr before its
            # push landed, so the chronologically last final CTA advances counter_ptr
            # lock-free without spinning on an SM.
            tl.debug_barrier()
            prev_seen = tl.atomic_add(arrivals_ptr, 1, sem="acq_rel")
            if prev_seen == bs - 1:
                tl.atomic_xchg(arrivals_ptr, 0, sem="relaxed")
                tl.store(counter_ptr, count + 1)


class VocabParallelExchange(msgspec.Struct):
    """The symmetric push buffer of the vocab-parallel rejection and its geometry."""

    rank: int
    world: int
    shard_width: int
    vocab: int
    stride: int
    max_bs: int
    stats_span: int
    res_span: int
    local_blocks: int
    res_local_blocks: int
    sim_splits: int
    rows_max: int
    parity_words: int
    sim_offset: int
    res_offset: int
    # The draft logit at each verify row's token (the fused accept's round 1).
    dtok_offset: int
    # Cross-replica metadata gather region (candidates + temperatures + sim args).
    meta_offset: int
    meta_stride: int
    buffer: torch.Tensor
    multicast_ptr: int
    parity: torch.Tensor
    # The fused accept's per-launch arrival count (rank-local).
    arrivals: torch.Tensor
    handle: object


def make_vocab_parallel_exchange(
    *,
    group: dist.ProcessGroup,
    rank: int,
    world: int,
    vocab: int,
    stride: int,
    max_bs: int,
    device,
) -> VocabParallelExchange:
    """Collective, outside graph capture: every rank calls it with the same args."""
    stats_span, res_span = shard_aligned_spans(vocab, world)
    shard_width = vocab // world
    local_blocks = shard_width // stats_span
    res_local_blocks = shard_width // res_span
    num_blocks = world * local_blocks
    sim_splits = triton.cdiv(shard_width, _SIM_BLOCK)
    nsplit = world * sim_splits
    assert nsplit == triton.next_power_of_2(nsplit)
    rows_max = max_bs * stride
    x1_words = 4 * rows_max * num_blocks + rows_max + max_bs * 2 * nsplit
    res_offset = triton.cdiv(x1_words, 16) * 16
    dtok_offset = res_offset + max_bs * 2 * world * res_local_blocks
    meta_stride = triton.next_power_of_2(stride + 4)
    meta_offset = triton.cdiv(dtok_offset + rows_max, 16) * 16
    parity_words = triton.cdiv(meta_offset + max_bs * meta_stride, 16) * 16
    with torch.inference_mode(False), torch.no_grad():
        buffer = symm_mem.empty(
            (_PARITIES * parity_words,), dtype=torch.int32, device=device
        )
    handle = symm_mem.rendezvous(buffer, group=group)
    assert handle.rank == rank and handle.multicast_ptr != 0
    buffer.fill_(-1)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    return VocabParallelExchange(
        rank=rank,
        world=world,
        shard_width=shard_width,
        vocab=vocab,
        stride=stride,
        max_bs=max_bs,
        stats_span=stats_span,
        res_span=res_span,
        local_blocks=local_blocks,
        res_local_blocks=res_local_blocks,
        sim_splits=sim_splits,
        rows_max=rows_max,
        parity_words=parity_words,
        sim_offset=4 * rows_max * num_blocks + rows_max,
        res_offset=res_offset,
        dtok_offset=dtok_offset,
        meta_offset=meta_offset,
        meta_stride=meta_stride,
        buffer=buffer,
        multicast_ptr=handle.multicast_ptr,
        parity=torch.zeros((1,), dtype=torch.int64, device=device),
        arrivals=torch.zeros((1,), dtype=torch.int32, device=device),
        handle=handle,
    )


class SimulatedBonusArgs(msgspec.Struct, frozen=True):
    """simulated_bonus_sample_graph's inputs."""

    correct_len: torch.Tensor
    temperatures: torch.Tensor
    seed: torch.Tensor


class FusedAcceptTail(msgspec.Struct, frozen=True):
    """sampled_accept_tail's operands, fused into _vp_fused_accept_kernel's final program."""

    seq_lens: torch.Tensor
    verify_lens: torch.Tensor
    gate: torch.Tensor
    correct_len_out: torch.Tensor
    bonus_out: torch.Tensor
    cap_trim_lens_out: torch.Tensor
    commit_lens_out: torch.Tensor
    new_seq_lens_out: torch.Tensor
    out_tokens_out: torch.Tensor
    gated_commit_lens_out: torch.Tensor
    block_accept_lens_out: Optional[torch.Tensor] = None
    relay: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    commit: Optional[CommitTail] = None
    gate_relay: bool = False


class FusedAccept(msgspec.Struct, frozen=True):
    """vocab_parallel_accept_fused's outputs. The first four are
    vocab_parallel_rejection's; ``accept_len`` / ``accept_bonus`` are what the step
    commits: the simulated length and bonus under a simulation, else correct_len and
    bonus."""

    correct_len: torch.Tensor
    bonus: torch.Tensor
    cap_trim_lens: torch.Tensor
    sim_bonus: Optional[torch.Tensor]
    accept_len: torch.Tensor
    accept_bonus: torch.Tensor


def vocab_parallel_accept_fused(
    *,
    exchange: VocabParallelExchange,
    candidates: torch.Tensor,
    shard_logits: torch.Tensor,
    softcap: Optional[float],
    draft_logits: Optional[torch.Tensor],
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    noise: RejectionNoise,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    sim: Optional[SimulatedBonusArgs] = None,
    tail: Optional[FusedAcceptTail] = None,
    cross_replica: bool = False,
    timeout_s: float = FUSED_WAIT_TIMEOUT_S,
) -> FusedAccept:
    """vocab_parallel_rejection in one launch and two exchange rounds
    (SGLANG_NVIDIA_MEGAKERNEL_DSPARK_VP_FUSED_ACCEPT): the same draws and outputs bit for bit.
    Reads only this rank's columns of ``draft_logits``; the draft logit at each token
    travels with round 1 from the rank that owns it.

    With ``cross_replica=True`` (attention DP with ``--lm-head-vp-size > 1`` spanning
    replicas), each rank passes its local ``[local_bs, stride]`` candidates and
    temperatures while ``shard_logits`` holds all ``world * local_bs`` requests in
    rank-major order. A pure-Triton NVLink multicast gather collects per-rank metadata
    without NCCL or CUDA Graph host nodes, and each rank writes ``tail`` only for its
    own ``[rank * local_bs : (rank + 1) * local_bs]`` slice."""
    ex = exchange
    local_bs, stride = candidates.shape
    bs = ex.world * local_bs if cross_replica else local_bs
    assert stride == ex.stride and bs <= ex.max_bs
    assert shard_logits.shape == (bs * stride, ex.shard_width)
    assert shard_logits.stride(-1) == 1
    has_draft = draft_logits is not None
    draft_sharded = False
    if has_draft:
        assert draft_logits.stride(-1) == 1 and draft_logits.shape[1] >= stride - 1
        assert draft_logits.shape[0] >= bs
        if draft_logits.shape[-1] == ex.shard_width:
            draft_sharded = True
        else:
            assert draft_logits.shape[-1] == ex.vocab
    device = candidates.device
    target_temperatures = target_temperatures.reshape(-1).contiguous()
    draft_temperatures = draft_temperatures.reshape(-1).contiguous()
    has_sim = sim is not None
    use_pdl = current_arch().supports_pdl
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    timeout_ns = int(timeout_s * 1e9)
    if cross_replica:
        assert cutoff_verify_lens is None, (
            "cross-replica static vocab-parallel verify does not use compact cutoffs"
        )
        gathered_cand = torch.empty((bs, stride), dtype=torch.int64, device=device)
        gathered_t_temp = torch.empty((bs,), dtype=torch.float32, device=device)
        gathered_d_temp = torch.empty((bs,), dtype=torch.float32, device=device)
        if has_sim:
            gathered_sim_len = torch.empty((bs,), dtype=torch.int64, device=device)
            gathered_sim_temp = torch.empty((bs,), dtype=torch.float32, device=device)
            sim_len_in = sim.correct_len
            sim_len_in_stride = sim_len_in.stride(0)
            sim_temp_in = sim.temperatures.reshape(-1).contiguous()
        else:
            gathered_sim_len = gathered_cand
            gathered_sim_temp = gathered_t_temp
            sim_len_in = candidates
            sim_len_in_stride = 0
            sim_temp_in = target_temperatures
        _vp_gather_meta_kernel[(local_bs + bs,)](
            ex.multicast_ptr,
            ex.buffer,
            candidates,
            candidates.stride(0),
            target_temperatures,
            draft_temperatures,
            sim_len_in,
            sim_len_in_stride,
            sim_temp_in,
            gathered_cand,
            gathered_t_temp,
            gathered_d_temp,
            gathered_sim_len,
            gathered_sim_temp,
            ex.vocab,
            local_bs,
            noise.counter,
            timeout_ns,
            RANK=ex.rank,
            STRIDE=stride,
            PARITY_WORDS=ex.parity_words,
            META_OFFSET=ex.meta_offset,
            META_STRIDE=ex.meta_stride,
            HAS_SIM=has_sim,
            USE_PDL=use_pdl,
            num_warps=1,
            **pdl_kwargs,
        )
        candidates = gathered_cand
        target_temperatures = gathered_t_temp
        draft_temperatures = gathered_d_temp
        if has_sim:
            sim = SimulatedBonusArgs(
                correct_len=gathered_sim_len,
                temperatures=gathered_sim_temp,
                seed=sim.seed,
            )
    num_blocks = ex.world * ex.local_blocks
    res_blocks = ex.world * ex.res_local_blocks
    nsplit = ex.world * ex.sim_splits
    col0 = ex.rank * ex.shard_width
    lens = torch.empty((4, bs), dtype=torch.int32, device=device)
    rej_lse = torch.empty((2, bs), dtype=torch.float32, device=device)
    bonuses = torch.empty((2, bs), dtype=torch.int64, device=device)
    sim_bonus = (
        torch.empty((bs,), dtype=torch.int64, device=device) if has_sim else None
    )
    d_ptr = draft_logits if has_draft else shard_logits
    d_s0 = draft_logits.stride(0) if has_draft else 0
    d_s1 = draft_logits.stride(1) if has_draft else 0
    has_softcap = softcap is not None
    has_cutoff = cutoff_verify_lens is not None
    verify_lens = (
        cutoff_verify_lens.to(device=device).contiguous() if has_cutoff else lens
    )
    n_stats = bs * (stride - 1) * ex.local_blocks * (2 if has_draft else 1)
    n_sim = bs * ex.sim_splits if has_sim else 0
    n_res = bs * ex.res_local_blocks
    sim_len = sim.correct_len if has_sim else lens
    has_tail = tail is not None
    dummy = lens
    if has_tail:
        assert candidates.stride(1) == 1 and tail.out_tokens_out.stride(1) == 1
        t_relay = tail.relay
        t_commit = tail.commit
        t_rows = t_relay[0] if t_relay is not None else None
        t_history = t_commit.history if t_commit is not None else None
        t_stage = t_commit.stage if t_commit is not None else None
        if t_commit is not None:
            assert t_rows is None or t_rows.data_ptr() == t_commit.req_slots.data_ptr()
            t_rows = t_commit.req_slots
        if t_history is not None:
            assert t_history.stride(1) == 1 and t_history.shape[1] > 0
        if t_stage is not None:
            assert (
                t_stage.cache_loc.is_contiguous() and t_stage.positions.is_contiguous()
            )
        t_max_bs = t_stage.commit_lens_dst.shape[0] if t_stage is not None else local_bs
        t_out_tok_stride = tail.out_tokens_out.stride(0)
        t_has_block = tail.block_accept_lens_out is not None
        t_has_relay = t_relay is not None
        t_has_history = t_history is not None
        t_hist_stride = t_history.stride(0) if t_history is not None else 0
        t_hist_width = t_history.shape[1] if t_history is not None else 0
        t_hist_block = triton.next_power_of_2(t_hist_width) if t_has_history else 1
        t_has_stage = t_stage is not None
        t_has_slot = t_stage is not None and t_stage.state_slot_dst is not None
        t_lens_block = triton.next_power_of_2(t_max_bs)
        t_gate_relay = cross_replica or tail.gate_relay
    else:
        t_relay = t_history = t_stage = t_rows = None
        t_max_bs = local_bs
        t_out_tok_stride = 0
        t_has_block = t_has_relay = t_has_history = t_has_stage = t_has_slot = False
        t_hist_stride = t_hist_width = 0
        t_hist_block = t_lens_block = 1
        t_gate_relay = False
    _vp_fused_accept_kernel[(n_stats + n_sim + n_res + bs,)](
        ex.multicast_ptr, ex.buffer, ex.arrivals,
        shard_logits, shard_logits.stride(0),
        d_ptr, d_s0, d_s1,
        candidates, candidates.stride(0),
        target_temperatures, draft_temperatures, verify_lens,
        lens, rej_lse, bonuses[0],
        sim_len, sim_len.stride(0) if has_sim else 0,
        sim.temperatures if has_sim else target_temperatures,
        sim.seed if has_sim else lens,
        sim_bonus if has_sim else bonuses[1],
        bonuses[1],
        tail.seq_lens if has_tail else dummy,
        tail.verify_lens if has_tail else dummy,
        tail.gate if has_tail else dummy,
        t_rows if t_rows is not None else dummy,
        tail.correct_len_out if has_tail else dummy,
        tail.bonus_out if has_tail else bonuses[0],
        tail.cap_trim_lens_out if has_tail else dummy,
        tail.commit_lens_out if has_tail else dummy,
        tail.new_seq_lens_out if has_tail else dummy,
        tail.out_tokens_out if has_tail else bonuses[0],
        tail.block_accept_lens_out if (has_tail and t_has_block) else dummy,
        tail.gated_commit_lens_out if has_tail else dummy,
        t_relay[1] if t_relay is not None else dummy,
        t_relay[2] if t_relay is not None else bonuses[0],
        t_history if t_history is not None else dummy,
        t_stage.cache_loc if t_stage is not None else bonuses[0],
        t_stage.cache_loc_dst if t_stage is not None else bonuses[0],
        t_stage.positions if t_stage is not None else bonuses[0],
        t_stage.positions_dst if t_stage is not None else bonuses[0],
        t_stage.state_slot_dst if (t_stage is not None and t_has_slot) else bonuses[0],
        t_stage.commit_lens_dst if t_stage is not None else dummy,
        t_max_bs,
        t_out_tok_stride,
        softcap if has_softcap else 1.0, col0, ex.shard_width, ex.vocab, bs,
        noise.key, noise.counter, timeout_ns,
        RANK=ex.rank, STRIDE=stride, PADDED_ROWS=triton.next_power_of_2(stride - 1),
        NUM_BLOCKS=num_blocks, PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
        LOCAL_BLOCKS=ex.local_blocks, STATS_BLOCK=_STATS_BLOCK, STATS_SPAN=ex.stats_span,
        RES_BLOCKS=res_blocks, RES_PADDED=triton.next_power_of_2(res_blocks),
        RES_LOCAL_BLOCKS=ex.res_local_blocks, RES_BLOCK=_RESAMPLE_BLOCK,
        RES_SPAN=ex.res_span,
        SIM_SPLITS=ex.sim_splits, SIM_BLOCK=_SIM_BLOCK, NSPLIT=nsplit,
        N_STATS=n_stats, N_SIM=n_sim, N_RES=n_res,
        ROWS_MAX=ex.rows_max, PARITY_WORDS=ex.parity_words,
        SIM_OFFSET=ex.sim_offset, RES_OFFSET=ex.res_offset, DTOK_OFFSET=ex.dtok_offset,
        HAS_DRAFT_LOGITS=has_draft, HAS_SOFTCAP=has_softcap, HAS_CUTOFF=has_cutoff,
        HAS_SIM=has_sim,
        HAS_TAIL=has_tail,
        TAIL_BLOCK_T=triton.next_power_of_2(stride),
        TAIL_HAS_BLOCK=t_has_block,
        TAIL_HAS_RELAY=t_has_relay,
        TAIL_HISTORY_STRIDE=t_hist_stride,
        TAIL_HISTORY_WIDTH=t_hist_width,
        TAIL_HISTORY_BLOCK=t_hist_block,
        TAIL_HAS_HISTORY=t_has_history,
        TAIL_HAS_STAGE=t_has_stage,
        TAIL_HAS_SLOT=t_has_slot,
        TAIL_LENS_BLOCK=t_lens_block,
        TAIL_GATE_RELAY=t_gate_relay,
        DRAFT_SHARDED=draft_sharded,
        CROSS_REPLICA=cross_replica,
        LOCAL_BS=local_bs,
        SINGLE_BS=(bs == 1),
        USE_PDL=use_pdl,
        num_warps=8,
        **pdl_kwargs,
    )  # fmt: skip
    if cross_replica:
        lo = ex.rank * local_bs
        hi = lo + local_bs
        return FusedAccept(
            correct_len=lens[0, lo:hi],
            bonus=bonuses[0, lo:hi],
            cap_trim_lens=lens[2, lo:hi],
            sim_bonus=None if sim_bonus is None else sim_bonus[lo:hi],
            accept_len=lens[3, lo:hi],
            accept_bonus=bonuses[1, lo:hi],
        )
    return FusedAccept(
        correct_len=lens[0],
        bonus=bonuses[0],
        cap_trim_lens=lens[2],
        sim_bonus=sim_bonus,
        accept_len=lens[3],
        accept_bonus=bonuses[1],
    )


def vocab_parallel_rejection(
    *,
    exchange: VocabParallelExchange,
    candidates: torch.Tensor,
    shard_logits: torch.Tensor,
    softcap: Optional[float],
    draft_logits: Optional[torch.Tensor],
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    noise: RejectionNoise,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    sim: Optional[SimulatedBonusArgs] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """``blockwise_rejection_triton(shards=world)`` on the gathered fp32 logits, from
    this rank's LM-head shard ``[bs * stride, vocab / world]`` (pre-softcap when
    ``softcap`` is set). Returns
    (correct_len, bonus, cap_trim_lens, simulated bonus or None); with ``sim`` the
    last is simulated_bonus_sample_graph's draw, bit for bit."""
    ex = exchange
    bs, stride = candidates.shape
    assert stride == ex.stride and bs <= ex.max_bs
    assert shard_logits.shape == (bs * stride, ex.shard_width)
    assert shard_logits.stride(-1) == 1
    has_draft = draft_logits is not None
    if has_draft:
        assert draft_logits.stride(-1) == 1 and draft_logits.shape[1] >= stride - 1
        assert draft_logits.shape[-1] == ex.vocab
    device = candidates.device
    target_temperatures = target_temperatures.reshape(-1).contiguous()
    draft_temperatures = draft_temperatures.reshape(-1).contiguous()
    num_blocks = ex.world * ex.local_blocks
    res_blocks = ex.world * ex.res_local_blocks
    nsplit = ex.world * ex.sim_splits
    col0 = ex.rank * ex.shard_width
    lens = torch.empty((3, bs), dtype=torch.int32, device=device)
    rej_lse = torch.empty((2, bs), dtype=torch.float32, device=device)
    bonus = torch.empty((bs,), dtype=torch.int64, device=device)
    sim_bonus = torch.empty((bs,), dtype=torch.int64, device=device) if sim else None
    correct_len, raw_len, trim = lens[0], lens[1], lens[2]
    d_ptr = draft_logits if has_draft else shard_logits
    d_s0 = draft_logits.stride(0) if has_draft else 0
    d_s1 = draft_logits.stride(1) if has_draft else 0
    has_sim = sim is not None
    has_softcap = softcap is not None
    softcap = softcap if has_softcap else 1.0
    _vp_stats_kernel[(bs * stride, ex.local_blocks)](
        ex.multicast_ptr,
        shard_logits, shard_logits.stride(0),
        d_ptr, d_s0, d_s1,
        candidates, candidates.stride(0),
        target_temperatures, draft_temperatures,
        noise.counter,
        softcap, col0, ex.shard_width, ex.vocab,
        RANK=ex.rank, STRIDE=stride, NUM_BLOCKS=num_blocks,
        LOCAL_BLOCKS=ex.local_blocks, BLOCK=_STATS_BLOCK, SPAN=ex.stats_span,
        ROWS_MAX=ex.rows_max, PARITY_WORDS=ex.parity_words,
        HAS_DRAFT_LOGITS=has_draft, HAS_SOFTCAP=has_softcap,
    )  # fmt: skip
    has_cutoff = cutoff_verify_lens is not None
    verify_lens = (
        cutoff_verify_lens.to(device=device).contiguous() if has_cutoff else correct_len
    )
    _vp_rejection_kernel[(bs,)](
        correct_len, raw_len, trim, rej_lse,
        ex.buffer,
        candidates, candidates.stride(0), verify_lens,
        d_ptr, d_s0, d_s1,
        target_temperatures, draft_temperatures,
        ex.vocab, bs,
        noise.key, noise.counter,
        STRIDE=stride, PADDED_ROWS=triton.next_power_of_2(stride - 1),
        NUM_BLOCKS=num_blocks, PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
        ROWS_MAX=ex.rows_max, PARITY_WORDS=ex.parity_words,
        HAS_DRAFT_LOGITS=has_draft, HAS_CUTOFF=has_cutoff,
        num_warps=1,
    )  # fmt: skip
    _vp_resample_kernel[(bs, ex.res_local_blocks)](
        ex.multicast_ptr, ex.parity,
        raw_len, rej_lse,
        candidates, candidates.stride(0),
        shard_logits, shard_logits.stride(0),
        d_ptr, d_s0, d_s1,
        target_temperatures, draft_temperatures,
        softcap, col0, ex.vocab, bs,
        noise.key, noise.counter,
        RANK=ex.rank, STRIDE=stride, NUM_BLOCKS=res_blocks,
        LOCAL_BLOCKS=ex.res_local_blocks, BLOCK=_RESAMPLE_BLOCK, SPAN=ex.res_span,
        RES_OFFSET=ex.res_offset, PARITY_WORDS=ex.parity_words,
        HAS_DRAFT_LOGITS=has_draft, HAS_SOFTCAP=has_softcap,
    )  # fmt: skip
    _vp_insert_kernel[(bs,)](
        bonus, correct_len, raw_len,
        ex.buffer, ex.parity,
        candidates, candidates.stride(0), noise.counter,
        RES_OFFSET=ex.res_offset, PARITY_WORDS=ex.parity_words,
        NUM_BLOCKS=res_blocks, PADDED_BLOCKS=triton.next_power_of_2(res_blocks),
        num_warps=1,
    )  # fmt: skip
    if has_sim:
        # After the accept, where the gathered path draws it: the simulation's own cost.
        _vp_sim_partial_kernel[(bs, ex.sim_splits)](
            ex.multicast_ptr, ex.parity,
            shard_logits, shard_logits.stride(0),
            sim.correct_len, sim.correct_len.stride(0), sim.temperatures, sim.seed,
            softcap, col0, ex.shard_width, ex.vocab,
            RANK=ex.rank, STRIDE=stride, SIM_SPLITS=ex.sim_splits, SIM_BLOCK=_SIM_BLOCK,
            NSPLIT=nsplit, SIM_OFFSET=ex.sim_offset, PARITY_WORDS=ex.parity_words,
            HAS_SOFTCAP=has_softcap,
            num_warps=8,
        )  # fmt: skip
        _vp_sim_select_kernel[(bs,)](
            sim_bonus, ex.buffer, ex.parity, ex.vocab,
            NSPLIT=nsplit, SIM_OFFSET=ex.sim_offset, PARITY_WORDS=ex.parity_words,
        )  # fmt: skip
    return correct_len, bonus, trim, sim_bonus


SGLANG_READS = {"kernels/arch/__init__.py": ("current_arch",)}
