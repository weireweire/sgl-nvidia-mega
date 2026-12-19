# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CUDA graphs (and folded verify-graph branch) of the temperature-sampling verify
accept of static DSpark decode steps.

When ``VerifyEpilogue`` folds this region into the target verify CUDA graph via
``SKIPPABLE``, sampled steps execute the accept (including vocab-parallel NVLink
symmetric-memory fused accept + ``FusedAcceptTail``) directly inside the verify
graph without a separate graph launch. When not folded, ``DsparkSamplingAcceptGraph``
captures the region per verify graph and replays it right after the verify graph.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable
from functools import partial
from typing import Optional

import msgspec
import torch
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

from sgl_nvidia_mega.deepseek_v41.dspark.accept import accept_draft_tokens
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.blockwise_rejection import (
    RejectionNoise,
)
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.sampled_accept_tail import (
    sampled_accept_tail,
)
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.vocab_parallel_rejection import (
    FusedAcceptTail,
    SimulatedBonusArgs,
)
from sgl_nvidia_mega.deepseek_v41.dspark.verify import (
    StaticVerifyIO,
    VerifyEpilogue,
    build_block_accept,
)

logger = logging.getLogger(__name__)
_sampled_accept_tail_logged: set[int] = set()


class GraphSamplingInfo(msgspec.Struct, frozen=True):
    """The SamplingBatchInfo fields the sampling accept reads, for an all-sampled
    batch without top-k / top-p / min-p."""

    temperatures: torch.Tensor
    facts: SamplingFacts = SamplingFacts()


def _simulated_bonus_args(
    epilogue: VerifyEpilogue, bs: int
) -> Optional[SimulatedBonusArgs]:
    """``VerifyEpilogue.sim_bonus`` staged inputs, or None without a simulation."""
    if epilogue.simulated_num_correct_drafts is None:
        return None
    return SimulatedBonusArgs(
        correct_len=epilogue.simulated_num_correct_drafts.expand(bs),
        temperatures=epilogue.sim_temperatures_buf[:bs],
        seed=epilogue.sim_seed_buf,
    )


def _log_sampled_accept_tail(bs: int) -> None:
    if (
        bs in _sampled_accept_tail_logged
        or not torch.cuda.is_available()
        or not torch.cuda.is_current_stream_capturing()
    ):
        return
    _sampled_accept_tail_logged.add(bs)
    logger.info("DSpark sampling-accept bs=%d: fused sampled accept tail", bs)


def _run_sampled_accept_tail(
    io: StaticVerifyIO,
    *,
    correct_len: torch.Tensor,
    bonus: torch.Tensor,
    cap_trim_lens: torch.Tensor,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    gated: bool,
    epilogue: VerifyEpilogue,
    tp_sync: SpecTpSync,
    simulated_applied: bool = False,
) -> Optional[torch.Tensor]:
    """``build_block_accept`` into the static buffers, gated commit lengths, relay
    scatter, and engram/KV staging in one Triton launch."""
    bs = io.candidates.shape[0]
    if epilogue.simulated_num_correct_drafts is not None and not simulated_applied:
        correct_len = epilogue.simulated_num_correct_drafts.repeat(bs).to(
            correct_len.dtype
        )
    site = SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE
    tp_sync.sync(site, correct_len)
    tp_sync.sync(site, bonus)
    tp_sync.sync(site, cap_trim_lens)
    out = epilogue.read_accept(bs)
    gated_commit_lens = torch.empty((bs,), dtype=torch.int32, device=correct_len.device)
    _log_sampled_accept_tail(bs)
    sampled_accept_tail(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=cap_trim_lens,
        seq_lens=io.seq_lens[:bs],
        candidates=io.candidates,
        verify_lens=verify_lens,
        gate=gate,
        correct_len_out=out.num_correct_drafts,
        bonus_out=out.bonus_tokens,
        cap_trim_lens_out=out.cap_trim_lens,
        commit_lens_out=out.accept_lens,
        new_seq_lens_out=out.new_seq_lens,
        out_tokens_out=out.tokens,
        gated_commit_lens_out=gated_commit_lens,
        block_accept_lens_out=epilogue.read_block_accept_lens(bs),
        relay=epilogue.take_future_relay(io.req_pool_indices, bs),
        commit=epilogue.take_commit_tail(),
        gate_relay=(
            epilogue.vocab_parallel is not None
            and epilogue.vocab_parallel.spans_replicas
        ),
    )
    return gated_commit_lens if gated else None


def sampling_accept_commit_lens(
    io: StaticVerifyIO,
    *,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    gated: bool,
    draft_sampler,
    epilogue: VerifyEpilogue,
    tp_sync: SpecTpSync,
    block_verification: bool,
    rejection_noise: Optional[RejectionNoise],
) -> Optional[torch.Tensor]:
    """The sampling accept and finalize into the epilogue's static buffers;
    returns the gated commit lengths when ``gated``."""
    bs, stride = io.candidates.shape
    params = draft_sampler.params
    draft_tokens = io.candidates[:, 1:]
    draft_block = DraftBlockResult(
        draft_tokens=draft_tokens,
        corrected_logits=(
            None if draft_sampler.greedy_draft else draft_sampler.step_logits[:bs]
        ),
        greedy_mask=params.greedy_mask[:bs],
        temperatures=params.temperatures[:bs],
        greedy_draft=draft_sampler.greedy_draft,
    )
    vocab_parallel = epilogue.vocab_parallel
    simulated_applied = False
    if (
        vocab_parallel is not None
        and vocab_parallel.is_shard(io.logits)
        and vocab_parallel.fused_accept
    ):
        assert rejection_noise is not None and not block_verification
        fuse_tail = not tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE)
        tail_args = None
        gated_commit_lens = None
        if fuse_tail:
            out = epilogue.read_accept(bs)
            gated_commit_lens = torch.empty(
                (bs,), dtype=torch.int32, device=io.candidates.device
            )
            _log_sampled_accept_tail(bs)
            tail_args = FusedAcceptTail(
                seq_lens=io.seq_lens[:bs],
                verify_lens=verify_lens,
                gate=gate,
                correct_len_out=out.num_correct_drafts,
                bonus_out=out.bonus_tokens,
                cap_trim_lens_out=out.cap_trim_lens,
                commit_lens_out=out.accept_lens,
                new_seq_lens_out=out.new_seq_lens,
                out_tokens_out=out.tokens,
                gated_commit_lens_out=gated_commit_lens,
                block_accept_lens_out=epilogue.read_block_accept_lens(bs),
                relay=epilogue.take_future_relay(io.req_pool_indices, bs),
                commit=epilogue.take_commit_tail(),
                gate_relay=vocab_parallel.spans_replicas,
            )
        fused = vocab_parallel.accept_fused(
            candidates=io.candidates,
            shard=io.logits,
            draft_logits=draft_block.corrected_logits,
            target_temperatures=params.temperatures[:bs],
            draft_temperatures=draft_block.temperatures,
            noise=rejection_noise,
            sim=_simulated_bonus_args(epilogue, bs),
            tail=tail_args,
        )
        correct_len, bonus = fused.accept_len, fused.accept_bonus
        cap_trim_lens = fused.cap_trim_lens
        simulated_applied = epilogue.simulated_num_correct_drafts is not None
        bonus_logits = None
        if fuse_tail:
            return gated_commit_lens if gated else None
    elif vocab_parallel is not None and vocab_parallel.is_shard(io.logits):
        assert rejection_noise is not None and not block_verification
        correct_len, bonus, cap_trim_lens, sim_bonus = vocab_parallel.reject(
            candidates=io.candidates,
            shard=io.logits,
            draft_logits=draft_block.corrected_logits,
            target_temperatures=params.temperatures[:bs],
            draft_temperatures=draft_block.temperatures,
            noise=rejection_noise,
            sim=_simulated_bonus_args(epilogue, bs),
        )
        if sim_bonus is not None:
            bonus = sim_bonus
        simulated_applied = epilogue.simulated_num_correct_drafts is not None
        bonus_logits = None
    else:
        correct_len, bonus, cap_trim_lens = accept_draft_tokens(
            candidates=io.candidates,
            target_logits=io.logits,
            draft_block=draft_block,
            # params.temperatures is the batch's, clamped at 1e-5
            # (resolve_draft_params_by_slot).
            # Default facts: only steps without logit edits or truncated sampling
            # reach here.
            sampling_info=GraphSamplingInfo(temperatures=params.temperatures[:bs]),
            draft_input=None,
            gamma=stride - 1,
            verify_num_draft_tokens=stride,
            block_verification=block_verification,
            rejection_noise=rejection_noise,
        )
        bonus_logits = io.logits
        if epilogue.simulated_num_correct_drafts is not None:
            bonus = epilogue.sim_bonus(io.logits, bs).to(bonus.dtype).view_as(bonus)
            bonus_logits = None
    if bonus_logits is None and io.candidates.is_cuda:
        return _run_sampled_accept_tail(
            io,
            correct_len=correct_len,
            bonus=bonus,
            cap_trim_lens=cap_trim_lens,
            verify_lens=verify_lens,
            gate=gate,
            gated=gated,
            epilogue=epilogue,
            tp_sync=tp_sync,
            simulated_applied=simulated_applied,
        )
    commit_lens = build_block_accept(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=draft_tokens.contiguous(),
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        tp_sync=tp_sync,
        sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
        simulated_num_correct_drafts=epilogue.simulated_num_correct_drafts,
        target_logits=bonus_logits,
        out=epilogue.read_accept(bs),
        block_accept_lens_out=epilogue.read_block_accept_lens(bs),
    ).accept_lens
    if not gated:
        return None
    return torch.minimum(commit_lens, verify_lens.to(torch.int32)) * gate


class DsparkSamplingAcceptGraph:
    """Per-verify-graph CUDA graphs of the sampling accept region of static verify."""

    # One key per verify graph is expected. More means addresses move, and the
    # further keys run eagerly. Arbitrary bound.
    MAX_GRAPHS = 64

    def __init__(
        self,
        *,
        epilogue: VerifyEpilogue,
        resolve_draft_sampler: Callable[[], Optional[object]],
        tp_sync: SpecTpSync,
        block_verification: bool,
        device,
        rejection_noise: Optional[RejectionNoise] = None,
    ) -> None:
        self._epilogue = epilogue
        self._resolve_draft_sampler = resolve_draft_sampler
        self._tp_sync = tp_sync
        self._block_verification = block_verification
        self._rejection_noise = rejection_noise
        # The region always commits; padded rows are gated by verify_lens.
        self._gate = torch.ones((1,), dtype=torch.int32, device=device)
        self._graphs: dict[Hashable, torch.cuda.CUDAGraph] = {}
        self._warmed_up: set[Hashable] = set()
        self._pool = None
        self.disabled = False
        self.num_replays = 0
        # Set by run(): whether this step's region committed the engram history.
        self.committed_engram = False

    def folded_accept_fn(self) -> Callable:
        """Accept callback for ``VerifyEpilogue.attach_sampled_fold``."""

        def _accept(io: StaticVerifyIO, *, verify_lens, gate, gated: bool):
            draft_sampler = self._resolve_draft_sampler()
            assert draft_sampler is not None
            return sampling_accept_commit_lens(
                io,
                verify_lens=verify_lens,
                gate=gate,
                gated=gated,
                draft_sampler=draft_sampler,
                epilogue=self._epilogue,
                tp_sync=self._tp_sync,
                block_verification=self._block_verification,
                rejection_noise=self._rejection_noise,
            )

        return _accept

    def can_run_folded(self) -> bool:
        """Whether the draft sampler's static buffers are ready for the folded branch."""
        if self.disabled:
            return False
        draft_sampler = self._resolve_draft_sampler()
        return draft_sampler is not None and (
            draft_sampler.greedy_draft or draft_sampler.step_logits is not None
        )

    def release_static_io(self) -> None:
        """The verify graphs are being replaced: forget their static IO and the
        regions recorded over it."""
        self._epilogue.static_io.clear()
        self._epilogue.greedy_full_logits.clear()
        self._epilogue.sampled_fold_io.clear()
        self._graphs.clear()
        self._warmed_up.clear()

    def run(
        self, *, bs: int, target_logits: torch.Tensor, target_hidden: torch.Tensor
    ) -> Optional[BlockAccept]:
        """This step's accept through the region, or None when the step must take the
        eager path. Reads only host state every TP rank holds identically."""
        if self.disabled:
            return None
        draft_sampler = self._resolve_draft_sampler()
        if draft_sampler is None or (
            not draft_sampler.greedy_draft and draft_sampler.step_logits is None
        ):
            return None
        epilogue = self._epilogue
        graph_bs = min((b for b, _ in epilogue.static_io if b >= bs), default=None)
        if graph_bs is None:
            return None
        io = epilogue.static_io.get((graph_bs, target_hidden.data_ptr()))
        # The replayed verify graph must be the one whose buffers were recorded.
        if io is None or target_logits.data_ptr() != io.logits.data_ptr():
            return None
        key = (
            graph_bs,
            io.logits.data_ptr(),
            io.hidden.data_ptr(),
            draft_sampler.params.temperatures.data_ptr(),
            0
            if draft_sampler.step_logits is None
            else draft_sampler.step_logits.data_ptr(),
        )
        region = partial(
            epilogue.run_static,
            io,
            accept=partial(
                sampling_accept_commit_lens,
                draft_sampler=draft_sampler,
                epilogue=epilogue,
                tp_sync=self._tp_sync,
                block_verification=self._block_verification,
                rejection_noise=self._rejection_noise,
            ),
            gate=self._gate,
            kv_projected=True,
        )
        self.committed_engram = epilogue.engram_history() is not None
        self._run(key, region)
        return epilogue.read_accept(bs)

    def _run(self, key: Hashable, region: Callable[[], object]) -> None:
        graph = self._graphs.get(key)
        if graph is None:
            if key not in self._warmed_up:
                if len(self._warmed_up) < self.MAX_GRAPHS:
                    self._warmed_up.add(key)
                region()
                return
            graph = self._capture(key, region)
            if graph is None:
                return
        graph.replay()
        self.num_replays += 1

    def _capture(
        self, key: Hashable, region: Callable[[], object]
    ) -> Optional[torch.cuda.CUDAGraph]:
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        try:
            # graph_capture() enables pynccl, which the in-graph accept broadcast needs.
            with (
                graph_capture() as ctx,
                torch.cuda.graph(
                    graph,
                    pool=self._pool,
                    stream=ctx.stream,
                    capture_error_mode="thread_local",
                ),
            ):
                region()
        except Exception:
            logger.warning(
                "DSpark sampling-accept graph capture failed for %s; sampling steps "
                "take the eager accept from now on.",
                key,
                exc_info=True,
            )
            self.disabled = True
            # A failed capture recorded the ops without running them.
            region()
            return None
        logger.info("Captured the DSpark sampling-accept region for %s.", key)
        self._graphs[key] = graph
        return graph


SGLANG_READS = {
    "srt/distributed/parallel_state.py": ("graph_capture",),
    "srt/sampling/sampling_batch_info.py": ("SamplingFacts",),
    "srt/sampling/verify_accept.py": ("BlockAccept", "accept_lens"),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "DraftBlockResult",
        "greedy_mask",
        "temperatures",
    ),
    "srt/speculative/dspark_components/dspark_draft_sampler.py": (
        "greedy_draft",
        "params",
        "step_logits",
    ),
    "srt/speculative/spec_tp_sync.py": (
        "SpecTpSync",
        "SpecTpSyncSite",
        "DSPARK_ACCEPT_SAMPLE",
        "enabled",
        "sync",
    ),
}
