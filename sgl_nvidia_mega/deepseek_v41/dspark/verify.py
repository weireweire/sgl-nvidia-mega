# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Static verify accept, Engram commit and draft KV commit owned by the round."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Callable, Optional

import msgspec
import torch
from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history
from sglang.kernels.ops.sampling import argmax
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    AcceptGreedy,
    FinalizeAcceptLens,
)
from sglang.kernels.ops.speculative.dspark.dspark_verify_window import BuildOutTokens
from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
    simulated_bonus_partials_graph,
)
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.managers.overlap_utils import (
    FutureRelayBuffers,
    offer_future_relay_buffers,
)
from sglang.srt.model_executor.runner_backend_utils.skippable_graph_nodes import (
    SKIPPABLE,
)
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    _simulated_rows,
    sample_simulated_bonus,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

from sgl_nvidia_mega.deepseek_v41.dspark.kernels.sampled_accept_tail import (
    CommitTail,
)
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.static_accept_tail import (
    static_accept_tail,
)

logger = logging.getLogger(__name__)

# The SKIPPABLE group of the static epilogue's folded sampled-accept branch.
_SAMPLED_FOLD = "sampled_accept"


@dataclass
class CommitContext:
    draft_model: object
    block_pos_offsets: torch.Tensor
    resolve_pool: object
    resolve_req_to_token: object
    kv_injector: object
    resolve_engram_hasher: object = None


class StaticVerifyIO(msgspec.Struct, frozen=True):
    """A static verify graph's input and output tensors for one captured batch size."""

    candidates: torch.Tensor
    logits: torch.Tensor
    hidden: torch.Tensor
    seq_lens: torch.Tensor
    req_pool_indices: torch.Tensor
    out_cache_loc: torch.Tensor
    positions: torch.Tensor


class VerifyEpilogue(DsparkVerifyEpilogue):
    def __init__(
        self,
        *,
        max_bs,
        verify_num_draft_tokens,
        device,
        tp_sync,
        commit_ctx=None,
        simulated_num_correct_drafts=None,
        simulate_fold=False,
        fused_accept_tail=True,
        deferred_draft_kv=None,
        vocab_parallel=None,
    ):
        super().__init__(
            max_bs=max_bs,
            verify_num_draft_tokens=verify_num_draft_tokens,
            device=device,
            tp_sync=tp_sync,
            commit_ctx=commit_ctx,
            simulated_num_correct_drafts=simulated_num_correct_drafts,
            simulate_fold=simulate_fold,
        )
        self._fused_accept_tail = bool(fused_accept_tail) and not tp_sync.enabled(
            SpecTpSyncSite.DSPARK_ACCEPT_GRAPH
        )
        self._accept_tail_logged = set()
        self.deferred_draft_kv = deferred_draft_kv
        self.vocab_parallel = vocab_parallel
        # Built at the first warmup and offered to the FutureMap, which adopts it.
        self.future_relay: Optional[FutureRelayBuffers] = None
        self.gated_commit_lens_buf = torch.zeros(
            (max_bs,), dtype=torch.int32, device=device
        )
        self.block_accept_lens_buf = torch.zeros(
            (max_bs,), dtype=torch.int32, device=device
        )
        # One batch size can have several verify graphs with distinct hidden outputs.
        self.static_io: dict[tuple[int, int], StaticVerifyIO] = {}
        self.greedy_full_logits: dict[int, torch.Tensor] = {}
        self.folds_engram_commit = False
        self._skips_disarmed_epilogue = SKIPPABLE.supported
        if self._skips_disarmed_epilogue:
            SKIPPABLE.keep_graph = True
        self._sampled_fold_accept: Optional[Callable] = None
        self._sampled_fold_gate: Optional[torch.Tensor] = None
        self._sampled_fold_gate_val: Optional[int] = None
        self._sampled_fold_stream: Optional[torch.cuda.Stream] = None
        self.sampled_fold_io: set[tuple[int, int]] = set()
        self.sampled_fold_engram = False
        self._relay_taken = False
        self._commit_tail: Optional[CommitTail] = None
        self._commit_tail_taken = False

    def attach_sampled_fold(self, accept: Callable) -> None:
        assert self._skips_disarmed_epilogue
        dev = self.inject_gate_buf.device
        self._sampled_fold_accept = accept
        self._sampled_fold_gate = torch.ones((1,), dtype=torch.int32, device=dev)
        self._sampled_fold_gate_val = 1
        SKIPPABLE.enabled[_SAMPLED_FOLD] = False

    def begin_step(self, verify_lens, armed: bool) -> None:
        if self._skips_disarmed_epilogue:
            SKIPPABLE.enabled[SKIPPABLE.DEFAULT] = armed
            SKIPPABLE.enabled[_SAMPLED_FOLD] = False
        super().begin_step(verify_lens, armed)

    def begin_static_step(self, bs: int, armed: bool, sampled: bool = False) -> None:
        """``sampled``: this replay runs the folded sampled-accept branch; the
        greedy branch is then disarmed."""
        assert not (armed and sampled)
        if self._skips_disarmed_epilogue:
            SKIPPABLE.enabled[SKIPPABLE.DEFAULT] = armed
            SKIPPABLE.enabled[_SAMPLED_FOLD] = sampled
        if self._sampled_fold_gate is not None:
            want_gate = 1 if (sampled and bs > 0) else 0
            if self._sampled_fold_gate_val != want_gate:
                self._sampled_fold_gate.fill_(want_gate)
                self._sampled_fold_gate_val = want_gate
        state = (bs, armed, sampled)
        if self._static_step_state == state:
            return
        if bs > 0:
            self.verify_lens_buf[:bs].fill_(self.stride)
        if bs < self.max_bs:
            self.verify_lens_buf[bs:].zero_()
        self.inject_gate_buf.fill_(int(armed))
        self._static_step_state = state

    def materialize_verify_logits(
        self,
        logits: torch.Tensor,
        *,
        graph_replayed: bool,
        keep_shard: bool = False,
        local_rows: Optional[int] = None,
    ) -> torch.Tensor:
        """Whole-vocab verify logits when vocab-parallel verify deferred the gather."""
        vp = self.vocab_parallel
        if vp is None or not vp.is_shard(logits):
            return logits
        if graph_replayed and keep_shard:
            return logits
        if (
            not vp.spans_replicas
            and graph_replayed
            and SKIPPABLE.enabled.get(SKIPPABLE.DEFAULT, True)
            and self.greedy_full_logits
        ):
            rows = logits.shape[0]
            graph_bs = min(
                b for b in self.greedy_full_logits if b * self.stride >= rows
            )
            return self.greedy_full_logits[graph_bs][:rows]
        if vp.spans_replicas:
            return vp.gather(logits, local_rows=local_rows)
        return vp.gather(logits)

    def _fork_sampled_fold(self) -> None:
        if self._sampled_fold_stream is None:
            _, high_priority = torch.cuda.Stream.priority_range()
            self._sampled_fold_stream = torch.cuda.Stream(
                device=self.inject_gate_buf.device, priority=high_priority
            )
        self._sampled_fold_stream.wait_stream(torch.cuda.current_stream())

    def _sampled_fold_branch(self, io: StaticVerifyIO, *, capturing: bool) -> None:
        """The sampling accept region's ops on a high-priority forked stream; eagerly
        (warmups) they run after the greedy branch, which writes the same buffers."""
        main = torch.cuda.current_stream()
        if not capturing:
            self._fork_sampled_fold()
        with torch.cuda.stream(self._sampled_fold_stream):
            with SKIPPABLE.region(_SAMPLED_FOLD) as skippable:
                if skippable or not capturing:
                    committed_engram = self.run_static(
                        io,
                        accept=self._sampled_fold_accept,
                        gate=self._sampled_fold_gate,
                        rejoin=True,
                    )
        main.wait_stream(self._sampled_fold_stream)
        if capturing and skippable:
            bs = io.candidates.shape[0]
            self.sampled_fold_io.add((bs, io.hidden.data_ptr()))
            self.sampled_fold_engram = committed_engram
            logger.info("DSpark verify graph bs=%d: sampling accept folded in.", bs)

    def _static_epilogue(self, out, forward_batch) -> None:
        bs = forward_batch.batch_size
        io = StaticVerifyIO(
            candidates=forward_batch.input_ids.view(bs, self.stride),
            logits=out.next_token_logits,
            hidden=out.hidden_states,
            seq_lens=forward_batch.seq_lens,
            req_pool_indices=forward_batch.req_pool_indices,
            out_cache_loc=forward_batch.out_cache_loc,
            positions=forward_batch.positions,
        )
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if capturing:
            self.static_io[(bs, io.hidden.data_ptr())] = io
        region = (
            SKIPPABLE.region()
            if self._skips_disarmed_epilogue
            else contextlib.nullcontext()
        )
        fold = self._sampled_fold_accept is not None
        vp = self.vocab_parallel
        if vp is not None and vp.spans_replicas and vp.is_shard(io.logits):
            # Cross-replica VP gather uses NCCL row_all_to_all (which inserts
            # cudaGraphNodeTypeHost nodes that cannot be disabled via SKIPPABLE).
            # Capture only the pure-kernel NVLink multicast sampled-accept branch;
            # greedy/fallback steps gather outside the graph after replay.
            if fold:
                with SKIPPABLE.region(_SAMPLED_FOLD) as skippable:
                    if skippable or not capturing:
                        committed_engram = self.run_static(
                            io,
                            accept=self._sampled_fold_accept,
                            gate=self._sampled_fold_gate,
                            rejoin=False,
                        )
                if capturing and skippable:
                    self.sampled_fold_io.add((bs, io.hidden.data_ptr()))
                    self.sampled_fold_engram = committed_engram
                    logger.info(
                        "DSpark cross-replica VP verify graph bs=%d: sampling accept "
                        "folded in.",
                        bs,
                    )
            return
        with region as skippable:
            # Both branches must be switchable before either can share the
            # accept buffers with the other on replay.
            fold = fold and (not capturing or skippable)
            if fold and capturing:
                self._fork_sampled_fold()
            greedy_io = io
            if vp is not None and vp.is_shard(io.logits):
                full_logits = vp.gather(io.logits)
                if capturing:
                    self.greedy_full_logits[bs] = full_logits
                greedy_io = StaticVerifyIO(
                    candidates=io.candidates,
                    logits=full_logits,
                    hidden=io.hidden,
                    seq_lens=io.seq_lens,
                    req_pool_indices=io.req_pool_indices,
                    out_cache_loc=io.out_cache_loc,
                    positions=io.positions,
                )
            committed_engram = self.run_static(
                greedy_io,
                accept=self._accept_static_greedy,
                gate=self.inject_gate_buf,
            )
        if committed_engram and capturing:
            self.folds_engram_commit = True
        if fold:
            self._sampled_fold_branch(io, capturing=capturing)

    def run_static(
        self,
        io: StaticVerifyIO,
        *,
        accept,
        gate: torch.Tensor,
        kv_projected=False,
        rejoin=False,
    ) -> bool:
        """Run ``accept`` into the accept buffers, then the commits gated by ``gate``;
        returns whether the engram history was committed. ``rejoin``: a second epilogue
        branch waits for the projection the first one joined."""
        bs = io.candidates.shape[0]
        verify_lens = self.verify_lens_buf[:bs]
        folds = self.folds_static_commit
        self._relay_taken = False
        self._commit_tail = self._commit_tail_plan(
            io, folds=folds, kv_projected=kv_projected, rejoin=rejoin
        )
        self._commit_tail_taken = False
        gated_commit_lens = accept(io, verify_lens=verify_lens, gate=gate, gated=folds)
        self._commit_tail = None
        if self._commit_tail_taken:
            return self._finish_commit_tail(
                io, folds=folds, kv_projected=kv_projected, rejoin=rejoin
            )
        # Both accept branches leave the ungated commit lengths in accept_lens_buf.
        committed_engram = self._commit_engram_history(
            io.candidates,
            io.req_pool_indices,
            self.accept_lens_buf[:bs],
            verify_lens,
            gate,
        )
        if not self._relay_taken:
            self._scatter_future_relay(io.req_pool_indices, bs)
        if not folds:
            return committed_engram
        if self._draft_folds_static_commit:
            with draft_model_scope():
                self.commit_ctx.draft_model.store_verify_commit(
                    req_pool_indices=io.req_pool_indices,
                    verify_hidden=io.hidden,
                    commit_lens=self.accept_lens_buf[:bs],
                    stride=self.stride,
                    valid=gated_commit_lens > 0,
                )
        cache_loc = io.out_cache_loc
        state_slot = None
        if self._commits_state_slot():
            state_slot = (
                io.req_pool_indices.view(-1, 1)
                .expand(bs, self.stride)
                .reshape(-1)
                .contiguous()
            )
        deferred_draft_kv = self.deferred_draft_kv
        if deferred_draft_kv is not None and (
            kv_projected or deferred_draft_kv.join_projection(again=rejoin)
        ):
            deferred_draft_kv.stage(
                cache_loc=cache_loc,
                positions=io.positions,
                commit_lens=gated_commit_lens,
                state_slot=state_slot,
            )
            return committed_engram
        self.commit_ctx.kv_injector.inject_target_hidden(
            target_hidden=io.hidden,
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc.view(bs, self.stride),
            positions=io.positions,
            commit_lens=gated_commit_lens,
            state_slot=state_slot,
        )
        return committed_engram

    def _commits_state_slot(self) -> bool:
        return self.commit_ctx.kv_injector.swa_ring_size is not None

    def _commit_tail_plan(
        self,
        io: StaticVerifyIO,
        *,
        folds: bool,
        kv_projected: bool,
        rejoin: bool = False,
    ) -> Optional[CommitTail]:
        """Commits ``run_static`` would issue after ``accept``, packaged so a fused
        accept tail can run them in its own kernel launch."""
        stage = None
        if folds:
            if self._draft_folds_static_commit:
                return None
            commit = self.deferred_draft_kv
            will_join = commit.will_join(again=rejoin) if commit is not None else False
            if commit is None or not (kv_projected or will_join):
                return None
            stage = commit.stage_targets(
                cache_loc=io.out_cache_loc,
                positions=io.positions,
                with_state_slot=self._commits_state_slot(),
            )
        return CommitTail(
            req_slots=io.req_pool_indices, history=self.engram_history(), stage=stage
        )

    def take_commit_tail(self) -> Optional[CommitTail]:
        """For the sampled accept tail: run_static's commits, which it then skips."""
        plan, self._commit_tail = self._commit_tail, None
        self._commit_tail_taken = plan is not None
        return plan

    def _finish_commit_tail(
        self, io: StaticVerifyIO, *, folds: bool, kv_projected: bool, rejoin: bool
    ) -> bool:
        if not self._relay_taken:
            self._scatter_future_relay(io.req_pool_indices, io.candidates.shape[0])
        if folds and not kv_projected:
            assert self.deferred_draft_kv.join_projection(again=rejoin)
        return self.engram_history() is not None

    def _accept_static_greedy(
        self, io: StaticVerifyIO, *, verify_lens, gate, gated: bool
    ) -> Optional[torch.Tensor]:
        bs = io.candidates.shape[0]
        if self._fused_accept_tail:
            gated_commit_lens = self._static_accept_tail(
                candidates=io.candidates,
                logits=io.logits,
                seq_lens=io.seq_lens,
                verify_lens=verify_lens,
                gated=gated,
            )
            block = self.read_block_accept_lens(bs)
            if block is not None:
                # The static tail never cap-trims (it writes cap_trim_lens 0).
                block.copy_(self.accept_lens_buf[:bs])
            return gated_commit_lens
        commit_lens = self._accept(
            candidates=io.candidates,
            logits=io.logits,
            draft_tokens=io.candidates[:, 1:].contiguous(),
            seq_lens=io.seq_lens,
        )
        # Same staged locations as target verify; padded and fallback rows skip KV.
        return (
            torch.minimum(commit_lens, verify_lens.to(torch.int32)) * gate
            if gated
            else None
        )

    def engram_history(self) -> Optional[torch.Tensor]:
        """The engram history the static epilogue commits into, or None."""
        if self.commit_ctx is None or self.commit_ctx.resolve_engram_hasher is None:
            return None
        hasher = self.commit_ctx.resolve_engram_hasher()
        return None if hasher is None else hasher.history

    def _static_accept_tail(
        self, *, candidates, logits, seq_lens, verify_lens, gated: bool
    ) -> Optional[torch.Tensor]:
        """The greedy ``_accept`` and gated commit lengths in one launch; under
        simulate_fold the bonus select runs in the tail."""
        bs = candidates.shape[0]
        # Under simulate_fold the tail does not read the argmax; it still runs as served.
        target_predict = argmax(logits).view(-1)
        bonus_parts = None
        if self.simulate_fold:
            bonus_parts = (
                *simulated_bonus_partials_graph(**self._sim_bonus_args(logits, bs)),
                logits.shape[1],
            )
        self._log_accept_tail(bs)
        static_accept_tail(
            candidates=candidates,
            target_predict=target_predict,
            seq_lens=seq_lens,
            verify_lens=verify_lens,
            gate=self.inject_gate_buf,
            num_correct_drafts_out=self.num_correct_drafts_buf,
            bonus_out=self.bonus_buf,
            cap_trim_lens_out=self.cap_trim_lens_buf,
            accept_lens_out=self.accept_lens_buf,
            new_seq_lens_out=self.new_seq_lens_buf,
            out_tokens_out=self.out_tokens_buf,
            simulated_num_correct_drafts=self.simulated_num_correct_drafts,
            bonus_parts=bonus_parts,
            gated_commit_lens_out=self.gated_commit_lens_buf if gated else None,
        )
        return self.gated_commit_lens_buf[:bs] if gated else None

    def _log_accept_tail(self, bs: int) -> None:
        """Once per captured batch size, from the branch that launches the kernel."""
        if (
            bs in self._accept_tail_logged
            or not torch.cuda.is_available()
            or not torch.cuda.is_current_stream_capturing()
        ):
            return
        self._accept_tail_logged.add(bs)
        logger.info(
            "DSpark verify graph bs=%d: fused accept tail (bonus=%s)",
            bs,
            "sim-fold" if self.simulate_fold else "argmax",
        )

    def _commit_engram_history(
        self, candidates, req_pool_indices, commit_lens, verify_lens, gate
    ) -> bool:
        """The post-verify engram history commit, gated per row: padded rows
        (verify_lens 0) and steps the graph does not commit (gate 0) are skipped."""
        history = self.engram_history()
        if history is None:
            return False
        engram_commit_history(
            history,
            candidates,
            req_pool_indices,
            commit_lens,
            live_rows=verify_lens,
            gate=gate,
        )
        return True

    def _future_relay_targets(
        self, req_pool_indices: torch.Tensor
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.commit_ctx is None or self.commit_ctx.resolve_req_to_token is None:
            return None
        if self.future_relay is None:
            assert not (
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            ), "the future relay is built at a warmup, before capture"
            self.future_relay = FutureRelayBuffers(
                req_pool_size=self.commit_ctx.resolve_req_to_token().shape[0],
                device=req_pool_indices.device,
            )
            offer_future_relay_buffers(self.future_relay)
        return (
            req_pool_indices,
            self.future_relay.new_seq_lens,
            self.future_relay.output_tokens,
        )

    def take_future_relay(
        self, req_pool_indices: torch.Tensor, bs: int
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """For an accept inside run_static that scatters the relay itself: (slots,
        new_seq_lens table, output_tokens table); run_static then skips its scatter."""
        targets = self._future_relay_targets(req_pool_indices)
        if targets is None:
            return None
        self._relay_taken = True
        return targets[0][:bs], targets[1], targets[2]

    def _scatter_future_relay(self, req_pool_indices: torch.Tensor, bs: int) -> None:
        """Unconditional: a step that takes another accept publishes and stashes on
        the host afterwards. Padded rows index slot 0, every pool's dummy row."""
        targets = self._future_relay_targets(req_pool_indices)
        if targets is None:
            return
        rows = req_pool_indices[:bs].to(torch.int64)
        targets[1][rows] = self.new_seq_lens_buf[:bs]
        targets[2][rows] = self.bonus_buf[:bs]

    def read_block_accept_lens(self, bs: int) -> Optional[torch.Tensor]:
        """commit_lens + cap_trim_lens from the in-graph accept, or None."""
        if self.block_accept_lens_buf is None:
            return None
        return self.block_accept_lens_buf[:bs]

    def _accept(
        self, *, candidates, logits, draft_tokens, seq_lens, cutoff_verify_lens=None
    ) -> torch.Tensor:
        bs = candidates.shape[0]
        correct_len, bonus, cap_trim_lens = AcceptGreedy.execute(
            candidates=candidates,
            target_logits=logits,
            verify_num_draft_tokens=self.stride,
            cutoff_verify_lens=cutoff_verify_lens,
        )
        if self.simulate_fold:
            # Before the TP broadcast in build_block_accept: every rank commits rank 0's draw.
            bonus = self.sim_bonus(logits, bs).to(bonus.dtype).view_as(bonus)
        accept = build_block_accept(
            correct_len=correct_len,
            bonus=bonus,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=seq_lens[:bs],
            draft_tokens=draft_tokens,
            gamma=self.gamma,
            verify_num_draft_tokens=self.stride,
            tp_sync=self._tp_sync,
            sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GRAPH,
            simulated_num_correct_drafts=self.simulated_num_correct_drafts,
            target_logits=None if self.simulate_fold else logits,
            out=self.read_accept(bs),
            block_accept_lens_out=self.read_block_accept_lens(bs),
        )
        return accept.accept_lens


def build_block_accept(
    *,
    correct_len: torch.Tensor,
    bonus: torch.Tensor,
    cap_trim_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    gamma: int,
    verify_num_draft_tokens: int,
    tp_sync: SpecTpSync,
    sync_site: SpecTpSyncSite,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    target_logits: Optional[torch.Tensor] = None,
    simulate_bonus_sampling_info=None,
    simulated_bonus_seed: Optional[int] = None,
    out: Optional[BlockAccept] = None,
    block_accept_lens_out: Optional[torch.Tensor] = None,
) -> BlockAccept:
    """``out``: static buffers (the in-graph accept's) to copy the results into;
    ``block_accept_lens_out`` (with ``out``) gets accept_lens + cap_trim_lens.
    ``simulated_bonus_seed`` (with ``simulate_bonus_sampling_info``) seeds the bonus."""
    bs = correct_len.shape[0]
    if simulated_num_correct_drafts is not None:
        # The accept runs as served; only its length is replaced.
        correct_len = simulated_num_correct_drafts.repeat(bs).to(correct_len.dtype)
        if simulate_bonus_sampling_info is not None:
            assert target_logits is not None and simulated_bonus_seed is not None
            bonus = sample_simulated_bonus(
                target_logits=target_logits,
                correct_len=correct_len,
                greedy_bonus=bonus,
                sampling_info=simulate_bonus_sampling_info,
                bs=bs,
                verify_num_draft_tokens=verify_num_draft_tokens,
                seed=simulated_bonus_seed,
            )
        elif target_logits is not None:
            # The accept's bonus is the real-length row's; take the simulated row's argmax.
            bonus = (
                target_logits.index_select(
                    0, _simulated_rows(correct_len, verify_num_draft_tokens)
                )
                .argmax(dim=-1)
                .to(bonus.dtype)
                .view_as(bonus)
            )
    tp_sync.sync(sync_site, correct_len)
    tp_sync.sync(sync_site, bonus)
    tp_sync.sync(sync_site, cap_trim_lens)

    finalized = FinalizeAcceptLens.execute(
        correct_len=correct_len,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=prefix_lens,
    )
    out_tokens = BuildOutTokens.execute(
        draft_tokens=draft_tokens,
        correct_len=correct_len,
        bonus=bonus,
        verify_num_draft_tokens=verify_num_draft_tokens,
        gamma=gamma,
    )
    accept = BlockAccept(
        num_correct_drafts=correct_len,
        bonus_tokens=bonus,
        cap_trim_lens=finalized.cap_trim_lens,
        accept_lens=finalized.commit_lens,
        new_seq_lens=finalized.new_seq_lens,
        tokens=out_tokens,
    )
    if out is not None:
        out.num_correct_drafts.copy_(accept.num_correct_drafts)
        out.bonus_tokens.copy_(accept.bonus_tokens)
        out.cap_trim_lens.copy_(accept.cap_trim_lens)
        out.accept_lens.copy_(accept.accept_lens)
        out.new_seq_lens.copy_(accept.new_seq_lens)
        out.tokens.copy_(accept.tokens)
        if block_accept_lens_out is not None:
            torch.add(
                accept.accept_lens, accept.cap_trim_lens, out=block_accept_lens_out
            )
        return out
    return accept


SGLANG_READS = {
    "srt/configs/model_execution.py": ("draft_model_scope",),
    "kernels/ops/embeddings/engram_hash.py": ("engram_commit_history",),
    "kernels/ops/sampling/__init__.py": ("argmax",),
    "kernels/ops/speculative/dspark/dspark_accept.py": (
        "AcceptGreedy",
        "FinalizeAcceptLens",
        "execute",
    ),
    "kernels/ops/speculative/dspark/dspark_verify_window.py": (
        "BuildOutTokens",
        "execute",
    ),
    "kernels/ops/speculative/dspark/simulated_bonus.py": (
        "simulated_bonus_partials_graph",
    ),
    "srt/managers/overlap_utils.py": (
        "FutureRelayBuffers",
        "new_seq_lens",
        "offer_future_relay_buffers",
        "output_tokens",
    ),
    "srt/model_executor/runner_backend_utils/skippable_graph_nodes.py": (
        "SKIPPABLE",
        "DEFAULT",
        "enabled",
        "keep_graph",
        "region",
        "supported",
    ),
    "srt/sampling/verify_accept.py": (
        "BlockAccept",
        "num_correct_drafts",
        "bonus_tokens",
        "cap_trim_lens",
        "accept_lens",
        "new_seq_lens",
        "tokens",
    ),
    "srt/speculative/dspark_components/dspark_kv_inject.py": (
        "inject_target_hidden",
        "swa_ring_size",
    ),
    "srt/speculative/dspark_components/dspark_verify.py": (
        "DsparkVerifyEpilogue",
        # Overridden here; SGLang's capture_hook and __call__ call them by name.
        "_accept",
        "_static_epilogue",
        "begin_static_step",
        "begin_step",
        "capture_hook",
        "_draft_folds_static_commit",
        "_sim_bonus_args",
        "_simulated_rows",
        "_tp_sync",
        "bonus_buf",
        "cap_trim_lens_buf",
        "commit_ctx",
        "accept_lens_buf",
        "num_correct_drafts_buf",
        "folds_static_commit",
        "gamma",
        "inject_gate_buf",
        "max_bs",
        "new_seq_lens_buf",
        "out_tokens_buf",
        "read_accept",
        "sample_simulated_bonus",
        "sim_bonus",
        "sim_seed_buf",
        "sim_temperatures_buf",
        "simulate_fold",
        "simulated_num_correct_drafts",
        "stride",
        "verify_lens_buf",
    ),
    "srt/speculative/spec_tp_sync.py": (
        "DSPARK_ACCEPT_GRAPH",
        "DSPARK_ACCEPT_SAMPLE",
        "SpecTpSync",
        "SpecTpSyncSite",
        "enabled",
        "sync",
    ),
    "srt/layers/engram.py": ("history",),
    "srt/layers/logits_processor.py": ("hidden_states", "next_token_logits"),
    "srt/model_executor/forward_batch_info.py": (
        "input_ids",
        "out_cache_loc",
        "positions",
        "req_pool_indices",
        "seq_lens",
        "seq_lens_cpu",
        "batch_size",
    ),
    "srt/models/inkling2_mtp.py": ("store_verify_commit",),
}
