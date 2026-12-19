# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Blockwise acceptance, with the shared greedy, mixed and truncated paths."""

from __future__ import annotations

import logging
from typing import Optional

import torch
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    AcceptGreedy,
    AcceptSampling,
    SelectMixedAccept,
)
try:
    from sglang.kernels.ops.communication.dspark_sharded_accept import (
        accept_sampling_sharded,
    )
except ImportError:
    from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
        accept_sampling_sharded,
    )
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyExecutor,
    _accepts_on_shards,
    _draft_probs,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

from sgl_nvidia_mega.deepseek_v41.dspark.kernels.blockwise_rejection import (
    BlockwiseRejection,
    RejectionNoise,
)
from sgl_nvidia_mega.deepseek_v41.dspark.verify import build_block_accept

logger = logging.getLogger(__name__)
_blockwise_rejection_noted = False


def _note_blockwise_rejection() -> None:
    global _blockwise_rejection_noted
    if not _blockwise_rejection_noted:
        _blockwise_rejection_noted = True
        logger.info("DSpark: sampled verify accepts use block-wise rejection")


def _blockwise_rejection_applies(
    *,
    facts: SamplingFacts,
    rejection_noise: Optional[RejectionNoise],
    block_verification: bool,
) -> bool:
    return (
        rejection_noise is not None and not block_verification and not facts.truncates
    )


def accept_draft_tokens(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_block: DraftBlockResult,
    sampling_info,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_layout: Optional[RaggedVerifyLayout] = None,
    block_verification: bool = False,
    rejection_noise: Optional[RejectionNoise] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    greedy_mask = draft_block.greedy_mask
    cutoff_verify_lens = None if cutoff_layout is None else cutoff_layout.verify_lens
    if sampling_info.facts.all_greedy:
        return AcceptGreedy.execute(
            candidates=candidates,
            target_logits=target_logits,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
        )
    if _accepts_on_shards(draft_block, sampling_info.facts, block_verification):
        # Block-wise rejection scans the whole draft vocab. This kernel is the
        # same chain rule and reads the draft logits on the local shard.
        shard = draft_block.vocab_shard
        sampled = accept_sampling_sharded(
            candidates=candidates,
            target_logits=target_logits,
            draft_logits=draft_block.corrected_logits,
            temperatures=draft_block.temperatures,
            vocab_start=shard.start,
            width=shard.width,
            gather_stacked=shard.gather.gather_stacked,
            key=draft_block.noise.key,
            offset=draft_block.noise.offset,
            verify_lens=cutoff_verify_lens,
        )
    elif _blockwise_rejection_applies(
        facts=sampling_info.facts,
        rejection_noise=rejection_noise,
        block_verification=block_verification,
    ):
        _note_blockwise_rejection()
        sampled = BlockwiseRejection.execute(
            candidates=candidates,
            target_logits=target_logits,
            draft_logits=(
                None if draft_block.greedy_draft else draft_block.corrected_logits
            ),
            target_temperatures=sampling_info.temperatures,
            draft_temperatures=draft_block.temperatures,
            noise=rejection_noise,
            cutoff_verify_lens=cutoff_verify_lens,
        )
    else:
        sampled = AcceptSampling.execute(
            candidates=candidates,
            target_logits=target_logits,
            draft_probs=_draft_probs(
                draft_block, target_logits.shape[-1], target_logits.device
            ),
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=block_verification,
        )
    if not sampling_info.facts.any_greedy:
        return sampled
    greedy_len, greedy_bonus, greedy_trim = AcceptGreedy.execute(
        candidates=candidates,
        target_logits=target_logits,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=cutoff_verify_lens,
    )
    sampling_len, sampling_bonus, sampling_trim = sampled
    selected = SelectMixedAccept.execute(
        greedy_mask=greedy_mask,
        greedy_len=greedy_len,
        greedy_bonus=greedy_bonus,
        greedy_trim=greedy_trim,
        sampling_len=sampling_len,
        sampling_bonus=sampling_bonus,
        sampling_trim=sampling_trim,
    )
    return selected.correct_len, selected.bonus, selected.cap_trim_lens


class VerifyExecutor(TargetVerifyExecutor):
    def __init__(self, *, simulated_acc_len_rng, rejection_noise=None, **kwargs):
        super().__init__(**kwargs)
        self._simulated_acc_len_rng = simulated_acc_len_rng
        self._rejection_noise = rejection_noise
        # The eager accept reads its own copies, not the base's private attributes.
        self._accept_tp_sync = kwargs["tp_sync"]
        self._accept_block_verification = kwargs.get("block_verification", False)
        self._accept_num_correct_drafts = kwargs.get("simulated_num_correct_drafts")

    def accept_and_finalize(
        self,
        *,
        folded_accept: bool,
        bs: int,
        verify_ids_2d: torch.Tensor,
        target_logits: Optional[torch.Tensor],
        draft_block: DraftBlockResult,
        sampling_info,
        draft_input: DFlashDraftInputV2,
        layout: Optional[RaggedVerifyLayout],
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        simulate_bonus_sampling_info=None,
    ) -> BlockAccept:
        """Produce the per-request accept outcome after target verify.

        Folded path: the accept/finalize/out-token kernels already ran inside
        the target-verify cuda graph (DsparkVerifyEpilogue); read its buffers.
        Eager path: run them here. Both apply the SGLANG_SIMULATE_ACC_LEN
        override drawn by begin_simulated_step.
        """
        if folded_accept:
            return self.verify_epilogue.read_accept(bs)

        correct_len, bonus, cap_trim_lens = accept_draft_tokens(
            candidates=verify_ids_2d,
            target_logits=target_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            cutoff_layout=layout,
            block_verification=self._accept_block_verification,
            rejection_noise=self._rejection_noise,
        )
        greedy_bonus = (
            simulate_bonus_sampling_info is None and sampling_info.facts.all_greedy
        )
        sync_site = (
            SpecTpSyncSite.DSPARK_ACCEPT_GREEDY
            if greedy_bonus
            else SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE
        )
        return build_block_accept(
            correct_len=correct_len,
            bonus=bonus,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            tp_sync=self._accept_tp_sync,
            sync_site=sync_site,
            simulated_num_correct_drafts=self._accept_num_correct_drafts,
            target_logits=target_logits,
            simulate_bonus_sampling_info=simulate_bonus_sampling_info,
            simulated_bonus_seed=self._simulated_bonus_seed,
        )


SGLANG_READS = {
    "srt/sampling/verify_accept.py": ("BlockAccept",),
    "srt/models/dspark.py": ("gather", "start", "width"),
    "kernels/ops/speculative/dspark/dspark_accept.py": (
        "AcceptGreedy",
        "AcceptSampling",
        "SelectMixedAccept",
        "execute",
        "correct_len",
        "bonus",
        "cap_trim_lens",
    ),
    "kernels/ops/communication/dspark_sharded_accept.py|"
    "kernels/ops/speculative/dspark/sharded_accept_hip.py": (
        "accept_sampling_sharded",
    ),
    "srt/sampling/sampling_batch_info.py": (
        "SamplingFacts",
        "all_greedy",
        "any_greedy",
        "truncates",
        "facts",
    ),
    "srt/speculative/dflash_info_v2.py": ("DFlashDraftInputV2",),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "DraftBlockResult",
        "corrected_logits",
        "greedy_draft",
        "greedy_mask",
        "key",
        "noise",
        "offset",
        "temperatures",
        "vocab_shard",
    ),
    "srt/speculative/dspark_components/dspark_verify.py": (
        "TargetVerifyExecutor",
        "_accepts_on_shards",
        "_draft_probs",
        "_simulated_acc_len_rng",
        "_simulated_bonus_seed",
        "gamma",
        "verify_epilogue",
        "verify_num_draft_tokens",
    ),
    "srt/speculative/ragged_verify.py": ("RaggedVerifyLayout", "verify_lens"),
    "srt/speculative/spec_tp_sync.py": (
        "DSPARK_ACCEPT_GREEDY",
        "DSPARK_ACCEPT_SAMPLE",
        "SpecTpSyncSite",
    ),
    "srt/distributed/device_communicators/vocab_gather.py": ("gather_stacked",),
}
