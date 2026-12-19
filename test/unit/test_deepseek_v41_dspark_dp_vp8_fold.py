# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit, multi-GPU parity, and served-shape GB300 benchmark for K1b:
unlocking DSpark static verify + sampled accept folding under attention DP
(Mode 1 local DP LM-head and Mode 2 cross-replica --lm-head-vp-size 8).

Run unit tests (CPU/single-GPU):
    pytest test/unit/test_deepseek_v41_dspark_dp_vp8_fold.py

Run multi-GPU NVLink / MNNVL parity + served-shape GB300 benchmark (4 or 8 GPUs):
    torchrun --nproc_per_node=4 ... test/unit/test_deepseek_v41_dspark_dp_vp8_fold.py --validate-and-bench
"""

from __future__ import annotations

import argparse
import json
import os
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sgl_nvidia_mega.deepseek_v41.dspark import verify as dspark_verify
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.blockwise_rejection import (
    RejectionNoise,
    blockwise_rejection_triton,
)
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.sampled_accept_tail import (
    CommitStage,
    CommitTail,
    sampled_accept_tail,
)
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.vocab_parallel_rejection import (
    FusedAcceptTail,
    SimulatedBonusArgs,
    make_vocab_parallel_exchange,
    vocab_parallel_accept_fused,
)

VOCAB = 129280
STRIDE = 6
GAMMA = STRIDE - 1
HISTORY_WIDTH = 4
BENCH_BATCH_SIZES = (4, 8, 20, 72, 128, 160)


def _dummy_verify_epilogue(*, bs: int, stride: int, spans_replicas: bool):
    epi = dspark_verify.VerifyEpilogue.__new__(dspark_verify.VerifyEpilogue)
    epi._draft_folds_static_commit_cache = False
    epi._folds_static_commit_cache = False
    epi._skips_disarmed_epilogue = True
    epi.stride = stride
    epi.gamma = stride - 1
    epi.max_bs = bs
    epi.verify_lens_buf = torch.full((bs,), stride, dtype=torch.int64)
    epi.inject_gate_buf = torch.ones((1,), dtype=torch.int32)
    epi.num_correct_drafts_buf = torch.zeros((bs,), dtype=torch.int64)
    epi.bonus_buf = torch.zeros((bs,), dtype=torch.int64)
    epi.cap_trim_lens_buf = torch.zeros((bs,), dtype=torch.int32)
    epi.accept_lens_buf = torch.zeros((bs,), dtype=torch.int32)
    epi.new_seq_lens_buf = torch.zeros((bs,), dtype=torch.int64)
    epi.out_tokens_buf = torch.zeros((bs, stride), dtype=torch.int64)
    epi.gated_commit_lens_buf = torch.zeros((bs,), dtype=torch.int32)
    epi.block_accept_lens_buf = torch.zeros((bs,), dtype=torch.int32)
    epi.simulated_num_correct_drafts = None
    epi.simulate_fold = False
    epi._fused_accept_tail = True
    epi._accept_tail_logged = set()
    epi._tp_sync = SimpleNamespace(sync=lambda site, t: None, enabled=lambda s: False)
    epi.folds_engram_commit = False
    epi.static_io = {}
    epi.greedy_full_logits = {}
    epi.sampled_fold_io = set()
    epi.sampled_fold_engram = False
    epi.deferred_draft_kv = None
    epi._sampled_fold_accept = None
    epi._sampled_fold_gate = torch.ones((1,), dtype=torch.int32)
    epi._sampled_fold_gate_val = 1
    epi._sampled_fold_stream = None
    epi._relay_taken = False
    epi._commit_tail = None
    epi._commit_tail_taken = False
    epi._static_step_state = None
    epi._post_fold = False
    epi._gate_relay = spans_replicas
    epi.future_relay = None
    epi.commit_ctx = None
    epi.vocab_parallel = SimpleNamespace(
        spans_replicas=spans_replicas,
        is_shard=lambda x: True,
        gather=lambda x, local_rows=None: (_ for _ in ()).throw(
            AssertionError("vp.gather must not be called inside cross-replica graph")
        ),
    )
    return epi


def test_cross_replica_epilogue_skips_nccl_greedy_gather(monkeypatch):
    """Cross-replica VP static epilogue never calls vp.gather inside the graph."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    bs, stride, shard_w = 4, 6, 16
    epi = _dummy_verify_epilogue(bs=bs, stride=stride, spans_replicas=True)
    called = []

    def fake_accept(io, *, verify_lens, gate, gated):
        called.append((io.candidates.shape, int(gate.item())))
        return None

    epi._sampled_fold_accept = fake_accept
    fb = SimpleNamespace(
        batch_size=bs,
        input_ids=torch.zeros((bs * stride,), dtype=torch.int64),
        seq_lens=torch.full((bs,), 32, dtype=torch.int64),
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
        out_cache_loc=torch.zeros((bs * stride,), dtype=torch.int64),
        positions=torch.zeros((bs * stride,), dtype=torch.int64),
    )
    out = SimpleNamespace(
        next_token_logits=torch.zeros((8 * bs * stride, shard_w), dtype=torch.float32),
        hidden_states=torch.zeros((bs * stride, 8), dtype=torch.bfloat16),
    )
    epi._static_epilogue(out, fb)
    assert called == [((bs, stride), 1)]


def test_begin_static_step_idle_dp_rank_zeros_gate_and_verify_lens():
    """An idle DP rank (bs=0) participating in cross-replica VP has gate=0 and vlen=0."""
    epi = _dummy_verify_epilogue(bs=4, stride=6, spans_replicas=True)
    epi.begin_static_step(0, armed=False, sampled=True)
    assert int(epi._sampled_fold_gate.item()) == 0
    assert int(epi.inject_gate_buf.item()) == 0
    assert bool((epi.verify_lens_buf == 0).all())
    epi.begin_static_step(2, armed=False, sampled=True)
    assert int(epi._sampled_fold_gate.item()) == 1
    assert epi.verify_lens_buf.tolist() == [6, 6, 0, 0]


def test_dspark_verify_epilogue_gated_future_relay_preserves_padded_slots():
    """With gate_relay=True, padded (verify_lens=0) and idle (gate=0) rows never
    overwrite FutureMap relay entries."""
    from sglang.srt.managers.overlap_utils import FutureRelayBuffers
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        DsparkVerifyEpilogue,
    )

    epi = DsparkVerifyEpilogue.__new__(DsparkVerifyEpilogue)
    epi._gate_relay = True
    epi.commit_ctx = SimpleNamespace(resolve_req_to_token=lambda: torch.zeros((16, 4)))
    epi.future_relay = FutureRelayBuffers(req_pool_size=16, device=torch.device("cpu"))
    epi.future_relay.new_seq_lens.fill_(777)
    epi.future_relay.output_tokens.fill_(888)
    epi.new_seq_lens_buf = torch.tensor([101, 102, 999, 999], dtype=torch.int64)
    epi.bonus_buf = torch.tensor([11, 12, 99, 99], dtype=torch.int64)

    req_slots = torch.tensor([3, 5, 7, 9], dtype=torch.int64)
    verify_lens = torch.tensor([6, 6, 0, 0], dtype=torch.int64)
    gate = torch.tensor([1], dtype=torch.int32)
    epi._scatter_future_relay(req_slots, 4, verify_lens=verify_lens, gate=gate)
    assert epi.future_relay.new_seq_lens[3].item() == 101
    assert epi.future_relay.new_seq_lens[5].item() == 102
    assert epi.future_relay.new_seq_lens[7].item() == 777
    assert epi.future_relay.new_seq_lens[9].item() == 777
    assert epi.future_relay.output_tokens[3].item() == 11
    assert epi.future_relay.output_tokens[5].item() == 12
    assert epi.future_relay.output_tokens[7].item() == 888
    assert epi.future_relay.output_tokens[9].item() == 888

    # Idle DP rank (gate=0) leaves every slot untouched.
    gate_zero = torch.tensor([0], dtype=torch.int32)
    epi.new_seq_lens_buf.fill_(555)
    epi.bonus_buf.fill_(666)
    epi._scatter_future_relay(req_slots, 4, verify_lens=verify_lens, gate=gate_zero)
    assert epi.future_relay.new_seq_lens[3].item() == 101
    assert epi.future_relay.output_tokens[3].item() == 11


def test_mlp_sync_batch_info_piggybacks_vp_sampled_fold_vote():
    """MLPSyncBatchInfo carries can_run_vp_sampled_fold in column 15 right before
    departure_pending (last column), enabling 0-extra-collective consensus."""
    from sglang.srt.managers.scheduler_components.dp_attn import (
        MLPSyncBatchInfo,
        _local_vp_sampled_fold_vote,
        _update_gather_batch,
    )
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode

    # Idle/None batches vote permissive (True) so active ranks can still fold.
    assert _local_vp_sampled_fold_vote(local_batch=None, disable_cuda_graph=False) is True
    assert _local_vp_sampled_fold_vote(local_batch=None, disable_cuda_graph=True) is False

    idle_b = ScheduleBatch.__new__(ScheduleBatch)
    idle_b.forward_mode = ForwardMode.IDLE
    assert _local_vp_sampled_fold_vote(local_batch=idle_b, disable_cuda_graph=False) is True

    # Active decode sampled batch votes True; greedy or truncating batch votes False.
    sampled_b = ScheduleBatch.__new__(ScheduleBatch)
    sampled_b.forward_mode = ForwardMode.DECODE
    sampled_b.replace_embeds = None
    sampled_b.return_logprob = False
    sampled_b.sampling_info = SimpleNamespace(
        sampling_mask_batch_indices=None,
        facts=SimpleNamespace(
            any_greedy=False,
            truncates=False,
            edits_logits=False,
            watermark=False,
            seeded=False,
        ),
    )
    assert _local_vp_sampled_fold_vote(local_batch=sampled_b, disable_cuda_graph=False) is True

    greedy_b = ScheduleBatch.__new__(ScheduleBatch)
    greedy_b.forward_mode = ForwardMode.DECODE
    greedy_b.replace_embeds = None
    greedy_b.return_logprob = False
    greedy_b.sampling_info = SimpleNamespace(
        sampling_mask_batch_indices=None,
        facts=SimpleNamespace(
            any_greedy=True,
            truncates=False,
            edits_logits=False,
            watermark=False,
            seeded=False,
        ),
    )
    assert _local_vp_sampled_fold_vote(local_batch=greedy_b, disable_cuda_graph=False) is False

    info = MLPSyncBatchInfo(
        num_dp_ranks=1,
        tp_size=1,
        cp_size=1,
        num_tokens=4,
        num_tokens_for_logprob=4,
        can_run_decode_cuda_graph=True,
        can_run_draft_cuda_graph=True,
        can_run_prefill_cuda_graph=False,
        is_extend_in_batch=False,
        local_can_run_tbo=False,
        local_forward_mode=ForwardMode.DECODE.value,
        can_run_vp_sampled_fold=True,
    )
    local_row = info._get_local_tensor(device="cpu")
    fallback_row = info._get_fallback_tensor(device="cpu")
    assert local_row.numel() == fallback_row.numel() == 17
    assert int(local_row[15].item()) == 1
    assert int(fallback_row[15].item()) == 1
    assert int(fallback_row[-1].item()) == 0

    info.finalize_local()
    target_batch = ScheduleBatch.__new__(ScheduleBatch)
    target_batch.can_run_dp_vp_sampled_fold = None
    _update_gather_batch(
        target_batch, info, require_mlp_tp_gather=True, skip_global_metadata=False
    )
    assert target_batch.can_run_dp_vp_sampled_fold is True


def _all_ok(ok: bool) -> bool:
    t = torch.tensor([int(ok)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def _build_cross_replica_step(
    *,
    step: int,
    local_bs: int,
    live_bs_per_rank: list[int],
    rank: int,
    world: int,
    draft_mode: str,
    device: torch.device,
):
    """Build identical full-vocab stacked rows across all ranks, then slice rank's
    vocab shard ``[world * local_bs * STRIDE, VOCAB // world]`` and rank-local
    ``[local_bs, ...]`` metadata (with idle ranks having ``live_bs == 0``)."""
    total_bs = world * local_bs
    shard_w = VOCAB // world
    col0 = rank * shard_w
    g = torch.Generator(device=device).manual_seed(41000 + step)
    full_logits = (
        torch.randn((total_bs * STRIDE, VOCAB), dtype=torch.float32, device=device, generator=g)
        * 2.5
    )
    shard_logits = full_logits[:, col0 : col0 + shard_w].contiguous()
    if draft_mode == "greedy_draft":
        full_draft = None
        draft_arg = None
    else:
        full_draft = (
            full_logits.view(total_bs, STRIDE, VOCAB)[:, :GAMMA]
            + 0.4
            * torch.randn(
                (total_bs, GAMMA, VOCAB), dtype=torch.float32, device=device, generator=g
            )
        ).contiguous()
        if draft_mode == "sharded":
            draft_arg = full_draft[:, :, col0 : col0 + shard_w].contiguous()
        else:
            # Poison foreign columns with NaN to prove kernel only reads local shard.
            draft_arg = torch.full_like(full_draft, float("nan"))
            draft_arg[:, :, col0 : col0 + shard_w] = full_draft[
                :, :, col0 : col0 + shard_w
            ]

    full_cand = torch.empty((total_bs, STRIDE), dtype=torch.int64, device=device)
    full_cand[:, 0] = torch.randint(0, VOCAB, (total_bs,), device=device, generator=g)
    pick = full_logits.view(total_bs, STRIDE, VOCAB).argmax(dim=-1)
    if full_draft is not None:
        draft_pick = full_draft.argmax(dim=-1)
    else:
        draft_pick = torch.randint(
            0, VOCAB, (total_bs, GAMMA), device=device, generator=g
        )
    full_cand[:, 1:] = torch.where(
        torch.rand((total_bs, GAMMA), device=device, generator=g) < 0.72,
        pick[:, :GAMMA],
        draft_pick,
    )
    # Heterogeneous temperatures across DP ranks (and 0.0 / NaN on padded slots
    # to test defensive clamping in _vp_gather_meta_kernel).
    full_t_temp = torch.empty((total_bs,), dtype=torch.float32, device=device)
    full_d_temp = torch.empty((total_bs,), dtype=torch.float32, device=device)
    ref_cand = full_cand.clone()
    ref_t_temp = torch.empty((total_bs,), dtype=torch.float32, device=device)
    ref_d_temp = torch.empty((total_bs,), dtype=torch.float32, device=device)
    for r in range(world):
        lo = r * local_bs
        hi = lo + local_bs
        live = live_bs_per_rank[r]
        base_t = 0.6 + 0.1 * (r % 5)
        full_t_temp[lo:hi] = base_t
        full_d_temp[lo:hi] = base_t
        ref_t_temp[lo:hi] = base_t
        ref_d_temp[lo:hi] = base_t
        if live < local_bs:
            # Padded / idle rows: inject adversarial -1 candidate and 0.0 temp.
            full_cand[lo + live : hi, 1] = -1
            ref_cand[lo + live : hi, 1] = VOCAB
            full_t_temp[lo + live : hi] = 0.0
            full_d_temp[lo + live : hi] = float("nan")
            ref_t_temp[lo + live : hi] = 1e-5
            ref_d_temp[lo + live : hi] = 1.0

    lo = rank * local_bs
    hi = lo + local_bs
    local_live = live_bs_per_rank[rank]
    local_cand = full_cand[lo:hi].contiguous()
    local_t_temp = full_t_temp[lo:hi].contiguous()
    local_d_temp = full_d_temp[lo:hi].contiguous()
    local_seq_lens = torch.randint(
        100, 400, (local_bs,), dtype=torch.int64, device=device, generator=g
    )
    local_vlen = torch.zeros((local_bs,), dtype=torch.int64, device=device)
    if local_live > 0:
        local_vlen[:local_live] = STRIDE
    local_gate = torch.tensor(
        [1 if local_live > 0 else 0], dtype=torch.int32, device=device
    )
    return SimpleNamespace(
        full_logits=full_logits,
        shard_logits=shard_logits,
        full_draft=full_draft,
        draft_arg=draft_arg,
        ref_cand=ref_cand,
        ref_t_temp=ref_t_temp,
        ref_d_temp=ref_d_temp,
        local_cand=local_cand,
        local_t_temp=local_t_temp,
        local_d_temp=local_d_temp,
        local_seq_lens=local_seq_lens,
        local_vlen=local_vlen,
        local_gate=local_gate,
        local_live=local_live,
    )


def _run_parity_suite(rank: int, world: int, device: torch.device, cpu_group) -> dict:
    from sglang.srt.distributed.device_communicators.vocab_exchange import (
        row_all_to_all,
    )
    from sglang.srt.model_executor.runner_backend_utils.skippable_graph_nodes import (
        SKIPPABLE,
    )

    local_bs = 4
    total_bs = world * local_bs
    exchange = make_vocab_parallel_exchange(
        group=dist.group.WORLD,
        rank=rank,
        world=world,
        vocab=VOCAB,
        stride=STRIDE,
        max_bs=total_bs,
        device=device,
    )
    # Heterogeneous DP batch sizes including bs=0 idle ranks!
    pattern = [4, 0, 3, 1, 0, 4, 2, 0]
    live_bs_per_rank = pattern[:world]
    local_live = live_bs_per_rank[rank]
    results = {}

    for draft_mode in ("sharded", "replicated", "greedy_draft"):
        counter_ref = torch.zeros((1,), dtype=torch.int64, device=device)
        counter_got = torch.zeros((1,), dtype=torch.int64, device=device)
        total_ref_acc = 0.0
        total_got_acc = 0.0
        total_live_reqs = 0
        for step in range(15):  # 5x full 3-parity wrap
            inp = _build_cross_replica_step(
                step=step,
                local_bs=local_bs,
                live_bs_per_rank=live_bs_per_rank,
                rank=rank,
                world=world,
                draft_mode=draft_mode,
                device=device,
            )
            # Full-vocab reference across all world * local_bs rows.
            ref_cl, ref_bonus, ref_trim = blockwise_rejection_triton(
                candidates=inp.ref_cand,
                target_logits=inp.full_logits,
                draft_logits=inp.full_draft,
                target_temperatures=inp.ref_t_temp,
                draft_temperatures=inp.ref_d_temp,
                noise=RejectionNoise(key=202604, counter=counter_ref),
                shards=world,
            )
            lo = rank * local_bs
            hi = lo + local_bs
            req_slots = torch.arange(1, 1 + local_bs, dtype=torch.int64, device=device)
            loc_src = torch.arange(local_bs * STRIDE, dtype=torch.int64, device=device)
            pos_src = torch.arange(
                100, 100 + local_bs * STRIDE, dtype=torch.int64, device=device
            )
            hist_init = torch.arange(
                16 * HISTORY_WIDTH, dtype=torch.int64, device=device
            ).view(16, HISTORY_WIDTH)

            def make_tail_bufs():
                return dict(
                    correct=torch.full((local_bs,), -7, dtype=torch.int64, device=device),
                    bonus=torch.full((local_bs,), -7, dtype=torch.int64, device=device),
                    trim=torch.full((local_bs,), -7, dtype=torch.int32, device=device),
                    commit=torch.full((local_bs,), -7, dtype=torch.int32, device=device),
                    new_seq=torch.full((local_bs,), -7, dtype=torch.int64, device=device),
                    out_tok=torch.full(
                        (local_bs, STRIDE), -7, dtype=torch.int64, device=device
                    ),
                    block=torch.full((local_bs,), -7, dtype=torch.int32, device=device),
                    gated=torch.full((local_bs,), -7, dtype=torch.int32, device=device),
                    relay_seq=torch.full((16,), 7777, dtype=torch.int64, device=device),
                    relay_tok=torch.full((16,), 8888, dtype=torch.int64, device=device),
                    history=hist_init.clone(),
                    loc_dst=torch.full(
                        (local_bs * STRIDE,), -7, dtype=torch.int64, device=device
                    ),
                    pos_dst=torch.full(
                        (local_bs * STRIDE,), -7, dtype=torch.int64, device=device
                    ),
                    slot_dst=torch.full(
                        (local_bs * STRIDE,), -7, dtype=torch.int64, device=device
                    ),
                    lens_dst=torch.full((local_bs,), -7, dtype=torch.int32, device=device),
                )

            rb = make_tail_bufs()
            sampled_accept_tail(
                correct_len=ref_cl[lo:hi],
                bonus=ref_bonus[lo:hi],
                cap_trim_lens=ref_trim[lo:hi],
                seq_lens=inp.local_seq_lens,
                candidates=inp.ref_cand[lo:hi],
                verify_lens=inp.local_vlen,
                gate=inp.local_gate,
                correct_len_out=rb["correct"],
                bonus_out=rb["bonus"],
                cap_trim_lens_out=rb["trim"],
                commit_lens_out=rb["commit"],
                new_seq_lens_out=rb["new_seq"],
                out_tokens_out=rb["out_tok"],
                gated_commit_lens_out=rb["gated"],
                block_accept_lens_out=rb["block"],
                relay=(req_slots, rb["relay_seq"], rb["relay_tok"]),
                commit=CommitTail(
                    req_slots=req_slots,
                    history=rb["history"],
                    stage=CommitStage(
                        cache_loc=loc_src,
                        positions=pos_src,
                        cache_loc_dst=rb["loc_dst"],
                        positions_dst=rb["pos_dst"],
                        commit_lens_dst=rb["lens_dst"],
                        state_slot_dst=rb["slot_dst"],
                    ),
                ),
                gate_relay=True,
            )

            gb = make_tail_bufs()
            got = vocab_parallel_accept_fused(
                exchange=exchange,
                candidates=inp.local_cand,
                shard_logits=inp.shard_logits,
                softcap=None,
                draft_logits=inp.draft_arg,
                target_temperatures=inp.local_t_temp,
                draft_temperatures=inp.local_d_temp,
                noise=RejectionNoise(key=202604, counter=counter_got),
                tail=FusedAcceptTail(
                    seq_lens=inp.local_seq_lens,
                    verify_lens=inp.local_vlen,
                    gate=inp.local_gate,
                    correct_len_out=gb["correct"],
                    bonus_out=gb["bonus"],
                    cap_trim_lens_out=gb["trim"],
                    commit_lens_out=gb["commit"],
                    new_seq_lens_out=gb["new_seq"],
                    out_tokens_out=gb["out_tok"],
                    gated_commit_lens_out=gb["gated"],
                    block_accept_lens_out=gb["block"],
                    relay=(req_slots, gb["relay_seq"], gb["relay_tok"]),
                    commit=CommitTail(
                        req_slots=req_slots,
                        history=gb["history"],
                        stage=CommitStage(
                            cache_loc=loc_src,
                            positions=pos_src,
                            cache_loc_dst=gb["loc_dst"],
                            positions_dst=gb["pos_dst"],
                            commit_lens_dst=gb["lens_dst"],
                            state_slot_dst=gb["slot_dst"],
                        ),
                    ),
                    gate_relay=True,
                ),
                cross_replica=True,
            )
            torch.cuda.synchronize()
            dist.barrier()

            bad = []
            for k in rb:
                if not torch.equal(rb[k], gb[k]):
                    bad.append(k)
            if not torch.equal(got.correct_len, ref_cl[lo:hi]):
                bad.append("ret_correct_len")
            if not torch.equal(got.bonus, ref_bonus[lo:hi]):
                bad.append("ret_bonus")
            # Verify #37472 zero-fill past accept_len on every row.
            for r_idx in range(local_bs):
                cl = int(gb["correct"][r_idx].item())
                if cl + 1 < STRIDE and not bool((gb["out_tok"][r_idx, cl + 1 :] == 0).all()):
                    bad.append(f"zero_fill_row_{r_idx}")
            # Verify idle rank (bs=0) and padded slots have ZERO side effects!
            if local_live == 0:
                if not bool((gb["relay_seq"] == 7777).all()):
                    bad.append("idle_relay_seq_dirty")
                if not bool((gb["relay_tok"] == 8888).all()):
                    bad.append("idle_relay_tok_dirty")
                if not torch.equal(gb["history"], hist_init):
                    bad.append("idle_history_dirty")
                if not bool((gb["gated"] == 0).all()):
                    bad.append("idle_gated_nonzero")
            elif local_live < local_bs:
                pad_slots = req_slots[local_live:]
                if not bool((gb["relay_seq"][pad_slots] == 7777).all()):
                    bad.append("pad_relay_seq_dirty")
                if not bool((gb["relay_tok"][pad_slots] == 8888).all()):
                    bad.append("pad_relay_tok_dirty")
                if not torch.equal(gb["history"][pad_slots], hist_init[pad_slots]):
                    bad.append("pad_history_dirty")
                if not bool((gb["gated"][local_live:] == 0).all()):
                    bad.append("pad_gated_nonzero")
            if local_live > 0:
                total_ref_acc += float(rb["commit"][:local_live].sum().item())
                total_got_acc += float(gb["commit"][:local_live].sum().item())
                total_live_reqs += local_live

            assert _all_ok(not bad), f"rank={rank} mode={draft_mode} step={step}: {bad}"

        # Aggregate acceptance-length drift across all ranks.
        acc_vec = torch.tensor(
            [total_ref_acc, total_got_acc, float(total_live_reqs)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(acc_vec, op=dist.ReduceOp.SUM)
        ref_mean = float(acc_vec[0].item() / max(acc_vec[2].item(), 1.0))
        got_mean = float(acc_vec[1].item() / max(acc_vec[2].item(), 1.0))
        drift = abs(ref_mean - got_mean)
        assert drift == 0.0, f"acceptance-length drift {drift} != 0"
        results[draft_mode] = {
            "steps": 15,
            "bit_exact": True,
            "ref_accept_len": round(ref_mean, 4),
            "got_accept_len": round(got_mean, 4),
            "accept_len_drift": round(drift, 6),
        }

    # CUDA Graph + SKIPPABLE toggling test including heterogeneous greedy/sampled fallback!
    inp_g = _build_cross_replica_step(
        step=999,
        local_bs=local_bs,
        live_bs_per_rank=live_bs_per_rank,
        rank=rank,
        world=world,
        draft_mode="sharded",
        device=device,
    )
    counter_g = torch.zeros((1,), dtype=torch.int64, device=device)
    g_out_correct = torch.full((local_bs,), -1, dtype=torch.int64, device=device)
    g_out_bonus = torch.full((local_bs,), -1, dtype=torch.int64, device=device)
    g_out_trim = torch.full((local_bs,), -1, dtype=torch.int32, device=device)
    g_out_commit = torch.full((local_bs,), -1, dtype=torch.int32, device=device)
    g_out_new_seq = torch.full((local_bs,), -1, dtype=torch.int64, device=device)
    g_out_tokens = torch.full((local_bs, STRIDE), -1, dtype=torch.int64, device=device)
    g_out_block = torch.full((local_bs,), -1, dtype=torch.int32, device=device)
    g_out_gated = torch.full((local_bs,), -1, dtype=torch.int32, device=device)
    g_tail = FusedAcceptTail(
        seq_lens=inp_g.local_seq_lens,
        verify_lens=inp_g.local_vlen,
        gate=inp_g.local_gate,
        correct_len_out=g_out_correct,
        bonus_out=g_out_bonus,
        cap_trim_lens_out=g_out_trim,
        commit_lens_out=g_out_commit,
        new_seq_lens_out=g_out_new_seq,
        out_tokens_out=g_out_tokens,
        gated_commit_lens_out=g_out_gated,
        block_accept_lens_out=g_out_block,
        gate_relay=True,
    )
    # Warmup outside capture
    vocab_parallel_accept_fused(
        exchange=exchange,
        candidates=inp_g.local_cand,
        shard_logits=inp_g.shard_logits,
        softcap=None,
        draft_logits=inp_g.draft_arg,
        target_temperatures=inp_g.local_t_temp,
        draft_temperatures=inp_g.local_d_temp,
        noise=RejectionNoise(key=55555, counter=counter_g),
        tail=g_tail,
        cross_replica=True,
    )
    counter_g.zero_()
    torch.cuda.synchronize()
    dist.barrier()

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    SKIPPABLE.keep_graph = True
    with SKIPPABLE.capturing(), torch.cuda.graph(graph):
        with SKIPPABLE.region("sampled_accept") as can_skip:
            assert can_skip, "SKIPPABLE must be active in captured graph"
            vocab_parallel_accept_fused(
                exchange=exchange,
                candidates=inp_g.local_cand,
                shard_logits=inp_g.shard_logits,
                softcap=None,
                draft_logits=inp_g.draft_arg,
                target_temperatures=inp_g.local_t_temp,
                draft_temperatures=inp_g.local_d_temp,
                noise=RejectionNoise(key=55555, counter=counter_g),
                tail=g_tail,
                cross_replica=True,
            )
    counter_g.zero_()
    torch.cuda.synchronize()
    dist.barrier()

    # Step 1: all sampled/idle -> vote=1 -> SKIPPABLE ON
    vote = torch.tensor([1, int(local_live == 0)], dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=cpu_group)
    assert bool(vote[0].item()) is True
    SKIPPABLE.enabled["sampled_accept"] = True
    SKIPPABLE.apply(graph)
    graph.replay()
    torch.cuda.synchronize()
    assert int(counter_g.item()) == 1

    # Step 2: rank 0 greedy (vote=0), rank 1 idle (vote=1), others sampled (vote=1)
    local_vote = 0 if rank == 0 else 1
    vote2 = torch.tensor([local_vote, int(local_live == 0)], dtype=torch.int32)
    dist.all_reduce(vote2, op=dist.ReduceOp.MIN, group=cpu_group)
    assert bool(vote2[0].item()) is False
    g_out_commit.fill_(-99)
    SKIPPABLE.enabled["sampled_accept"] = False
    SKIPPABLE.apply(graph)
    graph.replay()
    # Post-replay row_all_to_all fallback across all 8 ranks (idle rank passes local_rows=0)
    class _GroupWrap:
        world_size = world

        @staticmethod
        def all_to_all_single(recv, send):
            dist.all_to_all_single(recv, send)

    full_fallback = row_all_to_all(
        _GroupWrap(),
        inp_g.shard_logits,
        local_rows=local_live * STRIDE,
        vocab_size=VOCAB,
        softcap=None,
    )
    torch.cuda.synchronize()
    dist.barrier()
    # Verify graph skipped epilogue (counter unchanged, buffer untouched) and fallback logits match exact slice!
    lo_tok = rank * local_bs * STRIDE
    expected_fallback = inp_g.full_logits[lo_tok : lo_tok + local_live * STRIDE]
    fallback_ok = (
        int(counter_g.item()) == 1
        and bool((g_out_commit == -99).all())
        and full_fallback.shape == (local_live * STRIDE, VOCAB)
        and (local_live == 0 or torch.equal(full_fallback, expected_fallback))
    )
    assert _all_ok(fallback_ok), f"rank={rank} heterogeneous fallback failed"

    # Step 3: toggle SKIPPABLE back ON and replay again!
    SKIPPABLE.enabled["sampled_accept"] = True
    SKIPPABLE.apply(graph)
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    re_enabled_ok = int(counter_g.item()) == 2 and bool((g_out_commit > 0).all())
    assert _all_ok(re_enabled_ok), f"rank={rank} SKIPPABLE re-enable failed"
    SKIPPABLE.forget(graph)
    results["skippable_heterogeneous_fallback"] = {
        "graph_skip_on_mixed_greedy": True,
        "row_all_to_all_idle_bs0_exact": True,
        "skippable_re_enable_exact": True,
    }
    return results


def _measure_fn(fn, *, warmup: int = 25, steps: int = 120):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(steps)]
    t0 = time.perf_counter()
    for i in range(steps):
        starts[i].record()
        fn()
        ends[i].record()
    host_us = (time.perf_counter() - t0) * 1e6 / steps
    torch.cuda.synchronize()
    dist.barrier()
    gpu_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {
        "gpu_p50_us": round(gpu_ms[steps // 2] * 1e3, 2),
        "gpu_mean_us": round((sum(gpu_ms) / steps) * 1e3, 2),
        "gpu_p90_us": round(gpu_ms[int(steps * 0.9)] * 1e3, 2),
        "host_submit_us": round(host_us, 2),
    }


def _run_bench_suite(rank: int, world: int, device: torch.device, cpu_group) -> dict:
    from sglang.srt.distributed.device_communicators.vocab_exchange import (
        row_all_to_all,
    )
    from sglang.srt.model_executor.runner_backend_utils.skippable_graph_nodes import (
        SKIPPABLE,
    )

    max_local_bs = max(BENCH_BATCH_SIZES)
    max_total_bs = world * max_local_bs
    exchange = make_vocab_parallel_exchange(
        group=dist.group.WORLD,
        rank=rank,
        world=world,
        vocab=VOCAB,
        stride=STRIDE,
        max_bs=max_total_bs,
        device=device,
    )

    class _GroupWrap:
        world_size = world

        @staticmethod
        def all_to_all_single(recv, send):
            dist.all_to_all_single(recv, send)

    # Measure CPU vote vs GPU pynccl+sync plan overhead
    vote_cpu = torch.tensor([1, 0], dtype=torch.int32)
    t0 = time.perf_counter()
    for _ in range(200):
        dist.all_reduce(vote_cpu, op=dist.ReduceOp.MIN, group=cpu_group)
    cpu_vote_us = round((time.perf_counter() - t0) * 1e6 / 200, 2)

    vote_gpu = torch.tensor([1], dtype=torch.int32, device=device)
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(200):
        dist.all_reduce(vote_gpu, op=dist.ReduceOp.MIN)
        torch.cuda.synchronize()
    gpu_sync_vote_us = round((time.perf_counter() - t0) * 1e6 / 200, 2)

    bench = {
        "world_size": world,
        "cpu_gloo_vote_us": cpu_vote_us,
        "gpu_nccl_sync_plan_us": gpu_sync_vote_us,
        "shapes": {},
    }

    for local_bs in BENCH_BATCH_SIZES:
        total_bs = world * local_bs
        shard_w = VOCAB // world
        g = torch.Generator(device=device).manual_seed(7000 + local_bs + rank)
        shard_logits = (
            torch.randn((total_bs * STRIDE, shard_w), dtype=torch.bfloat16, device=device, generator=g)
            * 2.0
        )
        draft_sharded = (
            torch.randn((total_bs, GAMMA, shard_w), dtype=torch.float32, device=device, generator=g)
            * 2.0
        )
        draft_full_local = torch.randn(
            (local_bs, GAMMA, VOCAB), dtype=torch.float32, device=device, generator=g
        )
        local_cand = torch.randint(
            0, VOCAB, (local_bs, STRIDE), dtype=torch.int64, device=device, generator=g
        )
        local_t_temp = torch.full((local_bs,), 0.8, dtype=torch.float32, device=device)
        local_d_temp = torch.full((local_bs,), 0.8, dtype=torch.float32, device=device)
        local_seq_lens = torch.full((local_bs,), 512, dtype=torch.int64, device=device)
        local_vlen = torch.full((local_bs,), STRIDE, dtype=torch.int64, device=device)
        local_gate = torch.ones((1,), dtype=torch.int32, device=device)
        req_slots = torch.arange(local_bs, dtype=torch.int64, device=device)
        loc_src = torch.arange(local_bs * STRIDE, dtype=torch.int64, device=device)
        pos_src = torch.arange(local_bs * STRIDE, dtype=torch.int64, device=device)
        hist = torch.zeros((max_local_bs, HISTORY_WIDTH), dtype=torch.int64, device=device)

        def make_bufs():
            return dict(
                correct=torch.zeros((local_bs,), dtype=torch.int64, device=device),
                bonus=torch.zeros((local_bs,), dtype=torch.int64, device=device),
                trim=torch.zeros((local_bs,), dtype=torch.int32, device=device),
                commit=torch.zeros((local_bs,), dtype=torch.int32, device=device),
                new_seq=torch.zeros((local_bs,), dtype=torch.int64, device=device),
                out_tok=torch.zeros((local_bs, STRIDE), dtype=torch.int64, device=device),
                block=torch.zeros((local_bs,), dtype=torch.int32, device=device),
                gated=torch.zeros((local_bs,), dtype=torch.int32, device=device),
                relay_seq=torch.zeros((max_local_bs,), dtype=torch.int64, device=device),
                relay_tok=torch.zeros((max_local_bs,), dtype=torch.int64, device=device),
                loc_dst=torch.zeros((max_local_bs * STRIDE,), dtype=torch.int64, device=device),
                pos_dst=torch.zeros((max_local_bs * STRIDE,), dtype=torch.int64, device=device),
                slot_dst=torch.zeros((max_local_bs * STRIDE,), dtype=torch.int64, device=device),
                lens_dst=torch.zeros((max_local_bs,), dtype=torch.int32, device=device),
            )

        # Baseline (Unfolded DP-Attention VP8): row_all_to_all + eager blockwise_rejection + sampled_accept_tail
        base_bufs = make_bufs()
        base_counter = torch.zeros((1,), dtype=torch.int64, device=device)
        base_out_logits = torch.empty(
            (local_bs * STRIDE, VOCAB), dtype=torch.float32, device=device
        )

        def run_baseline():
            full_l = row_all_to_all(
                _GroupWrap(),
                shard_logits,
                local_rows=local_bs * STRIDE,
                vocab_size=VOCAB,
                softcap=None,
                out=base_out_logits,
            )
            cl, bn, tr = blockwise_rejection_triton(
                candidates=local_cand,
                target_logits=full_l,
                draft_logits=draft_full_local,
                target_temperatures=local_t_temp,
                draft_temperatures=local_d_temp,
                noise=RejectionNoise(key=1234, counter=base_counter),
                shards=world,
            )
            sampled_accept_tail(
                correct_len=cl,
                bonus=bn,
                cap_trim_lens=tr,
                seq_lens=local_seq_lens,
                candidates=local_cand,
                verify_lens=local_vlen,
                gate=local_gate,
                correct_len_out=base_bufs["correct"],
                bonus_out=base_bufs["bonus"],
                cap_trim_lens_out=base_bufs["trim"],
                commit_lens_out=base_bufs["commit"],
                new_seq_lens_out=base_bufs["new_seq"],
                out_tokens_out=base_bufs["out_tok"],
                gated_commit_lens_out=base_bufs["gated"],
                block_accept_lens_out=base_bufs["block"],
                relay=(req_slots, base_bufs["relay_seq"], base_bufs["relay_tok"]),
                commit=CommitTail(
                    req_slots=req_slots,
                    history=hist,
                    stage=CommitStage(
                        cache_loc=loc_src,
                        positions=pos_src,
                        cache_loc_dst=base_bufs["loc_dst"],
                        positions_dst=base_bufs["pos_dst"],
                        commit_lens_dst=base_bufs["lens_dst"],
                        state_slot_dst=base_bufs["slot_dst"],
                    ),
                ),
                gate_relay=True,
            )

        base_m = _measure_fn(run_baseline)

        # K1b Folded (In-Graph SKIPPABLE pure-Triton NVLink multicast meta gather + fused VP accept + tail)
        k1b_bufs = make_bufs()
        k1b_counter = torch.zeros((1,), dtype=torch.int64, device=device)
        k1b_tail = FusedAcceptTail(
            seq_lens=local_seq_lens,
            verify_lens=local_vlen,
            gate=local_gate,
            correct_len_out=k1b_bufs["correct"],
            bonus_out=k1b_bufs["bonus"],
            cap_trim_lens_out=k1b_bufs["trim"],
            commit_lens_out=k1b_bufs["commit"],
            new_seq_lens_out=k1b_bufs["new_seq"],
            out_tokens_out=k1b_bufs["out_tok"],
            gated_commit_lens_out=k1b_bufs["gated"],
            block_accept_lens_out=k1b_bufs["block"],
            relay=(req_slots, k1b_bufs["relay_seq"], k1b_bufs["relay_tok"]),
            commit=CommitTail(
                req_slots=req_slots,
                history=hist,
                stage=CommitStage(
                    cache_loc=loc_src,
                    positions=pos_src,
                    cache_loc_dst=k1b_bufs["loc_dst"],
                    positions_dst=k1b_bufs["pos_dst"],
                    commit_lens_dst=k1b_bufs["lens_dst"],
                    state_slot_dst=k1b_bufs["slot_dst"],
                ),
            ),
            gate_relay=True,
        )

        # Warmup outside graph capture
        vocab_parallel_accept_fused(
            exchange=exchange,
            candidates=local_cand,
            shard_logits=shard_logits,
            softcap=None,
            draft_logits=draft_sharded,
            target_temperatures=local_t_temp,
            draft_temperatures=local_d_temp,
            noise=RejectionNoise(key=1234, counter=k1b_counter),
            tail=k1b_tail,
            cross_replica=True,
        )
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        SKIPPABLE.keep_graph = True
        with SKIPPABLE.capturing(), torch.cuda.graph(graph):
            with SKIPPABLE.region("sampled_accept"):
                vocab_parallel_accept_fused(
                    exchange=exchange,
                    candidates=local_cand,
                    shard_logits=shard_logits,
                    softcap=None,
                    draft_logits=draft_sharded,
                    target_temperatures=local_t_temp,
                    draft_temperatures=local_d_temp,
                    noise=RejectionNoise(key=1234, counter=k1b_counter),
                    tail=k1b_tail,
                    cross_replica=True,
                )
        SKIPPABLE.enabled["sampled_accept"] = True
        SKIPPABLE.apply(graph)
        torch.cuda.synchronize()
        dist.barrier()

        k1b_m = _measure_fn(graph.replay)
        SKIPPABLE.forget(graph)

        # Also measure greedy_draft=True (no draft logits read)
        gd_counter = torch.zeros((1,), dtype=torch.int64, device=device)
        vocab_parallel_accept_fused(
            exchange=exchange,
            candidates=local_cand,
            shard_logits=shard_logits,
            softcap=None,
            draft_logits=None,
            target_temperatures=local_t_temp,
            draft_temperatures=local_d_temp,
            noise=RejectionNoise(key=1234, counter=gd_counter),
            tail=k1b_tail,
            cross_replica=True,
        )
        torch.cuda.synchronize()
        dist.barrier()
        gd_graph = torch.cuda.CUDAGraph(keep_graph=True)
        with SKIPPABLE.capturing(), torch.cuda.graph(gd_graph):
            with SKIPPABLE.region("sampled_accept"):
                vocab_parallel_accept_fused(
                    exchange=exchange,
                    candidates=local_cand,
                    shard_logits=shard_logits,
                    softcap=None,
                    draft_logits=None,
                    target_temperatures=local_t_temp,
                    draft_temperatures=local_d_temp,
                    noise=RejectionNoise(key=1234, counter=gd_counter),
                    tail=k1b_tail,
                    cross_replica=True,
                )
        SKIPPABLE.enabled["sampled_accept"] = True
        SKIPPABLE.apply(gd_graph)
        torch.cuda.synchronize()
        dist.barrier()
        gd_m = _measure_fn(gd_graph.replay)
        SKIPPABLE.forget(gd_graph)

        bench["shapes"][f"bs={local_bs} (total={total_bs})"] = {
            "baseline_unfolded_row_a2a_eager": base_m,
            "k1b_folded_vp_sharded_draft": k1b_m,
            "k1b_folded_vp_greedy_draft": gd_m,
            "gpu_p50_delta_us": round(k1b_m["gpu_p50_us"] - base_m["gpu_p50_us"], 2),
            "host_submit_delta_us": round(
                k1b_m["host_submit_us"] - base_m["host_submit_us"], 2
            ),
            "gpu_p50_delta_greedy_draft_us": round(
                gd_m["gpu_p50_us"] - base_m["gpu_p50_us"], 2
            ),
        }

    return bench


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-and-bench", action="store_true")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()
    if not args.validate_and_bench:
        return
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device)
    cpu_group = dist.new_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        parity = _run_parity_suite(rank, world, device, cpu_group)
        bench = _run_bench_suite(rank, world, device, cpu_group)
        payload = {"rank": rank, "world": world, "parity": parity, "bench": bench}
        if rank == 0:
            text = json.dumps(payload, indent=2)
            print(text, flush=True)
            if args.json_out:
                with open(args.json_out, "w", encoding="utf-8") as fh:
                    fh.write(text + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
