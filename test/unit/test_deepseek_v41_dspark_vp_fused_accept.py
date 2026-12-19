# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SGLANG_NVIDIA_MEGAKERNEL_DSPARK_VP_FUSED_ACCEPT: the vocab-parallel sampled accept in one
launch and two exchange rounds.

- Bit for bit: every output equals the six-launch vocab_parallel_rejection's, eagerly
  over 12 steps (every parity reused) and under CUDA graph replay, with and without a
  simulated acceptance, a draft distribution and a verify cutoff; the fused path never
  reads the draft logits outside this rank's shard (those columns are NaN in its run).
- In law (seeded, many steps): the first emitted token follows the target row, the
  first draft is accepted at the analytic rate sum(min(p, q)), a rejected row's
  replacement follows the normalized residual max(p - q, 0), the all-accepted bonus
  and the simulated bonus follow their target rows (chi-square / z bounds below).

Needs NVLink multicast (2, 4 or 8 GPUs).

Usage::

    python test/registered/kernels/ops/speculative/test_dspark_vp_fused_accept.py --num-gpu 4
"""

from __future__ import annotations

import atexit
import math
import os

import pytest
import torch
import torch.distributed as dist
from sglang.test.kernels.utils import multigpu_pytest_main

from sgl_nvidia_mega.deepseek_v41.dspark.kernels.blockwise_rejection import (
    RejectionNoise,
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
    vocab_parallel_rejection,
)

VOCAB = 129280
STRIDE = 6  # DSpark block 5: anchor + 5 drafts
MAX_BS = 4
STEPS = 12  # > 3 parities, so every parity set is reused after its reset
# Statistical bounds: chi-square tail probability and |z| of a rate.
P_MIN = 1e-4
Z_MAX = 4.0

_STATE = {}


def _init():
    if _STATE:
        return _STATE
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    atexit.register(dist.destroy_process_group)
    rank, world = dist.get_rank(), dist.get_world_size()
    _STATE.update(
        rank=rank,
        world=world,
        exchange=make_vocab_parallel_exchange(
            group=dist.group.WORLD,
            rank=rank,
            world=world,
            vocab=VOCAB,
            stride=STRIDE,
            max_bs=MAX_BS,
            device=torch.device("cuda", local_rank),
        ),
    )
    return _STATE


def _inputs(step: int, bs: int, rank: int, world: int, temp: float, sim_len: int):
    """The same full-vocab rows on every rank; this rank keeps its shard."""
    g = torch.Generator(device="cuda").manual_seed(1000 + step)
    full = torch.randn((bs * STRIDE, VOCAB), device="cuda", generator=g) * 3.0
    width = VOCAB // world
    shard = full[:, rank * width : (rank + 1) * width].contiguous()
    draft = (
        full[: bs * STRIDE].view(bs, STRIDE, VOCAB)
        + 0.5 * torch.randn((bs, STRIDE, VOCAB), device="cuda", generator=g)
    ).contiguous()
    cand = torch.empty((bs, STRIDE), dtype=torch.int64, device="cuda")
    cand[:, 0] = torch.randint(0, VOCAB, (bs,), device="cuda", generator=g)
    pick = full.view(bs, STRIDE, VOCAB).argmax(-1)
    cand[:, 1:] = torch.where(
        torch.rand((bs, STRIDE - 1), device="cuda", generator=g) < 0.7,
        pick[:, : STRIDE - 1],
        draft[:, : STRIDE - 1].argmax(-1),
    )
    temps = torch.full((bs,), temp, dtype=torch.float32, device="cuda")
    sim = SimulatedBonusArgs(
        correct_len=torch.full((1,), sim_len, dtype=torch.int64, device="cuda").expand(
            bs
        ),
        temperatures=temps.clone(),
        seed=torch.full((1,), 77 + step, dtype=torch.int32, device="cuda"),
    )
    return shard, draft, cand, temps, sim


def _poison_foreign_columns(draft: torch.Tensor, rank: int, world: int):
    width = VOCAB // world
    out = torch.full_like(draft, float("nan"))
    cols = slice(rank * width, (rank + 1) * width)
    out[..., cols] = draft[..., cols]
    return out


def _all_ok(ok: bool) -> bool:
    t = torch.tensor([int(ok)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def _check_replicated(tensors):
    for t in tensors:
        gathered = [torch.empty_like(t) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, t)
        assert all(torch.equal(gathered[0], x) for x in gathered)


@pytest.mark.parametrize("bs", [1, 3])
@pytest.mark.parametrize("temp", [1.0, 0.6])
@pytest.mark.parametrize("variant", ["sim", "nosim", "greedy_draft", "cutoff"])
def test_fused_matches_six_launch_eager(bs, temp, variant):
    st = _init()
    rank, world = st["rank"], st["world"]
    counter = torch.zeros(1, dtype=torch.int64, device="cuda")
    for step in range(STEPS):
        shard, draft, cand, temps, sim = _inputs(
            step, bs, rank, world, temp, sim_len=step % STRIDE
        )
        use_sim = sim if variant == "sim" else None
        ref_draft = None if variant == "greedy_draft" else draft
        got_draft = (
            None
            if variant == "greedy_draft"
            else _poison_foreign_columns(draft, rank, world)
        )
        cutoff = (
            torch.tensor([3, 6, 1, 5][:bs], dtype=torch.int64, device="cuda")
            if variant == "cutoff"
            else None
        )
        start = counter.clone()
        ref = vocab_parallel_rejection(
            exchange=st["exchange"],
            candidates=cand,
            shard_logits=shard,
            softcap=None,
            draft_logits=ref_draft,
            target_temperatures=temps,
            draft_temperatures=temps,
            noise=RejectionNoise(key=12345, counter=counter),
            cutoff_verify_lens=cutoff,
            sim=use_sim,
        )
        ref = [None if t is None else t.clone() for t in ref]
        after_ref = counter.clone()
        torch.cuda.synchronize()
        dist.barrier()
        counter.copy_(start)
        got = vocab_parallel_accept_fused(
            exchange=st["exchange"],
            candidates=cand,
            shard_logits=shard,
            softcap=None,
            draft_logits=got_draft,
            target_temperatures=temps,
            draft_temperatures=temps,
            noise=RejectionNoise(key=12345, counter=counter),
            cutoff_verify_lens=cutoff,
            sim=use_sim,
        )
        torch.cuda.synchronize()
        dist.barrier()
        pairs = [
            ("correct_len", ref[0], got.correct_len),
            ("bonus", ref[1], got.bonus),
            ("cap_trim", ref[2], got.cap_trim_lens),
            ("counter", after_ref, counter),
        ]
        if use_sim is not None:
            pairs.append(("sim_bonus", ref[3], got.sim_bonus))
            pairs.append(("accept_bonus", ref[3], got.accept_bonus))
            pairs.append(
                (
                    "accept_len",
                    use_sim.correct_len.to(torch.int32).contiguous(),
                    got.accept_len,
                )
            )
        else:
            pairs.append(("accept_bonus", ref[1], got.accept_bonus))
            pairs.append(("accept_len", ref[0], got.accept_len))
        bad = [n for n, a, b in pairs if a.dtype != b.dtype or not torch.equal(a, b)]
        assert _all_ok(not bad), f"{variant} step {step}: {bad} differ"
        _check_replicated([got.correct_len, got.bonus, got.accept_bonus])


def test_fused_matches_six_launch_graph():
    st = _init()
    rank, world = st["rank"], st["world"]
    bs = 2
    shard, draft, cand, temps, sim = _inputs(99, bs, rank, world, 1.0, sim_len=3)
    poisoned = _poison_foreign_columns(draft, rank, world)
    outs = {}
    for fused in (False, True):
        counter = torch.zeros(1, dtype=torch.int64, device="cuda")

        def run():
            if fused:
                r = vocab_parallel_accept_fused(
                    exchange=st["exchange"],
                    candidates=cand,
                    shard_logits=shard,
                    softcap=None,
                    draft_logits=poisoned,
                    target_temperatures=temps,
                    draft_temperatures=temps,
                    noise=RejectionNoise(key=777, counter=counter),
                    sim=sim,
                )
                return [r.correct_len, r.bonus, r.cap_trim_lens, r.sim_bonus]
            return list(
                vocab_parallel_rejection(
                    exchange=st["exchange"],
                    candidates=cand,
                    shard_logits=shard,
                    softcap=None,
                    draft_logits=draft,
                    target_temperatures=temps,
                    draft_temperatures=temps,
                    noise=RejectionNoise(key=777, counter=counter),
                    sim=sim,
                )
            )

        run()  # warm-up / compile outside capture
        counter.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res = run()
        counter.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        seq = []
        for _ in range(7):  # the counter advances: new draws and parities each replay
            graph.replay()
            seq.append([t.clone() for t in res])
        torch.cuda.synchronize()
        outs[fused] = seq
        dist.barrier()
    ok = all(
        torch.equal(a, b)
        for ra, rb in zip(outs[False], outs[True])
        for a, b in zip(ra, rb)
    )
    assert _all_ok(ok), "graph replays differ"


@pytest.mark.parametrize("bs", [1, 3])
@pytest.mark.parametrize("use_sim", [False, True])
def test_fused_accept_tail_matches_separate(bs, use_sim):
    """FusedAcceptTail inside _vp_fused_accept_kernel matches a separate
    sampled_accept_tail launch bit for bit (eager and CUDA graph replay)."""
    st = _init()
    rank, world = st["rank"], st["world"]
    shard, draft, cand, temps, sim = _inputs(71 + bs, bs, rank, world, 0.7, sim_len=2)
    poisoned = _poison_foreign_columns(draft, rank, world)
    sim_arg = sim if use_sim else None
    seq_lens = torch.tensor([100, 200, 300][:bs], dtype=torch.int32, device="cuda")
    verify_lens = torch.tensor(
        [STRIDE, STRIDE - 1, 2][:bs], dtype=torch.int32, device="cuda"
    )
    gate = torch.tensor([1], dtype=torch.int32, device="cuda")
    req_slots = torch.tensor([2, 0, 3][:bs], dtype=torch.int64, device="cuda")
    loc_src = torch.arange(10, 10 + bs * STRIDE, dtype=torch.int64, device="cuda")
    pos_src = torch.arange(100, 100 + bs * STRIDE, dtype=torch.int64, device="cuda")
    hist_init = torch.arange(MAX_BS * 8, dtype=torch.int32, device="cuda").view(
        MAX_BS, 8
    )

    def make_bufs():
        return dict(
            correct_len_out=torch.full((bs,), -9, dtype=torch.int32, device="cuda"),
            bonus_out=torch.full((bs,), -9, dtype=torch.int64, device="cuda"),
            cap_trim_lens_out=torch.full((bs,), -9, dtype=torch.int32, device="cuda"),
            commit_lens_out=torch.full((bs,), -9, dtype=torch.int32, device="cuda"),
            new_seq_lens_out=torch.full((bs,), -9, dtype=torch.int32, device="cuda"),
            out_tokens_out=torch.full(
                (bs, STRIDE), -9, dtype=torch.int64, device="cuda"
            ),
            block_accept_lens_out=torch.full(
                (bs,), -9, dtype=torch.int32, device="cuda"
            ),
            gated_commit_lens_out=torch.full(
                (bs,), -9, dtype=torch.int32, device="cuda"
            ),
            relay_seq=torch.full((MAX_BS,), -9, dtype=torch.int32, device="cuda"),
            relay_tok=torch.full((MAX_BS,), -9, dtype=torch.int64, device="cuda"),
            history=hist_init.clone(),
            loc_dst=torch.full(
                (MAX_BS * STRIDE,), -9, dtype=torch.int64, device="cuda"
            ),
            pos_dst=torch.full(
                (MAX_BS * STRIDE,), -9, dtype=torch.int64, device="cuda"
            ),
            slot_dst=torch.full(
                (MAX_BS * STRIDE,), -9, dtype=torch.int64, device="cuda"
            ),
            lens_dst=torch.full((MAX_BS,), -9, dtype=torch.int32, device="cuda"),
        )

    def run_pair(fused_tail: bool):
        bufs = make_bufs()
        counter = torch.zeros(1, dtype=torch.int64, device="cuda")
        stage = CommitStage(
            cache_loc=loc_src,
            positions=pos_src,
            cache_loc_dst=bufs["loc_dst"],
            positions_dst=bufs["pos_dst"],
            commit_lens_dst=bufs["lens_dst"],
            state_slot_dst=bufs["slot_dst"],
        )
        commit = CommitTail(req_slots=req_slots, history=bufs["history"], stage=stage)
        relay = (req_slots, bufs["relay_seq"], bufs["relay_tok"])

        def step():
            if fused_tail:
                tail = FusedAcceptTail(
                    seq_lens=seq_lens,
                    verify_lens=verify_lens,
                    gate=gate,
                    correct_len_out=bufs["correct_len_out"],
                    bonus_out=bufs["bonus_out"],
                    cap_trim_lens_out=bufs["cap_trim_lens_out"],
                    commit_lens_out=bufs["commit_lens_out"],
                    new_seq_lens_out=bufs["new_seq_lens_out"],
                    out_tokens_out=bufs["out_tokens_out"],
                    gated_commit_lens_out=bufs["gated_commit_lens_out"],
                    block_accept_lens_out=bufs["block_accept_lens_out"],
                    relay=relay,
                    commit=commit,
                )
                return vocab_parallel_accept_fused(
                    exchange=st["exchange"],
                    candidates=cand,
                    shard_logits=shard,
                    softcap=None,
                    draft_logits=poisoned,
                    target_temperatures=temps,
                    draft_temperatures=temps,
                    noise=RejectionNoise(key=9001, counter=counter),
                    cutoff_verify_lens=verify_lens,
                    sim=sim_arg,
                    tail=tail,
                )
            r = vocab_parallel_accept_fused(
                exchange=st["exchange"],
                candidates=cand,
                shard_logits=shard,
                softcap=None,
                draft_logits=poisoned,
                target_temperatures=temps,
                draft_temperatures=temps,
                noise=RejectionNoise(key=9001, counter=counter),
                cutoff_verify_lens=verify_lens,
                sim=sim_arg,
            )
            sampled_accept_tail(
                correct_len=r.accept_len,
                bonus=r.accept_bonus,
                cap_trim_lens=r.cap_trim_lens,
                seq_lens=seq_lens,
                candidates=cand,
                verify_lens=verify_lens,
                gate=gate,
                correct_len_out=bufs["correct_len_out"],
                bonus_out=bufs["bonus_out"],
                cap_trim_lens_out=bufs["cap_trim_lens_out"],
                commit_lens_out=bufs["commit_lens_out"],
                new_seq_lens_out=bufs["new_seq_lens_out"],
                out_tokens_out=bufs["out_tokens_out"],
                gated_commit_lens_out=bufs["gated_commit_lens_out"],
                block_accept_lens_out=bufs["block_accept_lens_out"],
                relay=relay,
                commit=commit,
            )
            return r

        step()
        torch.cuda.synchronize()
        dist.barrier()
        snaps = [{k: v.clone() for k, v in bufs.items()}]
        counter.zero_()
        bufs["history"].copy_(hist_init)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        torch.cuda.synchronize()
        dist.barrier()
        counter.zero_()
        bufs["history"].copy_(hist_init)
        for _ in range(5):
            graph.replay()
            snaps.append({k: v.clone() for k, v in bufs.items()})
        torch.cuda.synchronize()
        dist.barrier()
        return snaps

    ref_snaps = run_pair(False)
    got_snaps = run_pair(True)
    bad = [
        (i, k)
        for i, (ra, rb) in enumerate(zip(ref_snaps, got_snaps))
        for k in ra
        if not torch.equal(ra[k], rb[k])
    ]
    assert _all_ok(not bad), f"FusedAcceptTail mismatches: {bad}"
    from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
        BuildOutTokens,
    )

    for i, snap in enumerate(got_snaps):
        expected_tokens = BuildOutTokens.execute(
            draft_tokens=cand[:, 1:].contiguous(),
            correct_len=snap["correct_len_out"],
            bonus=snap["bonus_out"],
            verify_num_draft_tokens=STRIDE,
            gamma=STRIDE - 1,
        )
        assert _all_ok(
            torch.equal(snap["out_tokens_out"], expected_tokens)
        ), f"out_tokens_out drifted from BuildOutTokens at replay {i}"


# ---------------------------------------------------------------- in law

SUPPORT = 8  # tokens with non-negligible mass per row
TAIL = -40.0  # every other logit: exp(-40) * 129280 is below 1e-12 of the mass


def _support_tokens(world: int) -> torch.Tensor:
    width = VOCAB // world
    # spread over every rank's shard, away from block edges
    return torch.tensor(
        [(k % world) * width + 37 + 1013 * k for k in range(SUPPORT)],
        dtype=torch.int64,
        device="cuda",
    )


def _law_case(seed: int, temp: float, same_draft: bool):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t_sup = torch.randn((STRIDE, SUPPORT), device="cuda", generator=g) * 1.2
    d_sup = (
        t_sup.clone()
        if same_draft
        else t_sup + torch.randn((STRIDE, SUPPORT), device="cuda", generator=g) * 1.0
    )
    p = torch.softmax(t_sup / temp, dim=-1)
    q = torch.softmax(d_sup / temp, dim=-1)
    return t_sup, d_sup, p, q


def _chi2_p(counts: torch.Tensor, probs: torch.Tensor) -> tuple[float, int]:
    """Pearson chi-square tail probability; cells with expectation < 5 pooled."""
    n = counts.sum().item()
    exp = probs.double() * n
    big = exp >= 5
    obs_c = torch.cat([counts.double()[big], counts.double()[~big].sum().view(1)])
    exp_c = torch.cat([exp[big], exp[~big].sum().view(1)])
    keep = exp_c > 0
    obs_c, exp_c = obs_c[keep], exp_c[keep]
    stat = ((obs_c - exp_c) ** 2 / exp_c).sum().item()
    dof = obs_c.numel() - 1
    pval = torch.special.gammaincc(
        torch.tensor(dof / 2.0, dtype=torch.float64),
        torch.tensor(stat / 2.0, dtype=torch.float64),
    ).item()
    return pval, dof


@pytest.mark.parametrize("temp", [1.0, 0.7])
def test_fused_accept_in_law(temp):
    st = _init()
    rank, world = st["rank"], st["world"]
    bs, calls = MAX_BS, 4000
    sup = _support_tokens(world)
    width = VOCAB // world
    results = {}
    for same_draft in (False, True):
        t_sup, d_sup, p, q = _law_case(4242 + int(same_draft), temp, same_draft)
        full = torch.full((bs * STRIDE, VOCAB), TAIL, device="cuda")
        full.view(bs, STRIDE, VOCAB)[:, :, sup] = t_sup.unsqueeze(0).expand(bs, -1, -1)
        shard = full[:, rank * width : (rank + 1) * width].contiguous()
        draft = torch.full((bs, STRIDE, VOCAB), TAIL, device="cuda")
        draft[:, :, sup] = d_sup.unsqueeze(0).expand(bs, -1, -1)
        temps = torch.full((bs,), temp, dtype=torch.float32, device="cuda")
        # drafts drawn from q, the same on every rank
        gq = torch.Generator(device="cuda").manual_seed(99 + int(same_draft))
        idx = torch.multinomial(
            q[: STRIDE - 1].repeat(calls * bs, 1), 1, generator=gq
        ).view(calls, bs, STRIDE - 1)
        cands = torch.empty((calls, bs, STRIDE), dtype=torch.int64, device="cuda")
        cands[:, :, 0] = sup[0]
        cands[:, :, 1:] = sup[idx]
        sim_row = 2
        sim_seed = torch.zeros((1,), dtype=torch.int32, device="cuda")
        sim = SimulatedBonusArgs(
            correct_len=torch.full(
                (1,), sim_row, dtype=torch.int64, device="cuda"
            ).expand(bs),
            temperatures=temps.clone(),
            seed=sim_seed,
        )
        counter = torch.zeros(1, dtype=torch.int64, device="cuda")
        noise = RejectionNoise(key=31337, counter=counter)
        acc = torch.empty((calls, bs), dtype=torch.int32, device="cuda")
        bon = torch.empty((calls, bs), dtype=torch.int64, device="cuda")
        sbon = torch.empty((calls, bs), dtype=torch.int64, device="cuda")
        for i in range(calls):
            sim_seed.fill_(1000 + i)
            r = vocab_parallel_accept_fused(
                exchange=st["exchange"],
                candidates=cands[i],
                shard_logits=shard,
                softcap=None,
                draft_logits=draft,
                target_temperatures=temps,
                draft_temperatures=temps,
                noise=noise,
                sim=sim,
            )
            acc[i].copy_(r.correct_len)
            bon[i].copy_(r.bonus)
            sbon[i].copy_(r.sim_bonus)
        torch.cuda.synchronize()
        _check_replicated([acc, bon, sbon])
        results[same_draft] = (p, q, cands, acc, bon, sbon)

    def to_support(tokens):
        hits = tokens.view(-1, 1) == sup.view(1, -1)
        assert bool(hits.any(-1).all()), "a token outside the support"
        return hits.to(torch.int64).argmax(-1)

    lines, fails = [], []

    def chi2(name, tokens, probs):
        counts = torch.bincount(to_support(tokens), minlength=SUPPORT)
        pval, dof = _chi2_p(counts.cpu(), probs.cpu())
        lines.append(f"{name}: n={int(counts.sum())} dof={dof} p={pval:.3g}")
        if pval < P_MIN:
            fails.append(name)

    p, q, cands, acc, bon, sbon = results[False]
    first = torch.where(acc >= 1, cands[:, :, 1], bon)
    chi2("first token ~ p0", first, p[0])
    alpha = torch.minimum(p[0], q[0]).sum().item()
    rate = (acc >= 1).double().mean().item()
    n = acc.numel()
    z = (rate - alpha) / math.sqrt(alpha * (1 - alpha) / n)
    lines.append(f"accept rate row 0: {rate:.4f} vs analytic {alpha:.4f} (z={z:+.2f})")
    if abs(z) > Z_MAX:
        fails.append("accept rate")
    residual = torch.clamp(p[0] - q[0], min=0)
    rej = acc == 0
    chi2("residual after a row-0 rejection", bon[rej], residual / residual.sum())
    chi2("simulated bonus ~ p2", sbon, p[2])
    p_s, _, _, acc_s, bon_s, _ = results[True]
    all_in = acc_s == STRIDE - 1
    # q = p up to the two LSEs' rounding: a rejection needs u within that of 1
    frac = all_in.double().mean().item()
    lines.append(f"q = p: all accepted in {frac:.5f}")
    if frac < 0.999:
        fails.append("q = p accepts")
    chi2("all-accepted bonus ~ p5", bon_s[all_in], p_s[STRIDE - 1])
    if rank == 0:
        print(f"\n[in law, T={temp}, world {world}]\n  " + "\n  ".join(lines))
    assert not fails, f"in-law checks failed: {fails}\n" + "\n".join(lines)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4, 8))
