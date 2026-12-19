# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""sampling-accept graph: the captured sampling accept must equal the
eager one at the same generator state, and greedy / ineligible steps never route to it."""

import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import torch
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.spec_tp_sync import SpecTpSync

from sgl_nvidia_mega.deepseek_v41.dspark import sampling_accept_graph as sag
from sgl_nvidia_mega.deepseek_v41.dspark import verify as dspark_verify

STRIDE = 6
GAMMA = STRIDE - 1


def _tp_sync():
    sync = SpecTpSync.__new__(SpecTpSync)
    sync._sites = frozenset()
    return sync


@pytest.mark.parametrize(
    ("greedy_skippable", "sampled_skippable"),
    [(False, False), (True, False), (True, True)],
)
def test_sampled_fold_requires_both_regions_to_be_skippable(
    monkeypatch, greedy_skippable, sampled_skippable
):
    epi = dspark_verify.VerifyEpilogue(
        max_bs=1, verify_num_draft_tokens=STRIDE, device="cpu", tp_sync=_tp_sync()
    )
    monkeypatch.setattr(dspark_verify.SKIPPABLE, "enabled", {})
    epi._skips_disarmed_epilogue = True
    epi.attach_sampled_fold(Mock())
    epilogue_stream = Mock()
    monkeypatch.setattr(epi, "_fork_sampled_fold", Mock())
    monkeypatch.setattr(epi, "run_static", Mock(return_value=False))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: epilogue_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: contextlib.nullcontext())

    def region(group=dspark_verify.SKIPPABLE.DEFAULT):
        return contextlib.nullcontext(
            greedy_skippable
            if group == dspark_verify.SKIPPABLE.DEFAULT
            else sampled_skippable
        )

    monkeypatch.setattr(dspark_verify.SKIPPABLE, "region", region)
    hidden = torch.zeros(STRIDE, 1)
    epi._static_epilogue(
        SimpleNamespace(next_token_logits=hidden, hidden_states=hidden),
        SimpleNamespace(
            batch_size=1,
            input_ids=torch.zeros(STRIDE, dtype=torch.long),
            seq_lens=None,
            req_pool_indices=None,
            out_cache_loc=None,
            positions=None,
        ),
    )
    folded = greedy_skippable and sampled_skippable
    assert epi.run_static.call_count == 1 + folded
    assert epi._fork_sampled_fold.called == greedy_skippable
    assert epilogue_stream.wait_stream.called == greedy_skippable
    assert epi.sampled_fold_io == ({(1, hidden.data_ptr())} if folded else set())


# ---------------------------------------------------------------- GPU parity


def _gpu_case(*, bs, graph_bs, vocab, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    target = torch.randn(graph_bs * STRIDE, vocab, device=dev, generator=gen) * 3
    step_logits = torch.randn(8, GAMMA, vocab, device=dev, generator=gen) * 3
    candidates = torch.randint(0, vocab, (graph_bs, STRIDE), device=dev, generator=gen)
    temps = torch.rand(8, device=dev, generator=gen) * 1.5 + 0.25
    io = dspark_verify.StaticVerifyIO(
        candidates=candidates,
        logits=target,
        hidden=torch.zeros(graph_bs * STRIDE, 8, device=dev),
        seq_lens=torch.randint(
            100, 200, (graph_bs,), device=dev, dtype=torch.int64, generator=gen
        ),
        req_pool_indices=torch.arange(graph_bs, device=dev),
        out_cache_loc=torch.zeros(graph_bs * STRIDE, dtype=torch.int64, device=dev),
        positions=torch.zeros(graph_bs * STRIDE, dtype=torch.int64, device=dev),
    )
    sampler = SimpleNamespace(
        greedy_draft=False,
        step_logits=step_logits,
        params=SimpleNamespace(
            temperatures=temps, greedy_mask=torch.zeros(8, dtype=torch.bool, device=dev)
        ),
    )
    epi = dspark_verify.VerifyEpilogue(
        max_bs=8, verify_num_draft_tokens=STRIDE, device=dev, tp_sync=_tp_sync()
    )
    epi.static_io[(graph_bs, io.hidden.data_ptr())] = io
    epi.begin_static_step(bs, armed=False)
    return io, sampler, epi


def _eager_reference(io, sampler, bs, rejection_noise=None):
    """The worker's eager sampling accept on the live rows only."""
    cand = io.candidates[:bs]
    params = sampler.params
    block = DraftBlockResult(
        draft_tokens=cand[:, 1:],
        corrected_logits=sampler.step_logits[:bs],
        greedy_mask=params.greedy_mask[:bs],
        temperatures=params.temperatures[:bs],
        greedy_draft=False,
    )
    info = sag.GraphSamplingInfo(temperatures=params.temperatures[:bs].view(bs, 1))
    correct_len, bonus, trim = sag.accept_draft_tokens(
        candidates=cand,
        target_logits=io.logits[: bs * STRIDE],
        draft_block=block,
        sampling_info=info,
        draft_input=None,
        gamma=GAMMA,
        verify_num_draft_tokens=STRIDE,
        rejection_noise=rejection_noise,
    )
    return dspark_verify.build_block_accept(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=trim,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=cand[:, 1:].contiguous(),
        gamma=GAMMA,
        verify_num_draft_tokens=STRIDE,
        tp_sync=_tp_sync(),
        sync_site=dspark_verify.SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
    )


@contextlib.contextmanager
def _single_rank_capture():
    yield SimpleNamespace(stream=torch.cuda.Stream())


def _graph(epi, sampler, monkeypatch, rejection_noise=None):
    monkeypatch.setattr(sag, "graph_capture", _single_rank_capture)
    return sag.DsparkSamplingAcceptGraph(
        epilogue=epi,
        resolve_draft_sampler=lambda: sampler,
        tp_sync=_tp_sync(),
        block_verification=False,
        device="cuda",
        rejection_noise=rejection_noise,
    )


_FIELDS = (
    "num_correct_drafts",
    "bonus_tokens",
    "accept_lens",
    "new_seq_lens",
    "tokens",
)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("gate_value", [0, 1])
def test_cpu_sampling_region_writes_block_accept(monkeypatch, gated, gate_value):
    bs, width = 2, 3
    candidates = torch.tensor([[7, 2, 3], [8, 4, 5]])
    io = dspark_verify.StaticVerifyIO(
        candidates=candidates,
        logits=torch.zeros(bs * width, 10),
        hidden=torch.zeros(bs * width, 4),
        seq_lens=torch.tensor([10, 20]),
        req_pool_indices=torch.arange(bs),
        out_cache_loc=torch.zeros(bs * width, dtype=torch.int64),
        positions=torch.arange(bs * width),
    )
    epi = dspark_verify.VerifyEpilogue(
        max_bs=bs, verify_num_draft_tokens=width, device="cpu", tp_sync=_tp_sync()
    )
    sampler = SimpleNamespace(
        greedy_draft=True,
        params=SimpleNamespace(
            greedy_mask=torch.zeros(bs, dtype=torch.bool),
            temperatures=torch.ones(bs, 1),
        ),
    )
    # CPU stand-in for the sampled accept kernel; finalization and buffer writes
    # run unchanged, including the BlockAccept returned by the real epilogue.
    monkeypatch.setattr(
        sag,
        "accept_draft_tokens",
        lambda **kw: (torch.tensor([1, 0]), torch.tensor([6, 9]), torch.tensor([0, 1])),
    )
    lengths = sag.sampling_accept_commit_lens(
        io,
        verify_lens=torch.tensor([3, 0]),
        gate=torch.tensor([gate_value], dtype=torch.int32),
        gated=gated,
        draft_sampler=sampler,
        epilogue=epi,
        tp_sync=_tp_sync(),
        block_verification=False,
        rejection_noise=None,
    )
    accept = epi.read_accept(bs)
    assert accept.num_correct_drafts.tolist() == [1, 0]
    assert accept.bonus_tokens.tolist() == [6, 9]
    assert accept.accept_lens.tolist() == [2, 1]
    assert accept.new_seq_lens.tolist() == [12, 21]
    assert accept.tokens.tolist() == [[2, 6, 0], [9, 0, 0]]
    assert epi.read_block_accept_lens(bs).tolist() == [2, 2]
    if gated:
        assert lengths.tolist() == [2 * gate_value, 0]
    else:
        assert lengths is None


def test_cpu_region_keeps_each_verify_graphs_hidden(monkeypatch):
    bs, hidden_size = 2, 8
    logits = torch.zeros(bs * STRIDE, 4)
    hiddens = [torch.full((bs * STRIDE, hidden_size), value) for value in (1.0, 2.0)]
    seen = torch.zeros_like(hiddens[0])

    def inject_target_hidden(*, target_hidden, commit_lens, **_):
        live = commit_lens.repeat_interleave(STRIDE).view(-1, 1) > 0
        seen.copy_(torch.where(live, target_hidden, seen))

    epi = dspark_verify.VerifyEpilogue(
        max_bs=bs,
        verify_num_draft_tokens=STRIDE,
        device="cpu",
        tp_sync=_tp_sync(),
        commit_ctx=dspark_verify.CommitContext(
            draft_model=None,
            block_pos_offsets=None,
            resolve_req_to_token=None,
            resolve_pool=lambda: SimpleNamespace(
                set_swa_key_buffer_radix_fused_norm_rope=None
            ),
            kv_injector=SimpleNamespace(
                swa_ring_size=None, inject_target_hidden=inject_target_hidden
            ),
        ),
    )
    epi.begin_static_step(bs, armed=False)
    # Built at a warmup; this test drives the capture alone.
    epi.future_relay = SimpleNamespace(
        new_seq_lens=torch.zeros(bs, dtype=torch.int64),
        output_tokens=torch.zeros(bs, dtype=torch.int64),
    )

    def accept(io, *, verify_lens, gate, gated, **_):
        epi.accept_lens_buf.fill_(1)
        return torch.minimum(epi.accept_lens_buf, verify_lens) * gate

    monkeypatch.setattr(epi, "_accept_static_greedy", accept)
    monkeypatch.setattr(sag, "sampling_accept_commit_lens", accept)
    fb = SimpleNamespace(
        batch_size=bs,
        input_ids=torch.zeros(bs * STRIDE, dtype=torch.int64),
        seq_lens=torch.ones(bs, dtype=torch.int64),
        req_pool_indices=torch.arange(bs),
        out_cache_loc=torch.zeros(bs * STRIDE, dtype=torch.int64),
        positions=torch.zeros(bs * STRIDE, dtype=torch.int64),
    )
    with monkeypatch.context() as capture:
        capture.setattr(torch.cuda, "is_available", lambda: True)
        capture.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        for hidden in hiddens:
            epi._static_epilogue(
                SimpleNamespace(next_token_logits=logits, hidden_states=hidden), fb
            )
    assert set(epi.static_io) == {(bs, hidden.data_ptr()) for hidden in hiddens}
    sampler = SimpleNamespace(
        greedy_draft=True,
        step_logits=None,
        params=SimpleNamespace(temperatures=torch.ones(bs)),
    )
    region = sag.DsparkSamplingAcceptGraph(
        epilogue=epi,
        resolve_draft_sampler=lambda: sampler,
        tp_sync=_tp_sync(),
        block_verification=False,
        device="cpu",
    )

    def capture_region(key, callback):
        graph = SimpleNamespace(replay=callback)
        region._graphs[key] = graph
        return graph

    monkeypatch.setattr(region, "_capture", capture_region)
    for step in range(6):
        hidden = hiddens[step % 2]
        region.run(bs=bs, target_logits=logits, target_hidden=hidden)
        assert torch.equal(seen, hidden), step
    assert len(region._graphs) == 2
    assert region.num_replays == 4
    seen.fill_(-1)
    assert (
        region.run(bs=bs, target_logits=logits, target_hidden=hiddens[0].clone())
        is None
    )
    assert (
        region.run(bs=bs, target_logits=logits.clone(), target_hidden=hiddens[0])
        is None
    )
    assert torch.equal(seen, torch.full_like(seen, -1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bs", [1, 3, 8])
def test_replay_equals_eager_at_same_seed(monkeypatch, bs):
    # Same batch size as the graph, so the generator draws have the same shapes.
    io, sampler, epi = _gpu_case(bs=bs, graph_bs=bs, vocab=2048, seed=bs)
    graph = _graph(epi, sampler, monkeypatch)
    for step in range(4):  # eager warm-up, capture + replay, then replays
        torch.cuda.manual_seed(1234 + step)
        ref = _eager_reference(io, sampler, bs)
        torch.cuda.manual_seed(1234 + step)
        out = graph.run(bs=bs, target_logits=io.logits, target_hidden=io.hidden)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in _FIELDS:
            assert torch.equal(got[name], want[name]), (step, name)
    assert graph.num_replays == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_replay_survives_the_chain_buffers_growing(monkeypatch):
    """A region captured at batch 1 keeps writing the chain verify buffers it captured.
    A later eager accept at batch 8 grows the cache; the replay must still equal the
    eager accept and must not write into the memory that growth gave back."""
    from sglang.srt.speculative import dflash_utils

    monkeypatch.setattr(dflash_utils, "_DFLASH_CHAIN_VERIFY_BUFFERS", {})
    monkeypatch.setattr(dflash_utils, "_DFLASH_CHAIN_VERIFY_RETIRED", [])
    io, sampler, epi = _gpu_case(bs=1, graph_bs=1, vocab=2048, seed=21)
    graph = _graph(epi, sampler, monkeypatch)
    for step in range(2):  # eager warm-up, then capture + replay at capacity 1
        torch.cuda.manual_seed(4321 + step)
        graph.run(bs=1, target_logits=io.logits, target_hidden=io.hidden)
    dflash_utils._get_or_create_chain_verify_buffers(
        bs=8, draft_token_num=STRIDE, device=io.logits.device
    )
    # Small blocks that would take over whatever the growth gave back.
    sentinels = [
        torch.full((64,), -7, dtype=torch.int64, device="cuda") for _ in range(256)
    ]
    for step in range(2, 4):
        torch.cuda.manual_seed(4321 + step)
        ref = _eager_reference(io, sampler, 1)
        torch.cuda.manual_seed(4321 + step)
        out = graph.run(bs=1, target_logits=io.logits, target_hidden=io.hidden)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in _FIELDS:
            assert torch.equal(got[name], want[name]), (step, name)
    assert graph.num_replays == 3
    assert all(bool((s == -7).all()) for s in sentinels)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_injects_the_hidden_of_the_replayed_verify_graph(monkeypatch):
    """Two verify graphs of one batch size share every input buffer and the logits."""
    io, sampler, epi = _gpu_case(bs=2, graph_bs=2, vocab=512, seed=11)
    graphs = [
        msgspec.structs.replace(io, hidden=torch.full_like(io.hidden, value))
        for value in (1.0, 2.0)
    ]
    epi.static_io = {(2, g.hidden.data_ptr()): g for g in graphs}
    seen = torch.zeros_like(io.hidden)

    def inject_target_hidden(*, target_hidden, **_):
        seen.copy_(target_hidden)

    epi.commit_ctx = dspark_verify.CommitContext(
        draft_model=None,
        block_pos_offsets=None,
        resolve_pool=lambda: SimpleNamespace(
            set_swa_key_buffer_radix_fused_norm_rope=None
        ),
        resolve_req_to_token=None,
        kv_injector=SimpleNamespace(
            swa_ring_size=None, inject_target_hidden=inject_target_hidden
        ),
    )
    region = _graph(epi, sampler, monkeypatch)
    for step in range(6):  # per graph: eager warm-up, capture + replay, replay
        replayed = graphs[step % 2]
        region.run(bs=2, target_logits=io.logits, target_hidden=replayed.hidden)
        torch.cuda.synchronize()
        assert torch.equal(seen, replayed.hidden), step
    assert region.num_replays == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bs", [3])
def test_blockwise_replay_equals_eager_at_same_counter(monkeypatch, bs):
    """blockwise rejection in the region: its draws depend only on (seed,
    device step counter, row, token), so a region replay equals the eager block-wise accept
    at the same counter; two noise objects from one seed advance once per step each."""
    from sgl_nvidia_mega.deepseek_v41.dspark.kernels.blockwise_rejection import (
        make_rejection_noise,
    )

    io, sampler, epi = _gpu_case(bs=bs, graph_bs=bs, vocab=2048, seed=100 + bs)
    graph = _graph(epi, sampler, monkeypatch, make_rejection_noise(1234, "cuda"))
    ref_noise = make_rejection_noise(1234, "cuda")
    for step in range(4):  # eager warm-up, capture + replay, then replays
        ref = _eager_reference(io, sampler, bs, rejection_noise=ref_noise)
        out = graph.run(bs=bs, target_logits=io.logits, target_hidden=io.hidden)
        torch.cuda.synchronize()
        got, want = msgspec.structs.asdict(out), msgspec.structs.asdict(ref)
        for name in _FIELDS:
            assert torch.equal(got[name], want[name]), (step, name)
    assert graph.num_replays == 3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
