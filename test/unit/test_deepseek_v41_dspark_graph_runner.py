# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU coverage of the two graph runners: the round gate, the target's captured
metadata and staged inputs, the draft's head hooks, and a recapture."""

import gc
import weakref
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

# sgl-project/sglang#54361 adds it, with the runner seams these tests drive.
pytest.importorskip("sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding")

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph

from sgl_nvidia_mega.deepseek_v41.dspark import graph_runner
from sgl_nvidia_mega.deepseek_v41.dspark.graph_runner import (
    STAGED_SLOTS,
    DraftGraphRunner,
    RoundGate,
    TargetGraphRunner,
    bind,
)
from sgl_nvidia_mega.deepseek_v41.dspark.sampling_accept_graph import (
    DsparkSamplingAcceptGraph,
)
from sgl_nvidia_mega.deepseek_v41.dspark.verify import VerifyEpilogue

KEY = (2, "target_verify", "decode", "early")


class Snapshot:
    def __init__(self):
        self.core_attn_metadata = NS(swa_out_cache_loc=None)
        self.indexer_metadata = self.c1_indexer_metadata = self.c2_indexer_metadata = (
            None
        )

    def copy_(self, other):
        self.core_attn_metadata = other.core_attn_metadata


def _target(monkeypatch, *, variant="candidate_filtered"):
    """A target runner past ``capture()``'s decisions, on fakes of what it reads."""
    backend = NS(
        max_kv_len=8192,
        online_c128_mtp=NS(state_slot_offset=lambda: 0),
        token_to_kv_pool=NS(
            request_window=None,
            swa_req_ring_size=None,
            translate_loc_from_full_to_swa=lambda x: x + 100,
        ),
        init_forward_metadata_target_verify=lambda **kw: kw,
        make_forward_metadata_from_raw_verify=lambda **kw: Snapshot(),
        forward_metadata=None,
        tail_forward_metadata=object(),
    )
    cls = bind(
        TargetGraphRunner,
        gate=RoundGate(),
        epilogue=NS(capture_hook=Mock()),
        accept_graph=NS(release_static_io=Mock()),
        early=NS(
            take=Mock(return_value=False),
            discard=Mock(),
            count_variant=Mock(),
            stage=Mock(),
        ),
    )
    runner = object.__new__(cls)
    runner.attn_backend = backend
    runner.captured_req_width = 3
    runner.buffers = NS(out_cache_loc=torch.arange(12) + 20)
    runner._glues = runner._stages_early = True
    runner._took_staged = False
    runner._early_metadata = {}
    runner._builder = graph_runner._MetadataBuilder(runner)
    runner._record_in_graph_metadata_prep_done = Mock()
    runner._global_num_tokens_for_graph = lambda num_tokens: None
    runner.seq_len_fill_value = runner.capture_forward_mode = None
    runner.is_encoder_decoder = False
    fb = NS(
        seq_lens=torch.tensor([3, 5]),
        req_pool_indices=torch.tensor([1, 2]),
        out_cache_loc=torch.arange(6),
        positions=torch.arange(6),
        seq_lens_cpu=None,
    )
    monkeypatch.setattr(
        graph_runner,
        "build_replay_fb_view",
        lambda **kw: NS(**vars(kw["forward_batch"])),
    )
    monkeypatch.setattr(graph_runner, "get_capture_attention_variant", lambda: variant)
    monkeypatch.setattr(graph_runner, "_set_capture_attention_variant", lambda v: None)
    return runner, backend, fb


def _replay_prep(runner, fb, *, raw_bs=2, variant="candidate_filtered"):
    runner._init_replay_attn_metadata(
        fb, raw_bs=raw_bs, bs=2, num_tokens=6, glue_key=KEY, attention_variant=variant
    )


# ---- the round gate


@pytest.mark.parametrize("runner_cls", [TargetGraphRunner, DraftGraphRunner])
def test_a_graph_replays_once_and_only_inside_the_runtimes_round(
    monkeypatch, runner_cls
):
    gate = RoundGate()
    runner = object.__new__(bind(runner_cls, gate=gate))
    runner._replayed_round = 0
    stock_can_run = Mock(return_value=True)
    replay = Mock(return_value="output")
    monkeypatch.setattr(DecodeCudaGraphRunner, "can_run_graph", stock_can_run)
    monkeypatch.setattr(DecodeCudaGraphRunner, "execute", replay)

    # SGLang's own round: its draft and verify forwards run eager.
    assert not runner.can_run_graph("batch")
    stock_can_run.assert_not_called()
    with pytest.raises(RuntimeError, match="inside the runtime's round"):
        runner.execute("batch")

    gate.id, gate.open = 1, True
    assert runner.can_run_graph("batch")
    assert runner.execute("batch") == "output"
    with pytest.raises(RuntimeError, match="replays once"):
        runner.execute("batch")
    gate.id = 2
    assert runner.execute("batch") == "output"
    assert replay.call_count == 2


def test_a_replay_returns_an_output_its_capture_recorded(monkeypatch):
    runner, _, fb = _target(monkeypatch)
    runner._captured_hidden = set()
    capturing = [False]
    runner.device_module = NS(is_current_stream_capturing=lambda: capturing[0])
    stock_tail = Mock()
    monkeypatch.setattr(DecodeCudaGraphRunner, "_run_capture_tail_hooks", stock_tail)
    monkeypatch.setattr(
        DecodeCudaGraphRunner, "_process_output_after_replay", lambda self, out, fb: out
    )
    warmup, captured = (NS(hidden_states=torch.zeros(6, 4)) for _ in range(2))
    runner._run_capture_tail_hooks(warmup, fb, 6)
    capturing[0] = True
    runner._run_capture_tail_hooks(captured, fb, 6)

    # SGLang's tail hooks first, then the epilogue, on warmups and the capture.
    assert stock_tail.call_count == 2
    assert runner.epilogue.capture_hook.call_args_list[1].args == (
        runner,
        captured,
        fb,
        6,
    )
    assert runner._process_output_after_replay(captured, fb) is captured
    with pytest.raises(RuntimeError, match="no capture recorded"):
        runner._process_output_after_replay(warmup, fb)


# ---- the target's metadata


def test_capture_reads_its_captured_metadata_after_the_backends_warmup_hook(
    monkeypatch,
):
    runner, backend, fb = _target(monkeypatch)
    stock = Mock(side_effect=AssertionError("an early capture ran SGLang's prep"))
    monkeypatch.setattr(DecodeCudaGraphRunner, "_init_capture_attn_metadata", stock)
    monkeypatch.setattr(DecodeCudaGraphRunner, "_run_in_graph_metadata_prep", stock)

    runner._init_capture_attn_metadata(backend, fb)
    captured = backend.forward_metadata
    assert captured is runner._early_metadata[2]
    assert backend.tail_forward_metadata is None

    # The backend's post-warmup hook puts an earlier capture's metadata back.
    backend.forward_metadata, backend.tail_forward_metadata = "raw", object()
    runner._run_in_graph_metadata_prep(backend, fb)
    assert backend.forward_metadata is captured
    assert backend.tail_forward_metadata is None
    runner._record_in_graph_metadata_prep_done.assert_called_once_with()


def test_other_variants_keep_sglangs_capture_prep(monkeypatch):
    runner, backend, fb = _target(monkeypatch, variant="default")
    stock = Mock()
    monkeypatch.setattr(DecodeCudaGraphRunner, "_init_capture_attn_metadata", stock)
    monkeypatch.setattr(DecodeCudaGraphRunner, "_run_in_graph_metadata_prep", stock)
    runner._init_capture_attn_metadata(backend, fb)
    runner._run_in_graph_metadata_prep(backend, fb)
    assert stock.call_count == 2
    assert not runner._early_metadata


def test_refresh_preserves_the_captured_swa_tensor_address(monkeypatch):
    runner, backend, fb = _target(monkeypatch)
    runner._init_capture_attn_metadata(backend, fb)
    captured = runner._early_metadata[2]
    swa = captured.core_attn_metadata.swa_out_cache_loc
    address = swa.data_ptr()
    runner._install_early_verify_metadata({}, torch.arange(6) + 17)
    assert runner._early_metadata[2] is captured
    assert captured.core_attn_metadata.swa_out_cache_loc is swa
    assert swa.data_ptr() == address
    assert torch.equal(swa, torch.arange(6, dtype=torch.int32) + 117)


@pytest.mark.parametrize("early_variant", [False, True])
def test_uncaptured_glue_reads_the_registry_cache_location_storage(
    monkeypatch, early_variant
):
    variant = "candidate_filtered" if early_variant else "default"
    runner, backend, fb = _target(monkeypatch, variant=variant)
    live = fb.out_cache_loc
    static = runner.buffers.out_cache_loc[:6]
    addresses = {}

    def record_storage(stage, out_cache_loc):
        addresses[stage] = (out_cache_loc.data_ptr(), out_cache_loc.shape)

    def run(builder, fb_view, key):
        assert key == KEY
        record_storage("glue", fb_view.out_cache_loc)
        builder.init_forward_metadata_out_graph(fb_view)

    if early_variant:

        def prepare_verify(**kwargs):
            record_storage("builder", kwargs["out_cache_loc"])
            return {}

        backend.init_forward_metadata_target_verify = prepare_verify
    else:

        def prepare_metadata(fb_view):
            record_storage("builder", fb_view.out_cache_loc)
            backend.forward_metadata = Snapshot()

        backend.init_forward_metadata_out_graph = prepare_metadata

    runner._glue = NS(disabled=False, is_captured=lambda key: False, run=run)
    assert not runner._take_staged_inputs(
        fb, raw_bs=1, bs=2, is_ragged=False, glue_key=KEY
    )
    _replay_prep(runner, fb, raw_bs=1, variant=variant)

    assert addresses == {
        stage: (static.data_ptr(), static.shape) for stage in ("glue", "builder")
    }
    assert static.data_ptr() != live.data_ptr()
    assert fb.out_cache_loc is live
    assert backend.forward_metadata is runner._builder.forward_metadata
    assert backend.tail_forward_metadata is None
    runner.early.count_variant.assert_called_once_with(variant, taken=False)
    if early_variant:
        assert torch.equal(
            runner._early_metadata[2].core_attn_metadata.swa_out_cache_loc,
            (static + 100).to(torch.int32),
        )


def test_sglangs_glue_graph_runs_the_builders_prep(monkeypatch):
    """SGLang's MetadataGlueGraph asks every backend it is handed, the builder
    included, whether this forward mode's prep stays eager; its warm-ups then run
    the builder's prep."""
    runner, backend, fb = _target(monkeypatch, variant="default")
    backend.init_forward_metadata_out_graph = lambda fb_view: setattr(
        backend, "forward_metadata", Snapshot()
    )
    fb.forward_mode = ForwardMode.TARGET_VERIFY
    runner._glue = MetadataGlueGraph("cpu", strict=True)
    _replay_prep(runner, fb, variant="default")
    assert isinstance(backend.forward_metadata, Snapshot)
    assert backend.forward_metadata is runner._builder.forward_metadata
    assert not runner._glue.disabled and runner._glue.eager == 0


@pytest.mark.parametrize("in_ci", [False, True])
def test_the_target_glue_is_strict_only_in_ci(monkeypatch, in_ci):
    glue = Mock()
    monkeypatch.setattr(DecodeCudaGraphRunner, "__init__", lambda self, mr, **kw: None)
    monkeypatch.setattr(graph_runner, "MetadataGlueGraph", glue)
    cls = bind(
        TargetGraphRunner,
        gate=RoundGate(),
        accept_graph=NS(release_static_io=Mock()),
    )
    with graph_runner.envs.SGLANG_IS_IN_CI.override(in_ci):
        cls(NS(device="cpu"))
    glue.assert_called_once_with("cpu", strict=in_ci)


def test_a_glue_whose_capture_failed_keeps_the_prep_eager(monkeypatch):
    """While serving a failed capture disables the glue, as in SGLang: later replays
    run the prep eagerly and do not capture again."""
    runner, backend, fb = _target(monkeypatch, variant="default")
    backend.init_forward_metadata_out_graph = lambda fb_view: setattr(
        backend, "forward_metadata", Snapshot()
    )
    runner._glue = NS(
        disabled=True,
        is_captured=lambda key: False,
        run=Mock(side_effect=AssertionError("a disabled glue ran again")),
    )
    assert not runner._take_staged_inputs(
        fb, raw_bs=2, bs=2, is_ragged=False, glue_key=KEY
    )
    _replay_prep(runner, fb, variant="default")
    assert isinstance(backend.forward_metadata, Snapshot)
    assert backend.forward_metadata is runner._builder.forward_metadata
    runner.early.count_variant.assert_called_once_with("default", taken=False)


def test_a_taken_early_stage_skips_only_its_four_slots(monkeypatch):
    runner, backend, fb = _target(monkeypatch)
    runner.early.take.return_value = True
    runner._glue = NS(is_captured=lambda key: True, reinstall=Mock(), replay=Mock())
    skipped = runner._take_staged_inputs(
        fb, raw_bs=2, bs=2, is_ragged=False, glue_key=KEY
    )
    assert skipped == STAGED_SLOTS and len(STAGED_SLOTS) == 4
    runner.early.take.assert_called_once_with(key=KEY, forward_batch=fb)
    runner.early.discard.assert_not_called()

    # The side stream replayed the glue graph already: only its metadata is installed.
    _replay_prep(runner, fb)
    runner._glue.reinstall.assert_called_once_with(KEY)
    runner._glue.replay.assert_not_called()
    runner.early.count_variant.assert_called_once_with("candidate_filtered", taken=True)


def test_a_mismatched_early_stage_is_discarded_before_the_refill(monkeypatch):
    runner, backend, fb = _target(monkeypatch)
    runner._took_staged = True  # the previous replay took its stage
    runner._glue = NS(is_captured=lambda key: True, reinstall=Mock(), replay=Mock())
    skipped = runner._take_staged_inputs(
        fb, raw_bs=1, bs=2, is_ragged=False, glue_key=KEY
    )
    assert not skipped
    runner.early.discard.assert_called_once_with()
    runner.early.take.assert_not_called()

    _replay_prep(runner, fb, raw_bs=1)
    runner._glue.replay.assert_called_once_with(KEY)
    runner._glue.reinstall.assert_not_called()


def test_early_variants_share_one_glue_graph(monkeypatch):
    runner, _, _ = _target(monkeypatch)
    monkeypatch.setattr(
        DecodeCudaGraphRunner, "_glue_key", lambda self, bs, mode, variant: (bs, mode)
    )
    keys = {
        variant: runner._glue_key(2, "decode", variant)
        for variant in ("candidate_unfiltered", "candidate_filtered", "default")
    }
    assert keys["candidate_unfiltered"] == keys["candidate_filtered"]
    assert keys["default"] not in (keys["candidate_filtered"], (2, "decode"))
    runner._stages_early = False
    assert runner._glue_key(2, "decode", "candidate_filtered") == (2, "decode")


def test_a_backend_without_the_static_builder_keeps_sglangs_replay_prep(monkeypatch):
    runner, backend, fb = _target(monkeypatch)
    stock_capture, stock_prep = Mock(), Mock()
    monkeypatch.setattr(DecodeCudaGraphRunner, "capture", stock_capture)
    monkeypatch.setattr(DecodeCudaGraphRunner, "_init_replay_attn_metadata", stock_prep)
    runner.capture()  # the fake backend is not SGLang's DSv4 backend
    stock_capture.assert_called_once_with()
    assert not runner._glues and not runner._stages_early

    assert not runner._take_staged_inputs(
        fb, raw_bs=2, bs=2, is_ragged=False, glue_key=KEY
    )
    assert not runner.stage_verify_metadata_early(
        seq_lens=fb.seq_lens,
        req_pool_indices=fb.req_pool_indices,
        out_cache_loc=fb.out_cache_loc,
        positions=fb.positions,
        max_seq_len=5,
        after=None,
    )
    _replay_prep(runner, fb)
    stock_prep.assert_called_once()
    for touched in (runner.early.take, runner.early.stage, runner.early.discard):
        touched.assert_not_called()


# ---- the draft's head


def _draft(monkeypatch, built, *, forks):
    stock_prep = Mock()
    monkeypatch.setattr(
        DecodeCudaGraphRunner, "_run_in_graph_metadata_prep", stock_prep
    )
    deferred = NS(capture_head_hook=Mock(), join=Mock(), disarm=Mock())
    runner = object.__new__(
        bind(DraftGraphRunner, gate=RoundGate(), built=built, deferred=deferred)
    )
    runner._joins = built is not None and built.can_join_before_kv_write
    order = []
    deferred.capture_head_hook.side_effect = lambda *a: order.append("deferred")
    deferred.join.side_effect = lambda: order.append("join")
    stock_prep.side_effect = lambda *a: order.append("prep")
    runner._fork = (
        NS(fork=lambda prep: (order.append("fork"), prep())) if forks else None
    )
    return runner, deferred, order


def test_the_megakernel_draft_writes_deferred_kv_then_forks_its_prep(monkeypatch):
    built = NS(can_join_before_kv_write=True, widths=(6,))
    runner, deferred, order = _draft(monkeypatch, built, forks=True)
    fb = NS(input_ids=torch.zeros(6, dtype=torch.int64))
    runner._run_in_graph_metadata_prep("backend", fb)
    assert order == ["deferred", "fork", "prep"]
    deferred.capture_head_hook.assert_called_once_with(runner, fb)

    # Without the fork (say unified KV), the stores still lead the graph.
    runner, _, order = _draft(monkeypatch, built, forks=False)
    runner._run_in_graph_metadata_prep("backend", fb)
    assert order == ["deferred", "prep"]


@pytest.mark.parametrize("forks", [True, False])
def test_sglangs_draft_forward_joins_the_deferred_kv_after_its_prep(monkeypatch, forks):
    """A width the megakernel's draft does not build: SGLang's forward has no join
    point, so the graph joins the forked stores before that forward starts."""
    built = NS(can_join_before_kv_write=True, widths=(3,))
    runner, deferred, order = _draft(monkeypatch, built, forks=forks)
    fb = NS(input_ids=torch.zeros(6, dtype=torch.int64))
    runner._run_in_graph_metadata_prep("backend", fb)
    assert order == ["deferred", "prep", "join"]
    deferred.capture_head_hook.assert_called_once_with(runner, fb)


@pytest.mark.parametrize("unjoined", [True, False])
def test_a_forked_prep_the_draft_forward_never_joined_fails_the_capture(
    monkeypatch, unjoined
):
    built = NS(can_join_before_kv_write=True, widths=(6,))
    runner, _, _ = _draft(monkeypatch, built, forks=True)
    runner._fork.join = lambda: unjoined
    runner.device_module = NS(is_current_stream_capturing=lambda: False)
    stock_tail = Mock()
    monkeypatch.setattr(DecodeCudaGraphRunner, "_run_capture_tail_hooks", stock_tail)
    if unjoined:
        with pytest.raises(RuntimeError, match="never joined"):
            runner._run_capture_tail_hooks("out", "fb", 6)
        stock_tail.assert_not_called()
    else:
        runner._run_capture_tail_hooks("out", "fb", 6)
        stock_tail.assert_called_once_with("out", "fb", 6)


@pytest.mark.parametrize(
    "built",
    [
        None,  # the draft has no megakernel
        NS(can_join_before_kv_write=False, widths=(6,)),
    ],
)
def test_a_draft_without_deferred_kv_keeps_sglangs_prep(monkeypatch, built):
    runner, _, order = _draft(monkeypatch, built, forks=False)
    runner.deferred = None  # what maybe_build_deferred_draft_kv gives such a draft
    runner._run_in_graph_metadata_prep(
        "backend", NS(input_ids=torch.zeros(6, dtype=torch.int64))
    )
    assert order == ["prep"]


def test_the_draft_capture_leaves_the_deferred_kv_disarmed(monkeypatch):
    deferred = NS(disarm=Mock())
    events = []
    deferred.disarm.side_effect = lambda: events.append("disarm")
    monkeypatch.setattr(
        DecodeCudaGraphRunner,
        "__init__",
        lambda self, model_runner, **kw: events.append("capture"),
    )
    runner = bind(DraftGraphRunner, gate=RoundGate(), built=None, deferred=deferred)(
        NS(device="cpu")
    )
    assert events == ["capture", "disarm"]
    assert not runner._joins and runner._fork is None


# ---- a recapture


def test_a_recapture_drops_what_the_previous_runner_left_in_the_stores(monkeypatch):
    epi = object.__new__(VerifyEpilogue)
    epi.static_io = {}
    epi.greedy_full_logits = {}
    epi.sampled_fold_io = set()
    region = DsparkSamplingAcceptGraph(
        epilogue=epi,
        resolve_draft_sampler=lambda: None,
        tp_sync=None,
        block_verification=False,
        device="cpu",
    )
    early = NS(discard=Mock())
    at_capture, refs = [], []

    def capture(self, model_runner, **kwargs):
        # What a capture leaves behind: private inputs, an output, static IO, a region.
        at_capture.append(
            (len(epi.static_io), len(region._graphs), early.discard.call_count)
        )
        self.buffers = NS(out_cache_loc=torch.zeros(6))
        hidden = torch.zeros(6, 4)
        key = len(at_capture)
        epi.static_io[key] = hidden
        region._graphs[key] = object()
        region._warmed_up.add(key)
        refs.append(
            tuple(weakref.ref(x) for x in (self, self.buffers.out_cache_loc, hidden))
        )

    monkeypatch.setattr(DecodeCudaGraphRunner, "__init__", capture)
    monkeypatch.setattr(graph_runner, "MetadataGlueGraph", lambda device, strict: NS())
    cls = bind(
        TargetGraphRunner,
        gate=RoundGate(),
        epilogue=epi,
        accept_graph=region,
        early=early,
    )
    runner = cls(NS(device="cpu"))
    for generation in (2, 3):
        runner = cls(NS(device="cpu"))
        gc.collect()
        # The stores were empty, and staged work joined, before the new capture ran.
        assert at_capture[-1] == (0, 0, generation)
        assert all(ref() is None for retired in refs[:-1] for ref in retired), (
            "a retired runner, its private inputs or its hidden output is retained"
        )
        assert all(ref() is not None for ref in refs[-1])
        assert list(epi.static_io) == list(region._graphs) == [generation]
        assert region._warmed_up == {generation}
