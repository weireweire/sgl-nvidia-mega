# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks of the round: what it declines and serves, its phase order, its
construction."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

host = pytest.importorskip("sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding")

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.sampling.sampling_batch_info import SamplingFacts

from sgl_nvidia_mega.deepseek_v41.dspark import runtime
from sgl_nvidia_mega.deepseek_v41.dspark.graph_runner import (
    DraftGraphRunner,
    RoundGate,
    TargetGraphRunner,
    bind,
)


def _batch(bs=2, *, mode=ForwardMode.DECODE, facts=None, **changes):
    return NS(
        **(
            dict(
                forward_mode=mode,
                sampling_info=NS(
                    facts=facts or SamplingFacts(all_greedy=True, any_greedy=True),
                    sampling_mask_batch_indices=None,
                ),
                batch_size=lambda: bs,
                can_run_decode_cuda_graph=True,
                has_grammar=False,
                return_logprob=False,
            )
            | changes
        )
    )


def _runtime():
    obj = runtime.DSparkRuntime.__new__(runtime.DSparkRuntime)
    obj._batch_sizes = frozenset({1, 2})
    obj._build_refusal = ""
    obj._declines = set()
    obj._deferred_draft_kv = None
    obj._draft_sampler_buffers = None
    obj._vocab_parallel = None
    obj._gate = RoundGate()
    return obj


@pytest.mark.parametrize(
    "changes",
    [
        dict(bs=3),
        dict(mode=ForwardMode.IDLE),
        dict(mode=ForwardMode.EXTEND),
    ],
)
def test_decline_precedes_rng_mutation_and_phases(monkeypatch, changes):
    obj = _runtime()
    obj._round = Mock(side_effect=AssertionError("a declined round ran"))
    monkeypatch.setattr(runtime, "get_parallel", lambda: NS(tp_rank=0))
    before = torch.get_rng_state().clone()
    batch = _batch(**changes)
    original = vars(batch).copy()
    assert obj.decode_round(batch, on_publish=None) is None
    assert vars(batch) == original
    assert torch.equal(torch.get_rng_state(), before)
    assert not obj._gate.open and obj._gate.id == 0
    obj._round.assert_not_called()


def test_an_idle_batch_never_reaches_the_staged_draft_kv(monkeypatch):
    """It names no requests, so every staged row would be dropped unwritten; idle
    batches come only with attention DP, which builds no store."""
    obj = _runtime()
    obj._deferred_draft_kv = NS(before_draft_forward=Mock())
    monkeypatch.setattr(runtime, "get_parallel", lambda: NS(tp_rank=0))
    with pytest.raises(AssertionError):
        obj.decode_round(_batch(mode=ForwardMode.IDLE, reqs=[]), on_publish=None)
    obj._deferred_draft_kv.before_draft_forward.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        dict(facts=SamplingFacts(any_greedy=True)),
        dict(facts=SamplingFacts(need_top_p=True)),
        dict(facts=SamplingFacts(need_top_k=True, need_min_p=True)),
        dict(facts=SamplingFacts(logit_bias=True)),
        dict(facts=SamplingFacts(grammar=True), has_grammar=True),
        dict(facts=SamplingFacts(seeded=True)),
        dict(return_logprob=True),
    ],
)
def test_no_sampling_request_takes_the_round_off_its_graphs(monkeypatch, changes):
    """What the graph accept cannot take runs eager inside the round, as in SGLang's
    round on main; the draft and the verify still replay."""
    obj = _runtime()
    runners = [
        object.__new__(bind(cls, gate=obj._gate))
        for cls in (DraftGraphRunner, TargetGraphRunner)
    ]
    monkeypatch.setattr(DecodeCudaGraphRunner, "can_run_graph", lambda self, fb: True)
    obj._round = lambda batch, *, on_publish: [r.can_run_graph(batch) for r in runners]
    batch = _batch(**changes)
    assert obj.decode_round(batch, on_publish=None) == [True, True]
    assert not any(r.can_run_graph(batch) for r in runners)


def test_the_gate_is_open_only_while_a_served_round_runs():
    obj = _runtime()
    seen = []

    def round_(batch, *, on_publish):
        seen.append((obj._gate.open, obj._gate.id))
        if len(seen) == 2:
            raise RuntimeError("the round failed")
        return "result"

    obj._round = round_
    assert obj.decode_round(_batch(), on_publish=None) == "result"
    assert not obj._gate.open
    with pytest.raises(RuntimeError, match="the round failed"):
        obj.decode_round(_batch(), on_publish=None)
    assert seen == [(True, 1), (True, 2)]
    assert not obj._gate.open


@pytest.mark.parametrize(
    "path, first_row_only, simulated_greedy, asks",
    [
        ("eager", False, False, {}),
        ("eager", True, False, {}),
        ("folded", False, False, {}),
        ("region", False, False, {}),
        ("eager", False, True, {}),
        # Both graphs replay and the accept runs eager.
        ("replayed", False, False, dict(facts=SamplingFacts(any_greedy=True))),
        ("replayed", False, False, dict(facts=SamplingFacts(need_top_p=True))),
        ("replayed", True, False, {}),
        # Neither a seed nor logprobs takes the accept out of its graph.
        ("region", False, False, dict(facts=SamplingFacts(seeded=True))),
        ("folded", False, False, dict(return_logprob=True)),
    ],
)
def test_verify_step_commits_round_data(
    monkeypatch, path, first_row_only, simulated_greedy, asks
):
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor
    from sglang.srt.sampling.sampling_batch_info import (
        ProcessorRows,
        SamplingBatchInfo,
    )
    from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
    from sglang.srt.sampling.verify_accept import BlockAccept

    class FirstRowProcessor(CustomLogitProcessor):
        supports_row_prefix = False

        def __call__(self, logits, custom_params):
            logits.fill_(-float("inf"))
            logits[:, 10] = 0
            return logits

    obj = _runtime()
    graph_accept = path in ("folded", "region")
    bs, width = 2, 3
    candidates = torch.tensor([[10, 11, 12], [20, 21, 22]])
    lens = torch.tensor([5, 7])
    static_commit = torch.tensor([2, 1], dtype=torch.int32)
    static_seq = torch.tensor([7, 8])
    static_bonus = torch.tensor([99, 98])
    accept = BlockAccept(
        tokens=candidates,
        num_correct_drafts=torch.tensor([1, 0]),
        cap_trim_lens=torch.zeros(bs, dtype=torch.int32),
        accept_lens=static_commit,
        new_seq_lens=static_seq,
        bonus_tokens=static_bonus,
    )
    draft_input = runtime.DFlashDraftInputV2.create_idle_input(device="cpu")
    draft_input.nxt_kv_lens_cpu = None
    proposal = NS(
        draft_block_ids=candidates,
        draft_block=NS(draft_tokens=candidates[:, 1:], greedy_mask=None),
        folded=path != "eager",
        verify_ids=candidates,
        confidence=None,
        confidence_raw=None,
        acceptance_features=None,
    )
    logits = LogitsProcessorOutput(
        next_token_logits=torch.zeros(bs * width, 100),
        hidden_states=torch.arange(bs * width * 4).reshape(bs * width, 4).float(),
    )
    hidden = logits.hidden_states.clone().view(bs, width, 4)
    batch = _batch()
    batch.seq_lens, batch.seq_lens_cpu = lens, lens
    batch.spec_info = draft_input
    batch.req_pool_indices = torch.tensor([1, 2])
    batch.reqs = [object(), object()]
    batch.forward_iter, batch.spec_verify_tier_num_tokens = 1, 0
    batch.hisparse_coordinator = None
    batch.sampling_info = SamplingBatchInfo.greedy(bs, vocab_size=100, device="cpu")
    if path == "region" or simulated_greedy:
        batch.sampling_info.facts = SamplingFacts()
        batch.sampling_info.temperatures.fill_(0.7)
    if first_row_only:
        batch.sampling_info.facts = SamplingFacts(
            all_greedy=True, any_greedy=True, custom_logit_processor=True
        )
        batch.sampling_info.custom_params = [{}, None]
        batch.sampling_info.custom_logit_processors = [
            ProcessorRows(FirstRowProcessor(), [0], torch.tensor([0]))
        ]
    if "facts" in asks:
        batch.sampling_info.facts = asks["facts"]
    batch.return_logprob = asks.get("return_logprob", False)
    logprobs = Mock()
    monkeypatch.setattr(BlockAccept, "compute_logprobs", logprobs)
    events = []
    pending_ids = [[7, 8], [9]]
    barrier = Mock(return_value=dict(zip(batch.reqs, pending_ids)))
    uncommitted = runtime.HostVerifyTree.uncommitted_output_ids

    def uncommitted_output_ids(tree, pending):
        assert pending == pending_ids
        return uncommitted(tree, pending)

    monkeypatch.setattr(
        runtime.HostVerifyTree, "uncommitted_output_ids", uncommitted_output_ids
    )
    positions = torch.arange(bs * width).reshape(bs, width)

    def bind_watermark(info):
        assert info is batch.sampling_info.watermark
        events.append("watermark")
        return None

    pipeline = SamplingPipeline(sampler=None, watermark=NS(bind_verify=bind_watermark))

    def bind_verify(actual_batch, rows):
        assert actual_batch is batch
        assert rows.draft_tokens is candidates
        assert rows.positions is positions
        assert rows.is_block and not rows.full_mask
        return pipeline.bind_verify(actual_batch, rows)

    from_block = runtime.HostVerifyTree.from_block

    def host_tree(tokens):
        assert events == ["watermark"]
        events.append("host_tree")
        return from_block(tokens)

    monkeypatch.setattr(runtime.HostVerifyTree, "from_block", host_tree)
    obj.device, obj.gamma, obj.verify_num_draft_tokens = "cpu", width - 1, width
    obj._block_pos_offsets = torch.arange(width)
    obj.target_worker = NS(
        model_runner=NS(model=object(), sampling_pipeline=NS(bind_verify=bind_verify)),
        sampling_barrier=barrier,
    )
    engram_lens, committed_lens = torch.zeros(bs), torch.zeros(bs)
    kv = torch.zeros_like(hidden)
    obj.model_runner = NS(
        ngram_embedding_manager=NS(
            update_after_verify=lambda **kw: engram_lens.copy_(kw["accept_lens"])
        )
    )
    obj._proposer = NS(
        draft_block_ids_view=lambda **kw: candidates,
        propose=lambda **kw: proposal,
    )
    obj._observers = NS(
        begin_step=lambda: None,
        segment=lambda *a: nullcontext(),
        observe_verify_step=lambda **kw: None,
    )
    obj._draft_context = nullcontext
    obj._verify_planner = NS(
        mode_value="static",
        resolve_verify_token_budget=lambda **kw: None,
        schedule_layout=lambda **kw: None,
        should_run_compact=lambda **kw: False,
    )
    epilogue = NS(
        simulate_fold=False,
        folds_static_commit=False,
        folds_engram_commit=False,
        future_relay=NS(adopted=True),
        begin_static_step=Mock(),
        begin_sim_bonus=lambda *a: None,
        read_block_accept_lens=lambda *a: None,
    )

    def eager_or_folded_accept(**kw):
        assert path != "region", "sampling region unexpectedly fell back"
        assert kw["folded_accept"] == (path == "folded")
        if simulated_greedy:
            assert kw["sampling_info"].top_ks.tolist() == [1, 1]
            assert kw["sampling_info"].temperatures.tolist() == [[1.0], [1.0]]
        return accept

    obj._verify_epilogue = epilogue

    def target_verify(**kw):
        assert events == (
            ["watermark", "host_tree"] if first_row_only else ["watermark"]
        )
        events.append("target")
        assert obj._gate.open
        return NS(logits_output=logits, can_run_cuda_graph=path != "eager")

    def commit_hidden(**kw):
        mask = torch.arange(width)[None, :] < kw["commit_lens"][:, None]
        kv.copy_(hidden * mask[:, :, None])

    obj._verify_executor = NS(
        verify_epilogue=epilogue,
        begin_simulated_step=lambda: None,
        run_non_compact=target_verify,
        accept_and_finalize=eager_or_folded_accept,
        commit_hidden=commit_hidden,
    )
    obj._sampling_accept_graph = NS(run=lambda **kw: accept, committed_engram=False)
    obj._commit_target_mamba_states_after_verify = lambda **kw: committed_lens.copy_(
        kw["accept_lens"]
    )

    published = {}

    def publish(new_seq_lens, **kw):
        # A graph accept publishes through the relay the verify graph scattered into.
        if graph_accept:
            assert epilogue.future_relay.published_seq_lens is new_seq_lens
        published.update(seq=new_seq_lens.clone())

    obj._verify_inputs_ready = obj._deferred_draft_kv = None
    obj._simulated_num_correct_drafts = torch.tensor([1]) if simulated_greedy else None
    obj._simulate_acc_len = 2 if simulated_greedy else 0
    obj._simulate_acc_greedy = simulated_greedy
    obj._sim_draw_ahead = False
    obj.num_folded_verify_ids_steps = obj.num_relayed_in_graph_steps = 0
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *a: None)
    monkeypatch.setattr(
        torch, "get_device_module", lambda *a: NS(current_stream=lambda: None)
    )
    monkeypatch.setattr(
        runtime,
        "alloc_verify_window",
        lambda **kw: NS(positions_2d=positions),
    )
    monkeypatch.setattr(
        runtime.SpeculativeSamplingMaskCapture, "from_logits", lambda *a, **kw: None
    )
    result = obj.decode_round(batch, on_publish=publish)
    assert not obj._gate.open
    # Only an all-greedy step without a logits stage accepts in the verify graph.
    epilogue.begin_static_step.assert_called_once_with(
        bs, path == "folded", sampled=False
    )
    assert logprobs.call_count == int(batch.return_logprob)
    assert barrier.call_count == int(first_row_only)
    expected_lens = torch.tensor([1, 1] if first_row_only else [2, 1])
    expected_seq = lens + expected_lens
    expected_bonus = torch.tensor([10, 98] if first_row_only else [99, 98])
    assert torch.equal(result.accept_lens, expected_lens)
    assert torch.equal(result.block_accept_lens, torch.tensor([2, 1]))
    assert torch.equal(result.new_seq_lens, expected_seq)
    assert torch.equal(published["seq"], expected_seq)
    bonus = result.next_draft_input.bonus_tokens
    assert torch.equal(bonus.view(-1), expected_bonus)
    assert obj.num_relayed_in_graph_steps == int(graph_accept)
    if graph_accept:
        assert epilogue.future_relay.published_bonus is bonus
    assert torch.equal(committed_lens, expected_lens)
    assert torch.equal(engram_lens, expected_lens)
    assert torch.equal(
        kv, hidden * (torch.arange(width)[None, :] < expected_lens[:, None])[:, :, None]
    )
    # First-row cutting must replace views, preserving the static graph buffers.
    assert static_commit.tolist() == [2, 1]
    assert static_seq.tolist() == [7, 8]
    assert static_bonus.tolist() == [99, 98]
    if first_row_only:
        assert logits.next_token_logits[0].argmax() == 10
    assert logits.hidden_states is None


@pytest.mark.parametrize(
    "device, widths, setup, reason",
    [
        ("cpu", (3, 6), {}, "CUDA graphs are unavailable"),
        (
            "cuda",
            (),
            {},
            "the target build covers none of the configured graph widths",
        ),
        # Each setup below declines a build that covers every graph width.
        ("cuda", (3, 6), {"mode_value": "compact"}, "verify is not static"),
        (
            "cuda",
            (3, 6),
            {"attn_dp_enabled": True},
            "attention DP owns different local batches",
        ),
        (
            "cuda",
            (3, 6),
            {"pp_size": 2},
            "pipeline parallelism owns multiple stages",
        ),
    ],
)
@pytest.mark.parametrize("simulate", [False, True])
def test_binding_constructs_the_runtime_with_only_declared_worker_reads(
    monkeypatch, device, widths, setup, reason, simulate
):
    names = runtime.DSPARK_BINDINGS
    scalar = torch.zeros(1, dtype=torch.int64) if simulate else None
    rng = torch.Generator().manual_seed(7) if simulate else None
    target_runner = NS(model_config=NS(hf_text_config=NS(model_type="deepseek_v41")))
    target = NS(model_runner=target_runner, random_seed=7)
    worker = NS(
        device=device,
        gamma=2,
        verify_num_draft_tokens=3,
        target_worker=target,
        model_runner=target_runner,
        draft_model_runner=NS(),
        draft_model=torch.nn.Linear(1, 1),
        _kv_injector=object(),
        _tp_sync=object(),
        _draft_context=nullcontext,
        _verify_planner=NS(mode_value=setup.get("mode_value", "static")),
        _observers=object(),
        _observe_acceptance=lambda **kw: None,
        _commit_target_mamba_states_after_verify=lambda **kw: None,
        _simulated_acc_len_rng=rng,
        _simulated_num_correct_drafts=scalar,
        _proposer=NS(propose=lambda **kw: None, draft_block_ids_view=lambda **kw: None),
        _draft_sampler=None,
        _greedy_draft=False,
        _sharded_accept=False,
        set_draft_sampler_buffers=lambda b: None,
    )
    parallel = NS(
        attn_dp_enabled=setup.get("attn_dp_enabled", False),
        pp_size=setup.get("pp_size", 1),
        tp_rank=0,
        tp_size=1,
    )
    monkeypatch.setattr(runtime, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        runtime,
        "get_exec",
        lambda: NS(graph=NS(cuda_graph_config=NS(decode=NS(bs=[1, 2])))),
    )
    monkeypatch.setattr(
        runtime, "get_spec", lambda: NS(speculative_use_block_verification=False)
    )
    monkeypatch.setattr(runtime, "make_rejection_noise", lambda *a: None)
    monkeypatch.setattr(
        runtime, "build_block_pos_offsets", lambda **kw: torch.arange(3)
    )
    monkeypatch.setattr(
        runtime,
        "built_megakernel",
        Mock(side_effect=AssertionError("an unserved build read the draft build")),
    )
    binding = host.DSparkBinding(worker, names)
    with runtime.envs.SGLANG_SIMULATE_ACC_LEN.override(2 if simulate else 0):
        obj = runtime.DSparkRuntime(binding, NS(widths=widths))
    assert not obj._batch_sizes
    assert obj._build_refusal == reason
    # SGLang keeps its own graph runners, and its round every time.
    assert obj.target_graph_runner is None and obj.draft_graph_runner is None
    assert obj._early is None and obj._deferred_draft_kv is None
    assert obj._verify_epilogue is None and obj._sampling_accept_graph is None
    assert obj._simulated_num_correct_drafts is scalar
    assert obj._verify_executor._simulated_acc_len_rng is rng
    obj._round = Mock(side_effect=AssertionError("an unserved build ran a round"))
    assert obj.decode_round(_batch(), on_publish=None) is None
    obj.reset_cache()


@pytest.mark.parametrize("simulate_fold", [False, True])
def test_construction_reads_no_pool_and_binds_both_graph_runners(
    monkeypatch, simulate_fold
):
    from sglang.srt.layers.attention.dsv4 import unified_kv_gate

    from sgl_nvidia_mega.deepseek_v41.dspark import deferred_draft_kv

    class Runner(NS):
        def __getattribute__(self, name):
            if (
                name
                in {
                    "req_to_token_pool",
                    "token_to_kv_pool",
                    "attn_backend",
                    "decode_cuda_graph_runner",
                    "prefill_cuda_graph_runner",
                }
                and not self.ready
            ):
                raise AssertionError(f"runtime construction read {name} before init")
            return super().__getattribute__(name)

    def cpu_allocation(allocate):
        def call(*args, **kwargs):
            return allocate(*args, **(kwargs | {"device": "cpu"}))

        return call

    for name in ("arange", "zeros", "ones", "empty"):
        monkeypatch.setattr(torch, name, cpu_allocation(getattr(torch, name)))
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    parallel = NS(attn_dp_enabled=False, pp_size=1, tp_rank=0)
    monkeypatch.setattr(runtime, "get_parallel", lambda: parallel)
    monkeypatch.setattr(deferred_draft_kv, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        runtime,
        "get_exec",
        lambda: NS(
            graph=NS(cuda_graph_config=NS(decode=NS(bs=[1, 2]))),
            overlap=NS(enable_two_batch_overlap=False),
        ),
    )
    monkeypatch.setattr(
        runtime, "get_spec", lambda: NS(speculative_use_block_verification=False)
    )
    monkeypatch.setattr(unified_kv_gate, "is_unified_kv_triton", lambda: False)
    monkeypatch.setattr(
        deferred_draft_kv,
        "get_memory",
        lambda: NS(
            enable_unified_memory=False,
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
        ),
    )
    monkeypatch.setattr(
        deferred_draft_kv, "get_disagg", lambda: NS(disaggregation_mode="null")
    )
    draft_built = NS(can_join_before_kv_write=True)
    monkeypatch.setattr(runtime, "built_megakernel", lambda model: draft_built)
    text_config = NS(
        model_type="deepseek_v41",
        candidate_source_layer_id=0,
        candidate_topk_blocks=2,
        candidate_block_size=64,
        compress_ratios=[1, 2],
        index_topk=4,
    )
    runners = [
        Runner(
            ready=False,
            req_to_token_pool=None,
            token_to_kv_pool=None,
            attn_backend=None,
            decode_cuda_graph_runner=None,
            prefill_cuda_graph_runner=None,
            model=torch.nn.Linear(1, 1),
            model_config=NS(
                hf_text_config=text_config,
                hf_config=NS(architectures=["DeepseekV4ForCausalLMDSpark"]),
            ),
            spec_algorithm=NS(is_dspark=lambda: True),
            is_draft_worker=is_draft,
            device="cuda",
            gpu_id=0,
            lora_manager=None,
        )
        for is_draft in (False, True)
    ]
    target_runner, draft_runner = runners
    draft_model = torch.nn.Linear(1, 1)
    draft_model.markov_head = None
    worker = NS(
        device="cuda",
        gamma=2,
        verify_num_draft_tokens=3,
        target_worker=NS(model_runner=target_runner, random_seed=7),
        model_runner=target_runner,
        draft_model_runner=draft_runner,
        draft_model=draft_model,
        _kv_injector=object(),
        _tp_sync=NS(enabled=lambda site: False),
        _draft_context=nullcontext,
        _verify_planner=NS(mode_value="static"),
        _observers=object(),
        _observe_acceptance=lambda **kw: None,
        _commit_target_mamba_states_after_verify=lambda **kw: None,
        _simulated_acc_len_rng=torch.Generator().manual_seed(7),
        _simulated_num_correct_drafts=torch.zeros(1, dtype=torch.int64),
        _proposer=NS(propose=lambda **kw: None, draft_block_ids_view=lambda **kw: None),
        _draft_sampler=None,
        _greedy_draft=False,
        _sharded_accept=False,
        set_draft_sampler_buffers=lambda b: None,
    )
    binding = host.DSparkBinding(worker, runtime.DSPARK_BINDINGS)
    with (
        runtime.envs.SGLANG_SIMULATE_ACC_LEN.override(2),
        runtime.envs.SGLANG_DSPARK_SIMULATE_FOLD.override(simulate_fold),
    ):
        obj = runtime.DSparkRuntime(
            binding, NS(widths=(3, 6), supports_dspark_projection=True)
        )
    assert obj._batch_sizes == frozenset({1, 2})
    assert obj._deferred_draft_kv is not None
    assert obj._verify_epilogue.simulate_fold is simulate_fold
    # Built by the first verify graph's warmup, from the pool's size then.
    assert obj._verify_epilogue.future_relay is None

    # The classes SGLang captures the two graphs with carry this runtime's stores.
    target, draft = obj.target_graph_runner, obj.draft_graph_runner
    assert issubclass(target, TargetGraphRunner) and target is not TargetGraphRunner
    assert issubclass(draft, DraftGraphRunner) and draft is not DraftGraphRunner
    # Named for this package in a repr or a traceback, not for type()'s caller.
    assert target.__module__ == draft.__module__ == TargetGraphRunner.__module__
    assert target.gate is draft.gate is obj._gate
    assert target.epilogue is obj._verify_epilogue
    assert target.accept_graph is obj._sampling_accept_graph
    assert target.early is obj._early is not None
    assert draft.built is draft_built
    assert draft.deferred is obj._deferred_draft_kv
    assert TargetGraphRunner.epilogue is None and DraftGraphRunner.built is None
