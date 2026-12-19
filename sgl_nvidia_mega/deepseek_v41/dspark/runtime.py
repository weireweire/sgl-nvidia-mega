# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DSpark whole round, declined before any RNG draw or launch."""

from __future__ import annotations

import logging
from bisect import bisect_left
from functools import partial

import torch
from sglang.srt.configs.model_config import uses_compressed_kv_attention
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import built_megakernel
from sglang.srt.layers.attention.graph_variants import (
    create_dsv41_candidate_graph_variants,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.draft_worker_common import build_block_pos_offsets
from sglang.srt.speculative.dspark_components.dspark_draft import make_next_draft_input
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    make_draft_sampler_buffers,
)
from sglang.srt.speculative.dspark_components.dspark_observability import InfoSegment
from sglang.srt.speculative.dspark_components.dspark_planner import alloc_verify_window
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture

from sgl_nvidia_mega.deepseek_v41.dspark.accept import VerifyExecutor
from sgl_nvidia_mega.deepseek_v41.dspark.deferred_draft_kv import (
    maybe_build_deferred_draft_kv,
)
from sgl_nvidia_mega.deepseek_v41.dspark.early_verify_metadata import (
    EarlyVerifyMetadata,
)
from sgl_nvidia_mega.deepseek_v41.dspark.graph_runner import (
    DraftGraphRunner,
    RoundGate,
    TargetGraphRunner,
    bind,
)
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.blockwise_rejection import (
    make_rejection_noise,
)
from sgl_nvidia_mega.deepseek_v41.dspark.protocol import DSPARK_BINDINGS
from sgl_nvidia_mega.deepseek_v41.dspark.sampling_accept_graph import (
    DsparkSamplingAcceptGraph,
    sampling_accept_commit_lens,
)
from sgl_nvidia_mega.deepseek_v41.dspark.verify import CommitContext, VerifyEpilogue
from sgl_nvidia_mega.deepseek_v41.dspark.vocab_parallel import (
    VocabParallelVerify,
    vocab_parallel_verify_supported,
)

logger = logging.getLogger(__name__)


class DSparkRuntime:
    bindings = DSPARK_BINDINGS
    # The DecodeCudaGraphRunner subclasses SGLang captures the two graphs with; None
    # while this build serves no round.
    target_graph_runner = None
    draft_graph_runner = None

    def __init__(self, binding, built):
        pull = binding.pull
        self.device = pull("device")
        self.gamma = pull("gamma")
        self.verify_num_draft_tokens = pull("verify_num_draft_tokens")
        self.target_worker = pull("target_worker")
        self.model_runner = pull("target_model_runner")
        self.draft_model_runner = pull("draft_model_runner")
        self.draft_model = pull("draft_model")
        self._kv_injector = pull("kv_injector")
        self._tp_sync = pull("tp_sync")
        self._draft_context = pull("draft_context")
        self._verify_planner = pull("verify_planner")
        self._observers = pull("observers")
        self._observe_acceptance = pull("observe_acceptance")
        self._commit_target_mamba_states_after_verify = pull(
            "commit_target_mamba_states"
        )
        self._proposer = pull("proposer")
        self._resolve_draft_sampler = lambda: pull("draft_sampler")
        self._greedy_draft = pull("greedy_draft")
        self._sharded_accept = pull("sharded_accept")
        self._set_draft_sampler_buffers = pull("set_draft_sampler_buffers")
        self._draft_sampler_buffers = None
        self._vocab_parallel = None
        self._block_pos_offsets = build_block_pos_offsets(
            length=self.verify_num_draft_tokens, device=self.device
        )
        self._simulate_acc_len = float(envs.SGLANG_SIMULATE_ACC_LEN.get())
        self._simulated_num_correct_drafts = pull("simulated_correct_len")
        self._simulate_acc_greedy = (
            self._simulate_acc_len > 0 and envs.SGLANG_SIMULATE_ACC_GREEDY.get()
        )
        self._sim_draw_ahead = self._simulated_num_correct_drafts is not None
        self._early = None
        self._verify_inputs_ready = None
        self._verify_epilogue = None
        self._deferred_draft_kv = None
        self._sampling_accept_graph = None
        self._rejection_noise = (
            make_rejection_noise(self.target_worker.random_seed, self.device)
            if torch.device(self.device).type == "cuda"
            else None
        )
        self.num_folded_verify_ids_steps = 0
        self.num_sim_draws_ahead = 0
        self.num_relayed_in_graph_steps = 0
        self._declines = set()
        # Open while this runtime's round runs; its graphs replay only then.
        self._gate = RoundGate()
        self._capture_bs = tuple(sorted(get_exec().graph.cuda_graph_config.decode.bs))
        parallel = get_parallel()
        self._build_refusal = (
            "verify is not static"
            if self._verify_planner.mode_value != "static"
            else "attention DP owns different local batches"
            if parallel.attn_dp_enabled
            else "pipeline parallelism owns multiple stages"
            if parallel.pp_size != 1
            else "CUDA graphs are unavailable"
            if torch.device(self.device).type != "cuda" or not self._capture_bs
            else ""
        )
        self._verify_executor = VerifyExecutor(
            target_worker=self.target_worker,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
            kv_injector=self._kv_injector,
            tp_sync=self._tp_sync,
            simulate_acc_len=self._simulate_acc_len,
            simulated_num_correct_drafts=self._simulated_num_correct_drafts,
            simulated_acc_len_rng=pull("simulated_acc_len_rng"),
            block_verification=get_spec().speculative_use_block_verification,
            rejection_noise=self._rejection_noise,
        )
        # The batch sizes whose padded verify width the target build covers.
        self._batch_sizes = (
            frozenset(
                bs
                for bs in range(1, max(self._capture_bs) + 1)
                if self._capture_bs[bisect_left(self._capture_bs, bs)]
                * self.verify_num_draft_tokens
                in built.widths
            )
            if not self._build_refusal
            else frozenset()
        )
        if not self._batch_sizes and not self._build_refusal:
            self._build_refusal = (
                "the target build covers none of the configured graph widths"
            )
        if self._build_refusal:
            if parallel.tp_rank == 0:
                logger.info("DSpark round runs stock: %s", self._build_refusal)
            return
        draft_built = built_megakernel(self.draft_model)
        if (
            create_dsv41_candidate_graph_variants(
                self.model_runner,
                ForwardMode.TARGET_VERIFY,
                self.verify_num_draft_tokens,
            )
            is not None
        ):
            self._early = EarlyVerifyMetadata(device=self.device, log_every=4096)
            self._verify_inputs_ready = torch.cuda.Event()
        self._deferred_draft_kv = maybe_build_deferred_draft_kv(
            static_verify=True,
            draft_is_moe=uses_compressed_kv_attention(
                self.draft_model_runner.model_config.hf_config
            ),
            max_bs=max(self._capture_bs),
            stride=self.verify_num_draft_tokens,
            device=self.device,
            kv_injector=self._kv_injector,
            target_built=built,
            draft_built=draft_built,
        )
        target_lps = [
            module
            for module in self.model_runner.model.modules()
            if isinstance(module, LogitsProcessor)
        ]
        if (
            len(target_lps) == 1
            and self._rejection_noise is not None
            and not get_spec().speculative_use_block_verification
            and vocab_parallel_verify_supported(
                tp_size=parallel.tp_size,
                vocab_size=target_lps[0].vocab_size,
            )
        ):
            self._vocab_parallel = VocabParallelVerify(
                logits_processor=target_lps[0],
                verify_num_draft_tokens=self.verify_num_draft_tokens,
                max_bs=max(self._capture_bs),
            )
        self._verify_epilogue = VerifyEpilogue(
            max_bs=max(self._capture_bs),
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            device=self.device,
            tp_sync=self._tp_sync,
            simulated_num_correct_drafts=self._simulated_num_correct_drafts,
            simulate_fold=envs.SGLANG_DSPARK_SIMULATE_FOLD.get(),
            deferred_draft_kv=self._deferred_draft_kv,
            vocab_parallel=self._vocab_parallel,
            commit_ctx=CommitContext(
                draft_model=self.draft_model,
                block_pos_offsets=self._block_pos_offsets,
                resolve_pool=lambda: self.draft_model_runner.token_to_kv_pool,
                resolve_req_to_token=lambda: (
                    self.model_runner.req_to_token_pool.req_to_token
                ),
                kv_injector=self._kv_injector,
                resolve_engram_hasher=lambda: (
                    self.model_runner.ngram_embedding_manager.engram_hasher
                ),
            ),
        )
        self._verify_executor.verify_epilogue = self._verify_epilogue
        self._sampling_accept_graph = DsparkSamplingAcceptGraph(
            epilogue=self._verify_epilogue,
            resolve_draft_sampler=self._resolve_draft_sampler,
            tp_sync=self._tp_sync,
            block_verification=get_spec().speculative_use_block_verification,
            device=self.device,
            rejection_noise=self._rejection_noise,
        )
        if (
            self._verify_epilogue._skips_disarmed_epilogue
            and envs.SGLANG_DSPARK_FOLDED_PROPOSAL.get()
            and self.draft_model.markov_head is not None
        ):
            self._draft_sampler_buffers = make_draft_sampler_buffers(
                model=self.draft_model,
                gamma=self.gamma,
                max_bs=self._verify_epilogue.max_bs,
                device=self.device,
                greedy_draft=self._greedy_draft,
                sharded_accept=self._sharded_accept,
            )
            self._set_draft_sampler_buffers(self._draft_sampler_buffers)
            self._verify_epilogue.attach_sampled_fold(
                partial(
                    sampling_accept_commit_lens,
                    draft_sampler=self._draft_sampler_buffers,
                    epilogue=self._verify_epilogue,
                    tp_sync=self._tp_sync,
                    block_verification=get_spec().speculative_use_block_verification,
                    rejection_noise=self._rejection_noise,
                )
            )
        self.target_graph_runner = bind(
            TargetGraphRunner,
            gate=self._gate,
            epilogue=self._verify_epilogue,
            accept_graph=self._sampling_accept_graph,
            early=self._early,
        )
        self.draft_graph_runner = bind(
            DraftGraphRunner,
            gate=self._gate,
            built=draft_built,
            deferred=self._deferred_draft_kv,
        )

    def _unserved(self, batch) -> str:
        """Why the round runs SGLang's way, or ""; rank-uniform, before any launch."""
        if self._build_refusal:
            return self._build_refusal
        if (
            batch.forward_mode != ForwardMode.DECODE
            or batch.batch_size() not in self._batch_sizes
        ):
            return "no graph of the build serves the batch"
        return ""

    def decode_round(self, batch, *, on_publish):
        """The whole decode round, or None (nothing launched) for SGLang's."""
        reason = self._unserved(batch)
        if reason:
            if reason not in self._declines and get_parallel().tp_rank == 0:
                logger.info("DSpark round runs stock: %s", reason)
                self._declines.add(reason)
            if self._deferred_draft_kv is not None:
                # An idle batch names no requests and would drop every staged row;
                # idle batches come only with attention DP, which builds no store.
                assert batch.forward_mode == ForwardMode.DECODE
                # SGLang's draft forward runs eager and writes none of the rows the
                # last verify graph staged: write them first.
                self._deferred_draft_kv.before_draft_forward(
                    graph_bs=None, reqs=batch.reqs
                )
            return None
        self._gate.id += 1
        self._gate.open = True
        try:
            return self._round(batch, on_publish=on_publish)
        finally:
            self._gate.open = False

    def reset_cache(self):
        # The staged rows' slots were just freed.
        if self._early is not None:
            self._early.discard()
        if self._deferred_draft_kv is not None:
            self._deferred_draft_kv.disarm()

    def _sampled_fold_step(self, *, bs: int, eligible: bool, sampling_info) -> bool:
        bufs = self._draft_sampler_buffers
        if not eligible or bufs is None:
            return False
        draft_sampler = self._resolve_draft_sampler()
        if (
            draft_sampler is None
            or draft_sampler.params is not bufs.params
            or draft_sampler.step_logits is not bufs.step_logits
            or sampling_info.facts.watermark
        ):
            return False
        epilogue = self._verify_epilogue
        graph_bs = min((b for b, _ in epilogue.static_io if b >= bs), default=None)
        if graph_bs is None:
            return False
        if all(
            key in epilogue.sampled_fold_io
            for key in epilogue.static_io
            if key[0] == graph_bs
        ):
            return True
        reason = "the target verify graph cannot switch accept branches"
        if reason not in self._declines:
            if get_parallel().tp_rank == 0:
                logger.info(
                    "DSpark sampled accept stays outside target verify: %s", reason
                )
            self._declines.add(reason)
        return False

    def _sampling_graph_eligible(
        self,
        *,
        proposal_folded: bool,
        sampling_info,
        simulate_bonus_sampling_info,
    ) -> bool:
        """An all-sampled static step the sampling-accept region reproduces exactly."""
        return (
            self._sampling_accept_graph is not None
            and proposal_folded
            and self._verify_planner.mode_value == "static"
            and not sampling_info.facts.any_greedy
            and not sampling_info.facts.truncates
            and not sampling_info.facts.edits_logits
            # A simulated bonus is drawn in the region from this batch's temperatures.
            and (
                simulate_bonus_sampling_info is None
                or simulate_bonus_sampling_info is sampling_info
            )
        )

    def _future_relay_in_graph(self, *, run_compact: bool, folded_accept: bool):
        """The FutureMap relay this step's static graph already scattered into
        (in-graph relay), or None for the host scatter."""
        epilogue = self._verify_executor.verify_epilogue
        if epilogue is None or run_compact or not folded_accept:
            return None
        relay = epilogue.future_relay
        if relay is None or not relay.adopted:
            return None
        self.num_relayed_in_graph_steps += 1
        if self.num_relayed_in_graph_steps == 1:
            logger.info("Seq lens and bonus relayed by the verify graph (first step).")
        return relay

    def _block_accept_lens(self, *, accept, folded_accept: bool, bs: int):
        in_graph = (
            self._verify_epilogue.read_block_accept_lens(bs)
            if folded_accept and self._verify_epilogue is not None
            else None
        )
        if in_graph is not None:
            return in_graph
        # Both truncations added back: the cutoff's cap_trim_lens, and the
        # first-row-only cut, which shortens accept_lens but not num_correct_drafts.
        return accept.num_correct_drafts + 1 + accept.cap_trim_lens

    def _round(self, batch, *, on_publish):
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(
                "DSpark spec-v2 expected DFlashDraftInputV2 state on the running batch."
            )
        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )
        bs = len(batch.seq_lens)
        device = self.device
        prefix_lens = batch.seq_lens

        self._observers.begin_step()

        target_model = self.target_worker.model_runner.model
        anchor_ids = self._proposer.draft_block_ids_view(
            bs=bs, device=prefix_lens.device
        )
        window_seq_lens_cpu = (
            batch.seq_lens_cpu
            if batch.seq_lens_cpu is not None
            else draft_input.nxt_kv_lens_cpu
        )
        verify_window = alloc_verify_window(
            batch=batch,
            bs=bs,
            device=device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
            model_runner=self.model_runner,
            seq_lens_cpu=window_seq_lens_cpu,
            bonus=draft_input.bonus_tokens.view(-1) if anchor_ids is not None else None,
            anchor_ids=anchor_ids,
        )
        if self._verify_inputs_ready is not None:
            # The verify's inputs are final here; the early metadata waits for this.
            self._verify_inputs_ready.record()

        sampling_info = batch.sampling_info
        facts = batch.sampling_info.facts
        # Simulated acceptance overrides num_correct_drafts; the bonus is drawn at that
        # row with the request's sampling params. SGLANG_SIMULATE_ACC_GREEDY also runs
        # the draft and accept greedy, on a greedy stand-in for the batch's info.
        simulate_bonus_sampling_info = None
        if (
            self._simulated_num_correct_drafts is not None
            and not sampling_info.facts.all_greedy
        ):
            simulate_bonus_sampling_info = sampling_info
            if (
                self._simulate_acc_greedy
                and not facts.edits_logits
                and not facts.truncates
            ):
                sampling_info = SamplingBatchInfo.greedy(
                    bs, vocab_size=sampling_info.vocab_size, device=device
                )
        if self._sim_draw_ahead:
            self._begin_simulated_step_ahead(
                bs=bs, simulate_bonus_sampling_info=simulate_bonus_sampling_info
            )
        with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):
            proposal = self._proposer.propose(
                batch=batch,
                draft_input=draft_input,
                verify_window=verify_window,
                bs=bs,
                device=device,
                target_model=target_model,
                sampling_info=sampling_info,
                anchor_prepared=anchor_ids is not None,
                before_forward=self._deferred_draft_kv.before_draft_forward
                if self._deferred_draft_kv is not None
                else None,
            )
        if self._verify_inputs_ready is not None:
            self._stage_target_verify_metadata(
                batch=batch,
                verify_window=verify_window,
                seq_lens_cpu=window_seq_lens_cpu,
            )
        draft_block_ids = proposal.draft_block_ids
        draft_block = proposal.draft_block
        draft_tokens = draft_block.draft_tokens
        confidence = proposal.confidence

        verify_token_budget = self._verify_planner.resolve_verify_token_budget(
            draft_input=draft_input,
            confidence=confidence,
            prefix_lens=prefix_lens,
            req_pool_indices=batch.req_pool_indices,
        )

        layout = self._verify_planner.schedule_layout(
            req_pool_indices=batch.req_pool_indices,
            prefix_lens=prefix_lens,
            device=device,
            confidence=confidence,
            budget=verify_token_budget,
            global_num_reqs=None,
            dp_tier_num_tokens=None,
        )
        run_compact = self._verify_planner.should_run_compact(layout=layout)

        verify_ids_2d = proposal.verify_ids
        if verify_ids_2d is None:
            verify_ids_2d = torch.cat(
                [draft_block_ids[:, :1], draft_tokens], dim=1
            ).contiguous()
        else:
            self.num_folded_verify_ids_steps += 1
            if self.num_folded_verify_ids_steps == 1:
                logger.info("Verify ids read from the draft graph output (first step).")

        verify = self.target_worker.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.block(verify_ids_2d, positions=verify_window.positions_2d)
        )
        # Must stay ahead of the target verify launch below.
        host_tree = (
            HostVerifyTree.from_block(verify_ids_2d) if verify.needs_host_tree else None
        )

        fold_eligible = (
            self._verify_executor.verify_epilogue is not None
            and proposal.folded
            # The epilogue's in-graph accept is greedy (AcceptGreedy);
            # sampling batches must take the eager accept path even when the
            # draft proposal itself folded.
            and sampling_info.facts.all_greedy
            # A live grammar forces the eager path: the folded epilogue accepts inside
            # the cuda graph off its own buffers, where the mask below never lands.
            and not facts.edits_logits
            # The graph accept is greedy: a sampled simulated bonus stays in the graph
            # only when the epilogue draws it there (SGLANG_DSPARK_SIMULATE_FOLD).
            and (
                simulate_bonus_sampling_info is None
                or self._verify_executor.verify_epilogue.simulate_fold
            )
        )
        if not self._sim_draw_ahead:
            self._verify_executor.begin_simulated_step()
            if fold_eligible and self._verify_executor.verify_epilogue.simulate_fold:
                self._verify_executor.verify_epilogue.begin_sim_bonus(
                    bs,
                    (
                        None
                        if simulate_bonus_sampling_info is None
                        else simulate_bonus_sampling_info.temperatures[:bs]
                    ),
                )
        sampled_fold = False
        with self._observers.segment(InfoSegment.TARGET_VERIFY):
            if run_compact:
                target_verify, hidden_strided = self._verify_executor.run_compact(
                    batch=batch,
                    layout=layout,
                    draft_block_ids=draft_block_ids,
                    draft_tokens=draft_tokens,
                    bs=bs,
                    device=device,
                    verify_window=verify_window,
                    inject_gate=fold_eligible,
                )
            else:
                if (
                    self._verify_epilogue is not None
                    and self._verify_planner.mode_value == "static"
                ):
                    sampled_fold = self._sampled_fold_step(
                        bs=bs,
                        eligible=not fold_eligible
                        and self._sampling_graph_eligible(
                            proposal_folded=proposal.folded,
                            sampling_info=sampling_info,
                            simulate_bonus_sampling_info=simulate_bonus_sampling_info,
                        ),
                        sampling_info=sampling_info,
                    )
                    if (
                        sampled_fold
                        and simulate_bonus_sampling_info is not None
                        and not (
                            self._sim_draw_ahead and self._verify_epilogue.simulate_fold
                        )
                    ):
                        self._verify_epilogue.begin_sim_bonus(
                            bs, simulate_bonus_sampling_info.temperatures[:bs]
                        )
                    self._verify_epilogue.begin_static_step(
                        bs, fold_eligible, sampled=sampled_fold
                    )
                target_verify = self._verify_executor.run_non_compact(
                    batch=batch,
                    draft_input=draft_input,
                    verify_ids_2d=verify_ids_2d,
                    verify_window=verify_window,
                )
                hidden_strided = None
        logits_output = target_verify.logits_output
        can_run_cuda_graph = target_verify.can_run_cuda_graph
        epilogue = self._verify_executor.verify_epilogue
        folded_accept = (
            fold_eligible
            and can_run_cuda_graph
            and (run_compact or self._verify_planner.mode_value == "static")
        )
        sampled_region_eligible = (
            not folded_accept
            and can_run_cuda_graph
            and not run_compact
            and self._sampling_graph_eligible(
                proposal_folded=proposal.folded,
                sampling_info=sampling_info,
                simulate_bonus_sampling_info=simulate_bonus_sampling_info,
            )
        )
        if (
            self._vocab_parallel is not None
            and logits_output.next_token_logits is not None
        ):
            logits_output.next_token_logits = epilogue.materialize_verify_logits(
                logits_output.next_token_logits,
                graph_replayed=can_run_cuda_graph,
                keep_shard=sampled_fold or sampled_region_eligible,
            )
        # run_compact scatters its rows back to (bs * chain_len), so the rows
        # line up with the verify ids on both verify paths.
        target_logits, info = verify.adjust(
            logits_output,
            host_tree=host_tree,
            barrier=self.target_worker.sampling_barrier,
        )
        # Without a stage, adjust returns the batch's info, which would replace
        # a simulated greedy accept's stand-in.
        if facts.edits_logits:
            sampling_info = info
        region_accept = None
        region_engram = False
        if sampled_fold and can_run_cuda_graph:
            graph_bs = min(b for b, _ in epilogue.static_io if b >= bs)
            io = epilogue.static_io.get(
                (graph_bs, logits_output.hidden_states.data_ptr())
            )
            assert (
                io is not None and target_logits.data_ptr() == io.logits.data_ptr()
            ), "the folded sampling accept read another replay's logits"
            region_accept = epilogue.read_accept(bs)
            region_engram = epilogue.sampled_fold_engram
        elif sampled_region_eligible:
            if simulate_bonus_sampling_info is not None:
                epilogue.begin_sim_bonus(
                    bs, simulate_bonus_sampling_info.temperatures[:bs]
                )
            region_accept = self._sampling_accept_graph.run(
                bs=bs,
                target_logits=target_logits,
                target_hidden=logits_output.hidden_states,
            )
            region_engram = self._sampling_accept_graph.committed_engram
            if (
                region_accept is None
                and self._vocab_parallel is not None
                and self._vocab_parallel.is_shard(target_logits)
            ):
                target_logits = self._vocab_parallel.gather(target_logits)
                logits_output.next_token_logits = target_logits
        graph_accept = folded_accept or region_accept is not None
        if graph_accept:
            # Graph accepts need no logits-editing stage, so commit never cuts them.
            assert not facts.edits_logits
        if region_accept is not None:
            accept = region_accept
        else:
            accept = self._verify_executor.accept_and_finalize(
                folded_accept=folded_accept,
                bs=bs,
                verify_ids_2d=verify_ids_2d,
                target_logits=target_logits,
                draft_block=draft_block,
                sampling_info=sampling_info,
                draft_input=draft_input,
                layout=layout,
                prefix_lens=prefix_lens,
                draft_tokens=draft_tokens,
                simulate_bonus_sampling_info=simulate_bonus_sampling_info,
            )
        accept = verify.commit(accept, logits_output=logits_output)
        if batch.hisparse_coordinator is not None:
            batch.hisparse_coordinator.commit_spec_accept_lens(
                batch, accept.accept_lens
            )
        if proposal.acceptance_features is not None and self._simulate_acc_len <= 0:
            self._observe_acceptance(
                features=proposal.acceptance_features,
                accept=accept,
                layout=layout if run_compact else None,
            )
        if graph_accept and self._deferred_draft_kv is not None:
            self._deferred_draft_kv.note_staged(batch.reqs)
        engram_in_graph = (
            folded_accept and not run_compact and epilogue.folds_engram_commit
        ) or (region_accept is not None and region_engram)
        # The static verify graph committed the engram history when it folded the accept.
        if not engram_in_graph:
            self.model_runner.ngram_embedding_manager.update_after_verify(
                verify_ids_2d=verify_ids_2d,
                req_pool_indices=batch.req_pool_indices,
                accept_lens=accept.accept_lens,
            )
        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits_output.next_token_logits,
            draft_input=draft_input,
            draft_token_num=self.verify_num_draft_tokens,
            bs=bs,
            greedy_mask=draft_block.greedy_mask,
        )
        if sampling_mask_capture is not None:
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                accept_tokens=accept.tokens,
                accept_lens=accept.accept_lens,
            )
        relay = self._future_relay_in_graph(
            run_compact=run_compact, folded_accept=graph_accept
        )
        if relay is not None:
            relay.published_seq_lens = accept.new_seq_lens
        if on_publish is not None:
            if confidence is not None:
                on_publish(accept.new_seq_lens, confidence=confidence)
            else:
                on_publish(accept.new_seq_lens)

        self._commit_target_mamba_states_after_verify(
            batch=batch,
            seq_lens_pre_verify=prefix_lens,
            seq_lens_post_verify=accept.new_seq_lens,
            accept_lens=accept.accept_lens,
        )

        folded_commit = graph_accept and (
            epilogue.folds_commit if run_compact else epilogue.folds_static_commit
        )
        # Consume in this step: every decode graph size shares one aux output,
        # which the next target forward overwrites (resolve_aux_hidden_states_width).
        if not folded_commit:
            with self._draft_context():
                self._verify_executor.commit_hidden(
                    batch=batch,
                    layout=layout,
                    hidden_strided=hidden_strided,
                    verify_window=verify_window,
                    logits_output=logits_output,
                    commit_lens=accept.accept_lens,
                    bs=bs,
                    run_compact=run_compact,
                )
        logits_output.hidden_states = None

        self._observers.observe_verify_step(
            forward_ct=int(batch.forward_iter),
            reqs=batch.reqs,
            bs=bs,
            proposal_folded=proposal.folded,
            verify_ids_2d=verify_ids_2d,
            target_logits=logits_output.next_token_logits,
            layout=layout,
            confidence=confidence,
            confidence_raw=proposal.confidence_raw,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            draft_block=draft_block,
            sampling_info=sampling_info,
            facts=facts,
            num_correct_drafts=accept.num_correct_drafts,
            cap_trim_lens=accept.cap_trim_lens,
            bonus_tokens=accept.bonus_tokens,
            accept_lens=accept.accept_lens,
            verify_token_budget=verify_token_budget,
            req_pool_indices=batch.req_pool_indices,
            verify_tier_num_tokens=int(batch.spec_verify_tier_num_tokens),
            dp_tier_num_tokens=None,
        )

        next_draft_input = make_next_draft_input(
            bonus_tokens=accept.bonus_tokens,
            new_seq_lens=accept.new_seq_lens,
        )
        if relay is not None:
            relay.published_bonus = next_draft_input.bonus_tokens
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.tokens.reshape(-1),
            accept_lens=accept.accept_lens,
            block_accept_lens=self._block_accept_lens(
                accept=accept, folded_accept=graph_accept, bs=bs
            ),
            cap_lens=(
                layout.verify_lens.to(torch.int32) if layout is not None else None
            ),
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=accept.new_seq_lens,
        )

    def _begin_simulated_step_ahead(self, *, bs: int, simulate_bonus_sampling_info):
        """Issued before the draft launch (neither write depends on it); a step that
        turns out not fold-eligible ignores the sim bonus buffers."""
        executor = self._verify_executor
        executor.begin_simulated_step()
        epilogue = executor.verify_epilogue
        if epilogue is not None and epilogue.simulate_fold:
            epilogue.begin_sim_bonus(
                bs,
                (
                    None
                    if simulate_bonus_sampling_info is None
                    else simulate_bonus_sampling_info.temperatures[:bs]
                ),
            )
        self.num_sim_draws_ahead += 1
        if self.num_sim_draws_ahead == 1:
            logger.info(
                "Simulated acceptance drawn ahead of the draft launch (first step)."
            )

    def _stage_target_verify_metadata(self, *, batch, verify_window, seq_lens_cpu):
        """Right after the draft graph's launch; the sources are the tensors the verify
        batch uses, and the side stream waits only for the head (_verify_inputs_ready)."""
        target_runner = self.target_worker.model_runner.decode_cuda_graph_runner
        if not isinstance(target_runner, TargetGraphRunner):
            return
        target_runner.stage_verify_metadata_early(
            seq_lens=batch.seq_lens,
            req_pool_indices=batch.req_pool_indices,
            out_cache_loc=verify_window.verify_cache_loc,
            positions=verify_window.positions_2d.reshape(-1),
            max_seq_len=(
                int(seq_lens_cpu.max())
                if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0
                else None
            ),
            after=self._verify_inputs_ready,
        )


SGLANG_READS = {
    "srt/arg_groups/fields/*.py": (
        "attn_dp_enabled",
        "pp_size",
        "speculative_use_block_verification",
    ),
    "srt/configs/model_config.py": ("uses_compressed_kv_attention", "hf_config"),
    "srt/environ.py": (
        "SGLANG_DSPARK_FOLDED_PROPOSAL",
        "SGLANG_DSPARK_SIMULATE_FOLD",
        "SGLANG_SIMULATE_ACC_GREEDY",
        "SGLANG_SIMULATE_ACC_LEN",
        "envs",
    ),
    "srt/kernel_plugins/nvidia/binding.py": ("built_megakernel",),
    "srt/layers/attention/graph_variants.py": (
        "create_dsv41_candidate_graph_variants",
    ),
    "srt/layers/logits_processor.py": (
        "LogitsProcessor",
        "hidden_states",
        "next_token_logits",
        "sampling_mask_output",
        "vocab_size",
    ),
    "srt/managers/hisparse_coordinator.py": ("commit_spec_accept_lens",),
    "srt/managers/overlap_utils.py": (
        "adopted",
        "published_bonus",
        "published_seq_lens",
    ),
    "srt/managers/schedule_batch.py": (
        "batch_size",
        "forward_iter",
        "forward_mode",
        "hisparse_coordinator",
        "req_pool_indices",
        "reqs",
        "sampling_info",
        "seq_lens",
        "seq_lens_cpu",
        "spec_info",
        "spec_verify_tier_num_tokens",
    ),
    "srt/managers/tp_worker.py": ("model_runner", "random_seed", "sampling_barrier"),
    "srt/managers/utils.py": ("GenerationBatchResult",),
    "srt/model_executor/forward_mode.py": ("ForwardMode", "DECODE", "TARGET_VERIFY"),
    "srt/model_executor/model_runner.py": (
        "decode_cuda_graph_runner",
        "model",
        "model_config",
        "ngram_embedding_manager",
        "req_to_token_pool",
        "sampling_pipeline",
        "token_to_kv_pool",
    ),
    "srt/runtime_context.py": (
        "get_exec",
        "get_parallel",
        "get_spec",
        "tp_rank",
        "tp_size",
    ),
    "srt/sampling/sampling_batch_info.py": (
        "SamplingBatchInfo",
        "all_greedy",
        "any_greedy",
        "edits_logits",
        "facts",
        "greedy",
        "truncates",
        "temperatures",
        "vocab_size",
        "watermark",
    ),
    "srt/sampling/sampling_pipeline.py": (
        "adjust",
        "commit",
        "needs_host_tree",
        "bind_verify",
    ),
    "srt/sampling/verify_rows.py": ("VerifyRows", "block"),
    "srt/sampling/verify_accept.py": (
        "num_correct_drafts",
        "bonus_tokens",
        "cap_trim_lens",
        "accept_lens",
        "new_seq_lens",
        "tokens",
    ),
    "srt/speculative/dflash_info_v2.py": (
        "DFlashDraftInputV2",
        "bonus_tokens",
        "nxt_kv_lens_cpu",
        "create_idle_input",
    ),
    "srt/speculative/draft_worker_common.py": ("build_block_pos_offsets",),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "DraftProposal",
        "acceptance_features",
        "draft_block_ids_view",
        "confidence",
        "confidence_raw",
        "draft_block",
        "draft_block_ids",
        "draft_tokens",
        "folded",
        "greedy_mask",
        "make_next_draft_input",
        "propose(before_forward)",
        "verify_ids",
    ),
    "srt/speculative/dspark_components/dspark_draft_sampler.py": (
        "make_draft_sampler_buffers",
        "params",
        "step_logits",
    ),
    "srt/speculative/dspark_components/dspark_observability.py": (
        "InfoSegment",
        "begin_step",
        "observe_verify_step",
        "segment",
        "DRAFT",
        "TARGET_VERIFY",
    ),
    "srt/speculative/dspark_components/dspark_planner.py": (
        "alloc_verify_window",
        "mode_value",
        "resolve_verify_token_budget",
        "schedule_layout",
        "should_run_compact",
        "positions_2d",
        "verify_cache_loc",
    ),
    "srt/speculative/dspark_components/dspark_verify.py": (
        "TargetVerifyExecutor",
        "accept_and_finalize",
        "begin_simulated_step",
        "begin_static_step",
        "can_run_cuda_graph",
        "commit_hidden",
        "run_compact",
        "run_non_compact",
        "verify_epilogue",
        "logits_output",
        "begin_sim_bonus",
        "folds_commit",
    ),
    "srt/sampling/host_verify_tree.py": ("HostVerifyTree", "from_block"),
    "srt/speculative/spec_sampling_mask.py": (
        "SpeculativeSamplingMaskCapture",
        "from_logits",
        "build_output",
    ),
    "srt/mem_cache/kv/requests.py": ("req_to_token",),
    "srt/model_executor/model_runner_components/ngram_embedding_manager.py": (
        "engram_hasher",
        "update_after_verify",
    ),
    "srt/model_executor/cuda_graph_config.py": ("decode", "bs"),
    "srt/speculative/ragged_verify.py": ("verify_lens",),
    "srt/kernel_plugins/nvidia/dspark_runtime_binding.py": ("pull",),
}
