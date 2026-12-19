# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The worker names consumed by the DSpark runtime."""

DSPARK_BINDINGS = frozenset(
    {
        "device",
        "gamma",
        "verify_num_draft_tokens",
        "target_worker",
        "target_model_runner",
        "draft_model_runner",
        "draft_model",
        "kv_injector",
        "tp_sync",
        "verify_planner",
        "observers",
        "simulated_correct_len",
        "simulated_acc_len_rng",
        "proposer",
        "draft_sampler",
        "greedy_draft",
        "sharded_accept",
        "set_draft_sampler_buffers",
        "draft_context",
        "observe_acceptance",
        "commit_target_mamba_states",
    }
)
RUNTIME = "sgl_nvidia_mega.deepseek_v41.dspark.runtime:DSparkRuntime"
