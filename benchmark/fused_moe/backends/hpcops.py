# Copyright (C) 2026 Tencent.

"""hpc-ops FusedMoE backend."""
from __future__ import annotations

from typing import Callable

import torch

from . import register
from .base import (
    Backend,
    BenchSpec,
    build_blockwise_fp8_activation,
    build_blockwise_fp8_weights,
    build_routing,
)


class HpcBackend(Backend):
    def __init__(self, label: str):
        assert label == "hpcops", label
        self.label = label
        self.name = label

    def setup(self, spec: BenchSpec) -> Callable[[], None]:
        import hpc

        E = spec.num_expert_local
        N = spec.intermediate_per_rank
        K = spec.hidden

        a_fp8, a_scale = build_blockwise_fp8_activation(
            spec.num_seq, K, seed=spec.seed,
        )
        w1_fp8, w2_fp8, w1_scale, w2_scale = build_blockwise_fp8_weights(
            E, N, K, seed=spec.seed + 1,
        )

        topk_ids, topk_w = build_routing(
            spec.num_seq, spec.num_expert_total, spec.num_topk, seed=spec.seed + 2,
        )

        rank_ep = 0
        num_expert_total = spec.num_expert_total
        output = torch.empty(
            (spec.num_seq, K), dtype=torch.bfloat16, device="cuda",
        )

        def call_fn():
            hpc.fuse_moe_blockwise(
                a_fp8,
                a_scale,
                w1_fp8,
                w1_scale,
                w2_fp8,
                w2_scale,
                topk_ids,
                topk_w,
                rank_ep,
                num_expert_total,
                output=output,
                activation_clamp=spec.activation_clamp,
            )

        self._tensors = (
            a_fp8, a_scale, w1_fp8, w2_fp8, w1_scale, w2_scale,
            topk_ids, topk_w, output,
        )
        self._activation_clamp = spec.activation_clamp
        return call_fn

    def extra_metadata(self) -> dict:
        try:
            import hpc
            return {
                "hpc_module_path": getattr(hpc, "__file__", "?"),
                "activation_clamp": getattr(self, "_activation_clamp", None),
            }
        except Exception as e:
            return {"hpc_import_error": str(e)}


register("hpcops", lambda: HpcBackend("hpcops"))
