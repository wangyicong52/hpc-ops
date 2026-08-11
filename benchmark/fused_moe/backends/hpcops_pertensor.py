# Copyright (C) 2026 Tencent.

"""hpc-ops per-tensor FP8 FusedMoE upper-bound backend."""
from __future__ import annotations

from typing import Callable

import torch

from . import register
from .base import (
    A_SCALE_VALUE,
    Backend,
    BenchSpec,
    build_fp8_weights,
    build_routing,
    scaled_fp8_quant_local,
)


class HpcPertensorBackend(Backend):
    def __init__(self):
        self.name = "hpcops_pertensor"

    def setup(self, spec: BenchSpec) -> Callable[[], None]:
        import hpc

        E = spec.num_expert_local
        N = spec.intermediate_per_rank
        K = spec.hidden

        a_half = torch.randn(
            (spec.num_seq, K),
            dtype=torch.float16,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(spec.seed),
        ) / 10
        a_fp8, a_scale = scaled_fp8_quant_local(a_half)
        w1_fp8, w2_fp8, w1_scale, w2_scale = build_fp8_weights(
            E, N, K, seed=spec.seed + 1
        )
        topk_ids, topk_w = build_routing(
            spec.num_seq,
            spec.num_expert_total,
            spec.num_topk,
            seed=spec.seed + 2,
        )

        rank_ep = 0
        num_expert_total = spec.num_expert_total
        act_and_mul_scale = torch.full((), A_SCALE_VALUE, device="cuda", dtype=torch.float32)
        output = torch.empty((spec.num_seq, K), dtype=torch.bfloat16, device="cuda")

        def call_fn():
            hpc.fuse_moe(
                a_fp8,
                w1_fp8,
                w2_fp8,
                w1_scale.view(-1),
                w2_scale.view(-1),
                act_and_mul_scale,
                topk_ids,
                topk_w,
                rank_ep,
                num_expert_total,
                output=output,
            )

        self._tensors = (
            a_half,
            a_fp8,
            a_scale,
            w1_fp8,
            w2_fp8,
            w1_scale,
            w2_scale,
            topk_ids,
            topk_w,
            act_and_mul_scale,
            output,
        )
        return call_fn

    def extra_metadata(self) -> dict:
        try:
            import hpc

            return {
                "hpc_module_path": getattr(hpc, "__file__", "?"),
                "backend_contract": "per-tensor-fp8-upper-bound",
            }
        except Exception as e:
            return {"hpc_import_error": str(e)}


register("hpcops_pertensor", HpcPertensorBackend)
