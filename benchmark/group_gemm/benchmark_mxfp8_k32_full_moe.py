#!/usr/bin/env python3
import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate_mxfp8_marlin import (  # noqa: E402
    CLAMP_LIMIT,
    GEMM1_ALPHA,
    GEMM1_BETA,
    compare_tensors,
    exact_full_reference,
    group_by_route,
    load_marlin_runtime,
    load_slice,
    make_topk,
    prepare_marlin_weights,
    quant_mxfp8_k32,
    reconstruct_route_order,
    run_marlin_full,
    swigluoai_uninterleave_activation,
)

import hpc  # noqa: E402


def parse_list(raw: str, cast=str):
    return [cast(x) for x in raw.replace(",", " ").split() if x]


def time_cuda(fn, warmup: int, iters: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return samples


def quant_group_hidden(hidden, topk_ids, experts):
    hidden_q, hidden_scale = quant_mxfp8_k32(hidden)
    route_order = reconstruct_route_order(topk_ids, experts)
    grouped_hidden_q, grouped_hidden_scale = group_by_route(hidden_q, hidden_scale, route_order)
    hpc.validate_mxfp8_k32_metadata(
        route_order.seqlens, route_order.cu_seqlens, grouped_hidden_q.shape[0]
    )
    return grouped_hidden_q, grouped_hidden_scale, route_order


def hpc_body_candidate(
    grouped_hidden_q,
    grouped_hidden_scale,
    route_order,
    topk_weights,
    w13,
    w2,
    s13,
    s2,
    hidden_dim,
    use_fused_activation_quant=False,
    use_hpc_reduce=False,
    topk_pos=None,
):
    gate_out = torch.empty(
        (grouped_hidden_q.shape[0], w13.shape[1]),
        dtype=torch.bfloat16,
        device=grouped_hidden_q.device,
    )
    hpc.group_gemm_mxfp8_k32_candidate(
        grouped_hidden_q,
        grouped_hidden_scale,
        w13,
        s13,
        route_order.seqlens,
        route_order.cu_seqlens,
        output=gate_out,
    )

    if use_fused_activation_quant:
        activated_q, activated_scale = hpc.swigluoai_mxfp8_k32_quant(
            gate_out, activation_clamp=CLAMP_LIMIT, alpha=GEMM1_ALPHA, beta=GEMM1_BETA
        )
    else:
        activated = swigluoai_uninterleave_activation(gate_out, CLAMP_LIMIT, GEMM1_ALPHA, GEMM1_BETA)
        activated_q, activated_scale = quant_mxfp8_k32(activated)
    routed_down = torch.empty(
        (activated_q.shape[0], hidden_dim),
        dtype=torch.bfloat16,
        device=activated_q.device,
    )
    hpc.group_gemm_mxfp8_k32_candidate(
        activated_q,
        activated_scale,
        w2,
        s2,
        route_order.seqlens,
        route_order.cu_seqlens,
        output=routed_down,
    )

    if use_hpc_reduce:
        if topk_pos is None:
            raise ValueError("topk_pos is required when use_hpc_reduce=True")
        return hpc.reduce(routed_down, topk_pos, topk_weights)

    flat_topk_weights = topk_weights.reshape(-1).index_select(0, route_order.flat_route_indices).float()
    final_output = torch.zeros(
        (topk_weights.shape[0], hidden_dim),
        dtype=torch.float32,
        device=activated_q.device,
    )
    final_output.index_add_(
        0, route_order.token_order, routed_down.float() * flat_topk_weights[:, None]
    )
    return final_output


def prepare_hpc_body_inputs(hidden, topk_ids, topk_weights, w13, w2, s13, s2, experts):
    grouped_hidden_q, grouped_hidden_scale, route_order = quant_group_hidden(hidden, topk_ids, experts)
    gate_out = torch.empty(
        (grouped_hidden_q.shape[0], w13.shape[1]),
        dtype=torch.bfloat16,
        device=hidden.device,
    )
    hpc.group_gemm_mxfp8_k32_candidate(
        grouped_hidden_q,
        grouped_hidden_scale,
        w13,
        s13,
        route_order.seqlens,
        route_order.cu_seqlens,
        output=gate_out,
    )
    activated = swigluoai_uninterleave_activation(gate_out, CLAMP_LIMIT, GEMM1_ALPHA, GEMM1_BETA)
    activated_q, activated_scale = quant_mxfp8_k32(activated)
    routed_down = torch.empty(
        (activated_q.shape[0], hidden.shape[1]),
        dtype=torch.bfloat16,
        device=hidden.device,
    )
    hpc.group_gemm_mxfp8_k32_candidate(
        activated_q,
        activated_scale,
        w2,
        s2,
        route_order.seqlens,
        route_order.cu_seqlens,
        output=routed_down,
    )
    flat_topk_weights = topk_weights.reshape(-1).index_select(
        0, route_order.flat_route_indices
    ).float()
    topk_pos = torch.empty((topk_ids.numel(),), dtype=torch.int32, device=hidden.device)
    topk_pos[route_order.flat_route_indices] = torch.arange(
        route_order.flat_route_indices.numel(), dtype=torch.int32, device=hidden.device
    )
    return {
        "grouped_hidden_q": grouped_hidden_q,
        "grouped_hidden_scale": grouped_hidden_scale,
        "route_order": route_order,
        "gate_out": gate_out,
        "activated": activated,
        "activated_q": activated_q,
        "activated_scale": activated_scale,
        "routed_down": routed_down,
        "flat_topk_weights": flat_topk_weights,
        "topk_pos": topk_pos.view_as(topk_ids),
    }


def hpc_full_candidate(hidden, topk_ids, topk_weights, w13, w2, s13, s2, experts):
    grouped_hidden_q, grouped_hidden_scale, route_order = quant_group_hidden(hidden, topk_ids, experts)
    return hpc_body_candidate(
        grouped_hidden_q,
        grouped_hidden_scale,
        route_order,
        topk_weights,
        w13,
        w2,
        s13,
        s2,
        hidden.shape[1],
    )


def summarize(samples):
    ordered = sorted(samples)
    return {
        "median_us": statistics.median(samples),
        "p10_us": ordered[int(0.1 * (len(ordered) - 1))],
        "p90_us": ordered[int(0.9 * (len(ordered) - 1))],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--model-batches", default="16,512,2048,8192")
    parser.add_argument("--routing", default="balanced,iid,hot")
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=6144)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--jsonl", required=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    print("device", torch.cuda.get_device_name(0), flush=True)
    print("hpc", hpc.__file__, flush=True)
    print("built", hpc.__built_json__, flush=True)

    w13, w2, s13, s2 = load_slice(args.weights, args.experts)
    hpc.validate_mxfp8_k32_scale_codes(s13, s2)
    marlin_runtime = load_marlin_runtime()
    marlin_weights = prepare_marlin_weights(marlin_runtime, w13, w2, s13, s2)

    with open(args.jsonl, "w") as out_file:
        for m in parse_list(args.model_batches, int):
            gen = torch.Generator(device="cuda").manual_seed(1000 + m)
            hidden = (
                torch.randn((m, args.hidden), dtype=torch.bfloat16, device="cuda", generator=gen)
                / 10
            )
            for mode in parse_list(args.routing):
                topk_ids, topk_weights = make_topk(
                    m, args.experts, args.topk, mode, seed=2000 + m
                )
                exact = exact_full_reference(
                    hidden, topk_ids, topk_weights, w13, w2, s13, s2, args.experts
                )
                hidden_q_api, hidden_scale_api = quant_mxfp8_k32(hidden)
                routing_cache = hpc.build_mxfp8_k32_moe_routing_cache(topk_ids, args.experts)
                prepared_hpc = prepare_hpc_body_inputs(
                    hidden, topk_ids, topk_weights, w13, w2, s13, s2, args.experts
                )
                grouped_hidden_q = prepared_hpc["grouped_hidden_q"]
                grouped_hidden_scale = prepared_hpc["grouped_hidden_scale"]
                route_order = prepared_hpc["route_order"]

                outputs = {
                    "marlin_full": run_marlin_full(
                        marlin_runtime, marlin_weights, hidden, topk_ids, topk_weights
                    ),
                    "hpc_body": hpc_body_candidate(
                        grouped_hidden_q,
                        grouped_hidden_scale,
                        route_order,
                        topk_weights,
                        w13,
                        w2,
                        s13,
                        s2,
                        args.hidden,
                    ),
                    "hpc_body_fused_act_quant": hpc_body_candidate(
                        grouped_hidden_q,
                        grouped_hidden_scale,
                        route_order,
                        topk_weights,
                        w13,
                        w2,
                        s13,
                        s2,
                        args.hidden,
                        use_fused_activation_quant=True,
                    ),
                    "hpc_body_fused_act_quant_reduce": hpc_body_candidate(
                        grouped_hidden_q,
                        grouped_hidden_scale,
                        route_order,
                        topk_weights,
                        w13,
                        w2,
                        s13,
                        s2,
                        args.hidden,
                        use_fused_activation_quant=True,
                        use_hpc_reduce=True,
                        topk_pos=prepared_hpc["topk_pos"],
                    ),
                    "hpc_api_body": hpc.fuse_moe_mxfp8_k32_candidate(
                        hidden_q_api,
                        hidden_scale_api,
                        w13,
                        s13,
                        w2,
                        s2,
                        routing_cache,
                        topk_weights,
                    ),
                    "hpc_full": hpc_full_candidate(
                        hidden, topk_ids, topk_weights, w13, w2, s13, s2, args.experts
                    ),
                }
                torch.cuda.synchronize()

                gate_out_tmp = torch.empty_like(prepared_hpc["gate_out"])
                down_out_tmp = torch.empty_like(prepared_hpc["routed_down"])
                reduce_out_tmp = torch.empty(
                    (m, args.hidden), dtype=torch.float32, device=hidden.device
                )
                api_grouped_hidden = torch.empty_like(prepared_hpc["grouped_hidden_q"])
                api_grouped_hidden_scale = torch.empty_like(prepared_hpc["grouped_hidden_scale"])
                api_gate = torch.empty_like(prepared_hpc["gate_out"])
                api_activated = torch.empty_like(prepared_hpc["activated_q"])
                api_activated_scale = torch.empty_like(prepared_hpc["activated_scale"])
                api_down = torch.empty_like(prepared_hpc["routed_down"])
                api_output = torch.empty((m, args.hidden), dtype=torch.bfloat16, device=hidden.device)
                variants = {
                    "marlin_full": lambda: run_marlin_full(
                        marlin_runtime, marlin_weights, hidden, topk_ids, topk_weights
                    ),
                    "hpc_body": lambda: hpc_body_candidate(
                        grouped_hidden_q,
                        grouped_hidden_scale,
                        route_order,
                        topk_weights,
                        w13,
                        w2,
                        s13,
                        s2,
                        args.hidden,
                    ),
                    "hpc_body_fused_act_quant": lambda: hpc_body_candidate(
                        grouped_hidden_q,
                        grouped_hidden_scale,
                        route_order,
                        topk_weights,
                        w13,
                        w2,
                        s13,
                        s2,
                        args.hidden,
                        use_fused_activation_quant=True,
                    ),
                    "hpc_body_fused_act_quant_reduce": lambda: hpc_body_candidate(
                        grouped_hidden_q,
                        grouped_hidden_scale,
                        route_order,
                        topk_weights,
                        w13,
                        w2,
                        s13,
                        s2,
                        args.hidden,
                        use_fused_activation_quant=True,
                        use_hpc_reduce=True,
                        topk_pos=prepared_hpc["topk_pos"],
                    ),
                    "hpc_api_body": lambda: hpc.fuse_moe_mxfp8_k32_candidate(
                        hidden_q_api,
                        hidden_scale_api,
                        w13,
                        s13,
                        w2,
                        s2,
                        routing_cache,
                        topk_weights,
                        output=api_output,
                        grouped_hidden=api_grouped_hidden,
                        grouped_hidden_scale=api_grouped_hidden_scale,
                        gate_output=api_gate,
                        activated_output=api_activated,
                        activated_scale=api_activated_scale,
                        down_output=api_down,
                    ),
                    "hpc_full": lambda: hpc_full_candidate(
                        hidden, topk_ids, topk_weights, w13, w2, s13, s2, args.experts
                    ),
                    "hpc_fused_activation_quant": lambda: hpc.swigluoai_mxfp8_k32_quant(
                        prepared_hpc["gate_out"],
                        activation_clamp=CLAMP_LIMIT,
                        alpha=GEMM1_ALPHA,
                        beta=GEMM1_BETA,
                    ),
                    "hpc_gate": lambda: hpc.group_gemm_mxfp8_k32_candidate(
                        grouped_hidden_q,
                        grouped_hidden_scale,
                        w13,
                        s13,
                        route_order.seqlens,
                        route_order.cu_seqlens,
                        output=gate_out_tmp,
                    ),
                    "hpc_activation": lambda: swigluoai_uninterleave_activation(
                        prepared_hpc["gate_out"], CLAMP_LIMIT, GEMM1_ALPHA, GEMM1_BETA
                    ),
                    "hpc_activation_quant": lambda: quant_mxfp8_k32(prepared_hpc["activated"]),
                    "hpc_down": lambda: hpc.group_gemm_mxfp8_k32_candidate(
                        prepared_hpc["activated_q"],
                        prepared_hpc["activated_scale"],
                        w2,
                        s2,
                        route_order.seqlens,
                        route_order.cu_seqlens,
                        output=down_out_tmp,
                    ),
                    "hpc_reduce": lambda: (
                        reduce_out_tmp.zero_(),
                        reduce_out_tmp.index_add_(
                            0,
                            route_order.token_order,
                            prepared_hpc["routed_down"].float()
                            * prepared_hpc["flat_topk_weights"][:, None],
                        ),
                    ),
                    "hpc_reduce_kernel": lambda: hpc.reduce(
                        prepared_hpc["routed_down"], prepared_hpc["topk_pos"], topk_weights
                    ),
                }

                iters = max(10, min(args.iters, 60000 // max(m, 1)))
                for name, fn in variants.items():
                    samples = time_cuda(fn, args.warmup, iters)
                    row = {
                        "variant": name,
                        "model_tokens": m,
                        "routed_rows": int(topk_ids.numel()),
                        "routing": mode,
                        "iters": iters,
                    }
                    row.update(summarize(samples))
                    if name in outputs:
                        row.update(compare_tensors(outputs[name], exact.final_output))
                    encoded = json.dumps(row, sort_keys=True)
                    out_file.write(encoded + "\n")
                    out_file.flush()
                    print(encoded, flush=True)


if __name__ == "__main__":
    main()
