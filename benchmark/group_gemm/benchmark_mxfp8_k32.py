#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.realpath(list(Path(__file__).parents[2].glob("build/lib.*/"))[0]))

import torch
from safetensors import safe_open

import hpc


FP8 = torch.float8_e4m3fn


def group_gemm_mxfp8_k32_op(op, x, x_scale, weight, weight_scale, seqlens, cu, output):
    if op == "exact":
        return hpc.group_gemm_mxfp8_k32(x, x_scale, weight, weight_scale, seqlens, cu, output=output)
    if op == "candidate":
        return hpc.group_gemm_mxfp8_k32_candidate(
            x, x_scale, weight, weight_scale, seqlens, cu, output=output
        )
    raise ValueError(op)


def quant_mxfp8_k32(x: torch.Tensor):
    m, k = x.shape
    groups = k // 32
    blocked = x.float().view(m, groups, 32)
    amax = blocked.abs().amax(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
    exponent = torch.floor(torch.log2(amax)).clamp(-127, 127)
    scale_byte = torch.clamp(exponent + 127, 0, 254).to(torch.uint8)
    scale = torch.exp2(exponent)
    q = (blocked / scale[..., None]).view(m, k).to(FP8)
    return q, scale_byte


def load_slice(path: str, experts: int):
    w13, w2, s13, s2 = [], [], [], []
    with safe_open(path, framework="pt", device="cpu") as f:
        for e in range(experts):
            w1 = f.get_tensor(f"experts.{e}.w1.weight")
            w3 = f.get_tensor(f"experts.{e}.w3.weight")
            w13.append(torch.cat([w1, w3], dim=0))
            w2.append(f.get_tensor(f"experts.{e}.w2.weight"))
            s1 = f.get_tensor(f"experts.{e}.w1.weight_scale_inv")
            s3 = f.get_tensor(f"experts.{e}.w3.weight_scale_inv")
            s13.append(torch.cat([s1, s3], dim=0))
            s2.append(f.get_tensor(f"experts.{e}.w2.weight_scale_inv"))
    return (
        torch.stack(w13).contiguous().cuda(),
        torch.stack(w2).contiguous().cuda(),
        torch.stack(s13).contiguous().cuda(),
        torch.stack(s2).contiguous().cuda(),
    )


def make_topk(m: int, experts: int, topk: int, mode: str, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if mode == "balanced":
        flat = torch.arange(m * topk, device="cuda", dtype=torch.int64) % experts
        ids = flat.view(m, topk).to(torch.int32)
    elif mode == "hot":
        hot = max(1, experts // 8)
        ids = torch.stack(
            [
                torch.sort(torch.randperm(hot, dtype=torch.int32, device="cuda", generator=gen)[:topk]).values
                for _ in range(m)
            ]
        )
    elif mode == "iid":
        ids = torch.stack(
            [
                torch.sort(torch.randperm(experts, dtype=torch.int32, device="cuda", generator=gen)[:topk]).values
                for _ in range(m)
            ]
        )
    else:
        raise ValueError(mode)
    weights = torch.softmax(
        torch.randn((m, topk), dtype=torch.float32, device="cuda", generator=gen),
        dim=-1,
    )
    return ids.contiguous(), weights.contiguous()


def group_by_expert(x, x_scale, topk_ids, experts):
    rows = []
    seqlens = []
    flat_ids = topk_ids.flatten()
    token_ids = (
        torch.arange(topk_ids.shape[0], device="cuda", dtype=torch.int64)
        .view(-1, 1)
        .expand_as(topk_ids)
        .flatten()
    )
    for e in range(experts):
        idx = token_ids[flat_ids == e]
        seqlens.append(int(idx.numel()))
        if idx.numel() > 0:
            rows.append(idx)
    if rows:
        order = torch.cat(rows)
        xg = x[order].contiguous()
        sg = x_scale[order].contiguous()
    else:
        xg = x[:0].contiguous()
        sg = x_scale[:0].contiguous()
    seqlens_t = torch.tensor(seqlens, dtype=torch.int32, device="cuda")
    cu = torch.cumsum(
        torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), seqlens_t]), dim=0
    ).to(torch.int32)
    return xg, sg, seqlens_t, cu


def pick_gate_bm(avg):
    if avg <= 64:
        return 16
    return 32


def pick_down_bm(avg):
    return 32


def stats(topk_ids, experts, bm, prefix):
    counts = torch.bincount(topk_ids.flatten().to(torch.int64), minlength=experts).cpu().tolist()
    counts_sorted = sorted(counts)
    routed = sum(counts)
    padded = sum(((c + bm - 1) // bm) * bm for c in counts if c > 0)
    def pct(p):
        return counts_sorted[min(len(counts_sorted) - 1, int(round(p * (len(counts_sorted) - 1))))]
    return {
        "g_active": sum(c > 0 for c in counts),
        "expert_tokens_min": min(counts),
        "expert_tokens_p50": pct(0.5),
        "expert_tokens_p90": pct(0.9),
        "expert_tokens_p99": pct(0.99),
        "expert_tokens_max": max(counts),
        f"{prefix}_bm": bm,
        f"{prefix}_padded_rows": padded,
        f"{prefix}_padding_ratio": padded / routed if routed else 0.0,
    }


def time_graph(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--model-batches", default="16,512,2048,8192")
    p.add_argument("--routing", default="balanced,iid,hot")
    p.add_argument("--experts", type=int, default=128)
    p.add_argument("--topk", type=int, default=4)
    p.add_argument("--hidden", type=int, default=6144)
    p.add_argument("--intermediate", type=int, default=192)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--op", choices=["exact", "candidate"], default="exact")
    p.add_argument("--jsonl", required=True)
    args = p.parse_args()

    print("device", torch.cuda.get_device_name(0), flush=True)
    print("hpc", hpc.__file__, flush=True)
    print("built", hpc.__built_json__, flush=True)
    w13, w2, s13, s2 = load_slice(args.weights, args.experts)
    hpc.validate_mxfp8_k32_scale_codes(s13, s2)
    rows = []
    with open(args.jsonl, "w") as out_file:
        for m in [int(x) for x in args.model_batches.replace(",", " ").split()]:
            gen = torch.Generator(device="cuda").manual_seed(1000 + m)
            hidden = torch.randn((m, args.hidden), dtype=torch.bfloat16, device="cuda", generator=gen) / 10
            hq, hs = quant_mxfp8_k32(hidden)
            down_input = torch.randn(
                (m, args.intermediate), dtype=torch.bfloat16, device="cuda", generator=gen
            ) / 10
            dq, ds = quant_mxfp8_k32(down_input)
            for mode in [x for x in args.routing.replace(",", " ").split() if x]:
                topk_ids, _ = make_topk(m, args.experts, args.topk, mode, seed=2000 + m)
                gate_x, gate_s, seqlens, cu = group_by_expert(hq, hs, topk_ids, args.experts)
                down_x, down_s, _, _ = group_by_expert(dq, ds, topk_ids, args.experts)
                hpc.validate_mxfp8_k32_metadata(seqlens, cu, gate_x.shape[0])
                gate_out = torch.empty((gate_x.shape[0], 2 * args.intermediate), dtype=torch.bfloat16, device="cuda")
                down_out = torch.empty((down_x.shape[0], args.hidden), dtype=torch.bfloat16, device="cuda")

                def gate_step():
                    group_gemm_mxfp8_k32_op(args.op, gate_x, gate_s, w13, s13, seqlens, cu, gate_out)

                def down_step():
                    group_gemm_mxfp8_k32_op(args.op, down_x, down_s, w2, s2, seqlens, cu, down_out)

                iters = max(20, min(args.iters, 120000 // max(m, 1)))
                gate_samples = time_graph(gate_step, args.warmup, iters)
                down_samples = time_graph(down_step, args.warmup, iters)
                gate_med = statistics.median(gate_samples)
                down_med = statistics.median(down_samples)
                row = {
                    "model_tokens": m,
                    "routed_rows": int(gate_x.shape[0]),
                    "routing": mode,
                    "gate_median_us": gate_med,
                    "down_median_us": down_med,
                    "gate_down_median_us": gate_med + down_med,
                    "op": args.op,
                    "gate_p10_us": sorted(gate_samples)[int(0.1 * (len(gate_samples) - 1))],
                    "gate_p90_us": sorted(gate_samples)[int(0.9 * (len(gate_samples) - 1))],
                    "down_p10_us": sorted(down_samples)[int(0.1 * (len(down_samples) - 1))],
                    "down_p90_us": sorted(down_samples)[int(0.9 * (len(down_samples) - 1))],
                    "iters": iters,
                }
                avg = gate_x.shape[0] / args.experts
                row.update(stats(topk_ids, args.experts, pick_gate_bm(avg), "gate"))
                row.update(stats(topk_ids, args.experts, pick_down_bm(avg), "down"))
                rows.append(row)
                out_file.write(json.dumps(row, sort_keys=True) + "\n")
                out_file.flush()
                print(json.dumps(row, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
