#!/usr/bin/env python3
import argparse
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, os.path.realpath(list(Path(__file__).parents[2].glob("build/lib.*/"))[0]))

import torch
from safetensors import safe_open

import hpc


FP8 = torch.float8_e4m3fn
CLAMP_LIMIT = 7.0
GEMM1_ALPHA = 1.702
GEMM1_BETA = 1.0
SUPPORTED_CASES = {"full"}
THRESHOLD_FACTORS = {
    "rel_l2": 1.05,
    "nrmse": 1.05,
    "one_minus_cosine": 1.05,
    "abs_p99": 1.10,
    "abs_p999": 1.10,
    "max_abs": 1.25,
}
THRESHOLD_METRICS = [
    "rel_l2",
    "nrmse",
    "mae",
    "max_abs",
    "abs_p99",
    "abs_p999",
    "one_minus_cosine",
    "observed_nonfinite_count",
    "reference_nonfinite_count",
    "diff_nonfinite_count",
]


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_csv_ints(raw: str) -> list[int]:
    values = [int(x) for x in raw.replace(",", " ").split() if x]
    if not values:
        raise ValueError("expected at least one integer value")
    return values


def parse_csv_strings(raw: str) -> list[str]:
    values = [x.strip() for x in raw.replace(",", " ").split() if x.strip()]
    if not values:
        raise ValueError("expected at least one string value")
    return values


def current_commit(repo_root: Path) -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
        )
    except Exception:
        return "unknown"


def quant_mxfp8_k32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    if k % 32 != 0:
        raise ValueError(f"expected K divisible by 32, got {k}")
    groups = k // 32
    blocked = x.float().view(m, groups, 32)
    amax = blocked.abs().amax(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
    exponent = torch.floor(torch.log2(amax)).clamp(-127, 127)
    scale_byte = torch.clamp(exponent + 127, 0, 254).to(torch.uint8)
    scale = torch.exp2(exponent)
    q = (blocked / scale[..., None]).view(m, k).to(FP8)
    return q, scale_byte


def apply_stress_hidden(hidden: torch.Tensor, seed: int) -> torch.Tensor:
    """Apply deterministic K32 scale stress while preserving per-row RMS."""
    if hidden.shape[1] % 32 != 0:
        raise ValueError(f"hidden dim must be divisible by 32, got {hidden.shape[1]}")
    gen = torch.Generator(device=hidden.device).manual_seed(seed)
    x = hidden.float()
    original_rms = x.square().mean(dim=1, keepdim=True).sqrt().clamp_min(torch.finfo(torch.float32).tiny)

    blocked = x.view(x.shape[0], x.shape[1] // 32, 32)
    exponents = torch.randint(-4, 5, blocked.shape[:2], dtype=torch.int32, device=hidden.device, generator=gen)
    blocked.mul_(torch.exp2(exponents.float())[..., None])

    signs = torch.where(
        torch.arange(32, device=hidden.device) % 2 == 0,
        torch.ones((), device=hidden.device),
        -torch.ones((), device=hidden.device),
    )
    blocked[:, 1::2, :].mul_(signs)

    stressed = blocked.reshape_as(x)
    stressed_rms = stressed.square().mean(dim=1, keepdim=True).sqrt().clamp_min(torch.finfo(torch.float32).tiny)
    stressed = stressed * (original_rms / stressed_rms)
    return stressed.to(torch.bfloat16)


def load_slice(path: str, experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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


def make_topk(
    m: int,
    experts: int,
    topk: int,
    mode: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if mode == "balanced":
        flat = torch.arange(m * topk, device="cuda", dtype=torch.int64) % experts
        ids = flat.view(m, topk).to(torch.int32)
    elif mode == "hot":
        hot = max(1, experts // 8)
        if topk > hot:
            raise ValueError(f"topk={topk} exceeds hot expert set size {hot}")
        ids = torch.stack(
            [
                torch.sort(torch.randperm(hot, dtype=torch.int32, device="cuda", generator=gen)[:topk]).values
                for _ in range(m)
            ]
        )
    elif mode == "iid":
        if topk > experts:
            raise ValueError(f"topk={topk} exceeds experts={experts}")
        ids = torch.stack(
            [
                torch.sort(
                    torch.randperm(experts, dtype=torch.int32, device="cuda", generator=gen)[:topk]
                ).values
                for _ in range(m)
            ]
        )
    else:
        raise ValueError(f"unsupported routing mode: {mode}")
    weights = torch.softmax(
        torch.randn((m, topk), dtype=torch.float32, device="cuda", generator=gen),
        dim=-1,
    )
    return ids.contiguous(), weights.contiguous()


@dataclass
class RouteOrder:
    flat_route_indices: torch.Tensor
    token_order: torch.Tensor
    topk_slot_order: torch.Tensor
    expert_order: torch.Tensor
    seqlens: torch.Tensor
    cu_seqlens: torch.Tensor


def reconstruct_route_order(topk_ids: torch.Tensor, experts: int) -> RouteOrder:
    flat_experts = topk_ids.reshape(-1).to(torch.int64)
    flat_route_indices_all = torch.arange(flat_experts.numel(), device=topk_ids.device, dtype=torch.int64)
    token_ids = (
        torch.arange(topk_ids.shape[0], device=topk_ids.device, dtype=torch.int64)
        .view(-1, 1)
        .expand_as(topk_ids)
        .reshape(-1)
    )
    topk_slots = (
        torch.arange(topk_ids.shape[1], device=topk_ids.device, dtype=torch.int64)
        .view(1, -1)
        .expand_as(topk_ids)
        .reshape(-1)
    )

    grouped_indices = []
    seqlens = []
    for expert in range(experts):
        expert_routes = flat_route_indices_all[flat_experts == expert]
        seqlens.append(int(expert_routes.numel()))
        if expert_routes.numel() > 0:
            grouped_indices.append(expert_routes)

    if grouped_indices:
        flat_route_indices = torch.cat(grouped_indices)
    else:
        flat_route_indices = torch.empty((0,), device=topk_ids.device, dtype=torch.int64)
    seqlens_t = torch.tensor(seqlens, dtype=torch.int32, device=topk_ids.device)
    cu = torch.cumsum(
        torch.cat([torch.zeros(1, dtype=torch.int32, device=topk_ids.device), seqlens_t]), dim=0
    ).to(torch.int32)
    return RouteOrder(
        flat_route_indices=flat_route_indices,
        token_order=token_ids.index_select(0, flat_route_indices),
        topk_slot_order=topk_slots.index_select(0, flat_route_indices),
        expert_order=flat_experts.index_select(0, flat_route_indices),
        seqlens=seqlens_t,
        cu_seqlens=cu,
    )


def group_by_route(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    route_order: RouteOrder,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        x.index_select(0, route_order.token_order).contiguous(),
        x_scale.index_select(0, route_order.token_order).contiguous(),
    )


def swigluoai_uninterleave_activation(
    gate_out: torch.Tensor,
    clamp_limit: float,
    alpha: float,
    beta: float,
) -> torch.Tensor:
    d = gate_out.shape[-1] // 2
    gate = torch.clamp(gate_out[:, :d].float(), max=clamp_limit)
    up = torch.clamp(gate_out[:, d:].float(), min=-clamp_limit, max=clamp_limit)
    activated = gate * torch.sigmoid(alpha * gate) * (up + beta)
    return activated.to(torch.bfloat16)


@dataclass
class ExactFullOutputs:
    routed_down: torch.Tensor
    final_output: torch.Tensor
    hidden_scale: torch.Tensor
    activated_scale: torch.Tensor
    route_order: RouteOrder


def exact_full_reference(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    s13: torch.Tensor,
    s2: torch.Tensor,
    experts: int,
) -> ExactFullOutputs:
    hidden_q, hidden_scale = quant_mxfp8_k32(hidden)
    route_order = reconstruct_route_order(topk_ids, experts)
    grouped_hidden_q, grouped_hidden_scale = group_by_route(hidden_q, hidden_scale, route_order)
    hpc.validate_mxfp8_k32_metadata(
        route_order.seqlens, route_order.cu_seqlens, grouped_hidden_q.shape[0]
    )

    gate_out = torch.empty(
        (grouped_hidden_q.shape[0], w13.shape[1]), dtype=torch.bfloat16, device=hidden.device
    )
    hpc.group_gemm_mxfp8_k32(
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
    routed_down = torch.empty((activated_q.shape[0], w2.shape[1]), dtype=torch.bfloat16, device=hidden.device)
    hpc.group_gemm_mxfp8_k32(
        activated_q,
        activated_scale,
        w2,
        s2,
        route_order.seqlens,
        route_order.cu_seqlens,
        output=routed_down,
    )

    flat_topk_weights = topk_weights.reshape(-1).index_select(0, route_order.flat_route_indices).float()
    final_output = torch.zeros((hidden.shape[0], w2.shape[1]), dtype=torch.float32, device=hidden.device)
    final_output.index_add_(0, route_order.token_order, routed_down.float() * flat_topk_weights[:, None])
    return ExactFullOutputs(
        routed_down=routed_down,
        final_output=final_output,
        hidden_scale=hidden_scale,
        activated_scale=activated_scale,
        route_order=route_order,
    )


@dataclass
class MarlinRuntime:
    MoEActivation: Any
    fused_marlin_moe: Any
    marlin_make_workspace_new: Any
    marlin_moe_intermediate_size: Any
    prepare_mxfp8_moe_layer_for_marlin: Any
    scalar_types: Any
    runtime_metadata: dict[str, Any]


def load_marlin_runtime() -> MarlinRuntime:
    try:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_make_workspace_new,
            marlin_moe_intermediate_size,
        )
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            prepare_mxfp8_moe_layer_for_marlin,
        )
        from vllm.scalar_type import scalar_types
    except Exception as exc:
        raise RuntimeError(
            "Failed to import vLLM Marlin MoE runtime. Install a vLLM build that provides "
            "prepare_mxfp8_moe_layer_for_marlin and fused_marlin_moe before running calibration."
        ) from exc
    runtime_metadata = {
        "fused_marlin_moe_file": inspect.getsourcefile(fused_marlin_moe),
        "prepare_mxfp8_moe_layer_for_marlin_file": inspect.getsourcefile(
            prepare_mxfp8_moe_layer_for_marlin
        ),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    return MarlinRuntime(
        MoEActivation=MoEActivation,
        fused_marlin_moe=fused_marlin_moe,
        marlin_make_workspace_new=marlin_make_workspace_new,
        marlin_moe_intermediate_size=marlin_moe_intermediate_size,
        prepare_mxfp8_moe_layer_for_marlin=prepare_mxfp8_moe_layer_for_marlin,
        scalar_types=scalar_types,
        runtime_metadata=runtime_metadata,
    )


@dataclass
class PreparedMarlinWeights:
    w13: torch.Tensor
    w2: torch.Tensor
    s13: torch.Tensor
    s2: torch.Tensor
    workspace: torch.Tensor
    n_marlin: int


def prepare_marlin_weights(
    runtime: MarlinRuntime,
    w13_raw: torch.Tensor,
    w2_raw: torch.Tensor,
    s13_raw: torch.Tensor,
    s2_raw: torch.Tensor,
) -> PreparedMarlinWeights:
    class Dummy:
        pass

    w13, w2, s13, s2 = runtime.prepare_mxfp8_moe_layer_for_marlin(
        Dummy(), w13_raw.clone(), w2_raw.clone(), s13_raw.clone(), s2_raw.clone()
    )
    n_marlin = runtime.marlin_moe_intermediate_size(w13, w2)
    workspace = runtime.marlin_make_workspace_new(torch.device("cuda"), 4)
    return PreparedMarlinWeights(w13=w13, w2=w2, s13=s13, s2=s2, workspace=workspace, n_marlin=n_marlin)


def run_marlin_full(
    runtime: MarlinRuntime,
    prepared: PreparedMarlinWeights,
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    m, hidden_dim = hidden.shape
    topk = topk_ids.shape[1]
    cache13 = torch.empty(
        (m * topk * max(2 * prepared.n_marlin, hidden_dim),),
        dtype=torch.bfloat16,
        device=hidden.device,
    )
    cache2 = torch.empty((m * topk, prepared.n_marlin), dtype=torch.bfloat16, device=hidden.device)
    out = torch.empty((m, hidden_dim), dtype=torch.bfloat16, device=hidden.device)
    runtime.fused_marlin_moe(
        hidden,
        prepared.w13,
        prepared.w2,
        None,
        None,
        prepared.s13,
        prepared.s2,
        topk_weights,
        topk_ids,
        runtime.scalar_types.float8_e4m3fn.id,
        activation=runtime.MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        workspace=prepared.workspace,
        intermediate_cache13=cache13,
        intermediate_cache2=cache2,
        output=out,
        input_dtype=None,
        clamp_limit=CLAMP_LIMIT,
        gemm1_alpha=GEMM1_ALPHA,
        gemm1_beta=GEMM1_BETA,
    )
    return out


def _quantile(values: torch.Tensor, q: float) -> float:
    values = values.reshape(-1)
    n = values.numel()
    if n == 0:
        return 0.0
    if n == 1:
        return float(values.item())
    if q >= 0.90:
        rank = min(n - 1, max(0, int(math.ceil(q * n)) - 1))
        tail = n - rank
        return float(torch.topk(values, tail, largest=True).values.min().item())
    return float(torch.quantile(values, q).item())


def tensor_stats(prefix: str, tensor: torch.Tensor) -> dict[str, float | int]:
    values = tensor.reshape(-1).float()
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return {
            f"{prefix}_nonfinite_count": int(values.numel()),
        }
    return {
        f"{prefix}_min": float(finite.min().item()),
        f"{prefix}_max": float(finite.max().item()),
        f"{prefix}_p01": _quantile(finite, 0.01),
        f"{prefix}_p50": _quantile(finite, 0.50),
        f"{prefix}_p90": _quantile(finite, 0.90),
        f"{prefix}_p99": _quantile(finite, 0.99),
        f"{prefix}_nonfinite_count": int(values.numel() - finite.numel()),
    }


def compare_tensors(observed: torch.Tensor, reference: torch.Tensor) -> dict[str, float | int]:
    observed_f = observed.reshape(-1).float()
    reference_f = reference.reshape(-1).float()
    finite_mask = torch.isfinite(observed_f) & torch.isfinite(reference_f)
    observed_nonfinite_count = int((~torch.isfinite(observed_f)).sum().item())
    reference_nonfinite_count = int((~torch.isfinite(reference_f)).sum().item())
    diff_nonfinite_count = int((~finite_mask).sum().item())

    if not torch.any(finite_mask):
        return {
            "rel_l2": math.inf,
            "nrmse": math.inf,
            "mae": math.inf,
            "max_abs": math.inf,
            "abs_p99": math.inf,
            "abs_p999": math.inf,
            "one_minus_cosine": math.inf,
            "observed_nonfinite_count": observed_nonfinite_count,
            "reference_nonfinite_count": reference_nonfinite_count,
            "diff_nonfinite_count": diff_nonfinite_count,
            "reference_rms": 0.0,
            "reference_abs_p99": 0.0,
        }

    observed_valid = observed_f[finite_mask]
    reference_valid = reference_f[finite_mask]
    diff = observed_valid - reference_valid
    abs_diff = diff.abs()
    err_norm = float(torch.linalg.vector_norm(diff).item())
    ref_norm = float(torch.linalg.vector_norm(reference_valid).item())
    mse = float(torch.mean(diff.square()).item())
    ref_rms = math.sqrt(float(torch.mean(reference_valid.square()).item()))

    if ref_norm == 0.0:
        rel_l2 = 0.0 if err_norm == 0.0 else math.inf
    else:
        rel_l2 = err_norm / ref_norm
    if ref_rms == 0.0:
        nrmse = 0.0 if mse == 0.0 else math.inf
    else:
        nrmse = math.sqrt(mse) / ref_rms

    obs_norm = float(torch.linalg.vector_norm(observed_valid).item())
    denom = obs_norm * ref_norm
    if denom == 0.0:
        one_minus_cosine = 0.0 if err_norm == 0.0 else math.inf
    else:
        cosine = float(torch.dot(observed_valid, reference_valid).item()) / denom
        one_minus_cosine = 1.0 - max(-1.0, min(1.0, cosine))

    return {
        "rel_l2": rel_l2,
        "nrmse": nrmse,
        "mae": float(abs_diff.mean().item()),
        "max_abs": float(abs_diff.max().item()),
        "abs_p99": _quantile(abs_diff, 0.99),
        "abs_p999": _quantile(abs_diff, 0.999),
        "one_minus_cosine": one_minus_cosine,
        "observed_nonfinite_count": observed_nonfinite_count,
        "reference_nonfinite_count": reference_nonfinite_count,
        "diff_nonfinite_count": diff_nonfinite_count,
        "reference_rms": ref_rms,
        "reference_abs_p99": _quantile(reference_valid.abs(), 0.99),
    }


def route_stats(topk_ids: torch.Tensor, topk_weights: torch.Tensor, experts: int) -> dict[str, float | int]:
    counts = torch.bincount(topk_ids.reshape(-1).to(torch.int64), minlength=experts).cpu().tolist()
    counts_sorted = sorted(counts)
    routed = sum(counts)

    def pct(p: float) -> int:
        if not counts_sorted:
            return 0
        index = min(len(counts_sorted) - 1, int(round(p * (len(counts_sorted) - 1))))
        return counts_sorted[index]

    weights = topk_weights.reshape(-1).float()
    return {
        "routed_rows": routed,
        "active_experts": sum(c > 0 for c in counts),
        "expert_tokens_min": min(counts) if counts else 0,
        "expert_tokens_p50": pct(0.50),
        "expert_tokens_p90": pct(0.90),
        "expert_tokens_p99": pct(0.99),
        "expert_tokens_max": max(counts) if counts else 0,
        "topk_weight_min": float(weights.min().item()),
        "topk_weight_p50": _quantile(weights, 0.50),
        "topk_weight_p99": _quantile(weights, 0.99),
        "topk_weight_max": float(weights.max().item()),
    }


def build_thresholds(
    rows: Iterable[dict[str, Any]],
    calibration_seeds: list[int],
    stress_seed: int | None,
    repo_root: Path,
    weights_sha256: str,
    runtime_metadata: dict[str, Any],
) -> dict[str, Any]:
    rows = [row for row in rows if row["calibration_seed"]]
    thresholds: dict[str, dict[str, float | int]] = {}
    for case in sorted({row["case"] for row in rows}):
        case_rows = [row for row in rows if row["case"] == case]
        case_thresholds: dict[str, float | int] = {}
        for metric in THRESHOLD_METRICS:
            values = [row[metric] for row in case_rows if metric in row]
            if not values:
                continue
            peak = max(values)
            factor = THRESHOLD_FACTORS.get(metric, 1.0)
            case_thresholds[metric] = peak * factor if isinstance(peak, float) else peak
        thresholds[case] = case_thresholds

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": current_commit(repo_root),
        "script": str((repo_root / "benchmark/group_gemm/calibrate_mxfp8_marlin.py").relative_to(repo_root)),
        "weights_sha256": weights_sha256,
        "runtime": runtime_metadata,
        "calibration_seeds": calibration_seeds,
        "stress_seed": stress_seed,
        "thresholds": thresholds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--model-batches", required=True)
    parser.add_argument("--routings", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--stress-seed", type=int, default=None)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--thresholds-out")
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=6144)
    parser.add_argument("--intermediate", type=int, default=192)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    cases = parse_csv_strings(args.cases)
    unsupported_cases = [case for case in cases if case not in SUPPORTED_CASES]
    if unsupported_cases:
        raise NotImplementedError(
            "TODO: isolated gate/down calibration metrics are not implemented yet; "
            f"unsupported cases: {', '.join(unsupported_cases)}. Supported cases: {', '.join(sorted(SUPPORTED_CASES))}."
        )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(0)
    print("device", torch.cuda.get_device_name(0), flush=True)
    print("hpc", getattr(hpc, "__file__", "?"), flush=True)
    print("built", getattr(hpc, "__built_json__", "?"), flush=True)
    weights_sha256 = sha256_file(args.weights)
    print("weights_sha256", weights_sha256, flush=True)

    model_batches = parse_csv_ints(args.model_batches)
    routings = parse_csv_strings(args.routings)
    seeds = parse_csv_ints(args.seeds)
    seed_plan = [(seed, True) for seed in seeds]
    if args.stress_seed is not None:
        seed_plan.append((args.stress_seed, False))

    w13, w2, s13, s2 = load_slice(args.weights, args.experts)
    hpc.validate_mxfp8_k32_scale_codes(s13, s2)
    marlin_runtime = load_marlin_runtime()
    marlin_weights = prepare_marlin_weights(marlin_runtime, w13, w2, s13, s2)

    static_scale_stats = {}
    static_scale_stats.update(tensor_stats("weight_gate_scale", s13))
    static_scale_stats.update(tensor_stats("weight_down_scale", s2))

    rows: list[dict[str, Any]] = []
    with open(args.jsonl, "w") as out_file:
        for case in cases:
            for m in model_batches:
                for routing in routings:
                    for seed, calibration_seed in seed_plan:
                        sample_seed = int(seed)
                        hidden_seed = 1000 + m + sample_seed
                        routing_seed = 2000 + m + sample_seed
                        gen = torch.Generator(device="cuda").manual_seed(hidden_seed)
                        hidden = (
                            torch.randn(
                                (m, args.hidden),
                                dtype=torch.bfloat16,
                                device="cuda",
                                generator=gen,
                            )
                            / 10
                        )
                        stress_case = args.stress_seed is not None and sample_seed == args.stress_seed
                        if stress_case:
                            hidden = apply_stress_hidden(hidden, sample_seed + m)
                        topk_ids, topk_weights = make_topk(
                            m,
                            args.experts,
                            args.topk,
                            routing,
                            seed=routing_seed,
                        )

                        if case != "full":
                            raise AssertionError(f"unexpected supported case: {case}")

                        exact = exact_full_reference(hidden, topk_ids, topk_weights, w13, w2, s13, s2, args.experts)
                        marlin_output = run_marlin_full(
                            marlin_runtime, marlin_weights, hidden, topk_ids, topk_weights
                        )

                        row: dict[str, Any] = {
                            "case": case,
                            "model_tokens": m,
                            "routing": routing,
                            "seed": sample_seed,
                            "calibration_seed": calibration_seed,
                            "stress_case": stress_case,
                            "hidden_seed": hidden_seed,
                            "routing_seed": routing_seed,
                            "source_commit": current_commit(repo_root),
                            "weights_sha256": weights_sha256,
                            "experts": args.experts,
                            "topk": args.topk,
                            "hidden": args.hidden,
                            "intermediate": args.intermediate,
                            "clamp_limit": CLAMP_LIMIT,
                            "gemm1_alpha": GEMM1_ALPHA,
                            "gemm1_beta": GEMM1_BETA,
                        }
                        row.update(compare_tensors(marlin_output, exact.final_output))
                        row.update(route_stats(topk_ids, topk_weights, args.experts))
                        row.update(tensor_stats("hidden_scale", exact.hidden_scale))
                        row.update(tensor_stats("activated_scale", exact.activated_scale))
                        row.update(static_scale_stats)

                        rows.append(row)
                        encoded = json.dumps(row, sort_keys=True)
                        out_file.write(encoded + "\n")
                        out_file.flush()
                        print(encoded, flush=True)

    if args.thresholds_out:
        payload = build_thresholds(rows, seeds, args.stress_seed, repo_root, weights_sha256, marlin_runtime.runtime_metadata)
        with open(args.thresholds_out, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")


if __name__ == "__main__":
    main()
