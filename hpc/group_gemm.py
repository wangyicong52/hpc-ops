# Copyright (C) 2026 Tencent.

import torch
from torch import Tensor
from dataclasses import dataclass as _dataclass
from typing import Optional


def reformat_x_scale(
    x_scale: Tensor,
    seqlens: Tensor,
    cu_seqlens: Tensor,
    num_seq_per_group_avg: int,
    output: Optional[Tensor] = None,
) -> Tensor:
    """Performs transpose, pad to aligned to tile m and compact arrangement
    just for deepep format input when use fp8 blockwise group gemm
    Args:
        x_scale: Scaling factor for x FP8 quantization
            Shape: [total_seq_pad, hidden_size // 128]
            Dtype: float32

        seqlens: Sequence lengths for each group
            Shape: [num_group]
            Dtype: int32

        cu_seqlens: Cumulative sequence lengths indicating start indices in input tensor
            Shape: [num_group + 1]
            Dtype: int32

        num_seq_per_group_avg: average number seqs per group, use for get tile m

    Returns:
        Tensor: Output x scale tensor after reformat
            Shape: [hidden_size // 128, compact_total_seq_pad]
            Dtype: float32

    Raises:
        RuntimeError: If the input tensors have incompatible shapes or types,
            or if the CUDA kernel execution fails.

    Note:
        - All input tensors must be on CUDA device
        - The length of x_scale for each group must be aligned to multiple of 16/32/64 according to num_seq_per_group_avg

    """
    return torch.ops.hpc.reformat_x_scale(
        x_scale, seqlens, cu_seqlens, output, num_seq_per_group_avg
    )


def group_gemm_pertensor_fp8(
    x: Tensor,
    weight: Tensor,
    seqlens: Tensor,
    cu_seqlens: Tensor,
    y_scale: Tensor,
    num_seq_per_group_avg: int = 32,
    output: Tensor = None,
    tma_desc: Tensor = None,
    task_map_workspace: Tensor = None,
) -> Tensor:
    """Performs group GEMM operation with FP8 precision.

    This function executes multiple matrix multiplications in a group manner
    using FP8 precision for improved performance.

    Args:
        x: Input activation tensor
            Shape: [total_seq, hidden_size]
            Dtype: fp8
        weight: Weight tensor for group matrix multiplication
            Shape: [num_group, output_dim, hidden_size]
            Dtype: fp8
        seqlens: Sequence lengths for each group
            Shape: [num_group]
            Dtype: int32
        cu_seqlens: Cumulative sequence lengths indicating start indices in input tensor
            Shape: [num_group + 1]
            Dtype: int32
        y_scale: Scaling factor for FP8 quantization
            Shape: [num_group]
            Dtype: float32

    Returns:
        Tensor: Output tensor after group matrix multiplication
            Shape: [total_seq, output_dim]
            Dtype: bfloat16

    Raises:
        RuntimeError: If the input tensors have incompatible shapes or types,
            or if the CUDA kernel execution fails.

    Note:
        - All input tensors must be on CUDA device

    """
    return torch.ops.hpc.group_gemm_pertensor_fp8(
        x,
        weight,
        seqlens,
        cu_seqlens,
        y_scale,
        num_seq_per_group_avg,
        output,
        tma_desc,
        task_map_workspace,
    )


def group_gemm_fp8(
    x: Tensor,
    weight: Tensor,
    seqlens: Tensor,
    cu_seqlens: Tensor,
    y_scale: Tensor,
    num_seq_per_group_avg: int = 32,
    output: Tensor = None,
    tma_desc: Tensor = None,
    task_map_workspace: Tensor = None,
) -> Tensor:
    return torch.ops.hpc.group_gemm_fp8(
        x,
        weight,
        seqlens,
        cu_seqlens,
        y_scale,
        num_seq_per_group_avg,
        output,
        tma_desc,
        task_map_workspace,
    )


def group_gemm_blockwise_fp8(
    x: Tensor,
    weight: Tensor,
    seqlens: Tensor,
    cu_seqlens: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    num_seq_per_group_avg: int = 32,
    output: Tensor = None,
    tma_desc: Tensor = None,
    task_map_workspace: Tensor = None,
) -> Tensor:
    """Performs group GEMM operation with FP8 precision.

    This function executes multiple matrix multiplications in a group manner
    using FP8 precision for improved performance.

    Args:
        x: Input activation tensor
            Shape: [total_seq, hidden_size]
            Dtype: fp8
        weight: Weight tensor for group matrix multiplication
            Shape: [num_group, output_dim, hidden_size]
            Dtype: fp8
        seqlens: Sequence lengths for each group
            Shape: [num_group]
            Dtype: int32
        cu_seqlens: Cumulative sequence lengths indicating start indices in input tensor
            Shape: [num_group + 1]
            Dtype: int32
        x_scale: Scaling factor for x FP8 quantization
            Shape: [hidden_size // 128, total_seq_pad]
            Dtype: float32
        w_scale: Scaling factor for weight FP8 quantization
            Shape: [num_group, output_dim // 128, (hidden_size // 128 + 3) // 4 * 4]
            Dtype: float32

    Returns:
        Tensor: Output tensor after group matrix multiplication
            Shape: [total_seq, output_dim]
            Dtype: bfloat16

    Raises:
        RuntimeError: If the input tensors have incompatible shapes or types,
            or if the CUDA kernel execution fails.

    Note:
        - All input tensors must be on CUDA device
        - The length of x_scale for each group must be aligned to multiple of 16/32/64 according to num_seq_per_group_avg
        - The size of w_scale must be multiple of 4

    """
    return torch.ops.hpc.group_gemm_blockwise_fp8(
        x,
        weight,
        seqlens,
        cu_seqlens,
        x_scale,
        w_scale,
        num_seq_per_group_avg,
        output,
        tma_desc,
        task_map_workspace,
    )


def group_gemm_mxfp8_k32(
    x: Tensor,
    x_scale: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    seqlens: Tensor,
    cu_seqlens: Tensor,
    output: Optional[Tensor] = None,
) -> Tensor:
    """Run exact MXFP8 K32 grouped GEMM for MiniMax-M3 Gate/Down shapes."""
    return torch.ops.hpc.group_gemm_mxfp8_k32(
        x, x_scale, weight, weight_scale, seqlens, cu_seqlens, output
    )


def group_gemm_mxfp8_k32_candidate(
    x: Tensor,
    x_scale: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    seqlens: Tensor,
    cu_seqlens: Tensor,
    output: Optional[Tensor] = None,
) -> Tensor:
    """Run relaxed MiniMax-M3 MXFP8 K32 grouped GEMM candidate."""
    return torch.ops.hpc.group_gemm_mxfp8_k32_candidate(
        x, x_scale, weight, weight_scale, seqlens, cu_seqlens, output
    )


@_dataclass(frozen=True)
class MXFP8K32MoeRoutingCache:
    """Cached routing tensors for experimental MiniMax-M3 MXFP8 K32 MoE body."""

    token_order: Tensor
    topk_pos: Tensor
    seqlens: Tensor
    cu_seqlens: Tensor
    routed_rows: int
    num_experts: int


def build_mxfp8_k32_moe_routing_cache(
    topk_ids: Tensor,
    num_experts: int,
) -> MXFP8K32MoeRoutingCache:
    """Build reusable routing/grouping tensors for experimental MXFP8 K32 MoE.

    The cache groups routes by expert and maps grouped expert outputs back to
    token/top-k order for `hpc.reduce`.
    """
    if topk_ids.dim() != 2:
        raise ValueError("topk_ids must be a 2D tensor")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_ids must be int32 or int64")
    if not topk_ids.is_cuda:
        raise ValueError("topk_ids must be a CUDA tensor")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if topk_ids.numel() == 0:
        raise ValueError("topk_ids must be non-empty")
    if bool(torch.any(topk_ids < 0).item()) or bool(torch.any(topk_ids >= num_experts).item()):
        raise ValueError("topk_ids contains expert id outside [0, num_experts)")

    topk_ids = topk_ids.contiguous()
    num_tokens, topk = topk_ids.shape
    flat_experts = topk_ids.reshape(-1).to(torch.int64)
    flat_route_indices_all = torch.arange(flat_experts.numel(), device=topk_ids.device, dtype=torch.int64)

    grouped_route_indices = []
    seqlens = []
    for expert in range(num_experts):
        expert_routes = flat_route_indices_all[flat_experts == expert]
        seqlens.append(int(expert_routes.numel()))
        if expert_routes.numel() > 0:
            grouped_route_indices.append(expert_routes)

    if grouped_route_indices:
        route_indices = torch.cat(grouped_route_indices)
    else:
        route_indices = torch.empty((0,), device=topk_ids.device, dtype=torch.int64)
    token_order = torch.div(route_indices, topk, rounding_mode="floor")

    seqlens_t = torch.tensor(seqlens, dtype=torch.int32, device=topk_ids.device)
    cu_seqlens = torch.cumsum(
        torch.cat([torch.zeros(1, dtype=torch.int32, device=topk_ids.device), seqlens_t]), dim=0
    ).to(torch.int32)

    topk_pos_flat = torch.full((num_tokens * topk,), -1, dtype=torch.int32, device=topk_ids.device)
    topk_pos_flat[route_indices] = torch.arange(route_indices.numel(), dtype=torch.int32, device=topk_ids.device)

    return MXFP8K32MoeRoutingCache(
        token_order=token_order.contiguous(),
        topk_pos=topk_pos_flat.view_as(topk_ids).contiguous(),
        seqlens=seqlens_t,
        cu_seqlens=cu_seqlens,
        routed_rows=int(route_indices.numel()),
        num_experts=num_experts,
    )


def fuse_moe_mxfp8_k32_candidate(
    hidden_q: Tensor,
    hidden_scale: Tensor,
    gate_up_weight: Tensor,
    gate_up_weight_scale: Tensor,
    down_weight: Tensor,
    down_weight_scale: Tensor,
    routing_cache: MXFP8K32MoeRoutingCache,
    topk_weights: Tensor,
    output: Optional[Tensor] = None,
    grouped_hidden: Optional[Tensor] = None,
    grouped_hidden_scale: Optional[Tensor] = None,
    gate_output: Optional[Tensor] = None,
    activated_output: Optional[Tensor] = None,
    activated_scale: Optional[Tensor] = None,
    down_output: Optional[Tensor] = None,
    activation_clamp: float = 7.0,
    alpha: float = 1.702,
    beta: float = 1.0,
) -> Tensor:
    """Experimental MiniMax-M3 MXFP8 K32 full-MoE body.

    This prototype expects pre-quantized hidden states and a reusable routing
    cache. It intentionally does not replace production dispatch.
    """
    if hidden_q.dim() != 2 or hidden_scale.dim() != 2:
        raise ValueError("hidden_q and hidden_scale must be 2D tensors")
    if hidden_q.shape[0] != hidden_scale.shape[0]:
        raise ValueError("hidden_q and hidden_scale must share the token dimension")
    if topk_weights.shape != routing_cache.topk_pos.shape:
        raise ValueError("topk_weights shape must match cached topk_pos")
    if routing_cache.num_experts != gate_up_weight.shape[0] or routing_cache.num_experts != down_weight.shape[0]:
        raise ValueError("routing cache expert count must match weights")

    if grouped_hidden is None:
        grouped_hidden = hidden_q.index_select(0, routing_cache.token_order)
    else:
        torch.index_select(hidden_q, 0, routing_cache.token_order, out=grouped_hidden)
    if grouped_hidden_scale is None:
        grouped_hidden_scale = hidden_scale.index_select(0, routing_cache.token_order)
    else:
        torch.index_select(hidden_scale, 0, routing_cache.token_order, out=grouped_hidden_scale)

    gate_output = group_gemm_mxfp8_k32_candidate(
        grouped_hidden,
        grouped_hidden_scale,
        gate_up_weight,
        gate_up_weight_scale,
        routing_cache.seqlens,
        routing_cache.cu_seqlens,
        output=gate_output,
    )
    activated_output, activated_scale = torch.ops.hpc.swigluoai_mxfp8_k32_quant(
        gate_output, activated_output, activated_scale, activation_clamp, alpha, beta
    )
    down_output = group_gemm_mxfp8_k32_candidate(
        activated_output,
        activated_scale,
        down_weight,
        down_weight_scale,
        routing_cache.seqlens,
        routing_cache.cu_seqlens,
        output=down_output,
    )
    reduced = torch.ops.hpc.reduce(down_output, routing_cache.topk_pos, topk_weights.contiguous(), None)
    if output is not None:
        output.copy_(reduced)
        return output
    return reduced


def validate_mxfp8_k32_scale_codes(*scales: Tensor) -> None:
    """Fail fast on unsupported UE8M0 scale code 255 outside captured hot paths."""
    for scale in scales:
        if torch.any(scale == 255):
            raise ValueError("MXFP8 K32 scale code 255 is unsupported")


def validate_mxfp8_k32_metadata(seqlens: Tensor, cu_seqlens: Tensor, total_tokens: int) -> None:
    """Validate grouped-row metadata outside captured hot paths."""
    if seqlens.dtype != torch.int32 or cu_seqlens.dtype != torch.int32:
        raise ValueError("seqlens and cu_seqlens must be int32")
    if seqlens.numel() + 1 != cu_seqlens.numel():
        raise ValueError("cu_seqlens must have seqlens.numel() + 1 entries")
    seqlens_cpu = seqlens.detach().cpu()
    cu_cpu = cu_seqlens.detach().cpu()
    if int(cu_cpu[0].item()) != 0:
        raise ValueError("cu_seqlens[0] must be 0")
    if torch.any(seqlens_cpu < 0):
        raise ValueError("seqlens must be non-negative")
    if torch.any(cu_cpu[1:] < cu_cpu[:-1]):
        raise ValueError("cu_seqlens must be monotonic")
    if not torch.equal(cu_cpu[1:] - cu_cpu[:-1], seqlens_cpu):
        raise ValueError("cu_seqlens differences must match seqlens")
    if int(cu_cpu[-1].item()) != int(total_tokens):
        raise ValueError("cu_seqlens[-1] must equal total_tokens")


@torch.library.register_fake("hpc::group_gemm_fp8")
def group_gemm_fp8_fake(
    x, weight, seqlens, cu_seqlens, y_scale, num_seq_per_group_avg, output, tma_des, task_map
):
    return torch.empty((x.shape[0], weight.shape[1]), dtype=torch.bfloat16)


@torch.library.register_fake("hpc::group_gemm_pertensor_fp8")
def group_gemm_pertensor_fp8_fake(
    x, weight, seqlens, cu_seqlens, y_scale, num_seq_per_group_avg, output, tma_des, task_map
):
    return torch.empty((x.shape[0], weight.shape[1]), dtype=torch.bfloat16)


@torch.library.register_fake("hpc::group_gemm_blockwise_fp8")
def group_gemm_blockwise_fp8_fake(
    x,
    weight,
    seqlens,
    cu_seqlens,
    x_scale,
    w_scale,
    num_seq_per_group_avg,
    output,
    tma_des,
    task_map,
):
    return torch.empty((x.shape[0], weight.shape[1]), dtype=torch.bfloat16)


@torch.library.register_fake("hpc::group_gemm_mxfp8_k32")
def group_gemm_mxfp8_k32_fake(x, x_scale, weight, weight_scale, seqlens, cu_seqlens, output=None):
    if output is not None:
        return output
    return torch.empty((x.shape[0], weight.shape[1]), dtype=torch.bfloat16, device=x.device)


@torch.library.register_fake("hpc::group_gemm_mxfp8_k32_candidate")
def group_gemm_mxfp8_k32_candidate_fake(
    x, x_scale, weight, weight_scale, seqlens, cu_seqlens, output=None
):
    if output is not None:
        return output
    return torch.empty((x.shape[0], weight.shape[1]), dtype=torch.bfloat16, device=x.device)
