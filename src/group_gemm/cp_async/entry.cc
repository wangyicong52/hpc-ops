// Copyright (C) 2026 Tencent.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include <torch/all.h>
#include <torch/library.h>

#include <optional>
#include <tuple>

#include "src/activation/activation.h"
#include "src/fuse_moe/cp_async/fuse_moe_cp_async.h"
#include "src/fuse_moe/fuse_moe.h"
#include "src/group_gemm/cp_async/build_task_map.h"
#include "src/group_gemm/cp_async/group_gemm.h"
#include "src/utils/utils.h"

namespace hpc {
namespace group_gemm_cp_async {

static int pick_tile_m(int num_seq_per_group_avg) {
  if (num_seq_per_group_avg <= 8) {
    return 8;
  }
  if (num_seq_per_group_avg <= 16) {
    return 16;
  }
  if (num_seq_per_group_avg <= 32) {
    return 32;
  }
  if (num_seq_per_group_avg <= 48) {
    return 48;
  }
  return 64;
}

constexpr int kTileN = 64;

static int compute_task_map_len(int total_tokens, int num_group, int n, int tile_m) {
  int num_tile_n = (n + kTileN - 1) / kTileN;
  int max_tile_m = total_tokens / tile_m + num_group;
  return max_tile_m * num_tile_n;
}

torch::Tensor group_gemm_fp8_entry(const torch::Tensor &x, const torch::Tensor &weight,
                                   const torch::Tensor &y_scale, const torch::Tensor &seqlens,
                                   const torch::Tensor &cu_seqlens, const torch::Tensor &tiles,
                                   const torch::Tensor &cu_tiles, bool use_task_map) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn, "x must be float8_e4m3fn");
  TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn, "weight must be float8_e4m3fn");
  TORCH_CHECK(y_scale.scalar_type() == at::kFloat, "y_scale must be float32");
  TORCH_CHECK(seqlens.size(0) <= 512, "num_group must be <= 512");
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  int total_tokens = x.size(0);
  int k = x.size(1);
  int n = weight.size(1);
  int num_group = seqlens.size(0);

  auto options = x.options();
  auto y = torch::empty({total_tokens, n}, options.dtype(torch::kBFloat16));

  auto *y_ptr = y.mutable_data_ptr();
  const auto *x_ptr = x.const_data_ptr();
  const auto *weight_ptr = weight.const_data_ptr();
  const auto *y_scale_ptr = y_scale.const_data_ptr();
  const auto *seqlens_ptr = seqlens.const_data_ptr();
  const auto *cu_seqlens_ptr = cu_seqlens.const_data_ptr();
  auto *tiles_ptr = tiles.mutable_data_ptr();
  auto *cu_tiles_ptr = cu_tiles.mutable_data_ptr();

  torch::Tensor task_map;
  void *task_map_ptr = nullptr;
  int task_map_len = 0;
  int num_seq_per_group_avg = (num_group > 0) ? (total_tokens / num_group) : 0;
  int tile_m = pick_tile_m(num_seq_per_group_avg);
  if (use_task_map) {
    task_map_len = compute_task_map_len(total_tokens, num_group, n, tile_m);
    task_map = torch::empty({task_map_len, 4}, options.dtype(torch::kInt32));
    task_map_ptr = task_map.mutable_data_ptr();
    cudaMemsetAsync(task_map_ptr, 0xFF, task_map_len * 4 * sizeof(int), stream);
    int num_tile_n = (n + kTileN - 1) / kTileN;
    launch_build_task_map(task_map_ptr, cu_tiles_ptr, tiles_ptr, num_group, num_tile_n,
                          /*use_pdl=*/false, stream);
  }

  group_gemm_fp8_multistage_async(
      y_ptr, x_ptr, weight_ptr, y_scale_ptr, seqlens_ptr, cu_seqlens_ptr, tiles_ptr, cu_tiles_ptr,
      task_map_ptr, task_map_len, total_tokens, n, k, num_group, num_seq_per_group_avg,
      /*use_pdl=*/false, stream);

  return y;
}

torch::Tensor group_gemm_fp8_scatter_entry(
    const torch::Tensor &x, const torch::Tensor &weight, const torch::Tensor &y_scale,
    const torch::Tensor &row_indices, const torch::Tensor &seqlens, const torch::Tensor &cu_seqlens,
    const torch::Tensor &tiles, const torch::Tensor &cu_tiles, bool use_task_map) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn, "x must be float8_e4m3fn");
  TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn, "weight must be float8_e4m3fn");
  TORCH_CHECK(y_scale.scalar_type() == at::kFloat, "y_scale must be float32");
  TORCH_CHECK(row_indices.scalar_type() == at::kInt, "row_indices must be int32");
  TORCH_CHECK(seqlens.size(0) <= 512, "group_gemm_fp8_scatter_cp_async: num_group must be <= 512");
  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  int total_tokens = x.size(0);
  int k = x.size(1);
  int n = weight.size(1);
  int num_group = seqlens.size(0);

  auto options = x.options();
  auto y = torch::empty({total_tokens, n}, options.dtype(torch::kBFloat16));

  auto *y_ptr = y.mutable_data_ptr();
  const auto *x_ptr = x.const_data_ptr();
  const auto *weight_ptr = weight.const_data_ptr();
  const auto *y_scale_ptr = y_scale.const_data_ptr();
  const auto *row_indices_ptr = row_indices.const_data_ptr();
  const auto *seqlens_ptr = seqlens.const_data_ptr();
  const auto *cu_seqlens_ptr = cu_seqlens.const_data_ptr();
  auto *tiles_ptr = tiles.mutable_data_ptr();
  auto *cu_tiles_ptr = cu_tiles.mutable_data_ptr();

  torch::Tensor task_map;
  void *task_map_ptr = nullptr;
  int task_map_len = 0;
  int num_seq_per_group_avg = (num_group > 0) ? (total_tokens / num_group) : 0;
  int tile_m = pick_tile_m(num_seq_per_group_avg);
  if (use_task_map) {
    task_map_len = compute_task_map_len(total_tokens, num_group, n, tile_m);
    task_map = torch::empty({task_map_len, 4}, options.dtype(torch::kInt32));
    task_map_ptr = task_map.mutable_data_ptr();
    cudaMemsetAsync(task_map_ptr, 0xFF, task_map_len * 4 * sizeof(int), stream);
    int num_tile_n = (n + kTileN - 1) / kTileN;
    launch_build_task_map(task_map_ptr, cu_tiles_ptr, tiles_ptr, num_group, num_tile_n,
                          /*use_pdl=*/false, stream);
  }

  group_gemm_fp8_scatter_async(y_ptr, x_ptr, weight_ptr, y_scale_ptr, row_indices_ptr, seqlens_ptr,
                               cu_seqlens_ptr, tiles_ptr, cu_tiles_ptr, task_map_ptr, task_map_len,
                               total_tokens, n, k, num_group, num_seq_per_group_avg,
                               /*use_pdl=*/false, stream);

  return y;
}

torch::Tensor group_gemm_mxfp8_k32_entry_impl(
    const torch::Tensor &x, const torch::Tensor &x_scale, const torch::Tensor &weight,
    const torch::Tensor &weight_scale, const torch::Tensor &seqlens,
    const torch::Tensor &cu_seqlens, std::optional<torch::Tensor> output, bool approximate) {
  TORCH_CHECK(x.is_cuda() && x_scale.is_cuda() && weight.is_cuda() && weight_scale.is_cuda(),
              "x, x_scale, weight, and weight_scale must be CUDA tensors");
  TORCH_CHECK(seqlens.is_cuda() && cu_seqlens.is_cuda(),
              "seqlens and cu_seqlens must be CUDA tensors");
  TORCH_CHECK(x.device() == weight.device() && x.device() == x_scale.device() &&
                  x.device() == weight_scale.device() && x.device() == seqlens.device() &&
                  x.device() == cu_seqlens.device(),
              "all tensors must be on the same CUDA device");
  TORCH_CHECK(x.is_contiguous() && x_scale.is_contiguous() && weight.is_contiguous() &&
                  weight_scale.is_contiguous() && seqlens.is_contiguous() &&
                  cu_seqlens.is_contiguous(),
              "all tensors must be contiguous");
  TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn, "x must be float8_e4m3fn");
  TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn, "weight must be float8_e4m3fn");
  TORCH_CHECK(x_scale.scalar_type() == at::kByte, "x_scale must be uint8");
  TORCH_CHECK(weight_scale.scalar_type() == at::kByte, "weight_scale must be uint8");
  TORCH_CHECK(seqlens.scalar_type() == at::kInt, "seqlens must be int32");
  TORCH_CHECK(cu_seqlens.scalar_type() == at::kInt, "cu_seqlens must be int32");
  TORCH_CHECK(x.dim() == 2, "x must be [R, K]");
  TORCH_CHECK(x_scale.dim() == 2, "x_scale must be [R, K/32]");
  TORCH_CHECK(weight.dim() == 3, "weight must be [E, N, K]");
  TORCH_CHECK(weight_scale.dim() == 3, "weight_scale must be [E, N, K/32]");
  TORCH_CHECK(seqlens.dim() == 1, "seqlens must be [E]");
  TORCH_CHECK(cu_seqlens.dim() == 1, "cu_seqlens must be [E+1]");

  auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
  int total_tokens = x.size(0);
  int k = x.size(1);
  int num_group = weight.size(0);
  int n = weight.size(1);
  TORCH_CHECK(weight.size(2) == k, "weight K dimension must match x");
  TORCH_CHECK(x_scale.size(0) == total_tokens && x_scale.size(1) == k / 32,
              "x_scale shape must be [R, K/32]");
  TORCH_CHECK(weight_scale.size(0) == num_group && weight_scale.size(1) == n &&
                  weight_scale.size(2) == k / 32,
              "weight_scale shape must be [E, N, K/32]");
  TORCH_CHECK(seqlens.size(0) == num_group, "seqlens shape must be [E]");
  TORCH_CHECK(cu_seqlens.size(0) == num_group + 1, "cu_seqlens shape must be [E+1]");
  TORCH_CHECK(num_group >= 1 && num_group <= 512, "E must be in [1, 512]");
  TORCH_CHECK((n == 384 && k == 6144) || (n == 6144 && k == 192),
              "group_gemm_mxfp8_k32 only supports Gate (N,K)=(384,6144) "
              "or Down (N,K)=(6144,192)");
  TORCH_CHECK(n % 64 == 0, "N must be a multiple of 64");
  TORCH_CHECK(k % 32 == 0, "K must be a multiple of 32");
  TORCH_CHECK(x.get_device() >= 0, "x must be on CUDA");
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, x.get_device());
  TORCH_CHECK(prop.major == 9, "group_gemm_mxfp8_k32 requires SM90");

  torch::Tensor y;
  if (output.has_value()) {
    y = output.value();
    TORCH_CHECK(y.is_cuda() && y.device() == x.device(), "output must be on same CUDA device");
    TORCH_CHECK(y.is_contiguous(), "output must be contiguous");
    TORCH_CHECK(y.scalar_type() == at::kBFloat16, "output must be bfloat16");
    TORCH_CHECK(y.dim() == 2 && y.size(0) == total_tokens && y.size(1) == n,
                "output shape must be [R, N]");
  } else {
    y = torch::empty({total_tokens, n}, x.options().dtype(torch::kBFloat16));
  }
  if (total_tokens == 0) {
    return y;
  }

  int num_seq_per_group_avg = (num_group > 0) ? (total_tokens / num_group) : 0;
  if (approximate) {
    group_gemm_mxfp8_k32_candidate_async(
        y.mutable_data_ptr(), x.const_data_ptr(), x_scale.const_data_ptr(), weight.const_data_ptr(),
        weight_scale.const_data_ptr(), seqlens.const_data_ptr(), cu_seqlens.const_data_ptr(),
        total_tokens, n, k, num_group, num_seq_per_group_avg, stream);
  } else {
    group_gemm_mxfp8_k32_async(
        y.mutable_data_ptr(), x.const_data_ptr(), x_scale.const_data_ptr(), weight.const_data_ptr(),
        weight_scale.const_data_ptr(), seqlens.const_data_ptr(), cu_seqlens.const_data_ptr(),
        total_tokens, n, k, num_group, num_seq_per_group_avg, stream);
  }
  return y;
}

torch::Tensor group_gemm_mxfp8_k32_entry(
    const torch::Tensor &x, const torch::Tensor &x_scale, const torch::Tensor &weight,
    const torch::Tensor &weight_scale, const torch::Tensor &seqlens,
    const torch::Tensor &cu_seqlens, std::optional<torch::Tensor> output) {
  return group_gemm_mxfp8_k32_entry_impl(x, x_scale, weight, weight_scale, seqlens, cu_seqlens,
                                         output, /*approximate=*/false);
}

torch::Tensor group_gemm_mxfp8_k32_candidate_entry(
    const torch::Tensor &x, const torch::Tensor &x_scale, const torch::Tensor &weight,
    const torch::Tensor &weight_scale, const torch::Tensor &seqlens,
    const torch::Tensor &cu_seqlens, std::optional<torch::Tensor> output) {
  return group_gemm_mxfp8_k32_entry_impl(x, x_scale, weight, weight_scale, seqlens, cu_seqlens,
                                         output, /*approximate=*/true);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
build_mxfp8_k32_moe_routing_cache_entry(const torch::Tensor &topk_ids, int64_t num_experts) {
  TORCH_CHECK(topk_ids.is_cuda(), "topk_ids must be a CUDA tensor");
  TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt, "topk_ids must be int32");
  TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be [M, topk]");
  TORCH_CHECK(num_experts > 0 && num_experts <= 512, "num_experts must be in [1, 512]");

  auto stream = at::cuda::getCurrentCUDAStream(topk_ids.get_device());
  const int num_seq = topk_ids.size(0);
  const int num_topk = topk_ids.size(1);
  const int total_topk = num_seq * num_topk;
  const int num_seq_per_group_avg = total_topk / static_cast<int>(num_experts);
  auto options = topk_ids.options();

  torch::Tensor row_indices = torch::empty({total_topk}, options.dtype(torch::kInt32));
  torch::Tensor topk_pos = torch::empty({num_seq, num_topk}, options.dtype(torch::kInt32));
  torch::Tensor seqlens = torch::zeros({num_experts}, options.dtype(torch::kInt32));
  torch::Tensor cu_seqlens = torch::empty({num_experts + 1}, options.dtype(torch::kInt32));
  torch::Tensor tiles = torch::empty({num_experts}, options.dtype(torch::kInt32));
  torch::Tensor cu_tiles = torch::empty({num_experts + 1}, options.dtype(torch::kInt32));

  hpc::fuse_moe_cp_async::count_and_build_indices_async(
      topk_ids.const_data_ptr(), row_indices.mutable_data_ptr(), topk_pos.mutable_data_ptr(),
      seqlens.mutable_data_ptr(), cu_seqlens.mutable_data_ptr(), tiles.mutable_data_ptr(),
      cu_tiles.mutable_data_ptr(), nullptr, nullptr, 0, 0, 0, 0, num_seq, num_topk,
      static_cast<int>(num_experts), 0, num_seq_per_group_avg, stream);

  return std::make_tuple(row_indices, topk_pos, seqlens, cu_seqlens);
}

torch::Tensor fuse_moe_mxfp8_k32_candidate_entry(
    const torch::Tensor &hidden_q, const torch::Tensor &hidden_scale,
    const torch::Tensor &gate_up_weight, const torch::Tensor &gate_up_weight_scale,
    const torch::Tensor &down_weight, const torch::Tensor &down_weight_scale,
    const torch::Tensor &row_indices, const torch::Tensor &topk_pos, const torch::Tensor &seqlens,
    const torch::Tensor &cu_seqlens, const torch::Tensor &topk_weights,
    std::optional<torch::Tensor> output, std::optional<torch::Tensor> grouped_hidden,
    std::optional<torch::Tensor> grouped_hidden_scale, std::optional<torch::Tensor> gate_output,
    std::optional<torch::Tensor> activated_output, std::optional<torch::Tensor> activated_scale,
    std::optional<torch::Tensor> down_output, double activation_clamp, double alpha, double beta) {
  TORCH_CHECK(hidden_q.is_cuda() && hidden_scale.is_cuda() && gate_up_weight.is_cuda() &&
                  gate_up_weight_scale.is_cuda() && down_weight.is_cuda() &&
                  down_weight_scale.is_cuda() && row_indices.is_cuda() && topk_pos.is_cuda() &&
                  seqlens.is_cuda() && cu_seqlens.is_cuda() && topk_weights.is_cuda(),
              "all inputs must be CUDA tensors");
  TORCH_CHECK(hidden_q.is_contiguous() && hidden_scale.is_contiguous() &&
                  gate_up_weight.is_contiguous() && gate_up_weight_scale.is_contiguous() &&
                  down_weight.is_contiguous() && down_weight_scale.is_contiguous() &&
                  row_indices.is_contiguous() && topk_pos.is_contiguous() &&
                  seqlens.is_contiguous() && cu_seqlens.is_contiguous() &&
                  topk_weights.is_contiguous(),
              "all inputs must be contiguous");
  TORCH_CHECK(hidden_q.scalar_type() == at::kFloat8_e4m3fn, "hidden_q must be float8_e4m3fn");
  TORCH_CHECK(gate_up_weight.scalar_type() == at::kFloat8_e4m3fn,
              "gate_up_weight must be float8_e4m3fn");
  TORCH_CHECK(down_weight.scalar_type() == at::kFloat8_e4m3fn,
              "down_weight must be float8_e4m3fn");
  TORCH_CHECK(hidden_scale.scalar_type() == at::kByte, "hidden_scale must be uint8");
  TORCH_CHECK(gate_up_weight_scale.scalar_type() == at::kByte,
              "gate_up_weight_scale must be uint8");
  TORCH_CHECK(down_weight_scale.scalar_type() == at::kByte, "down_weight_scale must be uint8");
  TORCH_CHECK(row_indices.scalar_type() == at::kInt && topk_pos.scalar_type() == at::kInt &&
                  seqlens.scalar_type() == at::kInt && cu_seqlens.scalar_type() == at::kInt,
              "routing tensors must be int32");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat, "topk_weights must be float32");

  const int num_tokens = hidden_q.size(0);
  const int hidden = hidden_q.size(1);
  const int total_routed = row_indices.size(0);
  const int num_experts = gate_up_weight.size(0);
  const int gate_n = gate_up_weight.size(1);
  TORCH_CHECK(hidden == 6144 && gate_n == 384, "only MiniMax-M3 TP16 Gate shape is supported");
  TORCH_CHECK(hidden_scale.size(0) == num_tokens && hidden_scale.size(1) == hidden / 32,
              "hidden_scale shape must be [M, K/32]");
  TORCH_CHECK(gate_up_weight.size(2) == hidden, "gate_up_weight K mismatch");
  TORCH_CHECK(gate_up_weight_scale.sizes() ==
                  at::IntArrayRef({num_experts, gate_n, hidden / 32}),
              "gate_up_weight_scale shape mismatch");
  TORCH_CHECK(down_weight.size(0) == num_experts && down_weight.size(1) == hidden &&
                  down_weight.size(2) == gate_n / 2,
              "down_weight shape mismatch");
  TORCH_CHECK(down_weight_scale.sizes() ==
                  at::IntArrayRef({num_experts, hidden, (gate_n / 2) / 32}),
              "down_weight_scale shape mismatch");
  TORCH_CHECK(topk_pos.sizes() == topk_weights.sizes(), "topk_pos/topk_weights shape mismatch");
  TORCH_CHECK(topk_pos.size(0) == num_tokens, "topk_pos token dimension mismatch");
  TORCH_CHECK(seqlens.size(0) == num_experts && cu_seqlens.size(0) == num_experts + 1,
              "seqlens/cu_seqlens shape mismatch");

  auto stream = at::cuda::getCurrentCUDAStream(hidden_q.get_device());
  auto fp8_options = hidden_q.options();
  auto bf16_options = hidden_q.options().dtype(torch::kBFloat16);
  auto u8_options = hidden_q.options().dtype(torch::kUInt8);

  torch::Tensor grouped_hidden_tensor =
      grouped_hidden.has_value() ? grouped_hidden.value()
                                 : torch::empty({total_routed, hidden}, fp8_options);
  torch::Tensor grouped_hidden_scale_tensor =
      grouped_hidden_scale.has_value()
          ? grouped_hidden_scale.value()
          : torch::empty({total_routed, hidden / 32}, u8_options);
  torch::Tensor gate_output_tensor =
      gate_output.has_value() ? gate_output.value() : torch::empty({total_routed, gate_n}, bf16_options);
  torch::Tensor activated_output_tensor =
      activated_output.has_value() ? activated_output.value()
                                   : torch::empty({total_routed, gate_n / 2}, fp8_options);
  torch::Tensor activated_scale_tensor =
      activated_scale.has_value() ? activated_scale.value()
                                  : torch::empty({total_routed, (gate_n / 2) / 32}, u8_options);
  torch::Tensor down_output_tensor =
      down_output.has_value() ? down_output.value() : torch::empty({total_routed, hidden}, bf16_options);
  torch::Tensor output_tensor =
      output.has_value() ? output.value() : torch::empty({num_tokens, hidden}, bf16_options);

  TORCH_CHECK(grouped_hidden_tensor.sizes() == at::IntArrayRef({total_routed, hidden}),
              "grouped_hidden shape mismatch");
  TORCH_CHECK(grouped_hidden_scale_tensor.sizes() ==
                  at::IntArrayRef({total_routed, hidden / 32}),
              "grouped_hidden_scale shape mismatch");
  TORCH_CHECK(gate_output_tensor.sizes() == at::IntArrayRef({total_routed, gate_n}),
              "gate_output shape mismatch");
  TORCH_CHECK(activated_output_tensor.sizes() == at::IntArrayRef({total_routed, gate_n / 2}),
              "activated_output shape mismatch");
  TORCH_CHECK(activated_scale_tensor.sizes() ==
                  at::IntArrayRef({total_routed, (gate_n / 2) / 32}),
              "activated_scale shape mismatch");
  TORCH_CHECK(down_output_tensor.sizes() == at::IntArrayRef({total_routed, hidden}),
              "down_output shape mismatch");
  TORCH_CHECK(output_tensor.sizes() == at::IntArrayRef({num_tokens, hidden}),
              "output shape mismatch");
  TORCH_CHECK(grouped_hidden_tensor.scalar_type() == at::kFloat8_e4m3fn &&
                  activated_output_tensor.scalar_type() == at::kFloat8_e4m3fn,
              "fp8 buffers must be float8_e4m3fn");
  TORCH_CHECK(grouped_hidden_scale_tensor.scalar_type() == at::kByte &&
                  activated_scale_tensor.scalar_type() == at::kByte,
              "scale buffers must be uint8");
  TORCH_CHECK(gate_output_tensor.scalar_type() == at::kBFloat16 &&
                  down_output_tensor.scalar_type() == at::kBFloat16 &&
                  output_tensor.scalar_type() == at::kBFloat16,
              "bf16 buffers must be bfloat16");

  gather_mxfp8_k32_inputs_async(
      grouped_hidden_tensor.mutable_data_ptr(), grouped_hidden_scale_tensor.mutable_data_ptr(),
      hidden_q.const_data_ptr(), hidden_scale.const_data_ptr(), row_indices.const_data_ptr(),
      total_routed, hidden, hidden / 32, stream);

  const int avg = num_experts > 0 ? total_routed / num_experts : 0;
  group_gemm_mxfp8_k32_candidate_async(
      gate_output_tensor.mutable_data_ptr(), grouped_hidden_tensor.const_data_ptr(),
      grouped_hidden_scale_tensor.const_data_ptr(), gate_up_weight.const_data_ptr(),
      gate_up_weight_scale.const_data_ptr(), seqlens.const_data_ptr(), cu_seqlens.const_data_ptr(),
      total_routed, gate_n, hidden, num_experts, avg, stream);

  hpc::activation::swigluoai_mxfp8_k32_quant_async(
      reinterpret_cast<__nv_fp8_e4m3 *>(activated_output_tensor.mutable_data_ptr()),
      activated_scale_tensor.mutable_data_ptr<uint8_t>(),
      reinterpret_cast<const __nv_bfloat16 *>(gate_output_tensor.const_data_ptr()), total_routed,
      gate_n / 2, static_cast<float>(activation_clamp), static_cast<float>(alpha),
      static_cast<float>(beta), stream);

  group_gemm_mxfp8_k32_candidate_async(
      down_output_tensor.mutable_data_ptr(), activated_output_tensor.const_data_ptr(),
      activated_scale_tensor.const_data_ptr(), down_weight.const_data_ptr(),
      down_weight_scale.const_data_ptr(), seqlens.const_data_ptr(), cu_seqlens.const_data_ptr(),
      total_routed, hidden, gate_n / 2, num_experts, avg, stream);

  hpc::fuse_moe::reduce_async(output_tensor.mutable_data_ptr(), down_output_tensor.const_data_ptr(),
                              topk_pos.const_data_ptr(), topk_weights.const_data_ptr(), nullptr,
                              total_routed, num_tokens, hidden, topk_pos.size(1), false, stream);
  return output_tensor;
}

torch::Tensor fuse_moe_mxfp8_k32_bf16_candidate_impl(
    const torch::Tensor &hidden, const torch::Tensor &gate_up_weight,
    const torch::Tensor &gate_up_weight_scale, const torch::Tensor &down_weight,
    const torch::Tensor &down_weight_scale, const torch::Tensor &topk_ids,
    const torch::Tensor &topk_weights, std::optional<torch::Tensor> output,
    std::optional<torch::Tensor> row_indices, std::optional<torch::Tensor> topk_pos,
    std::optional<torch::Tensor> seqlens, std::optional<torch::Tensor> cu_seqlens,
    std::optional<torch::Tensor> grouped_hidden, std::optional<torch::Tensor> grouped_hidden_scale,
    std::optional<torch::Tensor> gate_output, std::optional<torch::Tensor> activated_output,
    std::optional<torch::Tensor> activated_scale, std::optional<torch::Tensor> down_output,
    double activation_clamp, double alpha, double beta) {
  TORCH_CHECK(hidden.is_cuda() && gate_up_weight.is_cuda() && gate_up_weight_scale.is_cuda() &&
                  down_weight.is_cuda() && down_weight_scale.is_cuda() && topk_ids.is_cuda() &&
                  topk_weights.is_cuda(),
              "all inputs must be CUDA tensors");
  TORCH_CHECK(hidden.is_contiguous() && gate_up_weight.is_contiguous() &&
                  gate_up_weight_scale.is_contiguous() && down_weight.is_contiguous() &&
                  down_weight_scale.is_contiguous() && topk_ids.is_contiguous() &&
                  topk_weights.is_contiguous(),
              "all inputs must be contiguous");
  TORCH_CHECK(hidden.scalar_type() == at::kBFloat16, "hidden must be bfloat16");
  TORCH_CHECK(gate_up_weight.scalar_type() == at::kFloat8_e4m3fn,
              "gate_up_weight must be float8_e4m3fn");
  TORCH_CHECK(down_weight.scalar_type() == at::kFloat8_e4m3fn,
              "down_weight must be float8_e4m3fn");
  TORCH_CHECK(gate_up_weight_scale.scalar_type() == at::kByte,
              "gate_up_weight_scale must be uint8");
  TORCH_CHECK(down_weight_scale.scalar_type() == at::kByte, "down_weight_scale must be uint8");
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt, "topk_ids must be int32");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat, "topk_weights must be float32");
  TORCH_CHECK(hidden.dim() == 2 && topk_ids.dim() == 2, "hidden and topk_ids must be 2D");

  const int num_tokens = hidden.size(0);
  const int hidden_dim = hidden.size(1);
  const int num_topk = topk_ids.size(1);
  const int total_routed = num_tokens * num_topk;
  const int num_experts = gate_up_weight.size(0);
  const int gate_n = gate_up_weight.size(1);
  TORCH_CHECK(hidden_dim == 6144 && gate_n == 384,
              "only MiniMax-M3 TP16 Gate shape is supported");
  TORCH_CHECK(topk_ids.size(0) == num_tokens && topk_weights.sizes() == topk_ids.sizes(),
              "topk tensor shape mismatch");
  TORCH_CHECK(num_topk > 0 && num_topk <= 4, "MiniMax-M3 BF16 fused path requires topk in (0, 4]");
  TORCH_CHECK(gate_up_weight.size(2) == hidden_dim, "gate_up_weight K mismatch");
  TORCH_CHECK(gate_up_weight_scale.sizes() ==
                  at::IntArrayRef({num_experts, gate_n, hidden_dim / 32}),
              "gate_up_weight_scale shape mismatch");
  TORCH_CHECK(down_weight.size(0) == num_experts && down_weight.size(1) == hidden_dim &&
                  down_weight.size(2) == gate_n / 2,
              "down_weight shape mismatch");
  TORCH_CHECK(down_weight_scale.sizes() ==
                  at::IntArrayRef({num_experts, hidden_dim, (gate_n / 2) / 32}),
              "down_weight_scale shape mismatch");
  TORCH_CHECK(num_experts > 0 && num_experts <= 512, "num_experts must be in [1, 512]");

  auto stream = at::cuda::getCurrentCUDAStream(hidden.get_device());
  auto fp8_options = hidden.options().dtype(torch::kFloat8_e4m3fn);
  auto bf16_options = hidden.options();
  auto u8_options = hidden.options().dtype(torch::kUInt8);
  auto int_options = hidden.options().dtype(torch::kInt32);

  torch::Tensor row_indices_tensor =
      row_indices.has_value() ? row_indices.value() : torch::empty({total_routed}, int_options);
  torch::Tensor topk_pos_tensor =
      topk_pos.has_value() ? topk_pos.value() : torch::empty({num_tokens, num_topk}, int_options);
  torch::Tensor seqlens_tensor =
      seqlens.has_value() ? seqlens.value() : torch::zeros({num_experts}, int_options);
  torch::Tensor cu_seqlens_tensor =
      cu_seqlens.has_value() ? cu_seqlens.value() : torch::empty({num_experts + 1}, int_options);
  torch::Tensor tiles = torch::empty({num_experts}, int_options);
  torch::Tensor cu_tiles = torch::empty({num_experts + 1}, int_options);

  TORCH_CHECK(row_indices_tensor.sizes() == at::IntArrayRef({total_routed}),
              "row_indices shape mismatch");
  TORCH_CHECK(topk_pos_tensor.sizes() == at::IntArrayRef({num_tokens, num_topk}),
              "topk_pos shape mismatch");
  TORCH_CHECK(seqlens_tensor.sizes() == at::IntArrayRef({num_experts}),
              "seqlens shape mismatch");
  TORCH_CHECK(cu_seqlens_tensor.sizes() == at::IntArrayRef({num_experts + 1}),
              "cu_seqlens shape mismatch");
  TORCH_CHECK(row_indices_tensor.scalar_type() == at::kInt &&
                  topk_pos_tensor.scalar_type() == at::kInt &&
                  seqlens_tensor.scalar_type() == at::kInt &&
                  cu_seqlens_tensor.scalar_type() == at::kInt,
              "routing workspace tensors must be int32");
  TORCH_CHECK(row_indices_tensor.is_contiguous() && topk_pos_tensor.is_contiguous() &&
                  seqlens_tensor.is_contiguous() && cu_seqlens_tensor.is_contiguous(),
              "routing workspace tensors must be contiguous");

  torch::Tensor grouped_hidden_tensor =
      grouped_hidden.has_value() ? grouped_hidden.value()
                                 : torch::empty({total_routed, hidden_dim}, fp8_options);
  torch::Tensor grouped_hidden_scale_tensor =
      grouped_hidden_scale.has_value()
          ? grouped_hidden_scale.value()
          : torch::empty({total_routed, hidden_dim / 32}, u8_options);
  torch::Tensor gate_output_tensor =
      gate_output.has_value() ? gate_output.value()
                              : torch::empty({total_routed, gate_n}, bf16_options);
  torch::Tensor activated_output_tensor =
      activated_output.has_value() ? activated_output.value()
                                   : torch::empty({total_routed, gate_n / 2}, fp8_options);
  torch::Tensor activated_scale_tensor =
      activated_scale.has_value()
          ? activated_scale.value()
          : torch::empty({total_routed, (gate_n / 2) / 32}, u8_options);
  torch::Tensor down_output_tensor =
      down_output.has_value() ? down_output.value()
                              : torch::empty({total_routed, hidden_dim}, bf16_options);
  torch::Tensor output_tensor =
      output.has_value() ? output.value() : torch::empty({num_tokens, hidden_dim}, bf16_options);

  TORCH_CHECK(grouped_hidden_tensor.sizes() == at::IntArrayRef({total_routed, hidden_dim}),
              "grouped_hidden shape mismatch");
  TORCH_CHECK(grouped_hidden_scale_tensor.sizes() ==
                  at::IntArrayRef({total_routed, hidden_dim / 32}),
              "grouped_hidden_scale shape mismatch");
  TORCH_CHECK(gate_output_tensor.sizes() == at::IntArrayRef({total_routed, gate_n}),
              "gate_output shape mismatch");
  TORCH_CHECK(activated_output_tensor.sizes() == at::IntArrayRef({total_routed, gate_n / 2}),
              "activated_output shape mismatch");
  TORCH_CHECK(activated_scale_tensor.sizes() ==
                  at::IntArrayRef({total_routed, (gate_n / 2) / 32}),
              "activated_scale shape mismatch");
  TORCH_CHECK(down_output_tensor.sizes() == at::IntArrayRef({total_routed, hidden_dim}),
              "down_output shape mismatch");
  TORCH_CHECK(output_tensor.sizes() == at::IntArrayRef({num_tokens, hidden_dim}),
              "output shape mismatch");
  TORCH_CHECK(grouped_hidden_tensor.scalar_type() == at::kFloat8_e4m3fn &&
                  activated_output_tensor.scalar_type() == at::kFloat8_e4m3fn,
              "fp8 buffers must be float8_e4m3fn");
  TORCH_CHECK(grouped_hidden_scale_tensor.scalar_type() == at::kByte &&
                  activated_scale_tensor.scalar_type() == at::kByte,
              "scale buffers must be uint8");
  TORCH_CHECK(gate_output_tensor.scalar_type() == at::kBFloat16 &&
                  down_output_tensor.scalar_type() == at::kBFloat16 &&
                  output_tensor.scalar_type() == at::kBFloat16,
              "bf16 buffers must be bfloat16");

  C10_CUDA_CHECK(cudaMemsetAsync(seqlens_tensor.mutable_data_ptr(), 0,
                                 num_experts * sizeof(int), stream));
  const int num_seq_per_group_avg = total_routed / num_experts;
  hpc::fuse_moe_cp_async::count_and_build_indices_async(
      topk_ids.const_data_ptr(), row_indices_tensor.mutable_data_ptr(),
      topk_pos_tensor.mutable_data_ptr(), seqlens_tensor.mutable_data_ptr(),
      cu_seqlens_tensor.mutable_data_ptr(), tiles.mutable_data_ptr(), cu_tiles.mutable_data_ptr(),
      nullptr, nullptr, 0, 0, 0, 0, num_tokens, num_topk, num_experts, 0,
      num_seq_per_group_avg, stream);

  quantize_scatter_mxfp8_k32_inputs_async(
      grouped_hidden_tensor.mutable_data_ptr(), grouped_hidden_scale_tensor.mutable_data_ptr(),
      hidden.const_data_ptr(), topk_pos_tensor.const_data_ptr(), num_tokens, num_topk, hidden_dim,
      stream);

  const int avg = num_experts > 0 ? total_routed / num_experts : 0;
  group_gemm_mxfp8_k32_candidate_async(
      gate_output_tensor.mutable_data_ptr(), grouped_hidden_tensor.const_data_ptr(),
      grouped_hidden_scale_tensor.const_data_ptr(), gate_up_weight.const_data_ptr(),
      gate_up_weight_scale.const_data_ptr(), seqlens_tensor.const_data_ptr(),
      cu_seqlens_tensor.const_data_ptr(), total_routed, gate_n, hidden_dim, num_experts, avg,
      stream);

  hpc::activation::swigluoai_mxfp8_k32_quant_async(
      reinterpret_cast<__nv_fp8_e4m3 *>(activated_output_tensor.mutable_data_ptr()),
      activated_scale_tensor.mutable_data_ptr<uint8_t>(),
      reinterpret_cast<const __nv_bfloat16 *>(gate_output_tensor.const_data_ptr()),
      total_routed, gate_n / 2, static_cast<float>(activation_clamp), static_cast<float>(alpha),
      static_cast<float>(beta), stream);

  group_gemm_mxfp8_k32_candidate_async(
      down_output_tensor.mutable_data_ptr(), activated_output_tensor.const_data_ptr(),
      activated_scale_tensor.const_data_ptr(), down_weight.const_data_ptr(),
      down_weight_scale.const_data_ptr(), seqlens_tensor.const_data_ptr(),
      cu_seqlens_tensor.const_data_ptr(), total_routed, hidden_dim, gate_n / 2, num_experts, avg,
      stream);

  hpc::fuse_moe::reduce_async(output_tensor.mutable_data_ptr(), down_output_tensor.const_data_ptr(),
                              topk_pos_tensor.const_data_ptr(), topk_weights.const_data_ptr(),
                              nullptr, total_routed, num_tokens, hidden_dim, num_topk, false,
                              stream);
  return output_tensor;
}

torch::Tensor fuse_moe_mxfp8_k32_bf16_candidate_entry(
    const torch::Tensor &hidden, const torch::Tensor &gate_up_weight,
    const torch::Tensor &gate_up_weight_scale, const torch::Tensor &down_weight,
    const torch::Tensor &down_weight_scale, const torch::Tensor &topk_ids,
    const torch::Tensor &topk_weights, std::optional<torch::Tensor> output,
    std::optional<torch::Tensor> row_indices, std::optional<torch::Tensor> topk_pos,
    std::optional<torch::Tensor> seqlens, std::optional<torch::Tensor> cu_seqlens,
    std::optional<torch::Tensor> grouped_hidden, std::optional<torch::Tensor> grouped_hidden_scale,
    std::optional<torch::Tensor> gate_output, std::optional<torch::Tensor> activated_output,
    std::optional<torch::Tensor> activated_scale, std::optional<torch::Tensor> down_output,
    double activation_clamp, double alpha, double beta) {
  TORCH_CHECK(
      !output.has_value() && !row_indices.has_value() && !topk_pos.has_value() &&
          !seqlens.has_value() && !cu_seqlens.has_value() && !grouped_hidden.has_value() &&
          !grouped_hidden_scale.has_value() && !gate_output.has_value() &&
          !activated_output.has_value() && !activated_scale.has_value() && !down_output.has_value(),
      "fuse_moe_mxfp8_k32_bf16_candidate is functional; use "
      "fuse_moe_mxfp8_k32_bf16_candidate_out for supplied output or workspaces");
  return fuse_moe_mxfp8_k32_bf16_candidate_impl(
      hidden, gate_up_weight, gate_up_weight_scale, down_weight, down_weight_scale, topk_ids,
      topk_weights, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
      std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
      activation_clamp, alpha, beta);
}

void fuse_moe_mxfp8_k32_bf16_candidate_out_entry(
    const torch::Tensor &hidden, const torch::Tensor &gate_up_weight,
    const torch::Tensor &gate_up_weight_scale, const torch::Tensor &down_weight,
    const torch::Tensor &down_weight_scale, const torch::Tensor &topk_ids,
    const torch::Tensor &topk_weights, const torch::Tensor &output,
    std::optional<torch::Tensor> row_indices, std::optional<torch::Tensor> topk_pos,
    std::optional<torch::Tensor> seqlens, std::optional<torch::Tensor> cu_seqlens,
    std::optional<torch::Tensor> grouped_hidden, std::optional<torch::Tensor> grouped_hidden_scale,
    std::optional<torch::Tensor> gate_output, std::optional<torch::Tensor> activated_output,
    std::optional<torch::Tensor> activated_scale, std::optional<torch::Tensor> down_output,
    double activation_clamp, double alpha, double beta) {
  (void)fuse_moe_mxfp8_k32_bf16_candidate_impl(
      hidden, gate_up_weight, gate_up_weight_scale, down_weight, down_weight_scale, topk_ids,
      topk_weights, output, row_indices, topk_pos, seqlens, cu_seqlens, grouped_hidden,
      grouped_hidden_scale, gate_output, activated_output, activated_scale, down_output,
      activation_clamp, alpha, beta);
}

}  // namespace group_gemm_cp_async
}  // namespace hpc

TORCH_LIBRARY_FRAGMENT(hpc, m) {
  m.def(
      "group_gemm_fp8_cp_async(Tensor x, Tensor weight, Tensor y_scale, Tensor seqlens, Tensor "
      "cu_seqlens, Tensor tiles, "
      "Tensor cu_tiles, bool use_task_map=False) -> "
      "(Tensor)");
  m.impl("group_gemm_fp8_cp_async", torch::kCUDA, &hpc::group_gemm_cp_async::group_gemm_fp8_entry);

  m.def(
      "group_gemm_fp8_scatter_cp_async(Tensor x, Tensor weight, Tensor y_scale, Tensor "
      "row_indices, Tensor seqlens, Tensor cu_seqlens, Tensor tiles, "
      "Tensor cu_tiles, bool use_task_map=False) -> "
      "(Tensor)");
  m.impl("group_gemm_fp8_scatter_cp_async", torch::kCUDA,
         &hpc::group_gemm_cp_async::group_gemm_fp8_scatter_entry);

  m.def(
      "group_gemm_mxfp8_k32(Tensor x, Tensor x_scale, Tensor weight, Tensor weight_scale, "
      "Tensor seqlens, Tensor cu_seqlens, Tensor? output=None) -> (Tensor)");
  m.impl("group_gemm_mxfp8_k32", torch::kCUDA,
         &hpc::group_gemm_cp_async::group_gemm_mxfp8_k32_entry);

  m.def(
      "group_gemm_mxfp8_k32_candidate(Tensor x, Tensor x_scale, Tensor weight, Tensor "
      "weight_scale, Tensor seqlens, Tensor cu_seqlens, Tensor? output=None) -> (Tensor)");
  m.impl("group_gemm_mxfp8_k32_candidate", torch::kCUDA,
         &hpc::group_gemm_cp_async::group_gemm_mxfp8_k32_candidate_entry);

  m.def(
      "build_mxfp8_k32_moe_routing_cache(Tensor topk_ids, int num_experts) -> "
      "(Tensor, Tensor, Tensor, Tensor)");
  m.impl("build_mxfp8_k32_moe_routing_cache", torch::kCUDA,
         &hpc::group_gemm_cp_async::build_mxfp8_k32_moe_routing_cache_entry);

  m.def(
      "fuse_moe_mxfp8_k32_candidate(Tensor hidden_q, Tensor hidden_scale, Tensor "
      "gate_up_weight, Tensor gate_up_weight_scale, Tensor down_weight, Tensor "
      "down_weight_scale, Tensor row_indices, Tensor topk_pos, Tensor seqlens, Tensor "
      "cu_seqlens, Tensor topk_weights, Tensor? output=None, Tensor? grouped_hidden=None, "
      "Tensor? grouped_hidden_scale=None, Tensor? gate_output=None, Tensor? "
      "activated_output=None, Tensor? activated_scale=None, Tensor? down_output=None, "
      "float activation_clamp=7., float alpha=1.702, float beta=1.) -> (Tensor)");
  m.impl("fuse_moe_mxfp8_k32_candidate", torch::kCUDA,
         &hpc::group_gemm_cp_async::fuse_moe_mxfp8_k32_candidate_entry);

  m.def(
      "fuse_moe_mxfp8_k32_bf16_candidate(Tensor hidden, Tensor gate_up_weight, Tensor "
      "gate_up_weight_scale, Tensor down_weight, Tensor down_weight_scale, Tensor topk_ids, "
      "Tensor topk_weights, Tensor? output=None, Tensor? row_indices=None, Tensor? "
      "topk_pos=None, Tensor? seqlens=None, Tensor? cu_seqlens=None, Tensor? "
      "grouped_hidden=None, Tensor? grouped_hidden_scale=None, Tensor? gate_output=None, "
      "Tensor? activated_output=None, Tensor? activated_scale=None, Tensor? down_output=None, "
      "float activation_clamp=7., float alpha=1.702, float beta=1.) -> (Tensor)");
  m.impl("fuse_moe_mxfp8_k32_bf16_candidate", torch::kCUDA,
         &hpc::group_gemm_cp_async::fuse_moe_mxfp8_k32_bf16_candidate_entry);

  m.def(
      "fuse_moe_mxfp8_k32_bf16_candidate_out(Tensor hidden, Tensor gate_up_weight, Tensor "
      "gate_up_weight_scale, Tensor down_weight, Tensor down_weight_scale, Tensor topk_ids, "
      "Tensor topk_weights, Tensor(a!) output, Tensor(a!)? row_indices=None, Tensor(a!)? "
      "topk_pos=None, Tensor(a!)? seqlens=None, Tensor(a!)? cu_seqlens=None, Tensor(a!)? "
      "grouped_hidden=None, Tensor(a!)? grouped_hidden_scale=None, Tensor(a!)? gate_output=None, "
      "Tensor(a!)? activated_output=None, Tensor(a!)? activated_scale=None, Tensor(a!)? "
      "down_output=None, float activation_clamp=7., float alpha=1.702, float beta=1.) -> ()");
  m.impl("fuse_moe_mxfp8_k32_bf16_candidate_out", torch::kCUDA,
         &hpc::group_gemm_cp_async::fuse_moe_mxfp8_k32_bf16_candidate_out_entry);
}
