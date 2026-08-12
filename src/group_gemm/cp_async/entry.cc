// Copyright (C) 2026 Tencent.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime_api.h>
#include <torch/all.h>
#include <torch/library.h>

#include <optional>
#include <tuple>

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
}
