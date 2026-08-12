// Copyright (C) 2026 Tencent.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime_api.h>

#include "src/group_gemm/cp_async/group_gemm.h"
#include "src/utils/utils.cuh"

namespace hpc {
namespace group_gemm_cp_async {
namespace kernels {

__global__ void gather_mxfp8_k32_inputs_kernel(uint4 *__restrict__ grouped_x,
                                               uint4 *__restrict__ grouped_scale,
                                               const uint4 *__restrict__ x,
                                               const uint4 *__restrict__ x_scale,
                                               const int *__restrict__ row_indices,
                                               int total_rows, int k_vec16,
                                               int scale_vec16) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int units_per_row = k_vec16 + scale_vec16;
  const int total_units = total_rows * units_per_row;
  if (idx >= total_units) {
    return;
  }

  const int row = idx / units_per_row;
  const int unit = idx - row * units_per_row;
  const int src_row = row_indices[row];
  if (unit < k_vec16) {
    grouped_x[row * k_vec16 + unit] = x[src_row * k_vec16 + unit];
  } else {
    const int scale_unit = unit - k_vec16;
    grouped_scale[row * scale_vec16 + scale_unit] = x_scale[src_row * scale_vec16 + scale_unit];
  }
}

}  // namespace kernels

void gather_mxfp8_k32_inputs_async(void *grouped_x_ptr, void *grouped_scale_ptr,
                                   const void *x_ptr, const void *x_scale_ptr,
                                   const void *row_indices_ptr, int total_rows, int k,
                                   int num_scale_k, cudaStream_t stream) {
  const int k_vec16 = k / 16;
  const int scale_vec16 = num_scale_k / 16;
  const int total_units = total_rows * (k_vec16 + scale_vec16);
  if (total_units == 0) {
    return;
  }
  constexpr int kThreads = 256;
  const int blocks = (total_units + kThreads - 1) / kThreads;
  kernels::gather_mxfp8_k32_inputs_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<uint4 *>(grouped_x_ptr), reinterpret_cast<uint4 *>(grouped_scale_ptr),
      reinterpret_cast<const uint4 *>(x_ptr), reinterpret_cast<const uint4 *>(x_scale_ptr),
      reinterpret_cast<const int *>(row_indices_ptr), total_rows, k_vec16, scale_vec16);
}

namespace kernels {

__global__ void quantize_scatter_mxfp8_k32_inputs_kernel(
    __nv_fp8_e4m3 *__restrict__ grouped_x, uint8_t *__restrict__ grouped_scale,
    const __nv_bfloat16 *__restrict__ x, const int *__restrict__ topk_pos, int num_tokens,
    int num_topk, int k_groups) {
  const int group = blockIdx.x % k_groups;
  const int token = blockIdx.x / k_groups;
  const int lane = threadIdx.x;
  if (token >= num_tokens || lane >= 32) {
    return;
  }

  const int col = group * 32 + lane;
  const float value = __bfloat162float(x[static_cast<int64_t>(token) * k_groups * 32 + col]);
  float max_abs = warp_reduce_max_down(fabsf(value));
  max_abs = __shfl_sync(0xFFFFFFFF, max_abs, 0);

  int exponent = -127;
  if (max_abs > 0.0f) {
    exponent = static_cast<int>(floorf(log2f(max_abs)));
    exponent = exponent < -127 ? -127 : exponent;
    exponent = exponent > 127 ? 127 : exponent;
  }
  int scale_code_int = exponent + 127;
  scale_code_int = scale_code_int < 0 ? 0 : scale_code_int;
  scale_code_int = scale_code_int > 254 ? 254 : scale_code_int;
  const uint8_t scale_code = static_cast<uint8_t>(scale_code_int);
  exponent = static_cast<int>(scale_code) - 127;
  const float scale = exp2f(static_cast<float>(exponent));

  const __nv_fp8_e4m3 q = __nv_fp8_e4m3(value / scale);
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    if (slot >= num_topk) {
      break;
    }
    const int dst_row = topk_pos[token * num_topk + slot];
    if (dst_row < 0) {
      continue;
    }
    grouped_x[static_cast<int64_t>(dst_row) * k_groups * 32 + col] = q;
    if (lane == 0) {
      grouped_scale[static_cast<int64_t>(dst_row) * k_groups + group] = scale_code;
    }
  }
}

}  // namespace kernels

void quantize_scatter_mxfp8_k32_inputs_async(void *grouped_x_ptr, void *grouped_scale_ptr,
                                             const void *x_ptr, const void *topk_pos_ptr,
                                             int num_tokens, int num_topk, int k,
                                             cudaStream_t stream) {
  const int k_groups = k / 32;
  if (num_tokens == 0 || k_groups == 0 || num_topk == 0) {
    return;
  }
  dim3 grid(num_tokens * k_groups);
  dim3 block(32);
  kernels::quantize_scatter_mxfp8_k32_inputs_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<__nv_fp8_e4m3 *>(grouped_x_ptr),
      reinterpret_cast<uint8_t *>(grouped_scale_ptr),
      reinterpret_cast<const __nv_bfloat16 *>(x_ptr),
      reinterpret_cast<const int *>(topk_pos_ptr), num_tokens, num_topk, k_groups);
}

}  // namespace group_gemm_cp_async
}  // namespace hpc
