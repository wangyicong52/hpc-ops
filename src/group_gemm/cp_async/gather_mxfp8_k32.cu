// Copyright (C) 2026 Tencent.

#include <cuda.h>
#include <cuda_runtime_api.h>

#include "src/group_gemm/cp_async/group_gemm.h"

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

}  // namespace group_gemm_cp_async
}  // namespace hpc
