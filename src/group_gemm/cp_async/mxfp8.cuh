// Copyright (C) 2026 Tencent.

#ifndef SRC_GROUP_GEMM_CP_ASYNC_MXFP8_CUH_
#define SRC_GROUP_GEMM_CP_ASYNC_MXFP8_CUH_

#include <cstdint>

namespace hpc {
namespace group_gemm_cp_async {
namespace mxfp8 {

__device__ __forceinline__ float scale_accum(float value, uint8_t a_code, uint8_t b_code) {
  return ldexpf(value, static_cast<int>(a_code) + static_cast<int>(b_code) - 254);
}

__device__ __forceinline__ float scale_accum_exp(float value, int exponent) {
  return ldexpf(value, exponent);
}

}  // namespace mxfp8
}  // namespace group_gemm_cp_async
}  // namespace hpc

#endif  // SRC_GROUP_GEMM_CP_ASYNC_MXFP8_CUH_
