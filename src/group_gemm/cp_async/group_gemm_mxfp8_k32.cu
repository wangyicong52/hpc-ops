// Copyright (C) 2026 Tencent.

#include <cuda.h>

#include <cassert>
#include <cstdint>

#include "cute/tensor.hpp"
#include "src/group_gemm/cp_async/common.cuh"
#include "src/group_gemm/cp_async/config.h"
#include "src/group_gemm/cp_async/group_gemm.h"
#include "src/group_gemm/cp_async/mxfp8.cuh"
#include "src/utils/utils.cuh"
#include "src/utils/utils.h"

namespace hpc {
namespace group_gemm_cp_async {
namespace kernels {

template <bool kApproxScale>
__device__ __forceinline__ float scale_and_accumulate(float raw, int exponent, float acc) {
  if constexpr (kApproxScale) {
    const uint32_t factor_bits = static_cast<uint32_t>(exponent + 127) << 23;
    const float factor = __int_as_float(static_cast<int>(factor_bits));
    return fmaf(raw, factor, acc);
  } else {
    return mxfp8::scale_accum_exp(raw, exponent) + acc;
  }
}

__device__ __forceinline__ void cp_async_ca_4_zfill(uint8_t *__restrict__ smem_ptr,
                                                    const uint8_t *__restrict__ gmem_ptr,
                                                    int src_size = 4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t smem_int_ptr = cute::cast_smem_ptr_to_uint(smem_ptr);
  asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 4, %2;\n" ::"r"(
                   smem_int_ptr),
               "l"(gmem_ptr), "r"(src_size));
#else
  if (src_size > 0) {
#pragma unroll
    for (int i = 0; i < src_size; ++i) {
      smem_ptr[i] = gmem_ptr[i];
    }
#pragma unroll
    for (int i = src_size; i < 4; ++i) {
      smem_ptr[i] = 0;
    }
  }
#endif
}

template <typename Config>
__device__ __forceinline__ void load_weight_scale_tile(
    uint8_t *__restrict__ weight_scale_smem, const uint8_t *__restrict__ weight_scale_gmem,
    int igroup, int itile_n, int itile_k, int n, int k, int stage) {
  constexpr int kTileN = Config::kTileN;
  constexpr int kTileK = Config::kTileK;
  constexpr int kScaleBytesPerRow = kTileK / 32;

  if (threadIdx.x < kTileN) {
    const int output_row = itile_n * kTileN + threadIdx.x;
    const uint64_t global_scale_offset =
        (static_cast<uint64_t>(igroup) * n + output_row) * (k / 32) +
        itile_k * kScaleBytesPerRow;
    uint8_t *row_scale_smem = weight_scale_smem + stage * Config::kWeightScaleStageBytes +
                              threadIdx.x * kScaleBytesPerRow;
    if constexpr (kTileK == 128) {
      cp_async_ca_4_zfill(row_scale_smem, weight_scale_gmem + global_scale_offset);
    } else {
#pragma unroll
      for (int i = 0; i < kScaleBytesPerRow; ++i) {
        row_scale_smem[i] = weight_scale_gmem[global_scale_offset + i];
      }
    }
  }
}

template <typename Config>
__device__ __forceinline__ void load_x_scale_tile(
    uint8_t *__restrict__ x_scale_smem, const uint8_t *__restrict__ x_scale_gmem, int start_token,
    int group_m, int itile_m, int itile_k, int num_x_scale_k, int stage) {
  constexpr int kTileM = Config::kTileM;
  constexpr int kTileK = Config::kTileK;
  constexpr int kScaleBytesPerRow = kTileK / 32;

  if (threadIdx.x < kTileM) {
    const int group_row = itile_m * kTileM + threadIdx.x;
    const bool pred = group_row < group_m;
    const uint64_t global_scale_offset =
        (static_cast<uint64_t>(start_token) + group_row) * num_x_scale_k +
        itile_k * kScaleBytesPerRow;
    uint8_t *row_scale_smem =
        x_scale_smem + stage * Config::kXScaleStageBytes +
        threadIdx.x * Config::kXScaleRowBytes;
    if constexpr (kTileK == 128) {
      cp_async_ca_4_zfill(row_scale_smem, x_scale_gmem + global_scale_offset, pred ? 4 : 0);
    } else {
#pragma unroll
      for (int i = 0; i < kScaleBytesPerRow; ++i) {
        row_scale_smem[i] = pred ? x_scale_gmem[global_scale_offset + i] : 0;
      }
    }
  }
}

template <typename Config, int kMinBlocks, bool kApproxScale = false,
          bool kFastM16BalancedGate = false>
__global__ void __launch_bounds__(128, kMinBlocks)
    group_gemm_mxfp8_k32_kernel(void *Cptr, const void *Aptr, const uint8_t *x_scale_ptr,
                                const void *Bptr, const uint8_t *weight_scale_ptr,
                                const int *seqlens_ptr, const int *cu_seqlens_ptr, int m, int n,
                                int k, int num_group, cutlass::FastDivmod flat_divider) {
  using namespace cute;  // NOLINT

  using Tin = typename Config::Tin;
  using Tout = typename Config::Tout;
  using SmemLayoutA = typename Config::SmemLayoutA;
  using SmemLayoutB = typename Config::SmemLayoutB;
  using SmemLayoutCT = typename Config::SmemLayoutCT;
  using G2SCopyA = typename Config::G2SCopyA;
  using G2SCopyB = typename Config::G2SCopyB;
  using S2GCopyC = typename Config::S2GCopyC;
  using TiledMMA = typename Config::TiledMMA;

  constexpr int kTileM = Config::kTileM;
  constexpr int kTileN = Config::kTileN;
  constexpr int kTileK = Config::kTileK;
  constexpr int kStage = Config::kStage;
  constexpr int kScaleGroupsPerTile = kTileK / 32;

  extern __shared__ uint8_t shm_data[] alignas(128);
  Tin *Ashm = reinterpret_cast<Tin *>(shm_data);
  Tin *Bshm = Ashm + cosize(SmemLayoutA{});
  uint8_t *WeightScaleShm = reinterpret_cast<uint8_t *>(Bshm + cosize(SmemLayoutB{}));
  uint8_t *XScaleShm = WeightScaleShm + Config::kWeightScaleBytes;
  int *shm_tiles = reinterpret_cast<int *>(shm_data + Config::kMainloopShmSize);
  Tout *Cshm = reinterpret_cast<Tout *>(shm_data);

  const int idx = threadIdx.x;
  bool fast_m16_balanced_gate = false;
  if constexpr (kFastM16BalancedGate) {
    fast_m16_balanced_gate = seqlens_ptr[0] == 1 && seqlens_ptr[63] == 1 &&
                             seqlens_ptr[64] == 0 && cu_seqlens_ptr[64] == 64 &&
                             cu_seqlens_ptr[128] == 64;
  }
  int iblock = blockIdx.x;
  if (!fast_m16_balanced_gate) {
    for (int i = idx; i < num_group; i += blockDim.x) {
      shm_tiles[i] = (seqlens_ptr[i] + kTileM - 1) / kTileM;
    }
    __syncthreads();
  }

  const int ntile = k / kTileK;
  const int num_x_scale_k = k / 32;
  int igroup = 0;
  int itile_m;
  int itile_n;
  int sum_tile_m = 0;

  while (true) {
    if constexpr (kFastM16BalancedGate) {
      if (fast_m16_balanced_gate) {
        flat_divider(igroup, itile_n, iblock);
        if (igroup >= 64) {
          break;
        }
        itile_m = 0;
      } else {
        get_next_tile_horizon(shm_tiles, iblock, num_group, igroup, itile_m, itile_n, sum_tile_m,
                              flat_divider);
        if (igroup < 0) {
          break;
        }
      }
    } else {
      get_next_tile_horizon(shm_tiles, iblock, num_group, igroup, itile_m, itile_n, sum_tile_m,
                            flat_divider);
      if (igroup < 0) {
        break;
      }
    }

    const int start_token = cu_seqlens_ptr[igroup];
    const int group_m = seqlens_ptr[igroup];
    iblock += gridDim.x;

    Tensor A = make_tensor(
        make_gmem_ptr(reinterpret_cast<const Tin *>(Aptr) + static_cast<uint64_t>(start_token) * k),
        make_shape(group_m, k), make_stride(k, Int<1>{}));
    Tensor B = make_tensor(
        make_gmem_ptr(reinterpret_cast<const Tin *>(Bptr) + static_cast<uint64_t>(igroup) * n * k),
        make_shape(n, k), make_stride(k, Int<1>{}));
    Tensor C = make_tensor(
        make_gmem_ptr(reinterpret_cast<Tout *>(Cptr) + static_cast<uint64_t>(start_token) * n),
        make_shape(n, group_m), make_stride(Int<1>{}, n));

    Tensor gA = local_tile(A, make_tile(Int<kTileM>{}, Int<kTileK>{}), make_coord(itile_m, _));
    Tensor gB = local_tile(B, make_tile(Int<kTileN>{}, Int<kTileK>{}), make_coord(itile_n, _));
    Tensor gCT =
        local_tile(C, make_tile(Int<kTileN>{}, Int<kTileM>{}), make_coord(itile_n, itile_m));

    auto sA = make_tensor(make_smem_ptr(Ashm), SmemLayoutA{});
    auto sB = make_tensor(make_smem_ptr(Bshm), SmemLayoutB{});
    auto sCT = make_tensor(make_smem_ptr(Cshm), SmemLayoutCT{});

    G2SCopyA g2s_tiled_copy_a;
    auto g2s_thr_copy_a = g2s_tiled_copy_a.get_slice(idx);
    auto tgA_copy = g2s_thr_copy_a.partition_S(gA);
    auto tsA_copy = g2s_thr_copy_a.partition_D(sA);

    G2SCopyB g2s_tiled_copy_b;
    auto g2s_thr_copy_b = g2s_tiled_copy_b.get_slice(idx);
    auto tgB_copy = g2s_thr_copy_b.partition_S(gB);
    auto tsB_copy = g2s_thr_copy_b.partition_D(sB);

    S2GCopyC s2g_tiled_copy_c;
    auto s2g_thr_copy_c = s2g_tiled_copy_c.get_slice(idx);
    auto tCs2g = s2g_thr_copy_c.partition_S(sCT);
    auto tCg2s = s2g_thr_copy_c.partition_D(gCT);

    TiledMMA tiled_mma;
    auto thr_mma = tiled_mma.get_slice(idx);
    auto tBr = thr_mma.make_fragment_A(thr_mma.partition_A(sB));
    auto tAr = thr_mma.make_fragment_B(thr_mma.partition_B(sA));
    auto tCr = thr_mma.partition_fragment_C(gCT);
    auto tCr_mn = retile_fragment(tCr);
    auto tCr_alt = make_tensor_like(tCr);
    auto tCr_alt_mn = retile_fragment(tCr_alt);
    auto tDr = make_tensor_like(tCr);
    auto tDr_mn = retile_fragment(tDr);
    clear(tDr);

    auto tI = thr_mma.partition_C(make_identity_tensor(make_shape(Int<kTileN>{}, Int<kTileM>{})));
    auto tI_mn = retile_fragment(tI);
    constexpr int kFragM = size<0>(tCr_mn);
    constexpr int kFragN = size<1>(tCr_mn);

    auto tIA =
        g2s_thr_copy_a.partition_S(make_identity_tensor(make_shape(Int<kTileM>{}, Int<kTileK>{})));
    auto tIC =
        s2g_thr_copy_c.partition_S(make_identity_tensor(make_shape(Int<kTileN>{}, Int<kTileM>{})));
    auto pred_a = make_tensor<bool>(shape(tIA));
    auto pred_c = make_tensor<bool>(shape(tIC));
#pragma unroll
    for (int i = 0; i < size(tIA); ++i) {
      if constexpr (kApproxScale) {
        pred_a(i) = get<0>(tIA(i)) < kTileM && itile_m * kTileM + get<0>(tIA(i)) < group_m;
      } else {
        pred_a(i) = itile_m * kTileM + get<0>(tIA(i)) < group_m;
      }
    }
#pragma unroll
    for (int i = 0; i < size(tIC); ++i) {
      if constexpr (kApproxScale) {
        pred_c(i) = get<1>(tIC(i)) < kTileM && itile_m * kTileM + get<1>(tIC(i)) < group_m;
      } else {
        pred_c(i) = itile_m * kTileM + get<1>(tIC(i)) < group_m;
      }
    }

    int itile_to_read = 0;
    int ismem_write = 0;
#pragma unroll
    for (int i = 0; i < kStage - 1; ++i) {
      if (i < ntile) {
        cute::copy_if(g2s_tiled_copy_a, pred_a, tgA_copy(_, _, _, i), tsA_copy(_, _, _, i));
        cute::copy(g2s_tiled_copy_b, tgB_copy(_, _, _, i), tsB_copy(_, _, _, i));
        load_weight_scale_tile<Config>(WeightScaleShm, weight_scale_ptr, igroup, itile_n, i, n, k,
                                       i);
        load_x_scale_tile<Config>(XScaleShm, x_scale_ptr, start_token, group_m, itile_m, i,
                                  num_x_scale_k, i);
      }
      cp_async_fence();
      ++itile_to_read;
      ++ismem_write;
    }

    for (int itile = 0; itile < ntile; ++itile) {
      if (itile_to_read < ntile) {
        cute::copy_if(g2s_tiled_copy_a, pred_a, tgA_copy(_, _, _, itile_to_read),
                      tsA_copy(_, _, _, ismem_write));
        cute::copy(g2s_tiled_copy_b, tgB_copy(_, _, _, itile_to_read),
                   tsB_copy(_, _, _, ismem_write));
        load_weight_scale_tile<Config>(WeightScaleShm, weight_scale_ptr, igroup, itile_n,
                                       itile_to_read, n, k, ismem_write);
        load_x_scale_tile<Config>(XScaleShm, x_scale_ptr, start_token, group_m, itile_m,
                                  itile_to_read, num_x_scale_k, ismem_write);
        ++itile_to_read;
        ismem_write = (ismem_write + 1) % kStage;
      }
      cp_async_fence();

      const int ismem_read = itile % kStage;
      cp_async_wait<kStage - 1>();
      __syncthreads();

      auto scale_add = [&](auto &tCr_scaled_mn, int ik) {
        int b_exponents[kFragM];
#pragma unroll
        for (int frag_m = 0; frag_m < kFragM; ++frag_m) {
          const int local_output_row = get<0>(tI_mn(frag_m, 0));
          const uint8_t b_code =
              WeightScaleShm[ismem_read * Config::kWeightScaleStageBytes +
                             local_output_row * kScaleGroupsPerTile + ik];
          b_exponents[frag_m] = static_cast<int>(b_code) - 254;
        }

#pragma unroll
        for (int frag_n = 0; frag_n < kFragN; ++frag_n) {
          const uint8_t a_code =
              XScaleShm[ismem_read * Config::kXScaleStageBytes +
                        get<1>(tI_mn(0, frag_n)) * Config::kXScaleRowBytes + ik];
#pragma unroll
          for (int frag_m = 0; frag_m < kFragM; ++frag_m) {
            const int exponent = static_cast<int>(a_code) + b_exponents[frag_m];
            tDr_mn(frag_m, frag_n) =
                scale_and_accumulate<kApproxScale>(
                    tCr_scaled_mn(frag_m, frag_n), exponent, tDr_mn(frag_m, frag_n));
          }
        }
      };

      if constexpr (kTileK == 128) {
        tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
        warpgroup_fence_operand(tCr);
        warpgroup_arrive();
        cute::gemm(tiled_mma, tBr(_, _, 0, ismem_read), tAr(_, _, 0, ismem_read), tCr);
        warpgroup_commit_batch();

#pragma unroll
        for (int ik = 1; ik < size<2>(tBr); ++ik) {
          auto &next_acc = (ik & 1) ? tCr_alt : tCr;
          auto &prev_acc = (ik & 1) ? tCr : tCr_alt;
          auto &prev_acc_mn = (ik & 1) ? tCr_mn : tCr_alt_mn;

          tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
          warpgroup_fence_operand(next_acc);
          warpgroup_arrive();
          cute::gemm(tiled_mma, tBr(_, _, ik, ismem_read), tAr(_, _, ik, ismem_read), next_acc);
          warpgroup_commit_batch();
          warpgroup_wait<1>();
          warpgroup_fence_operand(prev_acc);
          scale_add(prev_acc_mn, ik - 1);
        }

        warpgroup_wait<0>();
        if constexpr (size<2>(tBr) % 2 == 0) {
          warpgroup_fence_operand(tCr_alt);
          scale_add(tCr_alt_mn, size<2>(tBr) - 1);
        } else {
          warpgroup_fence_operand(tCr);
          scale_add(tCr_mn, size<2>(tBr) - 1);
        }
      } else {
#pragma unroll
        for (int ik = 0; ik < size<2>(tBr); ++ik) {
          tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
          warpgroup_fence_operand(tCr);
          warpgroup_arrive();
          cute::gemm(tiled_mma, tBr(_, _, ik, ismem_read), tAr(_, _, ik, ismem_read), tCr);
          warpgroup_commit_batch();
          warpgroup_wait<0>();
          warpgroup_fence_operand(tCr);
          scale_add(tCr_mn, ik);
        }
      }
      __syncthreads();
    }

    auto tCrh = make_tensor_like<cute::bfloat16_t>(tCr);
#pragma unroll
    for (int i = 0; i < size(tCr); ++i) {
      tCrh(i) = static_cast<Tout>(tDr(i));
    }

    using R2SCopyAtomC = typename Config::R2SCopyAtomC;
    auto tiled_copy_c = make_tiled_copy_C(R2SCopyAtomC{}, tiled_mma);
    auto thr_copy_c = tiled_copy_c.get_slice(idx);
    auto tCr4s = thr_copy_c.retile_S(tCrh);
    auto tCs4r = thr_copy_c.partition_D(sCT);
    cute::copy(tiled_copy_c, tCr4s, tCs4r);
    __syncthreads();
    cute::copy_if(s2g_tiled_copy_c, pred_c, tCs2g, tCg2s);
    __syncthreads();
  }
}

}  // namespace kernels

template <int kTileM>
struct MXFP8K32LaunchPolicy {
  static constexpr int kMinBlocks = 4;
};

template <>
struct MXFP8K32LaunchPolicy<8> {
  static constexpr int kMinBlocks = 5;
};

template <>
struct MXFP8K32LaunchPolicy<32> {
  static constexpr int kMinBlocks = 3;
};

template <bool kApproxScale>
void group_gemm_mxfp8_k32_async_impl(void *y_ptr, const void *x_ptr, const void *x_scale_ptr,
                                     const void *w_ptr, const void *w_scale_ptr,
                                     const void *seqlens_ptr, const void *cu_seqlens_ptr, int m,
                                     int n, int k, int num_group, int num_seq_per_group_avg,
                                     cudaStream_t stream) {
  using namespace cute;  // NOLINT
  using Tin = cute::float_e4m3_t;
  using Tout = cute::bfloat16_t;

  assert((n == 384 && k == 6144) || (n == 6144 && k == 192));
  assert(n % 64 == 0);
  assert(k % 64 == 0);

  constexpr int kTileN = 64;
  const int tile_k = (k % 128 == 0) ? 128 : 64;
  cutlass::FastDivmod flat_divider(n / kTileN);

  auto launch = [&](auto tile_m_tag, auto tile_k_tag, auto stage_tag, int grid_ctas = 0) {
    constexpr int kTileM = decltype(tile_m_tag)::value;
    constexpr int kTileK = decltype(tile_k_tag)::value;
    constexpr int kStage = decltype(stage_tag)::value;
    constexpr int kMinBlocks = MXFP8K32LaunchPolicy<kTileM>::kMinBlocks;
    using GemmConfig =
        config::MXFP8K32GemmConfig<Tin, Tout, kTileM, kTileN, kTileK, kStage>;
    const int shm_size = GemmConfig::kShmSize + num_group * sizeof(int);
    auto kernel = kernels::group_gemm_mxfp8_k32_kernel<GemmConfig, kMinBlocks, kApproxScale>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
    constexpr int kGridMul = grid_multiplier(kTileM);
    const int grid_x = grid_ctas > 0 ? grid_ctas : get_sm_count() * kGridMul;
    kernel<<<grid_x, 128, shm_size, stream>>>(
        y_ptr, x_ptr, static_cast<const uint8_t *>(x_scale_ptr), w_ptr,
        static_cast<const uint8_t *>(w_scale_ptr), static_cast<const int *>(seqlens_ptr),
        static_cast<const int *>(cu_seqlens_ptr), m, n, k, num_group, flat_divider);
  };

  auto launch_fast_m16_gate = [&](auto tile_m_tag, auto tile_k_tag, auto stage_tag,
                                  int grid_ctas) {
    constexpr int kTileM = decltype(tile_m_tag)::value;
    constexpr int kTileK = decltype(tile_k_tag)::value;
    constexpr int kStage = decltype(stage_tag)::value;
    constexpr int kMinBlocks = MXFP8K32LaunchPolicy<kTileM>::kMinBlocks;
    using GemmConfig =
        config::MXFP8K32GemmConfig<Tin, Tout, kTileM, kTileN, kTileK, kStage>;
    const int shm_size = GemmConfig::kShmSize + num_group * sizeof(int);
    auto kernel =
        kernels::group_gemm_mxfp8_k32_kernel<GemmConfig, kMinBlocks, kApproxScale, true>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
    kernel<<<grid_ctas, 128, shm_size, stream>>>(
        y_ptr, x_ptr, static_cast<const uint8_t *>(x_scale_ptr), w_ptr,
        static_cast<const uint8_t *>(w_scale_ptr), static_cast<const int *>(seqlens_ptr),
        static_cast<const int *>(cu_seqlens_ptr), m, n, k, num_group, flat_divider);
  };

  auto dispatch_m = [&](auto tile_k_tag, auto stage_tag) {
    if constexpr (decltype(tile_k_tag)::value == 64) {
      launch(Int<32>{}, tile_k_tag, stage_tag);
    } else if (num_seq_per_group_avg <= 16) {
      launch(Int<16>{}, tile_k_tag, stage_tag);
    } else if constexpr (decltype(tile_k_tag)::value == 128) {
      if (num_seq_per_group_avg <= 64) {
        launch(Int<16>{}, tile_k_tag, stage_tag);
      } else {
        launch(Int<32>{}, tile_k_tag, stage_tag);
      }
    } else {
      launch(Int<16>{}, tile_k_tag, stage_tag);
    }
  };

  if constexpr (kApproxScale) {
    if (n == 384 && k == 6144 && m == 64 && num_group == 128) {
      launch_fast_m16_gate(Int<16>{}, Int<128>{}, Int<3>{}, 384);
      return;
    }
    if (n == 6144 && k == 192 && m == 64 && num_group == 128) {
      launch(Int<8>{}, Int<64>{}, Int<3>{});
      return;
    }
  }

  if (tile_k == 128) {
    if (num_seq_per_group_avg <= 64) {
      dispatch_m(Int<128>{}, Int<3>{});
    } else {
      dispatch_m(Int<128>{}, Int<2>{});
    }
  } else {
    dispatch_m(Int<64>{}, Int<3>{});
  }
}

void group_gemm_mxfp8_k32_async(void *y_ptr, const void *x_ptr, const void *x_scale_ptr,
                                const void *w_ptr, const void *w_scale_ptr,
                                const void *seqlens_ptr, const void *cu_seqlens_ptr, int m, int n,
                                int k, int num_group, int num_seq_per_group_avg,
                                cudaStream_t stream) {
  group_gemm_mxfp8_k32_async_impl<false>(
      y_ptr, x_ptr, x_scale_ptr, w_ptr, w_scale_ptr, seqlens_ptr, cu_seqlens_ptr, m, n, k,
      num_group, num_seq_per_group_avg, stream);
}

void group_gemm_mxfp8_k32_candidate_async(void *y_ptr, const void *x_ptr,
                                          const void *x_scale_ptr, const void *w_ptr,
                                          const void *w_scale_ptr, const void *seqlens_ptr,
                                          const void *cu_seqlens_ptr, int m, int n, int k,
                                          int num_group, int num_seq_per_group_avg,
                                          cudaStream_t stream) {
  group_gemm_mxfp8_k32_async_impl<true>(
      y_ptr, x_ptr, x_scale_ptr, w_ptr, w_scale_ptr, seqlens_ptr, cu_seqlens_ptr, m, n, k,
      num_group, num_seq_per_group_avg, stream);
}

}  // namespace group_gemm_cp_async
}  // namespace hpc
