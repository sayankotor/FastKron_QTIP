#pragma once
#include <cooperative_groups.h>
#include "k2_vertical_api.h"

namespace vertical {
// Reproduce the original four FP32 partial sums and their reduction tree.
template <int K>
__device__ __forceinline__ float dot(const float* matrix_row, const float* column, int stride) {
    if constexpr (K == 1)
        return *column;
    float sums[4] = {};
#pragma unroll
    for (int k = 0; k < K; ++k) {
        int group = K == 12 ? k / 3 : (k / 8) % 4;
        sums[group] = __fadd_rn(sums[group], __fmul_rn(matrix_row[k], column[k * stride]));
    }
    if constexpr (K == 68)
        return __fadd_rn(__fadd_rn(sums[0], sums[1]), __fadd_rn(sums[2], sums[3]));
    return __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]), sums[3]);
}

template <int K, int P> __device__ __forceinline__ void input_wht(VerticalArgs args, float* tile) {
    const int t = threadIdx.x;
    for (int row = blockIdx.x; row < K; row += gridDim.x) {
        if (t < P) {
            int i = row * P + t;
            float v = __bfloat162float(static_cast<const __nv_bfloat16*>(args.x)[i]) *
                      __bfloat162float(static_cast<const __nv_bfloat16*>(args.su)[i]);
#pragma unroll
            for (int h = 1; h < 32; h *= 2) {
                float o = __shfl_xor_sync(0xffffffff, v, h);
                v = (t & h) ? __fsub_rn(o, v) : __fadd_rn(v, o);
            }
            tile[t] = v;
        }
        __syncthreads();
#pragma unroll
        for (int h = 32; h < P; h *= 2) {
            if (t < P / 2) {
                int i = (t / h) * 2 * h + t % h;
                float a = tile[i], b = tile[i + h];
                tile[i] = __fadd_rn(a, b);
                tile[i + h] = __fsub_rn(a, b);
            }
            __syncthreads();
        }
        if (t < P)
            args.work[row * P + t] = __fmul_rn(tile[t], args.norm_a);
        __syncthreads();
    }
}

template <int K, int P>
__device__ __forceinline__ void output_column(VerticalArgs args, float *tile, int low) {
    constexpr int H = P / 32;
    int t = threadIdx.x;
    // B already computed the first five levels in its final reduction warp.
    // All H high coordinates of a row reside in the same warp subgroup.
    for (int j = t; j < K * H; j += blockDim.x) {
        int hi = j % H;
        float v = args.work[j * 32 + low];
        unsigned mask = __activemask();
#pragma unroll
        for (int h = 1; h < H; h *= 2) {
            float o = __shfl_xor_sync(mask, v, h, H);
            v = (hi & h) ? __fsub_rn(o, v) : __fadd_rn(v, o);
        }
        tile[j] = __fmul_rn(v, args.norm_c);
    }
}

template <int K, int H>
__device__ __forceinline__ __nv_bfloat16 output_value(VerticalArgs args, const float *tile, int j, int low) {
    int row = j / H, hi = j % H, idx = j * 32 + low;
    float sum;
    if constexpr (K == 1)
        sum = tile[hi];
    else
        sum = dot<K>(args.hc + row * K, tile + hi, H);
    auto y = __float2bfloat16(sum * (args.sv[idx] * args.scale));
    return __float2bfloat16(__fadd_rn(__bfloat162float(y), 0.f));
}

template <int K, int P> __device__ __forceinline__ void output_wht(VerticalArgs args, float *tile) {
    constexpr int H = P / 32;
    for (int low = blockIdx.x; low < 32; low += gridDim.x) {
        output_column<K, P>(args, tile, low);
        __syncthreads();
        for (int j = threadIdx.x; j < K * H; j += blockDim.x)
            static_cast<__nv_bfloat16 *>(args.out)[j * 32 + low] = output_value<K, H>(args, tile, j, low);
        __syncthreads();
    }
}

template <bool Full, int M, int N, int KA, int KC>
__global__ __launch_bounds__(BLOCK_SIZE, 1) void k2_vertical(VerticalArgs args) {
    extern __shared__ float vertical_tile[];
    auto grid = cooperative_groups::this_grid();
    if constexpr (Full) {
        constexpr int P = N / KA;
        // The normalized row transforms must be visible to all HadK output rows.
        input_wht<KA, P>(args, vertical_tile);
        grid.sync();
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
            float v = dot<KA>(args.ha + (i / P) * KA, args.work + i % P, P);
            static_cast<__half*>(args.a)[i] = __float2half(v * args.inv_scale);
        }
        // Every B tile reads the complete FP16 vector.
        grid.sync();
    }
    decode_matvec_tiles<16, 9, 2, 1, M, 1, N, true>(
        args.work, static_cast<const uint32_t*>(args.trellis), static_cast<const half2*>(args.a),
        static_cast<const half2*>(args.lut), args.raw_b);
    // The remaining WHT levels span multiple 32-row B tiles.
    grid.sync();
    output_wht<KC, M / KC>(args, vertical_tile);
}

constexpr int smem_bytes = 1 << (9 + 5 + 1 + 1);
template <bool F, int M, int N, int KA, int KC> static void launch(VerticalArgs args, int blocks) {
    void* params[] = {&args};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel((const void*)k2_vertical<F, M, N, KA, KC>,
                                               dim3(blocks), dim3(BLOCK_SIZE), params, smem_bytes,
                                               at::cuda::getCurrentCUDAStream()));
}

template <bool F, int M, int N, int KA, int KC> static VerticalPlan plan() {
    int device, enabled, sm, per_sm;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    int major, minor;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    if (major != 8 || minor != 0)
        return {};
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&enabled, cudaDevAttrCooperativeLaunch, device));
    if (!enabled)
        return {};
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
    auto fn = k2_vertical<F, M, N, KA, KC>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    C10_CUDA_CHECK(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, BLOCK_SIZE, smem_bytes));
    if (per_sm == 0)
        return {};
    // A cooperative grid must fit concurrently on the active device.
    return {&launch<F, M, N, KA, KC>, std::min(M / 32, sm * per_sm), F};
}
} // namespace vertical
VerticalPlan select_vertical(int m, int n, int ka, int kc, bool full) {
#define V(M, N, KA, KC)                                                                              \
    if (m == M && n == N && ka == KA && kc == KC)                                                    \
        return full ? vertical::plan<true, M, N, KA, KC>() : vertical::plan<false, M, N, KA, KC>();
    V(1024, 5120, 20, 1)
    V(5120, 5120, 20, 20)
    V(5120, 6144, 12, 20)
    V(5120, 17408, 68, 20)
    V(6144, 5120, 20, 12)
    V(10240, 5120, 20, 20)
    V(12288, 5120, 20, 12)
    V(17408, 5120, 20, 68)
#undef V
    return {};
}
