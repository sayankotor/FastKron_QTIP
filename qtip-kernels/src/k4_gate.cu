#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include "inference.cu"
#include "k2_vertical.cuh"
#include "k4_gate_api.h"

namespace vertical {
// One cooperative y-plane owns the gate and the other owns up. Within each
// plane B visits every 32-row tile once. After the grid barrier each CTA can
// combine both C transforms for the same output indices.
template<bool Inspect>
__global__ __launch_bounds__(BLOCK_SIZE, 1) void k4_gate_up(VerticalArgs gate, VerticalArgs up,
                                                            const __nv_bfloat16 *silu, __nv_bfloat16 *product,
                                                            __nv_bfloat16 *debug_silu, GateTrace trace) {
    constexpr int N = 5120, M = 17408, KA = 20, KC = 68, P = 256, H = P / 32;
    extern __shared__ float tile[];
    auto grid = cooperative_groups::this_grid();
    auto branch = blockIdx.y ? up : gate;
    input_wht<KA, P>(branch, tile);
    grid.sync();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float v = dot<KA>(branch.ha + (i / P) * KA, branch.work + i % P, P);
        if constexpr (Inspect) {
            auto tr = blockIdx.y ? trace.up : trace.gate;
            tr.scaled_input[i] = __bfloat162float(static_cast<const __nv_bfloat16*>(branch.x)[i])
                * __bfloat162float(static_cast<const __nv_bfloat16*>(branch.su)[i]);
            tr.input_had[i] = v;
        }
        static_cast<__half *>(branch.a)[i] = __float2half(v * branch.inv_scale);
    }
    grid.sync();
    decode_matvec_tiles<16, 9, 4, 1, M, 1, N, true>(
        branch.work, static_cast<const uint32_t *>(branch.trellis), static_cast<const half2 *>(branch.a),
        static_cast<const half2 *>(branch.lut), branch.raw_b);
    grid.sync();
    int block = blockIdx.x + blockIdx.y * gridDim.x;
    for (int low = block; low < 32; low += 2 * gridDim.x) {
        float *up_tile = tile + KC * H;
        output_column<KC, P>(gate, tile, low);
        output_column<KC, P>(up, up_tile, low);
        __syncthreads();
        for (int j = threadIdx.x; j < KC * H; j += blockDim.x) {
            int idx = j * 32 + low;
            auto g = output_value<KC, H>(gate, tile, j, low);
            auto u = output_value<KC, H>(up, up_tile, j, low);
            auto activated = silu[__bfloat16_as_ushort(g)];
            float v;
            asm("mul.rn.f32 %0, %1, %2;"
                : "=f"(v)
                : "f"(__bfloat162float(activated)), "f"(__bfloat162float(u)));
            product[idx] = __float2bfloat16_rn(v);
            if constexpr (Inspect) {
                float cg=dot<KC>(gate.hc+(j/H)*KC, tile+j%H, H);
                float cu=dot<KC>(up.hc+(j/H)*KC, up_tile+j%H, H);
                trace.gate.output_had[idx]=cg;
                trace.gate.scaled_output[idx]=cg*(gate.sv[idx]*gate.scale);
                trace.up.output_had[idx]=cu;
                trace.up.scaled_output[idx]=cu*(up.sv[idx]*up.scale);
                static_cast<__nv_bfloat16 *>(gate.out)[idx] = g;
                static_cast<__nv_bfloat16 *>(up.out)[idx] = u;
                debug_silu[idx] = activated;
            }
        }
        __syncthreads();
    }
}
} // namespace vertical

int k4_gate_blocks(bool inspect) {
    auto kernel=inspect ? vertical::k4_gate_up<true> : vertical::k4_gate_up<false>;
    int dev, major, minor, coop, sms, per_sm;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev));
    if (major != 8 || minor != 0 || !coop)
        return 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        vertical::smem_bytes));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, BLOCK_SIZE,
                                                                 vertical::smem_bytes));
    return std::min(17408 / 32, sms * per_sm / 2);
}
void launch_k4_gate(VerticalArgs gate, VerticalArgs up, int blocks, const void *silu, void *out,
                    void *debug, GateTrace trace) {
    auto kernel=debug ? vertical::k4_gate_up<true> : vertical::k4_gate_up<false>;
    void *args[] = {&gate, &up, &silu, &out, &debug, &trace};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel((const void *)kernel, dim3(blocks, 2),
                                               dim3(BLOCK_SIZE), args, vertical::smem_bytes,
                                               at::cuda::getCurrentCUDAStream()));
}
