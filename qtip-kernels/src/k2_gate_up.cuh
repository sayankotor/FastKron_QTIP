#pragma once

namespace vertical {
// One cooperative y-plane owns the gate and the other owns up. Within each
// plane B visits every 32-row tile once. After the grid barrier each CTA can
// combine both C transforms for the same output indices.
__global__ __launch_bounds__(BLOCK_SIZE, 1) void k2_gate_up(VerticalArgs gate, VerticalArgs up,
                                                            const __nv_bfloat16 *silu, __nv_bfloat16 *product,
                                                            __nv_bfloat16 *debug_silu) {
    constexpr int N = 5120, M = 17408, KA = 20, KC = 68, P = 256, H = P / 32;
    extern __shared__ float tile[];
    auto grid = cooperative_groups::this_grid();
    auto branch = blockIdx.y ? up : gate;
    input_wht<KA, P>(branch, tile);
    grid.sync();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float v = dot<KA>(branch.ha + (i / P) * KA, branch.work + i % P, P);
        static_cast<__half *>(branch.a)[i] = __float2half(v * branch.inv_scale);
    }
    grid.sync();
    decode_matvec_tiles<16, 9, 2, 1, M, 1, N, true>(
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
            if (debug_silu) {
                static_cast<__nv_bfloat16 *>(gate.out)[idx] = g;
                static_cast<__nv_bfloat16 *>(up.out)[idx] = u;
                debug_silu[idx] = activated;
            }
        }
        __syncthreads();
    }
}
} // namespace vertical

int gate_up_blocks() {
    int dev, major, minor, coop, sms, per_sm;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev));
    if (major != 8 || minor != 0 || !coop)
        return 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaFuncSetAttribute(vertical::k2_gate_up, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        vertical::smem_bytes));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, vertical::k2_gate_up, BLOCK_SIZE,
                                                                 vertical::smem_bytes));
    return std::min(17408 / 32, sms * per_sm / 2);
}
void launch_gate_up(VerticalArgs gate, VerticalArgs up, int blocks, const void *silu, void *out,
                    void *debug) {
    void *args[] = {&gate, &up, &silu, &out, &debug};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel((const void *)vertical::k2_gate_up, dim3(blocks, 2),
                                               dim3(BLOCK_SIZE), args, vertical::smem_bytes,
                                               at::cuda::getCurrentCUDAStream()));
}
