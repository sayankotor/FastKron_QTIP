// One CTA computes 32 neighboring columns of the result. Below h=32 the
// butterfly exchanges warp lanes. Above it each lane reduces its own stripe.
#pragma once
template<bool Input, int K, int P>
__global__ void kernel_hadamard_columns(void* out, const void* in, const float* matrix,
                                       const void* scales, float factor, float normalization,
                                       bool add_zero) {
    constexpr int stripes = P / 32;
    __shared__ float transformed[K * 32];
    const int lane = threadIdx.x % 32;
    const int column = blockIdx.x * 32 + lane;
    for (int k = threadIdx.x / 32; k < K; k += blockDim.x / 32) {
        float partial[stripes];
        #pragma unroll
        for (int j = 0; j < stripes; ++j) {
            int i = k * P + 32 * j + lane;
            float v;
            if constexpr (Input)
                v = __bfloat162float(static_cast<const __nv_bfloat16*>(in)[i]) *
                    __bfloat162float(static_cast<const __nv_bfloat16*>(scales)[i]);
            else
                v = static_cast<const float*>(in)[i];
            #pragma unroll
            for (int h = 1; h < 32; h *= 2) {
                float other = __shfl_xor_sync(0xffffffff, v, h);
                v = (lane & h) ? __fsub_rn(other, v) : __fadd_rn(v, other);
            }
            partial[j] = v;
        }
        #pragma unroll
        for (int h = 1; h < stripes; h *= 2) {
            #pragma unroll
            for (int j = 0; j < stripes; j += 2*h) {
                float a = partial[j], b = partial[j+h];
                partial[j] = (blockIdx.x & h) ? __fsub_rn(a, b) : __fadd_rn(a, b);
            }
        }
        transformed[k*32 + lane] = __fmul_rn(partial[0], normalization);
    }
    __syncthreads();
    for (int kp = threadIdx.x/32 + blockIdx.y*(blockDim.x/32); kp < K;
         kp += gridDim.y*(blockDim.x/32)) {
        float result;
        if constexpr (K == 1) {
            result = transformed[lane];
        } else {
            float sum[4] = {};
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                constexpr bool groups_of_three = K == 12;
                int group = groups_of_three ? k/3 : (k/8)%4;
                sum[group] = __fadd_rn(sum[group], matrix[kp*K+k]*transformed[k*32+lane]);
            }
            if constexpr (K == 68)
                result = __fadd_rn(__fadd_rn(sum[0],sum[1]),__fadd_rn(sum[2],sum[3]));
            else
                result = __fadd_rn(__fadd_rn(__fadd_rn(sum[0],sum[1]),sum[2]),sum[3]);
        }
        int i = kp*P + column;
        if constexpr (Input) {
            static_cast<__half*>(out)[i] = __float2half(result*factor);
        } else {
            auto y = __float2bfloat16(result*(static_cast<const float*>(scales)[i]*factor));
            static_cast<__nv_bfloat16*>(out)[i] = add_zero ?
                __float2bfloat16(__fadd_rn(__bfloat162float(y),0.0f)) : y;
        }
    }
}

template<bool Input>
static bool launch_hadamard_columns(int k, int p, void* out, const void* x,
                                    const float* matrix, const void* scales,
                                    float factor, float normalization, bool add_zero,
                                    cudaStream_t stream) {
    // Tuned on SM80. The 1024-wide, K=1 case is faster on the original path.
#define QTIP_HAD_COLUMNS(K, P, WARPS, GROUPS) \
    if (k == K && p == P) { \
        kernel_hadamard_columns<Input,K,P><<<dim3(P/32,GROUPS),32*WARPS,0,stream>>>( \
            out,x,matrix,scales,factor,normalization,add_zero); \
        gpuErrchk(cudaPeekAtLastError()); \
        return true; \
    }
    QTIP_HAD_COLUMNS(20, 256, 32, 1)
    QTIP_HAD_COLUMNS(68, 256, 16, 4)
    QTIP_HAD_COLUMNS(12, 512, 16, 1)
    QTIP_HAD_COLUMNS(12, 1024, 16, 1)
    QTIP_HAD_COLUMNS(20, 512, 32, 1)
#undef QTIP_HAD_COLUMNS
    return false;
}
