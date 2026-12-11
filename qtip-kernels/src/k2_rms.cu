// Single-token Qwen3.5 RMSNorm. Follow ATen's contiguous FP32 MeanOps
// input_vec_size=4 reduction and its two distinct block/warp trees on sm80.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

namespace {
using bf16 = __nv_bfloat16;
// Explicit PTX rounding also excludes FTZ inherited from the extension's fast-math flags.
__device__ __forceinline__ float add(float a, float b) {
    float c;
    asm("add.rn.f32 %0,%1,%2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}
__device__ __forceinline__ float mul(float a, float b) {
    float c;
    asm("mul.rn.f32 %0,%1,%2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}
template <int D, int Threads, bool Cached>
__global__ void rms_decode(const bf16 *x, const void *weight, bf16 *y, int64_t stride, float eps) {
    const int t = threadIdx.x;
    x += blockIdx.x * stride;
    y += blockIdx.x * D;
    float partial[4] = {};
    for (int j = t * 4; j < D; j += Threads * 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = __bfloat162float(x[j + i]);
            partial[i] = add(partial[i], mul(v, v));
        }
    }
    float sum = add(add(add(partial[0], partial[1]), partial[2]), partial[3]);
    __shared__ float scratch[Threads];
    scratch[t] = sum;
    for (int jump = Threads / 2; jump >= 32; jump /= 2) {
        __syncthreads();
        if (t < jump)
            scratch[t] = sum = add(sum, scratch[t + jump]);
    }
    if (t < 32) {
#pragma unroll
        for (int k = 1; k < 32; k *= 2)
            sum = add(sum, __shfl_down_sync(0xffffffff, sum, k));
        if (!t)
            scratch[0] = rsqrtf(add(mul(sum, 1.f / D), eps));
    }
    __syncthreads();
    float inv = scratch[0];
    for (int j = t; j < D; j += Threads) {
        float scale = Cached ? static_cast<const float *>(weight)[j]
                             : add(1.f, __bfloat162float(static_cast<const bf16 *>(weight)[j]));
        y[j] = __float2bfloat16_rn(mul(mul(__bfloat162float(x[j]), inv), scale));
    }
}
template <int Width, int Threads>
void launch_rms(const at::Tensor &x, const at::Tensor &weight, at::Tensor &output, float eps,
                cudaStream_t stream) {
    auto input = static_cast<const bf16 *>(x.const_data_ptr());
    auto out = static_cast<bf16 *>(output.data_ptr());
    auto stride = x.stride(-2);
    auto rows = x.size(-2);
    // The diagnostic FP32 argument already contains the offset. Production
    // passes the live BF16 parameter so state_dict loads and edits take effect.
    if (weight.scalar_type() == at::kFloat)
        rms_decode<Width, Threads, true>
            <<<rows, Threads, 0, stream>>>(input, weight.const_data_ptr(), out, stride, eps);
    else
        rms_decode<Width, Threads, false>
            <<<rows, Threads, 0, stream>>>(input, weight.const_data_ptr(), out, stride, eps);
}
} // namespace

at::Tensor k2_rms_decode(at::Tensor x, at::Tensor w, double eps) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() >= 2 && x.stride(-1) == 1 &&
                    w.device() == x.device() && w.dim() == 1 && w.is_contiguous() &&
                    w.numel() == x.size(-1) &&
                    (w.scalar_type() == at::kBFloat16 || w.scalar_type() == at::kFloat),
                "invalid k2 RMSNorm tensors");
    int64_t d = x.size(-1), rows = x.numel() / std::max<int64_t>(d, 1), stride = x.stride(-2);
    TORCH_CHECK(x.size(-2) == rows && stride >= d &&
                    ((d == 5120 && rows == 1) || (d == 256 && (rows == 4 || rows == 24))),
                "unsupported k2 RMSNorm shape");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (d == 5120)
        launch_rms<5120, 512>(x, w, y, eps, stream);
    else if (rows == 4)
        launch_rms<256, 64>(x, w, y, eps, stream);
    else
        launch_rms<256, 32>(x, w, y, eps, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

namespace {
__device__ __forceinline__ float fma_square(float v, float acc) {
    float out;
    asm("fma.rn.f32 %0,%1,%1,%2;" : "=f"(out) : "f"(v), "f"(acc));
    return out;
}
__device__ __forceinline__ float reciprocal(float v) {
    float out;
    asm("div.full.f32 %0,0f3F800000,%1;" : "=f"(out) : "f"(v));
    return out;
}

// FLA's sm80 layouts assign four or eight consecutive values per lane.
// Keep its local FMA order, butterfly tree and FP32 gate evaluation.
template <int Items>
__global__ void gated_rms_decode(const bf16 *x, const bf16 *gate, const bf16 *weight, bf16 *y, float eps) {
    constexpr int lanes = 128 / Items;
    int row = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (row >= 48)
        return;
    int col = (threadIdx.x % lanes) * Items;
    float values[Items];
#pragma unroll
    for (int j = 0; j < Items; j++)
        values[j] = __bfloat162float(x[row * 128 + col + j]);
    float sum = fma_square(values[0], mul(values[1], values[1]));
#pragma unroll
    for (int j = 2; j < Items; j++)
        sum = fma_square(values[j], sum);
#pragma unroll
    for (int offset = lanes / 2; offset; offset /= 2)
        sum = add(sum, __shfl_xor_sync(0xffffffff, sum, offset, lanes));
    float var = add(eps, mul(sum, 1.f / 128)), root;
    asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(root) : "f"(var));
    float inv = reciprocal(root);
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int idx = row * 128 + col + j;
        float g = __bfloat162float(gate[idx]), e;
        float arg = mul(-g, 0x1.715476p+0f);
        asm("ex2.approx.f32 %0,%1;" : "=f"(e) : "f"(arg));
        float v = mul(mul(values[j], inv), __bfloat162float(weight[col + j]));
        y[idx] = __float2bfloat16_rn(mul(mul(v, g), reciprocal(add(e, 1.f))));
    }
}
} // namespace

at::Tensor k2_gated_rms_decode(at::Tensor x, at::Tensor g, at::Tensor w, double eps, int64_t items) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(0) == 48 &&
                    x.size(1) == 128 && x.is_contiguous() && g.sizes() == x.sizes() && g.is_contiguous() &&
                    w.dim() == 1 && w.numel() == 128 && w.is_contiguous() && w.device() == x.device() &&
                    g.device() == x.device() && w.scalar_type() == x.scalar_type() &&
                    g.scalar_type() == x.scalar_type() && (items == 4 || items == 8),
                "invalid k2 gated RMSNorm arguments");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty_like(x);
    auto in = static_cast<const bf16 *>(x.const_data_ptr()),
         z = static_cast<const bf16 *>(g.const_data_ptr());
    auto scale = static_cast<const bf16 *>(w.const_data_ptr());
    auto out = static_cast<bf16 *>(y.data_ptr());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (items == 4)
        gated_rms_decode<4><<<12, 128, 0, stream>>>(in, z, scale, out, eps);
    else
        gated_rms_decode<8><<<6, 128, 0, stream>>>(in, z, scale, out, eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// The contiguous FP32 temporary in the ATen reference has one reduction
// per row. For 5..128 tokens ATen vectorizes four FP32 inputs per lane;
// its block width is 512 / min(16, last_pow2(number_of_rows)).
at::Tensor k2_rms_short_prefill(at::Tensor x, at::Tensor w, double eps) {
    auto d = x.size(-1);
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && w.device() == x.device() &&
                w.scalar_type() == at::kBFloat16 && w.dim() == 1 && w.is_contiguous() &&
                w.numel() == d && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) >= d,
                "invalid short prefill RMSNorm arguments");
    auto rows = x.size(0);
    TORCH_CHECK((d == 5120 && rows >= 5 && rows <= 128) ||
                (d == 256 && rows >= 20 && rows <= 128 * 24), "unsupported short prefill shape");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (d == 256)
        launch_rms<256, 32>(x, w, y, eps, stream);
    else if (rows >= 16)
        launch_rms<5120, 32>(x, w, y, eps, stream);
    else if (rows >= 8)
        launch_rms<5120, 64>(x, w, y, eps, stream);
    else
        launch_rms<5120, 128>(x, w, y, eps, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
