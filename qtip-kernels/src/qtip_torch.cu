#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/Atomic.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#include <torch/types.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include "inference.cu"
#include "hadamard_decode.cuh"

using namespace torch::indexing;

template <uint32_t L, uint32_t S, uint32_t R, uint32_t V, uint32_t M, uint32_t N, uint32_t K>
__host__ static void decompress_matvec(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    CHECK_INPUT(out);
    TORCH_CHECK(out.dim() == 2);
    TORCH_CHECK(out.scalar_type() == torch::kFloat32);

    CHECK_INPUT(compressed);
    TORCH_CHECK(compressed.dim() == 1);
    TORCH_CHECK(compressed.scalar_type() == torch::kInt32);

    CHECK_INPUT(x);
    TORCH_CHECK(x.dim() == 2);
    TORCH_CHECK(x.scalar_type() == torch::kFloat16);

    CHECK_INPUT(codebook);
    TORCH_CHECK(codebook.dim() == 1);
    TORCH_CHECK(codebook.scalar_type() == torch::kFloat16);

    size_t m = out.size(0);
    size_t n = out.size(1);
    size_t k = x.size(0);

    TORCH_CHECK(m == M);
    //TORCH_CHECK(n == N);
    TORCH_CHECK(k == K);
    TORCH_CHECK(compressed.numel() * 32 == R * m * k);
    TORCH_CHECK(x.size(1) == n);
    TORCH_CHECK(codebook.size(0) == 1<<(S+V));

    at::DeviceGuard guard(x.device());
    
    decompress_matvec_ptr<L, S, R, V, M, N, K>(
            reinterpret_cast<float *>(out.data_ptr<float>()),
            reinterpret_cast<const uint32_t *>(compressed.data_ptr<int32_t>()),
            reinterpret_cast<const half2 *>(x.data_ptr<c10::Half>()),
            reinterpret_cast<const half2 *>(codebook.data_ptr<c10::Half>()),
            at::cuda::getCurrentCUDAStream()
    );
}


__host__ extern void decompress_matvec_16_9_2_1_5120_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 5120U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_5120_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 5120U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_5120_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 5120U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_1024_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 1024U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_1024_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 1024U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_1024_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 1024U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_8192_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 8192U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_8192_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 8192U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_8192_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 8192U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_5120_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 5120U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_5120_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 5120U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_5120_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 5120U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_5120_1_1024(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 5120U, 1U, 1024U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_5120_1_1024(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 5120U, 1U, 1024U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_5120_1_1024(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 5120U, 1U, 1024U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_8192_1_3072(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 8192U, 1U, 3072U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_1024_1_3072(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 1024U, 1U, 3072U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_3072_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 3072U, 1U, 8192U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_3072_1_3072(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 3072U, 1U, 3072U>(out, compressed, x, codebook);
}



__host__ extern void decompress_matvec_16_9_2_1_53248_1_16384(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 53248U, 1U, 16384U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_53248_1_16384(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 53248U, 1U, 16384U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_53248_1_16384(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 53248U, 1U, 16384U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_16384_1_53248(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 16384U, 1U, 53248U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_16384_1_53248(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 16384U, 1U, 53248U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_16384_1_53248(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 16384U, 1U, 53248U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_256_1_256(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 256U, 1U, 256U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_1024_1_16384(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 1024U, 1U, 16384U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_1024_1_16384(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 1024U, 1U, 16384U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_1024_1_16384(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 1024U, 1U, 16384U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_16384_1_16384(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 16384U, 1U, 16384U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_16384_1_16384(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 16384U, 1U, 16384U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_16384_1_16384(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 16384U, 1U, 16384U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_4096_1_14336(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 4096U, 1U, 14336U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_4096_1_14336(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 4096U, 1U, 14336U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_4096_1_14336(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 4096U, 1U, 14336U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_14336_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 14336U, 1U, 4096U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_14336_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 14336U, 1U, 4096U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_14336_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 14336U, 1U, 4096U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_1024_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 1024U, 1U, 4096U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_1024_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 1024U, 1U, 4096U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_1024_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 1024U, 1U, 4096U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_4096_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 4096U, 1U, 4096U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_4096_1_11008(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 4096U, 1U, 11008U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_11008_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 11008, 1U, 4096U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_12288_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 12288U, 1U, 4096U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_4096_1_12288(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 4096U, 1U, 12288U>(out, compressed, x, codebook);
}//

__host__ extern void decompress_matvec_16_9_2_1_22016_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 22016, 1U, 4096U>(out, compressed, x, codebook);
}



__host__ extern void decompress_matvec_16_9_2_1_8192_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 8192U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_10240_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 10240U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_10240_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 10240U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_10240_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 10240U, 1U, 8192U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_57344_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 57344U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_57344_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 57344U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_57344_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 57344U, 1U, 8192U>(out, compressed, x, codebook);
}



__host__ extern void decompress_matvec_16_9_2_1_8192_1_1024(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 8192U, 1U, 1024U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_8192_1_28672(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 8192U, 1U, 28672U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_2_1_28672_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 28672U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_1024_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 1024, 1U, 8192U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_3_1_256_1_256(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 256U, 1U, 256U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_4096_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 4096U, 1U, 4096U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_3_1_4096_1_11008(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 4096U, 1U, 11008U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_3_1_11008_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 11008, 1U, 4096U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_3_1_12288_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 12288U, 1U, 4096U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_4096_1_12288(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 4096U, 1U, 12288U>(out, compressed, x, codebook);
}//

__host__ extern void decompress_matvec_16_9_3_1_22016_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 22016, 1U, 4096U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_8192_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 8192U, 1U, 8192U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_3_1_8192_1_1024(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 8192U, 1U, 1024U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_3_1_8192_1_28672(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 8192U, 1U, 28672U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_3_1_28672_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 28672U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_3_1_1024_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 1024, 1U, 8192U>(out, compressed, x, codebook);
}



__host__ extern void decompress_matvec_16_9_4_1_256_1_256(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 256U, 1U, 256U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_4096_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 4096U, 1U, 4096U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_4096_1_11008(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 4096U, 1U, 11008U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_11008_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 11008, 1U, 4096U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_12288_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 12288U, 1U, 4096U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_4096_1_12288(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 4096U, 1U, 12288U>(out, compressed, x, codebook);
}//

__host__ extern void decompress_matvec_16_9_4_1_22016_1_4096(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 22016, 1U, 4096U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_8192_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 8192U, 1U, 8192U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_8192_1_1024(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 8192U, 1U, 1024U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_8192_1_28672(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 8192U, 1U, 28672U>(out, compressed, x, codebook);
}


__host__ extern void decompress_matvec_16_9_4_1_28672_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 28672U, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_1024_1_8192(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 1024, 1U, 8192U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_27648_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 27648U, 1U, 5120U>(out, compressed, x, codebook);
}
__host__ extern void decompress_matvec_16_9_3_1_27648_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 27648U, 1U, 5120U>(out, compressed, x, codebook);
}
__host__ extern void decompress_matvec_16_9_4_1_27648_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 27648U, 1U, 5120U>(out, compressed, x, codebook);
}
__host__ extern void decompress_matvec_16_9_2_1_5120_1_27648(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 5120U, 1U, 27648U>(out, compressed, x, codebook);
}
__host__ extern void decompress_matvec_16_9_3_1_5120_1_27648(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 3U, 1U, 5120U, 1U, 27648U>(out, compressed, x, codebook);
}
__host__ extern void decompress_matvec_16_9_4_1_5120_1_27648(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 5120U, 1U, 27648U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_10240_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 10240U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_12288_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 12288U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_17408_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 17408U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_5120_1_17408(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 5120U, 1U, 17408U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_5120_1_6144(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 5120U, 1U, 6144U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_2_1_6144_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 2U, 1U, 6144U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_10240_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 10240U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_12288_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 12288U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_17408_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 17408U, 1U, 5120U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_5120_1_17408(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 5120U, 1U, 17408U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_5120_1_6144(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 5120U, 1U, 6144U>(out, compressed, x, codebook);
}

__host__ extern void decompress_matvec_16_9_4_1_6144_1_5120(
        torch::Tensor &out,
        torch::Tensor &compressed,
        torch::Tensor &x,
        torch::Tensor &codebook
) {
    decompress_matvec<16U, 9U, 4U, 1U, 6144U, 1U, 5120U>(out, compressed, x, codebook);
}

// Ядро C (выходное): выход-Hadamard (WHT + K×K) + ×(SV·scale) + каст→bf16, за
// один запуск. Повторяет matmul_hadU_cuda(x, hadK, K) затем x*(SV*scale):
//   reshape x[m] -> [K, pow2]; WHT по pow2 (×m^-0.5); H_K @ (по оси K); *SV*scale.
// Промежуточные в fp32 (shared/регистры). K==1 (m — степень двойки) => без K×K.
// Один блок на вектор; весь x[m] резидентен в shared (<=68 КБ для m<=17408).
// ============================================================================
// gridDim.x = G блоков на вектор (сплит по pow2-столбцам). Каждый блок грузит весь x[m]
// в свой shared и делает ПОЛНЫЙ WHT (повтор дёшев при больших K), затем считает K×K только
// для своего диапазона столбцов p (дорогая часть m·K делится по блокам). Записи блоков по
// непересекающимся p → без гонок. G=1 => прежнее single-block поведение.
// Match the FP32 reduction tree used by eager cuBLAS for the 27B projection
// shapes on SM80. These matrices contain +/-1, so the only rounding in the
// dot product is from summation and the preceding WHT normalization.
__device__ static float hadamard_dot(const float *row, const float *wht,
                                     int stride, int K, float normalization) {
    float partial[4] = {};
    for (int k = 0; k < K; ++k) {
        int group = 0;
        if (K == 12) group = k / 3;
        else if (K == 20 || K == 68) group = (k / 8) % 4;
        float v = __fmul_rn(wht[k * stride], normalization);
        partial[group] = __fadd_rn(partial[group], row[k] * v);
    }
    if (K == 68)
        return __fadd_rn(__fadd_rn(partial[0], partial[1]),
                         __fadd_rn(partial[2], partial[3]));
    return __fadd_rn(__fadd_rn(__fadd_rn(partial[0], partial[1]),
                               partial[2]), partial[3]);
}

__global__ static void kernel_out_hadamard(
        __nv_bfloat16 *__restrict__ out,        // [m]
        const float   *__restrict__ x,          // [m] fp32 (выход matvec)
        const float   *__restrict__ hadK,       // [K*K] fp32 (не читается при K==1)
        const float *__restrict__ SV,           // [m] full-precision output scales
        float scale, int m, int K, int pow2, float inv_sqrt_m, bool add_zero
) {
    extern __shared__ float s[];                // [m]
    const int t = threadIdx.x, B = blockDim.x;
    for (int i = t; i < m; i += B) s[i] = x[i];
    __syncthreads();
    // WHT по оси pow2 для каждой из K строк (butterfly, как в dev_fused_C.fwht)
    const int halfPow2 = pow2 >> 1;
    for (int h = 1; h < pow2; h <<= 1) {
        const int lg = __ffs(h) - 1;            // log2(h)
        for (int idx = t; idx < (m >> 1); idx += B) {
            int k   = idx / halfPow2;
            int j   = idx - k * halfPow2;
            int off = j & (h - 1);
            int blk = j >> lg;
            int p0  = blk * (h << 1) + off;
            int base = k * pow2;
            float a = s[base + p0], b = s[base + p0 + h];
            s[base + p0] = a + b;  s[base + p0 + h] = a - b;
        }
        __syncthreads();
    }
    // диапазон столбцов [pBeg, pEnd) этого блока
    const int G = gridDim.x;
    const int colsPer = (pow2 + G - 1) / G;
    const int pBeg = blockIdx.x * colsPer;
    const int pEnd = min(pBeg + colsPer, pow2);
    const int nCols = pEnd - pBeg;
    if (nCols <= 0) return;
    // K×K (по оси K) для своих столбцов + нормировка m^-0.5 + ×SV·scale + каст
    const int work = K * nCols;                 // (kp, p) этого блока
    for (int w = t; w < work; w += B) {
        int kp = w / nCols;
        int p  = pBeg + (w - kp * nCols);
        float acc;
        if (K == 1) {
            acc = s[p] * inv_sqrt_m;            // K==1: pow2==m, kp==0
        } else {
            acc = hadamard_dot(hadK + kp * K, s + p, pow2, K, inv_sqrt_m);
        }
        int i = kp * pow2 + p;
        float sv = SV[i] * scale;
        auto value = __float2bfloat16(acc * sv);
        // Match PyTorch's BF16 scalar add, including zero sign and NaN conversion.
        out[i] = add_zero ? __float2bfloat16(__fadd_rn(__bfloat162float(value), 0.0f)) : value;
    }
}

// ============================================================================
// Ядро A (входное): ×SU → WHT(×n^-0.5) → (hk.T)@ → /scale → каст fp16, за один запуск.
// Повторяет x*SU -> matmul_hadUt_cuda(.,had_left,K)/scale -> .to(fp16). Вход bf16 [n],
// выход fp16 [n] (scratch для matvec). hadK = hk.T (host транспонирует → индексация как в C).
// Multi-block по столбцам (как ядро C). K==1 => без K×K.
// ============================================================================
__global__ static void kernel_in_hadamard(
        __half        *__restrict__ out,        // [n] fp16 (вход matvec)
        const __nv_bfloat16 *__restrict__ x,    // [n] bf16 (вход линейки)
        const float   *__restrict__ hadK,       // [K*K] fp32 = hk.T (не читается при K==1)
        const __nv_bfloat16 *__restrict__ SU,   // [n] ±1
        float inv_scale, int n, int K, int pow2, float inv_sqrt_n
) {
    extern __shared__ float s[];                // [n]
    const int t = threadIdx.x, B = blockDim.x;
    for (int i = t; i < n; i += B)              // ×SU прямо на загрузке (в fp32)
        s[i] = __bfloat162float(x[i]) * __bfloat162float(SU[i]);
    __syncthreads();
    const int halfPow2 = pow2 >> 1;
    for (int h = 1; h < pow2; h <<= 1) {
        const int lg = __ffs(h) - 1;
        for (int idx = t; idx < (n >> 1); idx += B) {
            int k = idx / halfPow2, j = idx - k * halfPow2;
            int off = j & (h - 1), blk = j >> lg;
            int p0 = blk * (h << 1) + off, base = k * pow2;
            float a = s[base + p0], b = s[base + p0 + h];
            s[base + p0] = a + b;  s[base + p0 + h] = a - b;
        }
        __syncthreads();
    }
    const int G = gridDim.x, colsPer = (pow2 + G - 1) / G;
    const int pBeg = blockIdx.x * colsPer, pEnd = min(pBeg + colsPer, pow2);
    const int nCols = pEnd - pBeg;
    if (nCols <= 0) return;
    const int work = K * nCols;
    for (int w = t; w < work; w += B) {
        int kp = w / nCols, p = pBeg + (w - kp * nCols);
        float acc;
        if (K == 1) { acc = s[p] * inv_sqrt_n; }
        else {
            acc = hadamard_dot(hadK + kp * K, s + p, pow2, K, inv_sqrt_n);
        }
        out[kp * pow2 + p] = __float2half(acc * inv_scale);
    }
}

__host__ extern void in_hadamard(
        torch::Tensor &out,      // [n] fp16
        torch::Tensor &x,        // [n] bf16
        torch::Tensor &hadK,     // [K,K] fp32 = hk.T (пустой при K==1)
        torch::Tensor &SU,       // [n] bf16 (±1)
        double scale,
        int64_t K
) {
    int n = x.numel();
    int pow2 = n / (int)K;
    float inv_sqrt_n = (float)(1.0 / sqrt((double)n));
    float inv_scale = 1.0f / (float)scale;
    if (K != 1 && launch_hadamard_columns<true>(K, pow2, out.data_ptr<at::Half>(),
            x.data_ptr<at::BFloat16>(), hadK.data_ptr<float>(), SU.data_ptr<at::BFloat16>(),
            inv_scale, inv_sqrt_n, false, at::cuda::getCurrentCUDAStream())) return;
    const int B = 1024;
    size_t smem = (size_t)n * sizeof(float);
    static bool s_set = false;
    if (!s_set) {
        cudaFuncSetAttribute(kernel_in_hadamard,
                cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);
        s_set = true;
    }
    const float *hadKp = (K == 1) ? nullptr : hadK.data_ptr<float>();
    long nk = (long)n * (long)K;
    int G = (int)(nk / 131072); if (G < 1) G = 1; if (G > 16) G = 16; if (G > pow2) G = pow2;
    kernel_in_hadamard<<<G, B, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<__half *>(out.data_ptr<at::Half>()),
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr<at::BFloat16>()),
        hadKp,
        reinterpret_cast<const __nv_bfloat16 *>(SU.data_ptr<at::BFloat16>()),
        inv_scale, n, (int)K, pow2, inv_sqrt_n);
    gpuErrchk(cudaPeekAtLastError());
}

__host__ extern void out_hadamard(
        torch::Tensor &out,      // [m] bf16
        torch::Tensor &x,        // [m] fp32
        torch::Tensor &hadK,     // [K,K] fp32 (пустой при K==1)
        torch::Tensor &SV,       // [m] bf16 (±1)
        double scale,
        int64_t K, bool add_zero
) {
    int m = x.numel();
    int pow2 = m / (int)K;
    float inv_sqrt_m = (float)(1.0 / sqrt((double)m));
    const int B = 1024;
    size_t smem = (size_t)m * sizeof(float);
    static bool s_set = false;
    if (!s_set) {
        cudaFuncSetAttribute(kernel_out_hadamard,
                cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);
        s_set = true;
    }
    const float *hadKp = (K == 1) ? nullptr : hadK.data_ptr<float>();
    // multi-block только при большом m·K (K×K-доминированные шейпы, напр. m=17408,K=68);
    // малые m·K остаются single-block (G=1). Порог ~128K, кап 16 блоков.
    long mk = (long)m * (long)K;
    int G = (int)(mk / 131072);
    if (G < 1) G = 1;
    if (G > 16) G = 16;
    if (G > pow2) G = pow2;                 // не больше, чем столбцов
    const auto sv_fp32 = SV.to(at::kFloat);
    if (K != 1 && launch_hadamard_columns<false>(K, pow2, out.data_ptr<at::BFloat16>(),
            x.data_ptr<float>(), hadK.data_ptr<float>(), sv_fp32.data_ptr<float>(),
            (float)scale, inv_sqrt_m, add_zero, at::cuda::getCurrentCUDAStream())) return;
    kernel_out_hadamard<<<G, B, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr<at::BFloat16>()),
        x.data_ptr<float>(), hadKp,
        sv_fp32.data_ptr<float>(),
        (float)scale, m, (int)K, pow2, inv_sqrt_m, add_zero);
    gpuErrchk(cudaPeekAtLastError());
}

#include "k2_vertical.cuh"
#include "k2_gate_up.cuh"
