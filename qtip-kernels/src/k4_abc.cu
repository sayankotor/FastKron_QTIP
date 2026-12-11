#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include "inference.cu"
#include "k2_vertical.cuh"
#include "k4_abc.h"

namespace {
template<int M, int N, int KA, int KC, bool Trace>
__global__ __launch_bounds__(BLOCK_SIZE,1)
void k4_abc(VerticalArgs a, K4Trace trace) {
    constexpr int P=N/KA, H=M/KC/32;
    extern __shared__ float tile[];
    const auto grid=cooperative_groups::this_grid();
    const int first=blockIdx.x*blockDim.x+threadIdx.x;
    const int stride=gridDim.x*blockDim.x;
    vertical::input_wht<KA,P>(a,tile);
    grid.sync();
    for(int i=first;i<N;i+=stride) {
        const float v=vertical::dot<KA>(a.ha+(i/P)*KA,a.work+i%P,P);
        static_cast<half*>(a.a)[i]=__float2half_rn(v*a.inv_scale);
        if constexpr(Trace) {
            trace.scaled_in[i]=__bfloat162float(static_cast<const __nv_bfloat16*>(a.x)[i]) *
                               __bfloat162float(static_cast<const __nv_bfloat16*>(a.su)[i]);
            trace.had_in[i]=v;
        }
    }
    grid.sync();
    // R=4 selects the four-bit trellis loaders, byte permutations and MMA operands.
    // Vector dimension is two (log2 V=1); each int32 contains eight weights.
    decode_matvec_tiles<16,9,4,1,M,1,N,true>(a.work,static_cast<const uint32_t*>(a.trellis),
        static_cast<const half2*>(a.a),static_cast<const half2*>(a.lut),Trace?a.raw_b:nullptr);
    grid.sync();
    for(int low=blockIdx.x;low<32;low+=gridDim.x) {
        vertical::output_column<KC,M/KC>(a,tile,low);
        __syncthreads();
        for(int j=threadIdx.x;j<KC*H;j+=blockDim.x) {
            const int idx=j*32+low;
            const float v=KC==1?tile[j%H]:vertical::dot<KC>(a.hc+(j/H)*KC,tile+j%H,H);
            const float scaled=v*(a.sv[idx]*a.scale);
            auto value=__float2bfloat16_rn(scaled);
            static_cast<__nv_bfloat16*>(a.out)[idx]=__float2bfloat16_rn(__fadd_rn(__bfloat162float(value),0.f));
            if constexpr(Trace) {trace.had_out[idx]=v;trace.scaled_out[idx]=scaled;}
        }
        __syncthreads();
    }
}

template<int M,int N,int KA,int KC,bool Trace>
K4Plan plan() {
    int device,coop,sms,per_sm,major,minor;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,device));
    if(major!=8 || minor!=0 || !coop)return {};
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
    auto f=k4_abc<M,N,KA,KC,Trace>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,vertical::smem_bytes));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,f,BLOCK_SIZE,vertical::smem_bytes));
    return {reinterpret_cast<const void*>(f),std::min(M/32,sms*per_sm)};
}
} // namespace

K4Plan k4_select(int m,int n,int ka,int kc,bool trace) {
#define SHAPE(M,N,KA,KC) if(m==M && n==N && ka==KA && kc==KC) \
    return trace ? plan<M,N,KA,KC,true>() : plan<M,N,KA,KC,false>();
    SHAPE(1024,5120,20,1)
    SHAPE(5120,5120,20,20)
    SHAPE(5120,6144,12,20)
    SHAPE(5120,17408,68,20)
    SHAPE(6144,5120,20,12)
    SHAPE(10240,5120,20,20)
    SHAPE(12288,5120,20,12)
    SHAPE(17408,5120,20,68)
#undef SHAPE
    return {};
}
void k4_launch(K4Plan plan,VerticalArgs a,K4Trace trace) {
    void* params[]={&a,&trace};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(plan.fn,dim3(plan.blocks),dim3(BLOCK_SIZE),
        params,vertical::smem_bytes,at::cuda::getCurrentCUDAStream()));
}
