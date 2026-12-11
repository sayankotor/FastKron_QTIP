#include <torch/extension.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include "k4_abc.h"

namespace py=pybind11;
namespace {
struct K4Projection {
    at::Tensor packed,lut,ha,su,hc,sv;
    int n,m,ka,kc;
    float scale;
    c10::cuda::CUDAStream prepared_stream;
    at::cuda::CUDAEvent ready;
    K4Plan run_plan,trace_plan;
    at::Tensor scratch_a,scratch_b;

    K4Projection(at::Tensor packed,at::Tensor lut,at::Tensor ha,at::Tensor su,
                 at::Tensor hc,at::Tensor sv,float scale,int ka,int kc):
        packed(packed),lut(lut),ha(ha),su(su),hc(hc),sv(sv),n(su.numel()),m(sv.numel()),
        ka(ka),kc(kc),scale(scale),prepared_stream(c10::cuda::getCurrentCUDAStream(su.device().index())) {
        const auto dev=su.device();
        TORCH_CHECK(dev.is_cuda() && scale==32 && ka>0 && kc>0 && n%ka==0 && m%kc==0);
        for(const auto& t:{packed,lut,ha,su,hc,sv}) {
            TORCH_CHECK(t.device()==dev && t.is_contiguous() && !t.is_neg());
        }
        TORCH_CHECK(packed.scalar_type()==at::kInt && packed.numel()==int64_t(m)*n/8 &&
                    lut.scalar_type()==at::kHalf && lut.numel()==1024 &&
                    su.scalar_type()==at::kBFloat16 && sv.scalar_type()==at::kFloat &&
                    ha.scalar_type()==at::kFloat && hc.scalar_type()==at::kFloat &&
                    ha.numel()==(ka==1?0:ka*ka) && hc.numel()==(kc==1?0:kc*kc));
        c10::cuda::CUDAGuard guard(dev);
        run_plan=k4_select(m,n,ka,kc,false);
        trace_plan=k4_select(m,n,ka,kc,true);
        if(run_plan.blocks && trace_plan.blocks) {
            scratch_a=at::empty({n},lut.options());
            scratch_b=at::empty({std::max(n,m)},sv.options());
            ready.record(prepared_stream);
        }
    }
    at::Tensor run(at::Tensor x,std::vector<at::Tensor>* trace=nullptr) {
        TORCH_CHECK(run_plan.blocks && trace_plan.blocks && x.device()==su.device() &&
                    x.scalar_type()==at::kBFloat16 && x.dim() && x.size(-1)==n && x.numel()==n);
        c10::cuda::CUDAGuard guard(x.device());
        auto stream=c10::cuda::getCurrentCUDAStream(x.device().index());
        const bool reuse=stream==prepared_stream && !trace;
        if(stream!=prepared_stream) {
            ready.block(stream);
            for(const auto& v:{packed,lut,ha,su,hc,sv})
                if(v.numel())c10::cuda::CUDACachingAllocator::recordStream(v.storage().data_ptr(),stream);
        }
        auto contiguous=x.resolve_neg().contiguous();
        auto a=reuse?scratch_a:at::empty_like(scratch_a);
        auto work=reuse?scratch_b:at::empty_like(scratch_b);
        auto shape=x.sizes().vec();shape.back()=m;
        auto output=at::empty(shape,x.options());
        VerticalArgs args{contiguous.data_ptr(),su.data_ptr(),ha.data_ptr<float>(),a.data_ptr(),
            packed.data_ptr(),lut.data_ptr(),work.data_ptr<float>(),nullptr,hc.data_ptr<float>(),
            sv.data_ptr<float>(),output.data_ptr(),scale,1.f/scale,float(1./std::sqrt(n)),float(1./std::sqrt(m))};
        K4Trace intermediate{};
        if(trace) {
            const auto f=sv.options();
            *trace={at::empty({1,n},f),at::empty({1,n},f),a.view({1,n}),at::empty({1,m},f),
                    at::empty({1,m},f),at::empty({1,m},f),output};
            intermediate={(*trace)[0].data_ptr<float>(),(*trace)[1].data_ptr<float>(),
                          (*trace)[4].data_ptr<float>(),(*trace)[5].data_ptr<float>()};
            args.raw_b=(*trace)[3].data_ptr<float>();
        }
        k4_launch(trace?trace_plan:run_plan,args,intermediate);
        return output;
    }
};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    py::class_<K4Projection,std::shared_ptr<K4Projection>>(m,"Projection")
        .def("__call__",[](K4Projection& p,at::Tensor x){return p.run(x);})
        .def("intermediates",[](K4Projection& p,at::Tensor x){
            std::vector<at::Tensor> trace;p.run(x,&trace);return trace;});
    m.def("prepare",[](at::Tensor packed,at::Tensor lut,at::Tensor ha,at::Tensor su,
                       at::Tensor hc,at::Tensor sv,float scale,int ka,int kc){
        auto plan=std::make_shared<K4Projection>(packed,lut,ha,su,hc,sv,scale,ka,kc);
        return plan->run_plan.blocks && plan->trace_plan.blocks?plan:std::shared_ptr<K4Projection>{};});
}
