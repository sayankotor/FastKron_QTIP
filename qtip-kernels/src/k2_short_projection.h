// Host orchestration only. The CUfunctions are Triton's existing SM80 binaries.
// Keep their Python owners alive for the lifetime of the prepared call.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <dlfcn.h>
namespace k2_short {
struct Launch {
    CUfunction fn;
    std::string name;
    unsigned grid[3], threads, shared;
    std::vector<uint32_t> scalars;
    pybind11::object owner;

    explicit Launch(pybind11::tuple desc) {
        owner = desc[0];
        name = owner.attr("name").cast<std::string>();
        fn = reinterpret_cast<CUfunction>(owner.attr("function").cast<uintptr_t>());
        auto blocks = desc[1].cast<std::array<unsigned,3>>();
        std::copy(blocks.begin(), blocks.end(), grid);
        auto meta = owner.attr("metadata");
        threads = meta.attr("num_warps").cast<unsigned>() * 32;
        shared = meta.attr("shared").cast<unsigned>();
        scalars = desc[2].cast<std::vector<uint32_t>>();
        TORCH_CHECK(scalars.size() <= 2 && threads && fn);
    }
    void operator()(CUstream stream, std::initializer_list<void*> tensors) const {
        using F = decltype(&cuLaunchKernel);
        static auto driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        static auto launch = driver ? reinterpret_cast<F>(dlsym(driver, "cuLaunchKernel")) : nullptr;
        TORCH_CHECK(launch, "CUDA driver launch is unavailable");
        void* args[9];
        unsigned count=0;
        for (auto &ptr:tensors) args[count++]=const_cast<void*>(static_cast<const void*>(&ptr));
        for (auto &word:scalars) args[count++]=const_cast<uint32_t*>(&word);
        void* scratch=nullptr;
        args[count++]=&scratch;
        TORCH_CHECK(launch(fn,grid[0],grid[1],grid[2],threads,1,1,shared,stream,args,nullptr)==CUDA_SUCCESS,
                    "k2 short prefill launch failed");
    }
};

struct Projection {
    std::vector<Launch> ops;
    int t,n,m,kl,kr,device;

    Projection(pybind11::list desc,int tokens,int input,int output,int left,int right,int gpu):
        t(tokens),n(input),m(output),kl(left),kr(right),device(gpu) {
        TORCH_CHECK(t>=2 && t<=128 && n>0 && m>0 && n%256==0 && m%32==0 &&
                    int64_t(n)*m < INT32_MAX && (kl==1 || kl==12 || kl==20 || kl==68)
                    && (kr==1 || kr==12 || kr==20 || kr==68));
        for(auto entry:desc) ops.emplace_back(pybind11::cast<pybind11::tuple>(entry));
        auto check_transform = [&](size_t &i, int k) {
            if(k == 20 && ops.at(i).name == "_whole") { ++i; return; }
            TORCH_CHECK(ops.at(i++).name == "_wht");
            if(k != 1) {
                auto name = ops.at(i++).name;
                TORCH_CHECK(name == "_scale_and_cast" || (k == 68 && name == "_mix68"));
            }
        };
        size_t i=0;
        check_transform(i,kl);
        TORCH_CHECK(ops.at(i++).name == "_validate_small_lut");
        TORCH_CHECK(ops.at(i++).name == "_unpack_compact");
        check_transform(i,kr);
        TORCH_CHECK(i==ops.size());
    }
    at::Tensor transform(size_t &i,CUstream stream,const at::Tensor &x,const at::Tensor &w,
                         const std::optional<at::Tensor> &h,int k,int width,bool input) const {
        auto opts=x.options();
        auto out=at::empty({t,width},opts.dtype(input?at::kHalf:at::kBFloat16));
        auto dest=out.data_ptr();
        if(ops[i].name=="_whole") {
            ops[i++](stream,{x.data_ptr(),w.data_ptr(),h->data_ptr(),dest});
        } else if(k==1) {
            ops[i++](stream,{x.data_ptr(),w.data_ptr(),dest});
        } else {
            auto tmp=at::empty({t,width},opts.dtype(at::kFloat));
            ops[i++](stream,{x.data_ptr(),w.data_ptr(),tmp.data_ptr()});
            if(ops[i].name=="_mix68") ops[i++](stream,{tmp.data_ptr(),h->data_ptr(),w.data_ptr(),dest});
            else {
                auto mixed=at::matmul(*h,tmp.view({t,k,width/k}));
                ops[i++](stream,{mixed.data_ptr(),w.data_ptr(),dest});
            }
        }
        return out;
    }
    std::optional<at::Tensor> run(at::Tensor x,at::Tensor su,at::Tensor sv,at::Tensor packed,
                                  at::Tensor lut,at::Tensor small,std::optional<at::Tensor> left,
                                  std::optional<at::Tensor> right, std::vector<at::Tensor>* debug=nullptr) const {
        auto dev=x.device();
        auto valid=[&](const at::Tensor &v,at::ScalarType dtype) {
            return v.device()==dev && v.scalar_type()==dtype && v.is_contiguous() && !v.is_neg() &&
                   !(reinterpret_cast<uintptr_t>(v.data_ptr())&15);
        };
        auto had=[&](const std::optional<at::Tensor>& h,int k) {
            return k==1 || (h && valid(*h,at::kFloat) && h->sizes()==at::IntArrayRef({k,k}));
        };
        if (!dev.is_cuda() || dev.index()!=device || !valid(x,at::kBFloat16) ||
            x.sizes()!=at::IntArrayRef({1,t,n}) || !valid(su,at::kBFloat16) || su.numel()!=n ||
            !valid(sv,at::kFloat) || sv.numel()!=m || !valid(lut,at::kHalf) ||
            lut.sizes()!=at::IntArrayRef({2,65536}) || !valid(small,at::kHalf) ||
            small.sizes()!=at::IntArrayRef({512,2}) ||
            (packed.scalar_type()!=at::kShort && packed.scalar_type()!=at::kUInt16) ||
            !valid(packed,packed.scalar_type()) || packed.numel()!=int64_t(n)*m/8 ||
            !had(left,kl) || !had(right,kr)) return std::nullopt;
        c10::cuda::CUDAGuard guard(dev);
        CUstream stream=at::cuda::getCurrentCUDAStream(device);
        size_t i=0;
        auto a=transform(i,stream,x,su,left,kl,n,true);
        auto w=at::empty({m,n},lut.options());
        auto flags=at::empty({64},x.options().dtype(at::kInt));
        ops[i++](stream,{lut.data_ptr(),small.data_ptr(),flags.data_ptr()});
        ops[i++](stream,{packed.data_ptr(),lut.data_ptr(),small.data_ptr(),flags.data_ptr(),w.data_ptr()});
        auto b=at::mm(a,w.t());
        auto y=transform(i,stream,b,sv,right,kr,m,false).view({1,t,m});
        if(debug) *debug={a,w,b,y};
        return y;
    }
};
inline void bind(pybind11::module_ &m) {
    pybind11::class_<Projection>(m,"K2ShortProjection")
        .def(pybind11::init<pybind11::list,int,int,int,int,int,int>())
        .def("__call__", [](const Projection &p, at::Tensor x, at::Tensor su, at::Tensor sv,
                            at::Tensor packed, at::Tensor lut, at::Tensor small,
                            std::optional<at::Tensor> l, std::optional<at::Tensor> r) {
            return p.run(x,su,sv,packed,lut,small,l,r);
        })
        .def("intermediates", [](const Projection &p, at::Tensor x, at::Tensor su, at::Tensor sv,
                                 at::Tensor packed, at::Tensor lut, at::Tensor small,
                                 std::optional<at::Tensor> l,std::optional<at::Tensor> r) {
            std::vector<at::Tensor> result;
            p.run(x,su,sv,packed,lut,small,l,r,&result);
            return result;
        });
}
}
