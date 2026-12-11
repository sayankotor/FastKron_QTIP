// Included after the shape-specific matvec declarations in wrapper.cpp.
#pragma once
#include <c10/core/DeviceGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>

#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "k2_vertical_api.h"
#include "k2_decode_weights.h"

using MatvecFn = void (*)(torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&);

static MatvecFn select_decode_matvec(int bits, int64_t m, int64_t n) {
#define QTIP_DECODE_SHAPE(M, N) \
    if (m == M && n == N) { \
        if (bits == 2) return &decompress_matvec_16_9_2_1_##M##_1_##N; \
        if (bits == 4) return &decompress_matvec_16_9_4_1_##M##_1_##N; \
    }
    QTIP_DECODE_SHAPE(1024, 5120)
    QTIP_DECODE_SHAPE(5120, 5120)
    QTIP_DECODE_SHAPE(5120, 6144)
    QTIP_DECODE_SHAPE(5120, 17408)
    QTIP_DECODE_SHAPE(6144, 5120)
    QTIP_DECODE_SHAPE(10240, 5120)
    QTIP_DECODE_SHAPE(12288, 5120)
    QTIP_DECODE_SHAPE(17408, 5120)
#undef QTIP_DECODE_SHAPE
    return nullptr;
}

// Capture the immutable weights and the original per-projection scratch once.
// Each call owns its output. Scratch can be reused only on its original stream.
static py::object make_fused_decode(
        int bits, torch::Tensor trellis, torch::Tensor lut, torch::Tensor xin,
        torch::Tensor mvout, torch::Tensor ha, torch::Tensor su,
        torch::Tensor hc, torch::Tensor sv, double scale, int64_t ka, int64_t kc) {
    const int64_t n = su.numel(), m = sv.numel();
    MatvecFn matvec = select_decode_matvec(bits, m, n);
    if (!matvec) return py::none();
    auto device = su.device();
    for (const auto& t : {trellis, lut, xin, mvout, ha, su, hc, sv})
        TORCH_CHECK(t.is_cuda() && t.device() == device && t.is_contiguous(),
                    "fused decode expects contiguous tensors on the projection device");
    TORCH_CHECK(ka > 0 && kc > 0 && n % ka == 0 && m % kc == 0 &&
                ((n/ka) & (n/ka-1)) == 0 && ((m/kc) & (m/kc-1)) == 0 &&
                (ka == 1 || ha.numel() == ka*ka) && (kc == 1 || hc.numel() == kc*kc) &&
                xin.sizes() == at::IntArrayRef({n,1}) && mvout.sizes() == at::IntArrayRef({m,1}),
                "invalid fused decode scratch or Hadamard shape");
    const c10::impl::VirtualGuardImpl device_impl(device.type());
    const auto scratch_stream = device_impl.getStream(device);
    VerticalPlan plan{};
    if (bits == 2) {
        const char* setting = std::getenv("QTIP_K2_VERTICAL");
        const std::string mode = setting ? setting : "abc";
        if ((mode == "bc" || mode == "abc") && xin.scalar_type() == at::kHalf &&
            mvout.scalar_type() == at::kFloat && su.scalar_type() == at::kBFloat16 &&
            sv.scalar_type() == at::kFloat && ha.scalar_type() == at::kFloat &&
            hc.scalar_type() == at::kFloat) {
            TORCH_CHECK(trellis.dim() == 1 && trellis.scalar_type() == at::kInt &&
                            trellis.numel() == m * n / 16 && lut.dim() == 1 &&
                            lut.scalar_type() == at::kHalf && lut.numel() == 1024,
                        "invalid packed k2 trellis or codebook");
            c10::DeviceGuard guard(device);
            plan = select_vertical(m, n, ka, kc, mode == "abc");
        }
    }
    const char* check_b = plan.launch ? std::getenv("QTIP_K2_VERTICAL_CHECK_B") : nullptr;
    const bool inspect = check_b && std::string(check_b) == "1";
    // The A row transform and B prefixes have disjoint lifetimes.
    auto work = plan.launch && (inspect || (plan.full && n > m))
                    ? torch::empty({std::max(n, m)}, mvout.options())
                    : torch::Tensor();
    const float norm_a = static_cast<float>(1.0 / std::sqrt(double(n)));
    const float norm_c = static_cast<float>(1.0 / std::sqrt(double(m)));
    std::shared_ptr<at::cuda::CUDAEvent> ready;
    if (plan.full) {
        c10::DeviceGuard guard(device);
        ready = std::make_shared<at::cuda::CUDAEvent>();
        ready->record(c10::cuda::CUDAStream(scratch_stream));
    }
    return py::cpp_function([=](torch::Tensor input) mutable {
        TORCH_CHECK(input.device() == device && input.scalar_type() == torch::kBFloat16 &&
                        input.dim() >= 1 && input.size(-1) == n && input.numel() == n,
                    "fused decode expects a single BF16 input vector");
        c10::DeviceGuard guard(device);
        auto x = input.contiguous();
        bool reuse = device_impl.getStream(device) == scratch_stream;
        if (!reuse && ready) {
            // Prepared transforms may still be in flight on the construction stream.
            auto stream = c10::cuda::getCurrentCUDAStream(device.index());
            ready->block(stream);
            for (const auto* tensor : {&trellis, &lut, &ha, &su, &hc, &sv})
                if (tensor->numel())
                    c10::cuda::CUDACachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
        }
        auto a = reuse ? xin : torch::empty_like(xin);
        auto b = reuse ? mvout : torch::empty_like(mvout);
        auto shape = input.sizes().vec();
        shape.back() = m;
        auto output = torch::empty(shape, x.options());
        if (plan.launch) {
            auto workspace = work.defined() ? (reuse ? work : torch::empty_like(work)) : b;
            if (!plan.full)
                in_hadamard(a, x, ha, su, scale, ka);
            VerticalArgs args{x.data_ptr(),
                              su.data_ptr(),
                              ha.data_ptr<float>(),
                              a.data_ptr(),
                              trellis.data_ptr(),
                              lut.data_ptr(),
                              workspace.data_ptr<float>(),
                              inspect ? b.data_ptr<float>() : nullptr,
                              hc.data_ptr<float>(),
                              sv.data_ptr<float>(),
                              output.data_ptr(),
                              static_cast<float>(scale),
                              1.f / static_cast<float>(scale),
                              norm_a,
                              norm_c};
            plan.launch(args, plan.blocks);
            return output;
        }
        in_hadamard(a, x, ha, su, scale, ka);
        matvec(b, trellis, a, lut);
        out_hadamard(output, b, hc, sv, scale, kc, true);
        return output;
    }, py::name(plan.full ? "k2_abc_decode" : "fused_decode"));
}
