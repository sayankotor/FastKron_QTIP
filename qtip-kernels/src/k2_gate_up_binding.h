#pragma once
#include "k2_vertical_api.h"

namespace gate_up {
constexpr int N = 5120, M = 17408;

struct Branch {
    std::vector<torch::Tensor> weights;
    torch::Tensor a, work;
    VerticalArgs args{};

    Branch(std::vector<torch::Tensor> tensors, float scale, c10::Device device)
        : weights(std::move(tensors)) {
        const int sizes[] = {N, 20 * 20, M * N / 16, 1024, 68 * 68, M};
        const at::ScalarType types[] = {at::kBFloat16, at::kFloat, at::kInt,
                                        at::kHalf,     at::kFloat, at::kFloat};
        TORCH_CHECK(weights.size() == 6 && std::isfinite(scale) && scale != 0, "invalid k2 gate/up branch");
        for (int i = 0; i < 6; ++i) {
            auto &w = weights[i];
            TORCH_CHECK(w.device() == device && w.is_contiguous() && w.numel() == sizes[i] &&
                            w.scalar_type() == types[i],
                        "invalid k2 gate/up weight ", i);
            c10::cuda::CUDACachingAllocator::recordStream(w.storage().data_ptr(),
                                                          c10::cuda::getCurrentCUDAStream(device.index()));
        }
        a = torch::empty({N}, weights[0].options().dtype(at::kHalf));
        work = torch::empty({M}, weights[0].options().dtype(at::kFloat));
        args = {nullptr,
                weights[0].data_ptr(),
                weights[1].data_ptr<float>(),
                a.data_ptr(),
                weights[2].data_ptr(),
                weights[3].data_ptr(),
                work.data_ptr<float>(),
                nullptr,
                weights[4].data_ptr<float>(),
                weights[5].data_ptr<float>(),
                nullptr,
                scale,
                1.f / scale,
                float(1. / std::sqrt(double(N))),
                float(1. / std::sqrt(double(M)))};
    }
};

static py::object prepare(std::vector<torch::Tensor> gate_weights, double gate_scale,
                          std::vector<torch::Tensor> up_weights, double up_scale, torch::Tensor silu) {
    TORCH_CHECK(silu.is_cuda() && silu.scalar_type() == at::kBFloat16 && silu.is_contiguous() &&
                    silu.numel() == 65536,
                "expected the BF16 SiLU table");
    auto device = silu.device();
    c10::DeviceGuard guard(device);
    int blocks = gate_up_blocks();
    if (!blocks)
        return py::none();
    auto stream = c10::cuda::getCurrentCUDAStream(device.index());
    Branch gate(std::move(gate_weights), gate_scale, device), up(std::move(up_weights), up_scale, device);
    return py::cpp_function(
        [=](torch::Tensor x, bool inspect) -> py::object {
            if (x.device() != device || x.scalar_type() != at::kBFloat16 || x.dim() == 0 || x.size(-1) != N ||
                x.numel() != N || c10::cuda::getCurrentCUDAStream(device.index()) != stream)
                return py::none();
            c10::DeviceGuard guard(device);
            auto input = x.contiguous();
            auto shape = x.sizes().vec();
            shape.back() = M;
            auto product = torch::empty(shape, x.options());
            auto g = gate.args, u = up.args;
            g.x = u.x = input.data_ptr();
            torch::Tensor gy, uy, sy, gb, ub;
            if (inspect) {
                gy = torch::empty_like(product);
                uy = torch::empty_like(product);
                sy = torch::empty_like(product);
                gb = torch::empty_like(gate.work);
                ub = torch::empty_like(up.work);
                g.out = gy.data_ptr();
                u.out = uy.data_ptr();
                g.raw_b = gb.data_ptr<float>();
                u.raw_b = ub.data_ptr<float>();
            }
            launch_gate_up(g, u, blocks, silu.data_ptr(), product.data_ptr(),
                           inspect ? sy.data_ptr() : nullptr);
            if (inspect)
                return py::make_tuple(gate.a.clone(), up.a.clone(), gb, ub, gy, uy, sy, product);
            return py::cast(product);
        },
        py::name("gate_up_decode"), py::arg("x"), py::arg("inspect") = false);
}
} // namespace gate_up
