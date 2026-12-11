// Watch the source tensors behind a prepared eager decode callable.
// The Python owner passes its current registries, including after Module._apply.
#pragma once

struct DecodeWeight {
    py::str key;
    py::object source;
    bool parameter;
    const void* data = nullptr;
    c10::ScalarType dtype{};
    std::vector<int64_t> sizes, strides;
    c10::Device device = c10::Device(c10::kCPU);
    bool copied = false;
    bool transpose;
    torch::Tensor refresh;
    uint32_t version = 0;

    DecodeWeight(const char* name, bool param, py::dict registry, const torch::Tensor& prepared,
                 bool transposed = false)
        : key(name), source(registry.attr("get")(key)), parameter(param), transpose(transposed) {
        if (source.is_none()) return;
        TORCH_CHECK(THPVariable_Check(source.ptr()), "expected a tensor for k2 weight ", name);
        const auto& t = THPVariable_Unpack(source.ptr());
        data = t.const_data_ptr();
        dtype = t.scalar_type();
        device = t.device();
        sizes = t.sizes().vec();
        strides = t.strides().vec();
        copied = !t.is_alias_of(prepared);
        if (copied) {
            if (t.is_inference()) refresh = prepared;
            else version = t._version();
        }
    }

    bool matches(PyObject* registry) const {
        auto* value = PyDict_GetItem(registry, key.ptr());
        if ((value ? value : Py_None) != source.ptr()) return false;
        if (source.is_none()) return true;
        const auto& t = THPVariable_Unpack(value);
        return t.device() == device && t.scalar_type() == dtype && t.const_data_ptr() == data &&
               t.sizes().equals(sizes) && t.strides().equals(strides) &&
               (!copied || refresh.defined() || (!t.is_inference() && t._version() == version));
    }
};

static py::object k2_decode_weight_guard(py::dict buffers, py::dict parameters,
                                        torch::Tensor trellis, torch::Tensor lut,
                                        torch::Tensor su, torch::Tensor sv,
                                        torch::Tensor ha, torch::Tensor hc) {
    std::vector<DecodeWeight> weights;
    weights.emplace_back("trellis", false, buffers, trellis);
    weights.emplace_back("tlut", true, parameters, lut);
    weights.emplace_back("SU", false, buffers, su);
    weights.emplace_back("SV", false, buffers, sv);
    weights.emplace_back("had_left", false, buffers, ha, true);
    weights.emplace_back("had_right", false, buffers, hc);
    // Inference tensors have no version counter. A derived copy must follow the
    // live source even between two calls under inference_mode. Only its owning
    // stream may update it; another stream will prepare a private callable.
    bool needs_refresh = std::any_of(weights.begin(), weights.end(),
        [](const auto& w) { return w.refresh.defined(); });
    auto stream = c10::cuda::getCurrentCUDAStream(su.get_device());
    return py::cpp_function([weights = std::move(weights), needs_refresh, stream](py::dict b, py::dict p) {
        for (const auto& w : weights)
            if (!w.matches(w.parameter ? p.ptr() : b.ptr())) return false;
        if (needs_refresh) {
            if (stream != c10::cuda::getCurrentCUDAStream(stream.device_index())) return false;
            c10::InferenceMode inference(true);
            for (const auto& w : weights) {
                if (!w.refresh.defined()) continue;
                const auto& live = THPVariable_Unpack(w.source.ptr());
                auto view = w.transpose ? live.t() : live;
                w.refresh.copy_(view.reshape(w.refresh.sizes()));
            }
        }
        return true;
    });
}
