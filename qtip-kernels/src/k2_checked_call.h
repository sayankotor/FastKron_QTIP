// Host-only shortcut for a previously validated k2 ABC projection.
#pragma once
#include <torch/csrc/jit/frontend/tracer.h>

namespace k2_checked {

struct ScalarField {
    py::str key;
    py::object expected;
};

static PyObject* item(PyObject* dict, const py::str& key) {
    return PyDict_Check(dict) ? PyDict_GetItemWithError(dict, key.ptr()) : nullptr;
}

static bool snapshot(py::dict state, std::initializer_list<const char*> names,
                     std::vector<ScalarField>& fields) {
    for (auto name : names) {
        py::str key(name);
        auto* value = item(state.ptr(), key);
        if (!value || !(value == Py_None || PyLong_CheckExact(value) || PyBool_Check(value) ||
                       PyFloat_CheckExact(value) || PyUnicode_CheckExact(value))) return false;
        fields.push_back({key, py::reinterpret_borrow<py::object>(value)});
    }
    return true;
}

static bool unchanged(PyObject* state, const std::vector<ScalarField>& fields) {
    for (const auto& field : fields)
        if (item(state, field.key) != field.expected.ptr()) return false;
    return true;
}

static bool hooks_empty(PyObject* state, const std::vector<py::str>& keys) {
    for (const auto& key : keys) {
        auto* hooks = item(state, key);
        if (!hooks || !PyDict_Check(hooks) || PyDict_Size(hooks)) return false;
    }
    return true;
}

static py::object make(py::object launch, py::object weights_current, py::dict owner,
                       py::object child, py::dict globals, torch::Tensor su,
                       py::object original_forward) {
    std::vector<ScalarField> parent_fields, child_fields;
    py::str attrs("__dict__"), modules("_modules"), child_key("codebook_class"),
            buffers("_buffers"), parameters("_parameters"), forward("forward"),
            compiled("_compiled_call_impl");
    py::dict child_state = child.attr(attrs);
    if (!snapshot(owner, {"training","mode","rcp","K","bias","built_codebook_class",
                          "in_features","K_left","K_right"}, parent_fields) ||
        !snapshot(child_state, {"has_kernel","scale"}, child_fields)) return py::none();
    std::vector<py::str> local_hooks, global_hooks;
    for (auto key : {"_forward_hooks","_forward_pre_hooks","_backward_hooks","_backward_pre_hooks"}) {
        local_hooks.emplace_back(key);
        global_hooks.emplace_back(std::string("_global")+key);
    }
    auto cls = py::type::of(child);
    auto device = su.device();
    auto n = su.numel();
    // The closure holds no owner or child module. Read their current dictionaries
    // on every call, including replaced hook registries and state_dict tensors.
    return py::cpp_function([=](py::handle x, py::dict state, py::handle expected_child) -> py::object {
        if (!THPVariable_CheckExact(x.ptr()) || at::GradMode::is_enabled() ||
            torch::jit::tracer::isTracing()) return py::none();
        const auto& input = THPVariable_Unpack(x.ptr());
        if (input.device()!=device || input.scalar_type()!=at::kBFloat16 || !input.dim() ||
            input.size(-1)!=n || input.numel()!=n || !unchanged(state.ptr(),parent_fields))
            return py::none();
        auto* registry = item(state.ptr(),modules);
        if (!registry || item(registry,child_key)!=expected_child.ptr() ||
            reinterpret_cast<PyObject*>(Py_TYPE(expected_child.ptr()))!=cls.ptr())
            return py::none();
        auto live = expected_child.attr(attrs);
        if (!unchanged(live.ptr(),child_fields) || item(live.ptr(),forward) ||
            cls.attr(forward).ptr() != original_forward.ptr() || !expected_child.attr(compiled).is_none() ||
            !hooks_empty(live.ptr(),local_hooks) || !hooks_empty(globals.ptr(),global_hooks))
            return py::none();
        PyObject* args[] = {item(state.ptr(),buffers),item(state.ptr(),parameters)};
        if (!args[0] || !args[1] || !PyDict_Check(args[0]) || !PyDict_Check(args[1]))
            return py::none();
        auto current=py::reinterpret_steal<py::object>(PyObject_Vectorcall(weights_current.ptr(),args,2,nullptr));
        if (!current) throw py::error_already_set();
        if (current.ptr()!=Py_True) return py::none();
        auto output=py::reinterpret_steal<py::object>(PyObject_CallOneArg(launch.ptr(),x.ptr()));
        if (!output) throw py::error_already_set();
        return output;
    },py::name("checked_k2_abc"));
}
} // namespace k2_checked
