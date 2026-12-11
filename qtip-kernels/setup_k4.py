"""Build the optional k4 module alongside the existing qtip_kernels extension."""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension,CUDAExtension
flags = {
    'cxx': ['-O3', '-std=c++17'],
    'nvcc': ['-O3', '--use_fast_math', '-std=c++17', '-lineinfo', '--expt-relaxed-constexpr',
             '-gencode=arch=compute_80,code=sm_80'],
}
exts = [CUDAExtension('qtip_k4_kernels', ['src/k4_binding.cpp', 'src/k4_abc.cu'], extra_compile_args=flags),
        CUDAExtension('qtip_k4_gate', ['src/k4_gate_binding.cpp', 'src/k4_gate.cu'], extra_compile_args=flags)]
setup(name='qtip-k4-kernels', ext_modules=exts, cmdclass={'build_ext': BuildExtension})
