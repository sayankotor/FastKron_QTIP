"""Cache launchers for unchanged, fixed-signature Triton kernels in short k2 prefill."""
from contextvars import ContextVar
import os
import struct

import triton

if triton.__version__ == '3.3.1':
    from triton.compiler.compiler import CompiledKernel

from lib.codebook.bitshift import _K2_SHORT_PREFILL as short_prefill


capture_launches = ContextVar("k2_short_launch_metadata", default=None)


class PreparedLaunch:
    def __init__(self, kernel, tensor_count):
        self.kernel = kernel
        self.tensor_count = tensor_count
        self.runners = {}

    def __getitem__(self, grid):
        kernel = self.kernel
        if (not short_prefill.get() or kernel.pre_run_hooks or kernel.used_global_vals or
                CompiledKernel.launch_enter_hook or CompiledKernel.launch_exit_hook or
                os.environ.get("TRITON_DEBUG") == "1"):
            return kernel[grid]

        def launch(*args, num_warps=4):
            # Triton 3.3.1 specializes tensor pointers by dtype and 16-byte
            # alignment. All scalar values and constexprs are in the key.
            tensors = args[:self.tensor_count]
            device = tensors[0].device
            signature = tuple((t.dtype, t.data_ptr() % 16 == 0) for t in tensors)
            recording = capture_launches.get()
            if recording is not None:
                compiled = kernel[grid](*args, num_warps=num_warps)
                if (compiled is not None and compiled.metadata.num_ctas == 1
                        and not compiled.metadata.global_scratch_size
                        and all(aligned for _, aligned in signature)):
                    words = []
                    for typ, value in zip(compiled.src.signature.values(), args):
                        if typ == "fp32":
                            words.append(struct.unpack("I", struct.pack("f", value))[0])
                        elif typ == "i32":
                            words.append(value)
                        elif not (typ.startswith("*") or typ == "constexpr"):
                            return
                    recording.append((kernel.fn.__name__, compiled, grid + (1,) * (3-len(grid)), words))
                return
            key = (device, grid, signature, args[self.tensor_count:], num_warps)
            run = self.runners.get(key)
            if run is None:
                compiled = kernel[grid](*args, num_warps=num_warps)
                if compiled is not None and len(self.runners) < 4096:
                    self.runners[key] = compiled[grid + (1,) * (3-len(grid))]
                return
            # CompiledKernel resolves the calling thread's current CUDA stream.
            run(*args)
        return launch


def prepare(kernel, tensor_count):
    return PreparedLaunch(kernel, tensor_count) if triton.__version__ == '3.3.1' else kernel
