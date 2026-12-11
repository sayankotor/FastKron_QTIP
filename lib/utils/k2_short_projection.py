"""Batch one eager host path. Learn launch metadata once from the reference dispatch."""
import os
import sys

import torch
import triton

from lib.utils import k2_prefill, k2_prefill_hadamard as had
from lib.utils.k2_prefill_launch import short_prefill, capture_launches

_plans = {}


def _stages(k, sequential):
    if k == 20 and sequential:
        return ['_whole']
    if k == 68 and sequential:
        return ['_wht', '_mix68']
    if k != 1:
        return ['_wht', '_scale_and_cast']
    return ['_wht']


def short_projection(x, su, sv, packed, cb, hl, hr, kl, kr):
    if (not short_prefill.get() or triton.__version__ != '3.3.1' or not had._KNOWN_REDUCTION
            or torch.get_float32_matmul_precision() != 'highest' or type(x) is not torch.Tensor
            or torch._C._len_torch_dispatch_stack() or os.environ.get('TRITON_DEBUG') == '1'):
        return None
    from triton.compiler.compiler import CompiledKernel
    if CompiledKernel.launch_enter_hook or CompiledKernel.launch_exit_hook:
        return None
    native = sys.modules.get('qtip_kernels')
    factory = getattr(native, 'K2ShortProjection', None)
    if factory is None:
        return None
    t, n = x.shape[1:]
    m = sv.numel()
    if (os.environ.get('QTIP_NO_MATMAT') != '1'
            and getattr(native, f'decompress_matmat_16_9_2_1_{m}_4_{n}', None) is not None):
        return None
    key = (x.device, t, n, m, kl, kr)
    entry = _plans.get(key)
    if entry is not None:
        plan, kernels = entry
        if any(kernel.pre_run_hooks for kernel in kernels):
            return None
        left = had._cached_hadK(hl, x.device, torch.float32, True) if kl>1 else None
        right = had._cached_hadK(hr, x.device, torch.float32, False) if kr>1 else None
        return plan(x, su, sv, packed, cb.lut, cb.tlut, left, right)
    if len(_plans) >= 1024:
        return None
    records = []
    token = capture_launches.set(records)
    try:
        a = had.short_transform(x.view(t,n), su, hl, kl, True)
        w = k2_prefill.short_unpack(packed, cb.lut, m, n, small_lut=cb.tlut)
        if w is None:
            return None
        b = a.to(w.dtype) @ w.T
        y = had.short_transform(b, sv, hr, kr, False).view(1,t,m)
    finally:
        capture_launches.reset(token)
    sequential = t in (5, 128)
    expected = _stages(kl, sequential) + ['_validate_small_lut','_unpack_compact'] + _stages(kr, sequential)
    if [name for name, *_ in records] == expected:
        desc = [(kernel, grid, words) for _,kernel,grid,words in records]
        _plans[key] = (factory(desc,t,n,m,kl,kr,x.device.index),
                       tuple(kernel.src.fn for _,kernel,_,_ in records))
    return y
