"""Inference-only RMS normalization for the Qwen3.5 k2 decoder on sm80."""
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
from types import MethodType

import torch
import os
from transformers.models.qwen3_5.modeling_qwen3_5 import FusedRMSNormGated, Qwen3_5RMSNorm

from lib.codebook import bitshift


def _decode(module, x, device):
    return (bitshift._K2_DECODE_PHASE.get(False) and bitshift._FUSED_HAD and not bitshift._CUDAGRAPH
            and not module.training and not torch.is_grad_enabled() and type(x) is torch.Tensor
            and x.dtype == torch.bfloat16 and x.device == device and not torch.is_autocast_enabled()
            and not torch.compiler.is_compiling() and not torch._C._get_tracing_state())


def _install_rms(module, kernel, short_kernel=None):
    original = type(module).forward
    device = module.weight.device

    @wraps(original)
    def forward(module, x):
        if _decode(module, x, device):
            weight = module.weight
            shape = x.shape
            if (len(shape) >= 2 and x.stride(-1) == 1 and x.stride(-2) >= shape[-1]
                    and (shape[-2:] in ((1, 5120), (4, 256), (24, 256)))
                    and x.numel() == shape[-2] * shape[-1]
                    and weight.dtype == torch.bfloat16 and weight.device == device
                    and weight.shape == (shape[-1],) and weight.is_contiguous()):
                return kernel(x, weight, module.eps)
        if (short_kernel is not None and bitshift._K2_SHORT_PREFILL.get()
                and type(x) is torch.Tensor and x.ndim in (3, 4)
                and x.shape[0] == 1 and 5 <= x.shape[1] <= 128
                and not module.training and not torch.is_grad_enabled()
                and x.dtype == torch.bfloat16 and x.device == device
                and x.stride(-1) == 1 and x.stride(-2) >= x.shape[-1]
                and not x.is_neg() and not torch.is_autocast_enabled()
                and not torch.compiler.is_compiling() and not torch.jit.is_tracing()):
            w = module.weight
            if (w.dtype == x.dtype and w.device == device and w.is_contiguous()
                    and not w.is_neg() and w.shape == (x.shape[-1],)
                    and ((x.ndim == 3 and x.shape[-1] == 5120) or
                         (x.ndim == 4 and x.shape[-2:] in ((4, 256), (24, 256))
                          and x.stride(1) == x.shape[2] * x.stride(2)))):
                return short_kernel(x.view(-1, x.shape[-1]), w, module.eps).view(x.shape)
        return original(module, x)

    module.forward = MethodType(forward, module)


def _install_gated(module, kernel, tuner):
    original = type(module).forward
    device = module.weight.device
    # A tuner decision applies to this dtype/shape on this device. Mirror the
    # selected reduction layout even when two processes choose different tiles.
    items = None

    @wraps(original)
    def forward(module, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        nonlocal items
        if (_decode(module, x, device) and type(g) is torch.Tensor and x.shape == (48, 128)
                and g.shape == x.shape and g.device == device and g.dtype == x.dtype
                and x.is_contiguous() and g.is_contiguous() and residual is None
                and not prenorm and not residual_in_fp32 and module.bias is None
                and module.activation in ('silu', 'swish')):
            w = module.weight
            if (w is not None and w.device == device and w.dtype == x.dtype and w.shape == (128,)
                    and w.is_contiguous() and not ((x.data_ptr() | g.data_ptr() | w.data_ptr()) & 15)):
                if items:
                    return kernel(x, g, w, module.eps, items)
                result = original(module, x, g)
                # best_config is shared with other concurrent shapes. Index the
                # FLA autotuner by this invocation's metadata and tensor dtypes.
                key = (128, 1, True, False, False, True, *('torch.bfloat16',) * 4, 'torch.float32')
                cfg = tuner.cache.get(key)
                if cfg is not None and cfg.kwargs.get('BT') in (16, 32, 64) and cfg.num_warps in (4, 8, 16):
                    items = 4 if cfg.kwargs['BT'] == cfg.num_warps else 8
                return result
        return original(module, x, g, residual=residual, prenorm=prenorm, residual_in_fp32=residual_in_fp32)

    module.forward = MethodType(forward, module)


def install_decode_norms(model, native):
    # FP32 reduction order follows the installed ATen and FLA kernels.
    if torch.__version__.split('+')[0] != '2.7.1':
        return
    tuner = None
    if FusedRMSNormGated is not None:
        try:
            verified = version('fla-core') == '0.5.1' and version('triton') == '3.3.1'
        except PackageNotFoundError:
            verified = False
        if verified:
            from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel
            tuner = layer_norm_gated_fwd_kernel.fn
    for m in model.model.language_model.modules():
        if type(m) not in (Qwen3_5RMSNorm, FusedRMSNormGated) or 'forward' in m.__dict__:
            continue
        w = m.weight
        if w is None or not w.is_cuda or torch.cuda.get_device_capability(w.device) != (8, 0):
            continue
        if type(m) is Qwen3_5RMSNorm and w.numel() in (5120, 256):
            _install_rms(m, native.k2_rms_decode, getattr(native, "k2_rms_short_prefill", None)
                         if os.environ.get("QTIP_K2_PREFILL", "1") == "1" else None)
        elif tuner is not None and type(m) is FusedRMSNormGated and w.numel() == 128:
            _install_gated(m, native.k2_gated_rms_decode, tuner)
