"""Install the SM80 row-reduction kernel for the supported k4 decode shapes."""
from importlib.metadata import PackageNotFoundError, version

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import FusedRMSNormGated, Qwen3_5RMSNorm

from lib.linear.k2_rms import _install_gated, _install_rms


def install_decode_norms(model, native):
    if torch.__version__.split('+')[0] != '2.7.1':
        return
    tuner = None
    if FusedRMSNormGated is not None and hasattr(native, 'k2_gated_rms_decode'):
        try:
            if version('fla-core') == '0.5.1' and version('triton') == '3.3.1':
                from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel
                tuner = layer_norm_gated_fwd_kernel.fn
        except PackageNotFoundError:
            pass
    for module in model.model.language_model.modules():
        if type(module) not in (Qwen3_5RMSNorm, FusedRMSNormGated) or 'forward' in module.__dict__:
            continue
        weight = module.weight
        if (weight is None or weight.dtype != torch.bfloat16 or not weight.is_cuda
                or torch.cuda.get_device_capability(weight.device) != (8, 0)):
            continue
        if type(module) is Qwen3_5RMSNorm and weight.numel() in (256, 5120):
            _install_rms(module, native.k2_rms_decode)
        elif tuner is not None and type(module) is FusedRMSNormGated and weight.numel() == 128:
            _install_gated(module, native.k2_gated_rms_decode, tuner)
