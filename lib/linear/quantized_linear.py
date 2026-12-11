import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn.modules import module as module_hooks

from lib.codebook import bitshift
from lib.utils import (clean, dtype_from_str, get_hadK, has_kernel,
                       matmul_hadU_cuda)


@dataclass(slots=True, eq=False)
class _PreparedK2:
    child: nn.Module
    launch: object
    weights_current: object
    device: torch.device
    dimensions: tuple
    make_checked: object
    checked: object = None


# A child module may gain hooks after its first decode.
def _child_needs_call(child):
    return (type(child) is not bitshift.BitshiftLinear or
            type(child).forward is not _bitshift_forward or "forward" in child.__dict__ or
            child._compiled_call_impl is not None or
            child._forward_pre_hooks or child._forward_hooks or
            child._backward_pre_hooks or child._backward_hooks or
            module_hooks._global_forward_pre_hooks or module_hooks._global_forward_hooks or
            module_hooks._global_backward_pre_hooks or module_hooks._global_backward_hooks)


_bitshift_forward = bitshift.BitshiftLinear.forward


class QuantizedLinear(nn.Module):

    _k2_direct = None

    def __init__(
        self,
        in_features,
        out_features,
        td_x,
        td_y,
        L,  # trellis window
        K,  # bpw
        V,  # vq dim
        tlut_bits,  # tunable LUT bits
        decode_mode,
        bias=False,
        dtype=torch.float16,
        mode='eval',
        grad_ckpt=False,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.td_x = td_x
        self.td_y = td_y
        self.L = L
        self.K = K
        self.V = V
        self.tlut_bits = tlut_bits
        self.decode_mode = decode_mode
        self.register_buffer('rcp', torch.tensor(0))
        # TP rank, not used unless rcp != 0
        self.register_buffer('tp_rank', torch.tensor(8))
        self.dtype = dtype
        # packed into int16
        self.register_buffer(
            'trellis',
            torch.zeros((out_features // td_x) * (in_features // td_y),
                        math.ceil((td_x * td_y) * K / 16),
                        dtype=torch.int16))

        if decode_mode in ['lut', 'quantlut', 'quantlut_sym']:
            self.tlut = nn.Parameter(torch.zeros(2**tlut_bits,
                                                 V,
                                                 dtype=torch.float16),
                                     requires_grad=False)
        else:
            self.tlut = None

        if bias:
            self.register_buffer('bias', torch.ones(out_features))
        else:
            self.bias = None

        self.register_buffer("SU", torch.ones(in_features, dtype=self.dtype))
        self.register_buffer("SV", torch.ones(out_features,
                                              dtype=torch.float32))

        self.built_codebook_class = False
        self.built_graph = False

        had_left, K_left = get_hadK(in_features)
        had_right, K_right = get_hadK(out_features)
        self.register_buffer('had_left', had_left, persistent=False)
        self.register_buffer('had_right', had_right, persistent=False)
        self.K_left = K_left
        self.K_right = K_right
        self.mode = mode
        self.grad_ckpt = grad_ckpt
        self.has_kernel = has_kernel(decode_mode, L, K, V, tlut_bits, td_x,
                                     td_y)

    def forward(self, input):
        if self.grad_ckpt:
            return self.ckpt_forward(input)
        prepared = self._k2_direct
        if (prepared is not None and bitshift._K2_DECODE_PHASE.get(bitshift._CAPTURE_ENABLED)
                and bitshift._FUSED_HAD and not bitshift._CUDAGRAPH):
            checked = prepared.checked
            if checked is not None and type(self) is QuantizedLinear:
                result = checked(input, self.__dict__, prepared.child)
                if result is not None:
                    return result
            if (not self.training and not torch.is_grad_enabled()
                    and self.mode == 'eval' and self.rcp == 0 and self.K == 2
                    and self.bias is None and self.built_codebook_class
                    and input.dtype == torch.bfloat16 and input.device == prepared.device
                    and input.ndim and input.shape[-1] == self.in_features
                    and input.numel() == self.in_features):
                child = self._modules['codebook_class']
                if (child is prepared.child and child.has_kernel
                        and (self.K_left, self.K_right, child.scale) == prepared.dimensions
                        and not _child_needs_call(child)
                        and not torch._C._get_tracing_state()
                        and prepared.weights_current(self._buffers, self._parameters)):
                    if prepared.make_checked is not None and type(self) is QuantizedLinear:
                        prepared.checked = prepared.make_checked(
                            prepared.launch, prepared.weights_current, self.__dict__, child,
                            module_hooks.__dict__, child._fz_SU, _bitshift_forward)
                        prepared.make_checked = None
                    return prepared.launch(input)
        return self.no_ckpt_forward(input)

    def ckpt_forward(self, input):
        return torch.utils.checkpoint.checkpoint(self.no_ckpt_forward,
                                                 input,
                                                 use_reentrant=True)

    def no_ckpt_forward(self, input):
        if not self.built_codebook_class:
            self.codebook_class = bitshift.BitshiftLinear(
                self.td_x,
                self.td_y,
                self.L,
                self.K,
                self.V,
                self.tlut_bits,
                self.decode_mode,
                dtype=self.dtype,
                tlut=self.tlut,
                has_kernel=self.has_kernel)

            rcp = self.rcp.item()
            del self.rcp
            self.rcp = rcp

            if self.mode == 'eval':
                pass
            elif self.mode == 'train-recons':
                if not self.has_kernel:
                    self.packed_trellis = self.trellis.cpu()
                    unpacked_trellis = self.codebook_class.cb.unpack_trellis(
                        self.trellis, self.td_x * self.td_y)
                    self.trellis = unpacked_trellis
                    clean()
            elif self.mode == 'train-fixW':
                self.codebook_class.cache_hatW(self.trellis, self.had_left,
                                               self.had_right, self.K_left,
                                               self.K_right, len(self.SV),
                                               len(self.SU), self.rcp,
                                               self.tp_rank)
                self.trellis = self.trellis.cpu()
                del self.had_left, self.had_right, self.K_left, self.K_right
                clean()
                self.had_left = None
                self.had_right = None
                self.K_left = None
                self.K_right = None
            else:
                raise Exception

            self.built_codebook_class = True

        owned_output = (bitshift._FUSED_HAD and input.dtype == torch.bfloat16
                        and self.codebook_class.can_fuse(input, self.mode, self.rcp, self.in_features))
        guard_factory = None
        if owned_output and self.K == 2 and bitshift._K2_DECODE_PHASE.get(bitshift._CAPTURE_ENABLED) and not bitshift._CUDAGRAPH:
            import qtip_kernels
            child = self.codebook_class
            guard_factory = getattr(qtip_kernels, 'k2_decode_weight_guard', None)
            if guard_factory and os.environ.get('QTIP_K2_VERTICAL', 'abc') == 'abc':
                prior = self._k2_direct
                # Child hooks can replace their arguments, so the slow path lets
                # the child prepare from the actual arguments it receives.
                observed = _child_needs_call(child)
                first = child.__dict__.get('_fz_parameters') is not self._parameters
                dims = (self.K_left, self.K_right, child.scale)
                reusable = (prior is not None and child is prior.child and dims == prior.dimensions
                            and input.device == prior.device
                            and prior.weights_current(self._buffers, self._parameters))
                if first or observed or child.__dict__.get('_fz_hooked') or (prior and not reusable):
                    child.__dict__.pop('_fused_init', None)
                child._fz_hooked = bool(observed)
                child._fz_parameters = self._parameters
                if observed or not reusable:
                    self._k2_direct = None
                if observed or reusable or not input.ndim or input.shape[-1] != self.in_features:
                    guard_factory = None
            else:
                guard_factory = None
        result = self.codebook_class(input,
                                     self.trellis,
                                     self.SU,
                                     self.SV,
                                     self.had_left,
                                     self.had_right,
                                     self.K_left,
                                     self.K_right,
                                     self.rcp,
                                     self.tp_rank,
                                     mode=self.mode, owned_output=owned_output)
        if guard_factory and not _child_needs_call(child):
            launch = getattr(child, '_fz_launch', None)
            if getattr(launch, '__name__', None) == 'k2_abc_decode':
                current = guard_factory(self._buffers, self._parameters, child._fz_trellis,
                                        child._fz_tlut, child._fz_SU, child._fz_SV,
                                        child._fz_hadA, child._fz_hadC)
                self._k2_direct = _PreparedK2(child, launch, current, input.device,
                                              (self.K_left, self.K_right, child.scale),
                                              getattr(qtip_kernels, 'make_checked_k2_call', None))
        if not owned_output:
            result = result + 0
        if self.bias is not None:
            return result + self.bias
        return result
