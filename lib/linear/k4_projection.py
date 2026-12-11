"""Single-launch k4 decode for the Qwen 3.5 quantlut_sym checkpoint format."""
from functools import wraps
from weakref import ref

import torch
from torch.nn.modules import module as module_hooks

from lib.codebook import bitshift
from lib.linear.quantized_linear import QuantizedLinear


_decode_phase = bitshift._K2_DECODE_PHASE
_bitshift_forward = bitshift.BitshiftLinear.forward


def install_decode_phase(model):
    if getattr(model, "_has_k4_decode_phase", False):
        return
    original = model.forward

    @wraps(original)
    def forward(*args, **kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        inputs = ids if ids is not None else kwargs.get("inputs_embeds", args[4] if len(args) > 4 else None)
        cache = kwargs.get("past_key_values", args[3] if len(args) > 3 else None)
        active = (inputs is not None and inputs.ndim >= 2 and inputs.shape[:2] == (1, 1)
                  and getattr(cache, "has_previous_state", False) is True)
        previous = _decode_phase.set(active)
        try:
            return original(*args, **kwargs)
        finally:
            _decode_phase.reset(previous)

    model.forward = forward
    model._has_k4_decode_phase = True


class K4BitshiftLinear(bitshift.BitshiftLinear):
    _k4_abc = None
    _weights_current = None

    def get_hatW_kernel(self, trellis, m, n):
        parent = self._owner()
        if (parent is not None and parent.mode == 'eval' and not parent.training and bitshift._FUSED_HAD
                and not torch.is_grad_enabled() and not torch.jit.is_tracing() and not torch.compiler.is_compiling()):
            from lib.utils.k4_prefill import unpack
            weights = unpack(trellis, self.cb.lut, m, n)
            if weights is not None:
                return weights
        return super().get_hatW_kernel(trellis, m, n)

    def _fused_forward(self, input, trellis, SU, SV, had_left, had_right,
                       K_left, K_right, n, m, owned_output=False):
        parent = self._owner()
        if (owned_output and parent is not None and not torch.is_grad_enabled()
                and not parent.training and self.scale == 32 and not torch.is_autocast_enabled()
                and not torch.jit.is_tracing() and not torch.compiler.is_compiling()
                and input.dtype == SU.dtype == torch.bfloat16 and SV.dtype == torch.float32
                and input.ndim and input.shape[-1] == n
                and SU is parent.SU and SV is parent.SV and trellis is parent.trellis
                and had_left is parent.had_left and had_right is parent.had_right
                and input.device == SU.device == SV.device == trellis.device
                and not any(t.is_neg() for t in (SU, SV, trellis))
                and parent.tlut is not None and parent.tlut.dtype == torch.float16):
            dimensions = (n, m, K_left, K_right)
            if (self._k4_abc is None or self._dimensions != dimensions
                    or not self._weights_current(parent._buffers, parent._parameters)):
                import qtip_k4_kernels
                import qtip_kernels
                packed = trellis.contiguous().view(torch.int32).reshape(-1)
                lut = parent.tlut.contiguous().reshape(-1)
                su = SU.contiguous()
                sv = SV.contiguous()
                ha = (had_left.t().contiguous().to(input.device, torch.float32) if K_left > 1
                      else torch.empty(0, device=input.device, dtype=torch.float32))
                hc = (had_right.contiguous().to(input.device, torch.float32) if K_right > 1
                      else torch.empty(0, device=input.device, dtype=torch.float32))
                plan = qtip_k4_kernels.prepare(packed, lut, ha, su, hc, sv, float(self.scale), K_left, K_right)
                if plan is not None:
                    self._weights_current = qtip_kernels.k2_decode_weight_guard(
                        parent._buffers, parent._parameters, packed, lut, su, sv, ha, hc)
                    self._dimensions = dimensions
                    self._k4_abc = plan
                    if (n, m) == (5120, 17408):
                        self._gate_weights = (su, ha, packed, lut, hc, sv)
                    if type(parent) is K4QuantizedLinear and type(self) is K4BitshiftLinear:
                        factory = getattr(qtip_kernels, 'make_checked_k2_call', None)
                        checked = (factory(plan, self._weights_current, parent.__dict__, self,
                                           module_hooks.__dict__, su, _bitshift_forward)
                                   if factory is not None else None)
                        parent._k4_direct = (checked, self) if checked is not None else None
                    return plan(input)
            else:
                return self._k4_abc(input)

        return super()._fused_forward(input, trellis, SU, SV, had_left, had_right,
                                      K_left, K_right, n, m, owned_output)


class K4QuantizedLinear(QuantizedLinear):
    _k4_direct = None

    def forward(self, input):
        direct = self._k4_direct
        if (direct is not None and _decode_phase.get(False) and bitshift._FUSED_HAD
                and not bitshift._CUDAGRAPH and not self.grad_ckpt and not torch.is_autocast_enabled()
                and not torch.compiler.is_compiling()):
            checked, child = direct
            result = checked(input, self.__dict__, child)
            if result is not None:
                return result
        return super().forward(input)

    def no_ckpt_forward(self, input):
        if not self.built_codebook_class and self.mode == 'eval' and self.has_kernel:
            self.codebook_class = K4BitshiftLinear(
                self.td_x, self.td_y, self.L, self.K, self.V, self.tlut_bits, self.decode_mode,
                dtype=self.dtype, tlut=self.tlut, has_kernel=self.has_kernel)
            self.codebook_class._owner = ref(self)
            rcp = self.rcp.item()
            del self.rcp
            self.rcp = rcp
            self.built_codebook_class = True
        return super().no_ckpt_forward(input)
