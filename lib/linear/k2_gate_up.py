"""Single-token gate/up/SwiGLU path for the full k2 decoder."""
from functools import wraps

import torch
from transformers.activations import SiLUActivation
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP

from lib.codebook import bitshift
from lib.linear.quantized_linear import QuantizedLinear, _child_needs_call

_linear_forward = QuantizedLinear.forward
_activation_forward = SiLUActivation.forward
_mlp_forward = Qwen3_5MLP.forward


def _plain(module, cls, forward):
    return (type(module) is cls and cls.forward is forward and 'forward' not in module.__dict__
            and module._compiled_call_impl is None and not module._forward_hooks
            and not module._forward_pre_hooks and not module._backward_hooks
            and not module._backward_pre_hooks)


def _ready(q, prepared):
    return (prepared is not None and q._k2_direct is prepared
            and _plain(q, QuantizedLinear, _linear_forward) and not q.training and not q.grad_ckpt
            and q.mode == 'eval' and q.rcp == 0 and q.K == 2 and q.bias is None
            and q.in_features == 5120 and q.out_features == 17408 and q.built_codebook_class
            and q._modules['codebook_class'] is prepared.child and prepared.child.has_kernel
            and (q.K_left, q.K_right, prepared.child.scale) == prepared.dimensions
            and not _child_needs_call(prepared.child)
            and prepared.weights_current(q._buffers, q._parameters))


def _weights(p):
    c = p.child
    return [c._fz_SU, c._fz_hadA, c._fz_trellis, c._fz_tlut, c._fz_hadC, c._fz_SV]


def _install(mlp, factory, tables):
    gate, up, act = mlp.gate_proj, mlp.up_proj, mlp.act_fn
    original = mlp.forward
    mlp._k2_gate_up = None

    @wraps(original)
    def forward(x):
        if (not bitshift._K2_DECODE_PHASE.get(False) or not bitshift._FUSED_HAD or bitshift._CUDAGRAPH
                or mlp.training or torch.is_grad_enabled() or type(x) is not torch.Tensor
                or x.dtype != torch.bfloat16 or x.numel() != 5120 or x.shape[-1] != 5120
                or torch._C._get_tracing_state()):
            return original(x)
        modules = mlp._modules
        if (modules['gate_proj'] is not gate or modules['up_proj'] is not up or modules['act_fn'] is not act
                or not _plain(act, SiLUActivation, _activation_forward)):
            return original(x)
        pair = mlp._k2_gate_up
        if pair is not None:
            g, u, launch = pair
            if _ready(gate, g) and _ready(up, u):
                product = launch(x)
                if product is not None:
                    return mlp.down_proj(product)
            mlp._k2_gate_up = None

        # The ordinary projections also establish cross-stream readiness before
        # their transformed weights are captured by this stream's pair.
        result = original(x)
        g, u = gate._k2_direct, up._k2_direct
        if _ready(gate, g) and _ready(up, u) and x.device == g.device == u.device:
            stream = torch.cuda.current_stream(x.device)
            key = (x.device, stream.cuda_stream)
            if key not in tables:
                # Every possible BF16 bit pattern, evaluated with the same ATen
                # SiLU as the original model. This table is shared by all layers.
                bits = torch.arange(65536, device=x.device, dtype=torch.int32).short()
                tables[key] = torch.nn.functional.silu(bits.view(torch.bfloat16))
            launch = factory(_weights(g), g.child.scale, _weights(u), u.child.scale, tables[key])
            if launch is not None:
                mlp._k2_gate_up = (g, u, launch)
        return result

    mlp.forward = forward


def install_gate_up(model, factory):
    tables = {}
    for layer in model.model.language_model.layers:
        mlp = getattr(layer, 'mlp', None)
        if (type(mlp) is Qwen3_5MLP and getattr(mlp.forward, "__func__", None) is _mlp_forward
                and type(mlp.act_fn) is SiLUActivation
                and all(type(q) is QuantizedLinear and q.K == 2 and q.in_features == 5120
                        and q.out_features == 17408 for q in (mlp.gate_proj, mlp.up_proj))):
            _install(mlp, factory, tables)
