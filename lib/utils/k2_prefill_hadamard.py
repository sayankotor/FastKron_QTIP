"""Scaled FP32 Hadamard transforms for batch-one SM80 k2 prefill."""
from functools import partial
from importlib.metadata import PackageNotFoundError, version

import torch
import triton
import triton.language as tl

from lib.utils.k2_prefill_launch import prepare

from lib.utils.k2_prefill import _mul, scale_and_cast, short_scale_and_cast
from lib.utils.matmul_had import _cached_hadK


# cuBLAS chooses the order of its FP32 batched reductions. On other
# library builds retain that reduction and fuse just the independent WHT.
try:
    _KNOWN_REDUCTION = (torch.__version__.split('+')[0] == '2.7.1' and
                        version('nvidia-cublas-cu12') == '12.6.4.1')
except PackageNotFoundError:
    _KNOWN_REDUCTION = False


@triton.jit
def _butterflies(value, rows: tl.constexpr, width: tl.constexpr, stages: tl.constexpr):
    col = tl.arange(0, width)
    for stage in tl.static_range(stages):
        partner = tl.broadcast_to((col ^ (1 << stage))[None, :], (rows, width))
        other = tl.gather(value, partner, axis=1)
        value = tl.where((col & (1 << stage))[None, :] != 0, other - value, value + other)
    return value


@triton.jit
def _finish(value, weight, idx, valid, input_side: tl.constexpr):
    if input_side:
        return _mul(value, 0.03125)
    scale = tl.load(weight + idx, valid, 0).to(tl.float32)
    return _mul(value, _mul(scale, 32.0))


@triton.jit
def _wht(x, weight, out, total, norm, K: tl.constexpr, P: tl.constexpr,
         LOG: tl.constexpr, ROWS: tl.constexpr, INPUT: tl.constexpr, FINISH: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, P)
    idx = row[:, None] * P + col[None, :]
    feature = (row % K)[:, None] * P + col[None, :]
    valid = row[:, None] < total
    value = tl.load(x + idx, valid, 0).to(tl.float32)
    if INPUT:
        value = _mul(value, tl.load(weight + feature).to(tl.float32))
    value = _mul(_butterflies(value, ROWS, P, LOG), norm)
    if FINISH:
        value = _finish(value, weight, feature, valid, INPUT)
    tl.store(out + idx, value, valid)


@triton.jit
def _whole(x, weight, matrix, out, norm, K: tl.constexpr, P: tl.constexpr,
           LOG: tl.constexpr, INPUT: tl.constexpr, FINISH: tl.constexpr):
    # One token per CTA. The result of WHT feeds the KxK transform on-chip.
    row = tl.arange(0, 32)
    col = tl.arange(0, P)
    idx = row[:, None] * P + col[None, :]
    token = tl.program_id(0) * K * P
    valid = row[:, None] < K
    value = tl.load(x + token + idx, valid, 0).to(tl.float32)
    if INPUT:
        value = _mul(value, tl.load(weight + idx, valid, 0).to(tl.float32))
    value = _mul(_butterflies(value, 32, P, LOG), norm)
    h = tl.load(matrix + row[:, None] * K + row[None, :], valid & (row[None, :] < K), 0)
    result = tl.dot(h, value, input_precision='ieee')
    if FINISH:
        result = _finish(result, weight, idx, valid, INPUT)
    tl.store(out + token + idx, result, valid)


@triton.jit
def _mix68(x, matrix, weight, out, INPUT: tl.constexpr, FINISH: tl.constexpr):
    row = tl.program_id(1) * 32 + tl.arange(0, 32)
    col = tl.program_id(2) * 64 + tl.arange(0, 64)
    token = tl.program_id(0) * 68 * 256
    result = tl.full((32, 64), 0, tl.float32)
    for tile in tl.static_range(5):
        r = tile * 16 + tl.arange(0, 16)
        a = tl.load(matrix + row[:, None] * 68 + r[None, :],
                    (row[:, None] < 68) & (r[None, :] < 68), 0)
        b = tl.load(x + token + r[:, None] * 256 + col[None, :], r[:, None] < 68, 0)
        result = tl.dot(a, b, result, input_precision='ieee')
    idx = row[:, None] * 256 + col[None, :]
    if FINISH:
        result = _finish(result, weight, idx, row[:, None] < 68, INPUT)
    tl.store(out + token + idx, result, row[:, None] < 68)


def transform(x, weight, matrix, k, input_side, *, finish=True, whole=_whole, wht=_wht,
              mix68=_mix68, scale=scale_and_cast):
    tokens, width = x.shape
    p = width // k
    stages = p.bit_length() - 1
    target = (torch.float16 if input_side else torch.bfloat16) if finish else torch.float32
    h = _cached_hadK(matrix, x.device, torch.float32, input_side) if k > 1 else None
    # The short-N batched cuBLAS kernels can use split accumulators. Only
    # replace the K-reduction in the verified sequential-accumulator cases.
    sequential = (_KNOWN_REDUCTION and tokens in (5, 128, 512, 1024, 2048) and
                  torch.get_float32_matmul_precision() == 'highest')
    with torch.cuda.device(x.device):
        if k == 20 and sequential:
            out = torch.empty_like(x, dtype=target)
            whole[(tokens,)](x, weight, h, out, width**-.5, k, p, stages, input_side, finish,
                              num_warps=4 if p == 256 else 8)
            return out
        rows, warps = (1, 1) if p <= 512 else (4, 4)
        tmp = torch.empty_like(x, dtype=target if k == 1 else torch.float32)
        wht[(triton.cdiv(tokens*k, rows),)](
            x, weight, tmp, tokens*k, width**-.5, k, p, stages, rows, input_side, k == 1 and finish,
            num_warps=warps)
        if k == 1:
            return tmp
        if k == 68 and sequential:
            out = torch.empty_like(x, dtype=target)
            mix68[(tokens, 3, 4)](tmp, h, weight, out, input_side, finish, num_warps=4)
            return out
        result = (h @ tmp.view(tokens, k, p)).view_as(x)
        return scale(result, weight, target, 1 if input_side else 2) if finish else result

short_transform = partial(transform, whole=prepare(_whole, 4), mix68=prepare(_mix68, 4),
                          wht=prepare(_wht, 3), scale=short_scale_and_cast)
