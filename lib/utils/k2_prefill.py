"""Unpack k2 16x16 MMA tiles to the contiguous weight matrix expected by GEMM."""
from functools import partial

import torch
import triton
import triton.language as tl

from lib.utils.k2_prefill_launch import prepare


@triton.jit
def _unpack_pairs(packed, lut_pairs, output_pairs, K: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)[:, None]
    pair = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)[None, :]
    # A 32x32 supertile interleaves the compressed words of four 16x16 tiles.
    base = ((row // 32) * (K // 32) + pair // 16) * 128 + ((pair // 8) % 2) * 2 + (row // 16) % 2
    word = (row % 8) * 4 + pair % 4
    shift = ((pair // 4) % 2) * 8 + ((row // 8) % 2) * 4
    valid = pair < K // 2
    current = tl.load(packed + base + word * 4, mask=valid, other=0).to(tl.uint32)
    following = tl.load(packed + base + ((word + 1) % 32) * 4, mask=valid, other=0).to(tl.uint32)
    state = ((current << shift) | (following >> (16 - shift))) & 65535
    # The two components come from the same state and are adjacent in the output.
    values = tl.load(lut_pairs + state)
    tl.store(output_pairs + row * (K // 2) + pair, values, mask=valid)


@triton.jit
def _validate_small_lut(expanded, compact, mismatches, BLOCK: tl.constexpr):
    # Compare bits on the calling stream. Both LUT tensors may be edited or
    # replaced by the caller, including in inference_mode without a version.
    state = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    code = state * (state + 1)
    candidate = tl.load(compact + ((code >> 6) & 511)).to(tl.uint32) ^ (code & 32768).to(tl.uint32)
    first = tl.load(expanded + state).to(tl.uint32)
    second = tl.load(expanded + 65536 + state).to(tl.uint32)
    tl.store(mismatches + tl.program_id(0), tl.max((candidate != (first | (second << 16))).to(tl.int32), 0))


@triton.jit
def _unpack_compact(packed, expanded, compact, mismatches, out, K: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)[:, None]
    pair = tl.program_id(1) * 128 + tl.arange(0, 128)[None, :]
    base = ((row // 32) * (K // 32) + pair // 16) * 128 + ((pair // 8) % 2) * 2 + (row // 16) % 2
    word = (row % 8) * 4 + pair % 4
    shift = ((pair // 4) % 2) * 8 + ((row // 8) % 2) * 4
    current = tl.load(packed + base + word * 4).to(tl.uint32)
    following = tl.load(packed + base + ((word + 1) % 32) * 4).to(tl.uint32)
    state = ((current << shift) | (following >> (16 - shift))) & 65535
    if tl.max(tl.load(mismatches + tl.arange(0, 64)), 0):
        lo = tl.load(expanded + state).to(tl.uint32)
        hi = tl.load(expanded + 65536 + state).to(tl.uint32)
        value = lo | (hi << 16)
    else:
        code = state * (state + 1)
        value = tl.load(compact + ((code >> 6) & 511)).to(tl.uint32) ^ (code & 32768)
    tl.store(out + row * (K // 2) + pair, value)


def unpack(packed, lut, m, n, *, small_lut=None, validate=_validate_small_lut, compact_kernel=_unpack_compact):
    if (packed.dtype not in (torch.int16, torch.uint16) or not packed.is_contiguous()
            or packed.is_neg() or lut.is_neg() or not packed.is_cuda or lut.device != packed.device or not lut.is_contiguous()
            or lut.shape != (2, 65536) or lut.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or torch.cuda.get_device_capability(packed.device) != (8, 0)
            or m <= 0 or n <= 0 or m % 32 or n % 32 or m * n >= 2**31 or packed.numel() != m * n // 8):
        return None
    out = torch.empty((m, n), dtype=lut.dtype, device=lut.device)
    pair_type = torch.int64 if lut.dtype == torch.float32 else torch.int32
    with torch.cuda.device(packed.device):
        if (small_lut is not None and n % 256 == 0 and lut.dtype == torch.float16
                and small_lut.dtype == lut.dtype and small_lut.device == lut.device
                and small_lut.shape == (512, 2) and small_lut.is_contiguous()
                and small_lut.storage_offset() % 2 == 0 and not small_lut.is_neg()):
            compact = small_lut.view(torch.int32)
            expanded = lut.view(torch.uint16)
            mismatches = torch.empty(64, dtype=torch.int32, device=lut.device)
            validate[(64,)](expanded, compact, mismatches, 1024)
            compact_kernel[(m // 16, n // 256)](
                packed.view(torch.uint16), expanded, compact, mismatches, out.view(torch.uint32), n,
                num_warps=4)
            return out
        # Read the current expanded LUT on the current stream. Packing the
        # small table also handles weight updates without versioned caches.
        table = lut.T.contiguous().view(pair_type)
        _unpack_pairs[(m // 16, triton.cdiv(n // 2, 32))](
            packed.view(torch.uint16), table, out.view(pair_type), n, 32, num_warps=4)
    return out

@triton.jit
def _mul(a, b):
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _scale_and_cast(x, scale, out, total, inverse_scale: tl.constexpr, width: tl.constexpr,
                    mode: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < total
    value = tl.load(x + i, mask=mask, other=0).to(tl.float32)
    if mode == 1:
        # The reference divides by 32 in FP32 before the GEMM input cast.
        value = _mul(value, inverse_scale)
    else:
        factor = tl.load(scale + i % width, mask=mask, other=0)
        if mode == 2:
            # PyTorch rounds (SV * 32) to SV.dtype before its FP32 product.
            factor = _mul(factor.to(tl.float32), 32.).to(factor.dtype)
        value = _mul(value, factor.to(tl.float32))
    tl.store(out + i, value.to(out.dtype.element_ty), mask=mask)


def scale_and_cast(x, weight, dtype, mode, *, kernel=_scale_and_cast):
    """Mode 0 applies SU, mode 1 prepares GEMM input, and mode 2 applies SV."""
    out = torch.empty(x.shape, device=x.device, dtype=dtype)
    with torch.cuda.device(x.device):
        kernel[(triton.cdiv(x.numel(), 512),)](
            x, weight, out, x.numel(), 1.0 / 32, x.shape[-1], mode, 512)
    return out

# Only the short path crosses PreparedLaunch. Long prompts call Triton directly.
short_unpack = partial(unpack, validate=prepare(_validate_small_lut, 3),
                       compact_kernel=prepare(_unpack_compact, 5))
short_scale_and_cast = partial(scale_and_cast, kernel=prepare(_scale_and_cast, 3))
