"""Unpack four-bit 16x16 MMA tiles for the original FP16 cuBLAS GEMM."""
import torch
import triton
import triton.language as tl


@triton.jit
def _unpack_k4(packed, lut, out, N: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)[:, None]
    pair = tl.program_id(1) * 32 + tl.arange(0, 32)[None, :]
    # Four MMA tiles share each 32x32 supertile. Each packed group contains
    # two 16-bit words per tile, stored in reverse trellis order.
    base = ((row // 32) * (N // 32) + pair // 16) * 256 + (pair // 8 % 2) * 4 + (row // 16 % 2) * 2
    word = ((row % 8) * 4 + pair % 4) * 2 + pair // 4 % 2
    following = (word + 1) % 64
    a = tl.load(packed + base + word // 2 * 8 + 1 - word % 2).to(tl.uint32)
    b = tl.load(packed + base + following // 2 * 8 + 1 - following % 2).to(tl.uint32)
    shift = row // 8 % 2 * 8
    state = ((a << shift) | (b >> (16 - shift))) & 65535
    lo = tl.load(lut + state).to(tl.uint32)
    hi = tl.load(lut + 65536 + state).to(tl.uint32)
    tl.store(out + row * (N // 2) + pair, lo | (hi << 16))


def unpack(trellis, lut, m, n):
    if (m <= 0 or n <= 0 or m % 32 or n % 64 or m*n >= 2**31 or trellis.numel() != m*n//4
            or trellis.dtype not in (torch.int16, torch.uint16) or not trellis.is_contiguous()
            or lut.shape != (2, 65536) or lut.dtype != torch.float16 or not lut.is_contiguous()
            or not trellis.is_cuda or lut.device != trellis.device or lut.is_neg() or trellis.is_neg()
            or torch.cuda.get_device_capability(trellis.device) != (8, 0)):
        return None
    out = torch.empty((m, n), device=lut.device, dtype=lut.dtype)
    with torch.cuda.device(lut.device):
        _unpack_k4[(m // 16, n // 64)](trellis.view(torch.uint16), lut.view(torch.uint16),
                                        out.view(torch.uint32), n, num_warps=4)
    return out
