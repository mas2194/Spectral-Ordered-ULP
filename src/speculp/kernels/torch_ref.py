"""Vectorized PyTorch reference kernels for 16x16 E8M0 Block-FP8 Ordered-ULP SR & Dequant."""

from __future__ import annotations

import torch
from torch import Tensor

FP8_E4M3_MAX = 448.0
_LUT_CACHE: dict[torch.device, tuple[Tensor, Tensor]] = {}


def _get_fp8_luts(device: torch.device) -> tuple[Tensor, Tensor]:
    """Return cached ``(ord_lut_f32 [256], ord_to_raw_i8 [256])`` on ``device``.

    Ordered integer ``o in [-127, 126]`` maps monotonically to finite ``float8_e4m3fn``
    values via the branchless involution ``Phi(s) = s ^ ((s >> 7) & 0x7F)``.
    """
    cached = _LUT_CACHE.get(device)
    if cached is not None:
        return cached
    ord_i = torch.arange(-128, 128, dtype=torch.int32)
    s_i = torch.where(ord_i < 0, ord_i ^ 0x7F, ord_i).to(torch.int8)
    fp8_dt = getattr(torch, "float8_e4m3fn")
    vals = s_i.view(fp8_dt).float()
    # Replace NaN slots at extreme ends with finite clamps for safe lookup
    vals = torch.where(torch.isfinite(vals), vals, torch.zeros_like(vals))
    pair = (vals.to(device), s_i.to(device))
    _LUT_CACHE[device] = pair
    return pair


def stateless_fp8_sr_ulp(x_scaled: Tensor, seed_step: int = 0) -> Tensor:
    """Exact unbiased Ordered-ULP stochastic rounding into ``float8_e4m3fn`` with stateless hash PRNG."""
    fp8_dt = getattr(torch, "float8_e4m3fn")
    xc = x_scaled.detach().float().clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    n = int(xc.numel())
    if n == 0:
        return torch.empty(xc.shape, device=xc.device, dtype=fp8_dt)

    ord_lut, _ = _get_fp8_luts(xc.device)
    flat = xc.reshape(-1)
    # Initial RTN code -> ordered int8 o0 in [-127, 126]
    s0 = flat.to(fp8_dt).view(torch.int8).to(torch.int32)
    o0 = torch.where(s0 < 0, s0 ^ 0x7F, s0).clamp(-127, 126)
    v0 = ord_lut[o0 + 128]
    diff = flat - v0
    step_dir = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0))
    o1 = (o0 + step_dir).clamp(-127, 126)
    v1 = ord_lut[o1 + 128]
    denom = (v1 - v0).abs().clamp_min(1e-30)
    prob = (diff.abs() / denom).clamp(0.0, 1.0)

    # Stateless 32-bit hash PRNG (no global RNG mutation, reproducible across devices)
    idx = torch.arange(n, device=xc.device, dtype=torch.int32)
    s1 = int(seed_step) & 0x7FFFFFFF
    h = (((idx & 0xFFFF) * 29943) ^ ((idx >> 16) * 19349) ^ s1) & 0x7FFFFFFF
    h = ((h ^ (h >> 11)) * 21013 + 12345) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 15973 + 98765) & 0x7FFFFFFF
    u = ((h >> 8) & 0x7FFFFF).float() * (1.0 / float(1 << 23))

    o_new = torch.where(u < prob, o1, o0)
    s_new = torch.where(o_new < 0, o_new ^ 0x7F, o_new).to(torch.int8)
    return s_new.view(fp8_dt).reshape(xc.shape)


def torch_block16_fp8_sr_ulp(
    w_tgt: Tensor,
    scale_exp: Tensor,
    *,
    block_size: int = 16,
    quant_mode: str = "sr_ulp",
    seed_step: int = 0,
) -> Tensor:
    """Quantize 2D ``w_tgt`` to ``float8_e4m3fn`` with 2D ``block_size x block_size`` E8M0 scales."""
    fp8_dt = getattr(torch, "float8_e4m3fn")
    o_dim, i_dim = int(w_tgt.shape[0]), int(w_tgt.shape[1])
    if o_dim == 0 or i_dim == 0:
        return torch.empty(w_tgt.shape, device=w_tgt.device, dtype=fp8_dt)
    scales = torch.exp2(scale_exp.to(device=w_tgt.device, dtype=torch.float32))
    s_exp = scales.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)[:o_dim, :i_dim]
    scaled = (w_tgt.float() / s_exp.clamp_min(1e-30)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    if quant_mode == "rtn":
        return scaled.to(fp8_dt)
    if quant_mode != "sr_ulp":
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}")
    return stateless_fp8_sr_ulp(scaled, seed_step=seed_step)


def torch_block16_fp8_dequant(
    w_fp8: Tensor,
    scale_exp: Tensor,
    *,
    block_size: int = 16,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Dequantize 2D ``float8_e4m3fn`` weight with 2D ``block_size x block_size`` E8M0 scales."""
    o_dim, i_dim = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    if o_dim == 0 or i_dim == 0:
        return torch.empty(w_fp8.shape, device=w_fp8.device, dtype=out_dtype)
    scales = torch.exp2(scale_exp.to(device=w_fp8.device, dtype=torch.float32))
    s_exp = scales.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)[:o_dim, :i_dim]
    return (w_fp8.float() * s_exp).to(out_dtype)
