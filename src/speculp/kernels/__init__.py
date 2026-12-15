"""Unified multi-backend kernel dispatcher for SpecULP (Metal / Triton / PyTorch)."""

from __future__ import annotations

import torch
from torch import Tensor

from .metal_kern import is_metal_available, metal_block16_fp8_dequant, metal_block16_fp8_sr_ulp
from .torch_ref import stateless_fp8_sr_ulp, torch_block16_fp8_dequant, torch_block16_fp8_sr_ulp
from .triton_kern import (
    is_cuda_available,
    is_triton_available,
    triton_block16_fp8_dequant,
    triton_block16_fp8_sr_ulp,
)

VALID_BACKENDS = ("auto", "metal", "triton", "torch")


def resolve_backend(backend: str = "auto", device: torch.device | str | None = None) -> str:
    b = str(backend).strip().lower()
    if b not in VALID_BACKENDS:
        raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {backend!r}")
    dev_type = (
        torch.device(device).type
        if device is not None
        else ("cuda" if is_cuda_available() else ("mps" if is_metal_available() else "cpu"))
    )
    if b == "auto":
        if dev_type == "mps" and is_metal_available():
            return "metal"
        if dev_type == "cuda" and is_triton_available():
            return "triton"
        return "torch"
    if b == "metal" and dev_type == "mps" and is_metal_available():
        return "metal"
    if b == "triton" and dev_type == "cuda" and is_triton_available():
        return "triton"
    return "torch"


def block16_fp8_sr_ulp(
    w_tgt: Tensor,
    scale_exp: Tensor,
    *,
    block_size: int = 16,
    quant_mode: str = "sr_ulp",
    seed_step: int = 0,
    backend: str = "auto",
) -> Tensor:
    resolved = resolve_backend(backend, w_tgt.device)
    if resolved == "metal":
        return metal_block16_fp8_sr_ulp(
            w_tgt, scale_exp, block_size=block_size, quant_mode=quant_mode, seed_step=seed_step
        )
    if resolved == "triton":
        return triton_block16_fp8_sr_ulp(
            w_tgt, scale_exp, block_size=block_size, quant_mode=quant_mode, seed_step=seed_step
        )
    return torch_block16_fp8_sr_ulp(
        w_tgt, scale_exp, block_size=block_size, quant_mode=quant_mode, seed_step=seed_step
    )


def block16_fp8_dequant(
    w_fp8: Tensor,
    scale_exp: Tensor,
    *,
    block_size: int = 16,
    out_dtype: torch.dtype = torch.float32,
    backend: str = "auto",
) -> Tensor:
    resolved = resolve_backend(backend, w_fp8.device)
    if resolved == "metal":
        return metal_block16_fp8_dequant(w_fp8, scale_exp, block_size=block_size, out_dtype=out_dtype)
    if resolved == "triton":
        return triton_block16_fp8_dequant(w_fp8, scale_exp, block_size=block_size, out_dtype=out_dtype)
    return torch_block16_fp8_dequant(w_fp8, scale_exp, block_size=block_size, out_dtype=out_dtype)


__all__ = [
    "VALID_BACKENDS",
    "block16_fp8_dequant",
    "block16_fp8_sr_ulp",
    "is_cuda_available",
    "is_metal_available",
    "is_triton_available",
    "resolve_backend",
    "stateless_fp8_sr_ulp",
]
