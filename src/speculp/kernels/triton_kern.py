"""Self-contained NVIDIA OpenAI Triton JIT kernels for 16x16 Block-FP8 SR-ULP & Dequant."""

from __future__ import annotations

import torch
from torch import Tensor

from .torch_ref import torch_block16_fp8_dequant, torch_block16_fp8_sr_ulp

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def is_cuda_available() -> bool:
    return bool(torch.cuda.is_available())


def is_triton_available() -> bool:
    return bool(_HAS_TRITON and torch.cuda.is_available())


if _HAS_TRITON:

    @triton.jit
    def _tl_exp2_i8(exp_i8):
        e_i32 = exp_i8.to(tl.int32)
        bits = ((e_i32 + 127) << 23).to(tl.int32)
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _tl_pcg32_u01(h_u32):
        state = h_u32 * tl.cast(747796405, tl.uint32) + tl.cast(2891336453, tl.uint32)
        word = ((state >> ((state >> tl.cast(28, tl.uint32)) + tl.cast(4, tl.uint32))) ^ state) * tl.cast(
            277803737, tl.uint32
        )
        r = (word >> tl.cast(22, tl.uint32)) ^ word
        return (r >> tl.cast(8, tl.uint32)).to(tl.float32) * (1.0 / 16777216.0)

    @triton.jit
    def _tl_f8_ord_to_f32(o_i32):
        is_neg = o_i32 < 0
        mag = tl.where(is_neg, -1 - o_i32, o_i32)
        exp4 = (mag >> 3) & 15
        man3 = mag & 7
        sub_val = man3.to(tl.float32) * (1.0 / 512.0)
        f32_bits = (((exp4 + 120) << 23) | (man3 << 20)).to(tl.int32)
        norm_val = f32_bits.to(tl.float32, bitcast=True)
        abs_val = tl.where(exp4 == 0, sub_val, norm_val)
        return tl.where(is_neg, -abs_val, abs_val)

    @triton.jit
    def _tl_fp8_sr_ord(st_tgt, u):
        a_c = tl.abs(st_tgt)
        mag_sub = tl.minimum(tl.maximum((a_c * 512.0).to(tl.int32), 0), 7)
        fb = a_c.to(tl.int32, bitcast=True)
        e4 = ((fb >> 23) & 0xFF) - 120
        m3 = (fb >> 20) & 7
        mag_norm = tl.minimum(tl.maximum((e4 << 3) | m3, 8), 126)
        mag_lo = tl.where(a_c < 0.015625, mag_sub, mag_norm)
        mag_hi = tl.minimum(mag_lo + 1, 126)

        is_neg = st_tgt < 0.0
        o_lo = tl.where(is_neg, -1 - mag_hi, mag_lo)
        o_hi = tl.where(is_neg, -1 - mag_lo, mag_hi)
        v0 = _tl_f8_ord_to_f32(o_lo)
        v1 = _tl_f8_ord_to_f32(o_hi)
        denom = tl.maximum(v1 - v0, 1e-30)
        prob = tl.minimum(tl.maximum((st_tgt - v0) / denom, 0.0), 1.0)
        return tl.minimum(tl.maximum(tl.where(u < prob, o_hi, o_lo), -127), 126)

    @triton.jit
    def _triton_block16_fp8_sr_ulp_kernel(
        W_ptr,
        ScaleExp_ptr,
        Out_i8_ptr,
        O,
        I,
        IB,
        seed_i,
        BLOCK_SIZE: tl.constexpr,
        IS_SR: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < O) & (offs_n[None, :] < I)

        se_idx = (offs_m // BLOCK_SIZE)[:, None] * IB + (offs_n // BLOCK_SIZE)[None, :]
        sc = _tl_exp2_i8(tl.load(ScaleExp_ptr + se_idx, mask=mask, other=0))

        idx_2d = offs_m[:, None] * I + offs_n[None, :]
        w_v = tl.load(W_ptr + idx_2d, mask=mask, other=0.0).to(tl.float32)
        st_tgt = tl.minimum(tl.maximum(w_v / tl.maximum(sc, 1e-30), -448.0), 448.0)

        if IS_SR != 0:
            h = (
                seed_i.to(tl.uint32)
                ^ (offs_m[:, None].to(tl.uint32) * tl.cast(73856093, tl.uint32))
                ^ (offs_n[None, :].to(tl.uint32) * tl.cast(19349663, tl.uint32))
            )
            o_new = _tl_fp8_sr_ord(st_tgt, _tl_pcg32_u01(h))
        else:
            a_c = tl.abs(st_tgt)
            mag_sub = tl.minimum(tl.maximum((a_c * 512.0).to(tl.int32), 0), 7)
            fb = a_c.to(tl.int32, bitcast=True)
            e4 = ((fb >> 23) & 0xFF) - 120
            m3 = (fb >> 20) & 7
            mag_norm = tl.minimum(tl.maximum((e4 << 3) | m3, 8), 126)
            mag_lo = tl.where(a_c < 0.015625, mag_sub, mag_norm)
            mag_hi = tl.minimum(mag_lo + 1, 126)
            d_lo = a_c - _tl_f8_ord_to_f32(mag_lo)
            d_hi = _tl_f8_ord_to_f32(mag_hi) - a_c
            pick_hi = (d_lo > d_hi) | ((d_lo == d_hi) & ((mag_lo & 1) != 0))
            mag_res = tl.minimum(tl.maximum(tl.where(pick_hi, mag_hi, mag_lo), 0), 126)
            o_new = tl.where(st_tgt < 0.0, -1 - mag_res, mag_res)

        s_new = tl.where(o_new < 0, o_new ^ 0x7F, o_new).to(tl.int8)
        tl.store(Out_i8_ptr + idx_2d, s_new, mask=mask)

    @triton.jit
    def _triton_block16_fp8_dequant_kernel(
        W_i8_ptr,
        ScaleExp_ptr,
        Out_ptr,
        O,
        I,
        IB,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < O) & (offs_n[None, :] < I)

        se_idx = (offs_m // BLOCK_SIZE)[:, None] * IB + (offs_n // BLOCK_SIZE)[None, :]
        sc = _tl_exp2_i8(tl.load(ScaleExp_ptr + se_idx, mask=mask, other=0))

        idx_2d = offs_m[:, None] * I + offs_n[None, :]
        s_i8 = tl.load(W_i8_ptr + idx_2d, mask=mask, other=0).to(tl.int32)
        o_i32 = tl.where(s_i8 < 0, s_i8 ^ 0x7F, s_i8)
        val = _tl_f8_ord_to_f32(o_i32) * sc
        tl.store(Out_ptr + idx_2d, val.to(Out_ptr.dtype.element_ty), mask=mask)


def triton_block16_fp8_sr_ulp(
    w_tgt: Tensor,
    scale_exp: Tensor,
    *,
    block_size: int = 16,
    quant_mode: str = "sr_ulp",
    seed_step: int = 0,
) -> Tensor:
    if (
        w_tgt.device.type == "cuda"
        and is_triton_available()
        and w_tgt.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        o_dim, i_dim = int(w_tgt.shape[0]), int(w_tgt.shape[1])
        se_c = scale_exp.to(device=w_tgt.device, dtype=torch.int8).contiguous()
        out_u8 = torch.empty((o_dim, i_dim), device=w_tgt.device, dtype=torch.uint8)
        grid = (triton.cdiv(o_dim, 32), triton.cdiv(i_dim, 32))
        _triton_block16_fp8_sr_ulp_kernel[grid](
            w_tgt.contiguous(),
            se_c,
            out_u8.view(torch.int8),
            o_dim,
            i_dim,
            int(se_c.shape[1]),
            int(seed_step) & 0x7FFFFFFF,
            BLOCK_SIZE=int(block_size),
            IS_SR=(1 if quant_mode == "sr_ulp" else 0),
            BLOCK_M=32,
            BLOCK_N=32,
        )
        return out_u8.view(torch.float8_e4m3fn)
    return torch_block16_fp8_sr_ulp(
        w_tgt, scale_exp, block_size=block_size, quant_mode=quant_mode, seed_step=seed_step
    )


def triton_block16_fp8_dequant(
    w_fp8: Tensor,
    scale_exp: Tensor,
    *,
    block_size: int = 16,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    if (
        w_fp8.device.type == "cuda"
        and is_triton_available()
        and out_dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        o_dim, i_dim = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        se_c = scale_exp.to(device=w_fp8.device, dtype=torch.int8).contiguous()
        out = torch.empty((o_dim, i_dim), device=w_fp8.device, dtype=out_dtype)
        grid = (triton.cdiv(o_dim, 32), triton.cdiv(i_dim, 32))
        _triton_block16_fp8_dequant_kernel[grid](
            w_fp8.contiguous().view(torch.int8),
            se_c,
            out,
            o_dim,
            i_dim,
            int(se_c.shape[1]),
            BLOCK_SIZE=int(block_size),
            BLOCK_M=32,
            BLOCK_N=32,
        )
        return out
    return torch_block16_fp8_dequant(w_fp8, scale_exp, block_size=block_size, out_dtype=out_dtype)
