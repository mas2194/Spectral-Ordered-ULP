"""Self-contained Apple Silicon Metal (MSL) kernels for 16x16 Block-FP8 SR-ULP & Dequant."""

from __future__ import annotations

import torch
from torch import Tensor

from .torch_ref import torch_block16_fp8_dequant, torch_block16_fp8_sr_ulp

_MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline uint pcg32_hash(uint h) {
    uint state = h * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float rand_u01(uint h) {
    return float(pcg32_hash(h) >> 8u) * (1.0f / 16777216.0f);
}

inline char ord_to_f8(char o) {
    return (o < 0) ? char(o ^ 0x7F) : o;
}

inline float f8_ord_to_f32(int o) {
    bool is_neg = (o < 0);
    int mag = is_neg ? (-1 - o) : o;
    int exp4 = (mag >> 3) & 15;
    int man3 = mag & 7;
    float abs_v = (exp4 == 0)
        ? (float(man3) * (1.0f / 512.0f))
        : as_type<float>(uint(((exp4 + 120) << 23) | (man3 << 20)));
    return is_neg ? -abs_v : abs_v;
}

inline int fp8_sr_ord(float st_tgt, float u) {
    float a = fabs(st_tgt);
    int mag_lo;
    if (a < 0.015625f) {
        mag_lo = clamp(int(a * 512.0f), 0, 7);
    } else {
        uint fb = as_type<uint>(a);
        int e4 = int((fb >> 23u) & 0xFFu) - 120;
        int m3 = int((fb >> 20u) & 7u);
        mag_lo = clamp((e4 << 3) | m3, 8, 126);
    }
    int mag_hi = min(mag_lo + 1, 126);
    bool is_neg = (st_tgt < 0.0f);
    int o_lo = is_neg ? (-1 - mag_hi) : mag_lo;
    int o_hi = is_neg ? (-1 - mag_lo) : mag_hi;
    float v0 = f8_ord_to_f32(o_lo);
    float v1 = f8_ord_to_f32(o_hi);
    float prob = clamp((st_tgt - v0) / max(v1 - v0, 1e-30f), 0.0f, 1.0f);
    return clamp((u < prob) ? o_hi : o_lo, -127, 126);
}

inline int fp8_rtn_ord(float st_tgt) {
    float a = fabs(st_tgt);
    int mag_lo;
    if (a < 0.015625f) {
        mag_lo = clamp(int(a * 512.0f), 0, 7);
    } else {
        uint fb = as_type<uint>(a);
        int e4 = int((fb >> 23u) & 0xFFu) - 120;
        int m3 = int((fb >> 20u) & 7u);
        mag_lo = clamp((e4 << 3) | m3, 8, 126);
    }
    int mag_hi = min(mag_lo + 1, 126);
    float d_lo = a - f8_ord_to_f32(mag_lo);
    float d_hi = f8_ord_to_f32(mag_hi) - a;
    bool pick_hi = (d_lo > d_hi) || ((d_lo == d_hi) && ((mag_lo & 1) != 0));
    int mag_res = clamp(pick_hi ? mag_hi : mag_lo, 0, 126);
    return (st_tgt < 0.0f) ? (-1 - mag_res) : mag_res;
}

kernel void block16_fp8_sr_ulp_kernel(
    device const float* W_tgt [[buffer(0)]],
    device const char* scale_exp [[buffer(1)]],
    device uchar* Out_u8 [[buffer(2)]],
    constant int& O [[buffer(3)]],
    constant int& I [[buffer(4)]],
    constant int& IB [[buffer(5)]],
    constant int& block_size [[buffer(6)]],
    constant int& seed_i [[buffer(7)]],
    constant int& sr_mode [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int r = int(gid.y);
    if (r >= O || c >= I) return;
    float sc = max(exp2(float(scale_exp[(r / block_size) * IB + (c / block_size)])), 1e-30f);
    int idx = r * I + c;
    float st_tgt = clamp(W_tgt[idx] / sc, -448.0f, 448.0f);
    int o_new = (sr_mode != 0)
        ? fp8_sr_ord(st_tgt, rand_u01(uint(seed_i) ^ (uint(r) * 73856093u) ^ (uint(c) * 19349663u)))
        : fp8_rtn_ord(st_tgt);
    Out_u8[idx] = uchar(ord_to_f8(char(o_new)));
}

kernel void block16_fp8_dequant_f16_kernel(
    device const uchar* W_u8 [[buffer(0)]],
    device const char* scale_exp [[buffer(1)]],
    device half* Out_f16 [[buffer(2)]],
    constant int& O [[buffer(3)]],
    constant int& I [[buffer(4)]],
    constant int& IB [[buffer(5)]],
    constant int& block_size [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int r = int(gid.y);
    if (r >= O || c >= I) return;
    int idx = r * I + c;
    char s = char(W_u8[idx]);
    int o = int((s < 0) ? char(s ^ 0x7F) : s);
    float sc = exp2(float(scale_exp[(r / block_size) * IB + (c / block_size)]));
    Out_f16[idx] = half(f8_ord_to_f32(o) * sc);
}

kernel void block16_fp8_dequant_f32_kernel(
    device const uchar* W_u8 [[buffer(0)]],
    device const char* scale_exp [[buffer(1)]],
    device float* Out_f32 [[buffer(2)]],
    constant int& O [[buffer(3)]],
    constant int& I [[buffer(4)]],
    constant int& IB [[buffer(5)]],
    constant int& block_size [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x);
    int r = int(gid.y);
    if (r >= O || c >= I) return;
    int idx = r * I + c;
    char s = char(W_u8[idx]);
    int o = int((s < 0) ? char(s ^ 0x7F) : s);
    float sc = exp2(float(scale_exp[(r / block_size) * IB + (c / block_size)]));
    Out_f32[idx] = f8_ord_to_f32(o) * sc;
}
"""

_METAL_LIB: object | None = None


def is_metal_available() -> bool:
    return bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "compile_shader")
    )


def _get_metal_lib() -> object:
    global _METAL_LIB
    if _METAL_LIB is None:
        _METAL_LIB = torch.mps.compile_shader(_MSL_SOURCE)  # type: ignore[attr-defined]
    return _METAL_LIB


def metal_block16_fp8_sr_ulp(
    w_tgt: Tensor,
    scale_exp: Tensor,
    *,
    block_size: int = 16,
    quant_mode: str = "sr_ulp",
    seed_step: int = 0,
) -> Tensor:
    if w_tgt.device.type == "mps" and is_metal_available():
        lib = _get_metal_lib()
        o_dim, i_dim = int(w_tgt.shape[0]), int(w_tgt.shape[1])
        se_i8 = scale_exp.to(device=w_tgt.device, dtype=torch.int8).contiguous()
        out_u8 = torch.empty((o_dim, i_dim), device=w_tgt.device, dtype=torch.uint8)
        gx = ((i_dim + 15) // 16) * 16
        gy = ((o_dim + 15) // 16) * 16
        lib.block16_fp8_sr_ulp_kernel(  # type: ignore[attr-defined]
            w_tgt.detach().float().contiguous(),
            se_i8,
            out_u8,
            o_dim,
            i_dim,
            int(se_i8.shape[1]),
            int(block_size),
            int(seed_step) & 0x7FFFFFFF,
            1 if quant_mode == "sr_ulp" else 0,
            threads=(gx, gy, 1),
            group_size=(16, 16, 1),
        )
        return out_u8.view(torch.float8_e4m3fn)
    return torch_block16_fp8_sr_ulp(
        w_tgt, scale_exp, block_size=block_size, quant_mode=quant_mode, seed_step=seed_step
    )


def metal_block16_fp8_dequant(
    w_fp8: Tensor,
    scale_exp: Tensor,
    *,
    block_size: int = 16,
    out_dtype: torch.dtype = torch.float16,
) -> Tensor:
    if w_fp8.device.type == "mps" and is_metal_available() and out_dtype in (torch.float16, torch.float32):
        lib = _get_metal_lib()
        o_dim, i_dim = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        se_i8 = scale_exp.to(device=w_fp8.device, dtype=torch.int8).contiguous()
        out = torch.empty((o_dim, i_dim), device=w_fp8.device, dtype=out_dtype)
        gx = ((i_dim + 15) // 16) * 16
        gy = ((o_dim + 15) // 16) * 16
        kern = (
            lib.block16_fp8_dequant_f16_kernel  # type: ignore[attr-defined]
            if out_dtype == torch.float16
            else lib.block16_fp8_dequant_f32_kernel  # type: ignore[attr-defined]
        )
        kern(
            w_fp8.contiguous().view(torch.uint8),
            se_i8,
            out,
            o_dim,
            i_dim,
            int(se_i8.shape[1]),
            int(block_size),
            threads=(gx, gy, 1),
            group_size=(16, 16, 1),
        )
        return out
    return torch_block16_fp8_dequant(w_fp8, scale_exp, block_size=block_size, out_dtype=out_dtype)
