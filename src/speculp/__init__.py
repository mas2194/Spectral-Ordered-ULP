"""SpecULP (Spectral Ordered-ULP): 2-Byte/Param Masterless Autograd-Fused FP8 Training."""

from .core import (
    FP8_E4M3_MAX,
    VALID_MOMENT_DTYPES,
    VALID_QUANT_MODES,
    SpecULPController,
    SpecULPLinear,
    compute_block_e8m0_scales,
    compute_row_e8m0_scales,
    convert_from_speculp,
    convert_to_speculp,
    gram_newton_schulz_polar,
    normuon_row_normalize,
)
from .kernels import (
    VALID_BACKENDS,
    block16_fp8_dequant,
    block16_fp8_sr_ulp,
    is_cuda_available,
    is_metal_available,
    is_triton_available,
    resolve_backend,
    stateless_fp8_sr_ulp,
)

__version__ = "0.1.0"

__all__ = [
    "FP8_E4M3_MAX",
    "VALID_BACKENDS",
    "VALID_MOMENT_DTYPES",
    "VALID_QUANT_MODES",
    "SpecULPController",
    "SpecULPLinear",
    "__version__",
    "block16_fp8_dequant",
    "block16_fp8_sr_ulp",
    "compute_block_e8m0_scales",
    "compute_row_e8m0_scales",
    "convert_from_speculp",
    "convert_to_speculp",
    "gram_newton_schulz_polar",
    "is_cuda_available",
    "is_metal_available",
    "is_triton_available",
    "normuon_row_normalize",
    "resolve_backend",
    "stateless_fp8_sr_ulp",
]
