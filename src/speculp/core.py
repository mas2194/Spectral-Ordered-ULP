"""SpecULP (Spectral Ordered-ULP): Core layer, spectral update, and controller.

SpecULP is an autograd-fused, masterless FP8 training engine for 2D Transformer weights
that uses ~2.01 B/param (FP8 momentum) or ~3.00 B/param (BF16 momentum) with 0 B
persistent weight gradients.

Important clarification:
    SpecULP uses standard Backpropagation (chain-rule activation gradient ``dX`` via
    PyTorch autograd). It is **not** BP-free; rather, it eliminates persistent ``dW``
    buffers by computing ``dW`` transiently inside ``backward()``, updating the 1-byte
    16x16 block-FP8 weight in-place, and freeing ``dW`` immediately.
"""

from __future__ import annotations

import copy
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .kernels import (
    block16_fp8_dequant,
    block16_fp8_sr_ulp,
    stateless_fp8_sr_ulp,
)

FP8_E4M3_MAX = 448.0
VALID_MOMENT_DTYPES = ("fp8", "bf16", "fp32")
VALID_QUANT_MODES = ("sr_ulp", "rtn")


def compute_block_e8m0_scales(
    w: Tensor,
    block_size: int = 16,
    *,
    headroom: float = 0.85,
) -> tuple[Tensor, Tensor]:
    """Compute 2D ``(block_size x block_size)`` power-of-two E8M0 scales for 2D ``w``.

    Returns ``(scales_f32 [rb, cb], scale_exp_int8 [rb, cb])`` such that
    ``max(|w_block|) / 2^exp <= 448.0 * headroom``. Power-of-two scaling incurs
    zero mantissa rounding error during scale division and multiplication.
    """
    r, c = int(w.shape[0]), int(w.shape[1])
    bs = max(int(block_size), 1)
    rb = (r + bs - 1) // bs
    cb = (c + bs - 1) // bs
    pad_r = rb * bs - r
    pad_c = cb * bs - c
    wa = w.detach().float().abs()
    if pad_r or pad_c:
        wa = F.pad(wa, (0, pad_c, 0, pad_r))
    blk_max = wa.view(rb, bs, cb, bs).amax(dim=(1, 3)).clamp_min(1e-12)
    target = blk_max / (FP8_E4M3_MAX * float(headroom))
    exp_i = torch.ceil(torch.log2(target)).clamp(-60, 60).to(torch.int8)
    return torch.exp2(exp_i.float()), exp_i


def compute_row_e8m0_scales(
    w: Tensor,
    *,
    headroom: float = 0.85,
) -> tuple[Tensor, Tensor]:
    """Compute per-row power-of-two E8M0 scales ``[O, 1]`` for 2D tensor ``w``."""
    row_max = w.detach().float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    exp_i = torch.ceil(torch.log2(row_max / (FP8_E4M3_MAX * float(headroom)))).clamp(-60, 60).to(torch.int8)
    return torch.exp2(exp_i.float()), exp_i


def gram_newton_schulz_polar(x: Tensor, steps: int = 5) -> Tensor:
    """Approximate ``polar(X) = U V^T`` via Gram Newton-Schulz iterations (Dion3 style).

    Computes the smaller ``min(m, n) x min(m, n)`` Gram matrix ``Y Y^T`` per iteration
    using quintic Muon/Dion coefficients ``(3.4445, -4.7750, 2.0315)``.
    """
    orig_shape = x.shape
    xf = x.detach().float()
    transposed = xf.shape[0] > xf.shape[1]
    if transposed:
        xf = xf.T
    norm = xf.norm().clamp_min(1e-7)
    y = xf / norm
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(max(int(steps), 1)):
        gram = y @ y.T
        y = a * y + (b * gram + c * (gram @ gram)) @ y
    if transposed:
        y = y.T
    return y.reshape(orig_shape)


def normuon_row_normalize(u: Tensor, target_rms: float | None = None) -> Tensor:
    """Apply NorMuon row-wise RMS normalization to orthogonalized update ``u``."""
    m, n = int(u.shape[0]), int(u.shape[1])
    row_rms = u.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-7)
    scale = (
        math.sqrt(max(m, n) / max(min(m, n), 1)) / math.sqrt(max(n, 1))
        if target_rms is None
        else float(target_rms)
    )
    return u * (scale / row_rms)


def _resolve_moment_dtype(moment_dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(moment_dtype, torch.dtype):
        return moment_dtype
    key = str(moment_dtype).strip().lower()
    if key == "bf16":
        return torch.bfloat16
    if key == "fp8":
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is None:
            raise RuntimeError("torch.float8_e4m3fn is not available in this PyTorch build")
        return fp8_dt
    if key == "fp32":
        return torch.float32
    raise ValueError(f"moment_dtype must be one of {VALID_MOMENT_DTYPES}, got {moment_dtype!r}")


class _SpecULPMatmul(torch.autograd.Function):
    """Autograd-compatible matmul performing in-place Dion3-NorMuon + SR-ULP update in backward."""

    @staticmethod
    def forward(ctx, x: Tensor, dummy_anchor: Tensor, bias: Tensor | None, layer: "SpecULPLinear") -> Tensor:
        compute_dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        w_f = layer.dequantize_weight(out_dtype=compute_dt)
        b_f = bias.to(compute_dt) if bias is not None else None
        ctx.save_for_backward(x)
        ctx.has_bias = bias is not None
        ctx.layer = layer
        return F.linear(x, w_f, b_f)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (x,) = ctx.saved_tensors
        layer: SpecULPLinear = ctx.layer
        compute_dt = grad_out.dtype if grad_out.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        w_f = layer.dequantize_weight(out_dtype=compute_dt)

        # 1. Propagate activation gradient dX through standard PyTorch autograd
        grad_x = grad_out @ w_f

        # 2. Optional 1D bias gradient
        grad_b = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0) if ctx.has_bias else None

        # 3. Compute transient dW and update FP8 weight in-place only on the final
        #    backward call for this layer in the step (preserves exact chain rule and
        #    single-step update semantics when a layer is reused / weight-shared).
        layer._pending_backward = max(layer._pending_backward - 1, 0)
        if layer.current_lr > 0.0:
            x_2d = x.reshape(-1, x.shape[-1]).float()
            go_2d = grad_out.reshape(-1, grad_out.shape[-1]).float()
            dw = go_2d.T @ x_2d
            if layer._pending_backward > 0:
                if layer._dw_accum is None:
                    layer._dw_accum = dw
                else:
                    layer._dw_accum.add_(dw)
                    del dw
            else:
                if layer._dw_accum is not None:
                    dw = layer._dw_accum.add_(dw)
                    layer._dw_accum = None
                layer.apply_inplace_update(dw)
                del dw
        elif layer._pending_backward == 0:
            layer._dw_accum = None

        return grad_x, None, grad_b, None


class SpecULPLinear(nn.Module):
    """Drop-in 1-byte 16x16 block-scaled FP8 Linear with 0 B persistent weight gradient.

    Combines:
      - ``float8_e4m3fn`` weights with 2D ``block_size x block_size`` E8M0 power-of-two scales
      - Dion3 cyclic block-aligned row subsampling (``subsample_frac``) + Gram Newton-Schulz polar update
      - NorMuon row-RMS normalization
      - Multi-backend Metal / Triton / PyTorch 16x16 block Ordered-ULP stochastic rounding
      - Single momentum buffer ``M`` in ``float8_e4m3fn`` (``~2.01 B/param``),
        ``bfloat16`` (``~3.00 B/param``), or ``float32`` (``~5.00 B/param``)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        block_size: int = 16,
        subsample_frac: float = 0.5,
        moment_dtype: str | torch.dtype = "fp8",
        quant_mode: str = "sr_ulp",
        beta1: float = 0.9,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        kernel_backend: str = "auto",
        device: torch.device | str | None = None,
        init_weight: Tensor | None = None,
        init_bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        if quant_mode not in VALID_QUANT_MODES:
            raise ValueError(f"quant_mode must be one of {VALID_QUANT_MODES}, got {quant_mode!r}")
        if not (0.0 < float(subsample_frac) <= 1.0):
            raise ValueError(f"subsample_frac must be in (0, 1], got {subsample_frac}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.block_size = max(int(block_size), 1)
        self.subsample_frac = float(subsample_frac)
        self.moment_dtype = _resolve_moment_dtype(moment_dtype)
        self.quant_mode = str(quant_mode)
        self.beta1 = float(beta1)
        self.weight_decay = float(weight_decay)
        self.ns_steps = int(ns_steps)
        self.kernel_backend = str(kernel_backend)

        self.current_lr: float = 0.0
        self.step_idx: int = 0
        self.row_cursor: int = 0
        self._pending_backward: int = 0
        self._dw_accum: Tensor | None = None

        dev = (
            init_weight.device
            if init_weight is not None
            else (torch.device(device) if device is not None else torch.device("cpu"))
        )

        # 1-element anchor parameter so autograd routes backward() through _SpecULPMatmul
        # without ever allocating a weight gradient tensor (grad stays None).
        self.dummy_anchor = nn.Parameter(torch.zeros(1, device=dev, dtype=torch.float32), requires_grad=True)

        if bias:
            if init_bias is not None:
                b_init = init_bias.detach().to(device=dev, dtype=torch.float32).clone()
            else:
                b_init = torch.zeros(self.out_features, device=dev, dtype=torch.float32)
            self.bias: nn.Parameter | None = nn.Parameter(b_init)
        else:
            self.register_parameter("bias", None)

        if init_weight is not None:
            w0 = init_weight.detach().to(device=dev, dtype=torch.float32)
        else:
            w0 = torch.empty((self.out_features, self.in_features), device=dev, dtype=torch.float32)
            nn.init.kaiming_uniform_(w0, a=math.sqrt(5))

        _, exp_i = compute_block_e8m0_scales(w0, self.block_size)
        self.register_buffer("scale_exp", exp_i)
        q_w = block16_fp8_sr_ulp(
            w0,
            exp_i,
            block_size=self.block_size,
            quant_mode="rtn",
            seed_step=0,
            backend=self.kernel_backend,
        )
        self.register_buffer("weight_fp8", q_w)

        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is not None and self.moment_dtype == fp8_dt:
            self.register_buffer("m_buf", torch.zeros((self.out_features, self.in_features), device=dev, dtype=fp8_dt))
            self.register_buffer("m_scale_exp", torch.full((self.out_features, 1), -20, device=dev, dtype=torch.int8))
        else:
            self.register_buffer(
                "m_buf", torch.zeros((self.out_features, self.in_features), device=dev, dtype=self.moment_dtype)
            )
            self.register_buffer("m_scale_exp", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        block_size: int = 16,
        subsample_frac: float = 0.5,
        moment_dtype: str | torch.dtype = "fp8",
        quant_mode: str = "sr_ulp",
        beta1: float = 0.9,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        kernel_backend: str = "auto",
    ) -> "SpecULPLinear":
        """Convert an existing ``nn.Linear`` into a :class:`SpecULPLinear`."""
        return cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            block_size=block_size,
            subsample_frac=subsample_frac,
            moment_dtype=moment_dtype,
            quant_mode=quant_mode,
            beta1=beta1,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            kernel_backend=kernel_backend,
            init_weight=linear.weight,
            init_bias=linear.bias,
        )

    @torch.no_grad()
    def to_linear(self, dtype: torch.dtype = torch.float16) -> nn.Linear:
        """Export back to a standard ``nn.Linear`` for deployment or evaluation."""
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.bias is not None),
            device=self.weight_fp8.device,
            dtype=dtype,
        )
        lin.weight.data.copy_(self.dequantize_weight(out_dtype=dtype))
        if self.bias is not None and lin.bias is not None:
            lin.bias.data.copy_(self.bias.data.to(dtype))
        return lin

    def dequantize_weight(self, out_dtype: torch.dtype = torch.float32) -> Tensor:
        """Dequantize 16x16 block-scaled FP8 weights via the resolved Metal/Triton/PyTorch backend."""
        return block16_fp8_dequant(
            self.weight_fp8,
            self.scale_exp,
            block_size=self.block_size,
            out_dtype=out_dtype,
            backend=self.kernel_backend,
        )

    def persistent_memory_bytes(self) -> dict[str, float]:
        """Return exact persistent tensor memory breakdown (bytes and bytes/param)."""
        w_bytes = int(self.weight_fp8.numel() * self.weight_fp8.element_size())
        s_bytes = int(self.scale_exp.numel() * self.scale_exp.element_size())
        m_bytes = int(self.m_buf.numel() * self.m_buf.element_size())
        if self.m_scale_exp is not None:
            m_bytes += int(self.m_scale_exp.numel() * self.m_scale_exp.element_size())
        g_bytes = (
            0
            if self.dummy_anchor.grad is None
            else int(self.dummy_anchor.grad.numel() * self.dummy_anchor.grad.element_size())
        )
        if self._dw_accum is not None:
            g_bytes += int(self._dw_accum.numel() * self._dw_accum.element_size())
        total = w_bytes + s_bytes + m_bytes + g_bytes
        n_params = max(self.in_features * self.out_features, 1)
        return {
            "weight": float(w_bytes),
            "scales": float(s_bytes),
            "momentum": float(m_bytes),
            "grad": float(g_bytes),
            "total": float(total),
            "bytes_per_param": float(total) / float(n_params),
        }

    def reset_backward_state(self) -> None:
        """Reset pending backward call counter and any transient shared-layer dW buffer."""
        self._pending_backward = 0
        self._dw_accum = None

    def forward(self, x: Tensor) -> Tensor:
        if self.training and torch.is_grad_enabled():
            # Avoid double-counting recomputed forwards during use_reentrant=False checkpointing
            # (where forward() re-runs inside an active backward graph task with _pending_backward > 0).
            graph_task_fn = getattr(torch._C, "_current_graph_task_id", None)
            in_recompute = bool(graph_task_fn is not None and graph_task_fn() != -1 and self._pending_backward > 0)
            if not in_recompute:
                self._pending_backward += 1
            return _SpecULPMatmul.apply(x, self.dummy_anchor, self.bias, self)
        compute_dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        w_f = self.dequantize_weight(out_dtype=compute_dt)
        b_f = self.bias.to(compute_dt) if self.bias is not None else None
        return F.linear(x, w_f, b_f)

    @torch.no_grad()
    def apply_inplace_update(self, dw: Tensor) -> None:
        """Apply Dion3-NorMuon + 16x16 block Ordered-ULP SR update in-place on ``weight_fp8``."""
        lr = float(self.current_lr)
        if lr <= 0.0:
            return
        self.step_idx += 1
        fp8_dt = getattr(torch, "float8_e4m3fn", None)

        # 1. Decode momentum buffer M
        if fp8_dt is not None and self.m_buf.dtype == fp8_dt and self.m_scale_exp is not None:
            m_f = self.m_buf.float() * torch.exp2(self.m_scale_exp.float())
        else:
            m_f = self.m_buf.float()

        # 2. EMA momentum update: M <- beta1 * M + (1 - beta1) * dW
        m_f.mul_(self.beta1).add_(dw, alpha=(1.0 - self.beta1))

        # 3. Dion3 cyclic block-aligned row subsampling
        if self.subsample_frac >= 1.0 or self.out_features <= self.block_size:
            k = self.out_features
            idx = None
        else:
            raw_k = int(round(self.out_features * self.subsample_frac))
            k = max(self.block_size, (raw_k // self.block_size) * self.block_size)
            k = min(k, self.out_features)
            r0 = self.row_cursor % self.out_features
            idx = (torch.arange(k, device=dw.device) + r0) % self.out_features
            self.row_cursor = (r0 + k) % self.out_features

        # 4. Gram Newton-Schulz polar orthogonalization + NorMuon row normalization
        m_sub = m_f if idx is None else m_f[idx]
        u_orth = gram_newton_schulz_polar(m_sub, steps=self.ns_steps)
        u_orth = normuon_row_normalize(u_orth)
        eff_lr = lr * (float(self.out_features) / float(k))

        # 5. Compute continuous target weights & requantize in-place via Metal/Triton/PyTorch SR-ULP
        w_cur = self.dequantize_weight(out_dtype=torch.float32)
        if idx is None:
            w_tgt = w_cur * (1.0 - eff_lr * self.weight_decay) - eff_lr * u_orth
        else:
            w_tgt = w_cur
            w_tgt[idx] = w_cur[idx] * (1.0 - eff_lr * self.weight_decay) - eff_lr * u_orth

        _, exp_i = compute_block_e8m0_scales(w_tgt, self.block_size)
        self.scale_exp.copy_(exp_i)
        seed_val = (self.step_idx * 2654435761 + self.out_features * 19349663 + self.in_features * 83492791) & 0x7FFFFFFF
        q_new = block16_fp8_sr_ulp(
            w_tgt,
            exp_i,
            block_size=self.block_size,
            quant_mode=self.quant_mode,
            seed_step=seed_val,
            backend=self.kernel_backend,
        )
        self.weight_fp8.copy_(q_new)

        # 6. Write momentum buffer back (FP8-SR or BF16/FP32)
        if fp8_dt is not None and self.m_buf.dtype == fp8_dt and self.m_scale_exp is not None:
            ms, mexp = compute_row_e8m0_scales(m_f)
            self.m_scale_exp.copy_(mexp)
            m_scaled = (m_f / ms).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            if self.quant_mode == "rtn":
                m_q = m_scaled.to(fp8_dt)
            else:
                m_q = stateless_fp8_sr_ulp(m_scaled, seed_step=seed_val ^ 0x5BD1E995)
            self.m_buf.copy_(m_q)
        else:
            self.m_buf.copy_(m_f.to(self.m_buf.dtype))

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, block_size={self.block_size}, "
            f"subsample_frac={self.subsample_frac}, moment_dtype={self.moment_dtype}, "
            f"quant_mode={self.quant_mode!r}, backend={self.kernel_backend!r}"
        )


def convert_to_speculp(
    model: nn.Module,
    *,
    block_size: int = 16,
    subsample_frac: float = 0.5,
    moment_dtype: str | torch.dtype = "fp8",
    quant_mode: str = "sr_ulp",
    beta1: float = 0.9,
    weight_decay: float = 0.01,
    ns_steps: int = 5,
    kernel_backend: str = "auto",
    exclude_names: Sequence[str] = ("lm_head", "embed_out"),
    min_features: int = 32,
    inplace: bool = True,
    _prefix: str = "",
) -> nn.Module:
    """Recursively replace eligible ``nn.Linear`` layers in any PyTorch model with :class:`SpecULPLinear`.

    Works uniformly across Llama, Pythia/GPT-NeoX, Qwen, ViT, and MLP architectures.
    Readout heads matching ``exclude_names`` (e.g. ``lm_head``, ``embed_out``) are kept
    in high precision by default.
    """
    target = model if inplace else copy.deepcopy(model)
    excl = tuple(str(n).lower() for n in exclude_names)

    for name, child in list(target.named_children()):
        full_name = f"{_prefix}.{name}" if _prefix else name
        lname = full_name.lower()
        if isinstance(child, nn.Linear) and not isinstance(child, SpecULPLinear):
            if any(tok in lname for tok in excl):
                continue
            if min(child.in_features, child.out_features) < int(min_features):
                continue
            setattr(
                target,
                name,
                SpecULPLinear.from_linear(
                    child,
                    block_size=block_size,
                    subsample_frac=subsample_frac,
                    moment_dtype=moment_dtype,
                    quant_mode=quant_mode,
                    beta1=beta1,
                    weight_decay=weight_decay,
                    ns_steps=ns_steps,
                    kernel_backend=kernel_backend,
                ),
            )
        else:
            convert_to_speculp(
                child,
                block_size=block_size,
                subsample_frac=subsample_frac,
                moment_dtype=moment_dtype,
                quant_mode=quant_mode,
                beta1=beta1,
                weight_decay=weight_decay,
                ns_steps=ns_steps,
                kernel_backend=kernel_backend,
                exclude_names=exclude_names,
                min_features=min_features,
                inplace=True,
                _prefix=full_name,
            )
    return target


def convert_from_speculp(
    model: nn.Module,
    *,
    dtype: torch.dtype = torch.float16,
    inplace: bool = True,
) -> nn.Module:
    """Recursively export :class:`SpecULPLinear` layers back to standard ``nn.Linear``."""
    target = model if inplace else copy.deepcopy(model)
    if isinstance(target, SpecULPLinear):
        return target.to_linear(dtype=dtype)
    for name, child in list(target.named_children()):
        if isinstance(child, SpecULPLinear):
            setattr(target, name, child.to_linear(dtype=dtype))
        else:
            convert_from_speculp(child, dtype=dtype, inplace=True)
    return target


class SpecULPController:
    """Unified training controller for models containing :class:`SpecULPLinear` layers.

    Manages:
      - Per-step LR for all :class:`SpecULPLinear` layers (updated in-place during
        ``loss.backward()`` with 0 B persistent gradient storage)
      - Standard ``AdamW`` for remaining non-fused parameters (embeddings, norms, biases, ``lm_head``)
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr_2d: float = 1.5e-2,
        lr_other: float = 3e-3,
        weight_decay: float = 0.01,
        other_betas: tuple[float, float] = (0.9, 0.999),
    ) -> None:
        self.model = model
        self.fused_layers: list[SpecULPLinear] = [
            m for m in model.modules() if isinstance(m, SpecULPLinear)
        ]
        other_params = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and not n.endswith("dummy_anchor")
        ]
        self.opt_other: torch.optim.AdamW | None = (
            torch.optim.AdamW(other_params, lr=float(lr_other), weight_decay=float(weight_decay), betas=other_betas)
            if other_params
            else None
        )
        self.set_lr(lr_2d=lr_2d, lr_other=lr_other)

    def set_lr(self, *, lr_2d: float, lr_other: float | None = None) -> None:
        """Update active learning rates for fused 2D FP8 layers and non-fused parameters."""
        for fl in self.fused_layers:
            fl.current_lr = float(lr_2d)
        if self.opt_other is not None and lr_other is not None:
            for pg in self.opt_other.param_groups:
                pg["lr"] = float(lr_other)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients for non-fused parameters and reset fused-layer backward trackers."""
        for fl in self.fused_layers:
            fl.reset_backward_state()
        if self.opt_other is not None:
            self.opt_other.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        """Step the auxiliary optimizer for non-fused parameters (embeddings/norms/heads/biases)."""
        if self.opt_other is not None:
            self.opt_other.step()

    def memory_summary(self) -> dict[str, float]:
        """Aggregate persistent memory statistics across all fused 2D FP8 layers."""
        totals = {"weight": 0.0, "scales": 0.0, "momentum": 0.0, "grad": 0.0, "total": 0.0}
        total_params = 0
        for fl in self.fused_layers:
            st = fl.persistent_memory_bytes()
            for k in totals:
                totals[k] += st[k]
            total_params += fl.in_features * fl.out_features
        totals["n_fused_layers"] = float(len(self.fused_layers))
        totals["n_fused_params"] = float(total_params)
        totals["bytes_per_param"] = totals["total"] / float(max(total_params, 1))
        return totals


__all__ = [
    "FP8_E4M3_MAX",
    "SpecULPController",
    "SpecULPLinear",
    "VALID_MOMENT_DTYPES",
    "VALID_QUANT_MODES",
    "compute_block_e8m0_scales",
    "compute_row_e8m0_scales",
    "convert_from_speculp",
    "convert_to_speculp",
    "gram_newton_schulz_polar",
    "normuon_row_normalize",
]
