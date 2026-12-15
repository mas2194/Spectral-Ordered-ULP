"""Comprehensive test suite for SpecULP (Spectral Ordered-ULP)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from speculp import (
    SpecULPController,
    SpecULPLinear,
    block16_fp8_dequant,
    block16_fp8_sr_ulp,
    compute_block_e8m0_scales,
    convert_from_speculp,
    convert_to_speculp,
    gram_newton_schulz_polar,
    is_cuda_available,
    is_metal_available,
    is_triton_available,
    normuon_row_normalize,
    resolve_backend,
)
from speculp.kernels.metal_kern import _MSL_SOURCE


def test_block_e8m0_scales_and_roundtrip_torch():
    torch.manual_seed(0)
    w = torch.randn(40, 52, dtype=torch.float32) * 3.5
    scales, exp_i = compute_block_e8m0_scales(w, block_size=16)
    assert exp_i.dtype == torch.int8
    assert exp_i.shape == (3, 4)
    assert torch.allclose(scales, torch.exp2(exp_i.float()))

    q_rtn = block16_fp8_sr_ulp(w, exp_i, block_size=16, quant_mode="rtn", backend="torch")
    w_rec = block16_fp8_dequant(q_rtn, exp_i, block_size=16, out_dtype=torch.float32, backend="torch")
    assert q_rtn.dtype == torch.float8_e4m3fn
    assert w_rec.shape == w.shape
    rel_err = (w_rec - w).norm() / w.norm()
    assert rel_err < 0.05


def test_sr_ulp_unbiasedness_beats_rtn_on_sub_ulp_signal():
    """Verify Ordered-ULP SR preserves sub-ULP increments where RTN stalls."""
    w0 = torch.full((64, 64), 1.0, dtype=torch.float32)
    # 0.02 is smaller than half the FP8 ULP at 1.0 (ULP at 1.0 is 0.125 -> half is 0.0625)
    delta = 0.02
    w_tgt = w0 + delta
    _, exp_i = compute_block_e8m0_scales(w_tgt, block_size=16)

    q_rtn = block16_fp8_sr_ulp(w_tgt, exp_i, block_size=16, quant_mode="rtn", backend="torch")
    w_rtn = block16_fp8_dequant(q_rtn, exp_i, block_size=16, backend="torch")

    acc = torch.zeros_like(w_tgt)
    n_trials = 64
    for s in range(n_trials):
        q_sr = block16_fp8_sr_ulp(w_tgt, exp_i, block_size=16, quant_mode="sr_ulp", seed_step=s + 1, backend="torch")
        acc += block16_fp8_dequant(q_sr, exp_i, block_size=16, backend="torch")
    w_sr_mean = acc / n_trials

    rtn_bias = abs(w_rtn.mean().item() - (1.0 + delta))
    sr_bias = abs(w_sr_mean.mean().item() - (1.0 + delta))
    assert sr_bias < rtn_bias * 0.25


def test_gram_newton_schulz_and_normuon_invariants():
    torch.manual_seed(7)
    # Ill-conditioned matrix
    u, _, vh = torch.linalg.svd(torch.randn(32, 48), full_matrices=False)
    s_in = torch.logspace(0, -2.5, 32)
    x = (u * s_in.unsqueeze(0)) @ vh

    cond_in = (s_in.max() / s_in.min()).item()
    p = gram_newton_schulz_polar(x, steps=5)
    assert p.shape == x.shape
    s_out = torch.linalg.svdvals(p)
    cond_out = (s_out.max() / s_out.min()).item()
    assert cond_out < cond_in * 0.6
    assert s_out.min().item() > 0.35
    assert s_out.max().item() < 1.45

    pn = normuon_row_normalize(p)
    row_rms = pn.pow(2).mean(dim=1).sqrt()
    expected = math.sqrt(48 / 32) / math.sqrt(48)
    assert torch.allclose(row_rms, torch.full_like(row_rms, expected), atol=1e-4)


def test_metal_and_triton_kernel_sources_and_fallback():
    assert "block16_fp8_sr_ulp_kernel" in _MSL_SOURCE
    assert "block16_fp8_dequant_f16_kernel" in _MSL_SOURCE
    assert "block16_fp8_dequant_f32_kernel" in _MSL_SOURCE
    # On CPU, requesting metal or triton gracefully falls back to torch
    assert resolve_backend("metal", "cpu") == "torch"
    assert resolve_backend("triton", "cpu") == "torch"
    assert resolve_backend("torch", "cpu") == "torch"
    with pytest.raises(ValueError):
        resolve_backend("invalid_backend", "cpu")
    assert isinstance(is_triton_available(), bool)
    assert isinstance(is_metal_available(), bool)


@pytest.mark.parametrize("moment_dtype,max_bpp", [("fp8", 2.15), ("bf16", 3.15)])
def test_speculp_linear_memory_and_zero_grad(moment_dtype: str, max_bpp: float):
    torch.manual_seed(11)
    layer = SpecULPLinear(128, 128, bias=False, moment_dtype=moment_dtype, subsample_frac=0.5)
    layer.current_lr = 1e-2

    x = torch.randn(4, 16, 128, requires_grad=True)
    y = layer(x)
    loss = y.pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    mem = layer.persistent_memory_bytes()
    assert mem["grad"] == 0.0
    assert mem["bytes_per_param"] < max_bpp
    assert layer.step_idx == 1


class _MiniLlama(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 64, d_ff: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.emb(idx)
        attn = F.scaled_dot_product_attention(self.q_proj(h), self.k_proj(h), self.v_proj(h), is_causal=True)
        h = h + self.o_proj(attn)
        h = h + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return self.lm_head(h)


class _MiniPythia(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 64, d_ff: int = 128):
        super().__init__()
        self.embed_in = nn.Embedding(vocab, d)
        self.ln1 = nn.LayerNorm(d)
        self.query_key_value = nn.Linear(d, 3 * d, bias=True)
        self.dense = nn.Linear(d, d, bias=True)
        self.ln2 = nn.LayerNorm(d)
        self.dense_h_to_4h = nn.Linear(d, d_ff, bias=True)
        self.dense_4h_to_h = nn.Linear(d_ff, d, bias=True)
        self.embed_out = nn.Linear(d, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.embed_in(idx)
        q, k, v = self.query_key_value(self.ln1(h)).chunk(3, dim=-1)
        attn = self.dense(F.scaled_dot_product_attention(q, k, v, is_causal=True))
        mlp = self.dense_4h_to_h(F.gelu(self.dense_h_to_4h(self.ln2(h))))
        return self.embed_out(h + attn + mlp)


@pytest.mark.parametrize("arch", ["llama", "pythia"])
def test_end_to_end_llama_and_pythia_training_and_export(arch: str):
    torch.manual_seed(123)
    model = _MiniLlama() if arch == "llama" else _MiniPythia()
    convert_to_speculp(model, moment_dtype="fp8", subsample_frac=0.5, quant_mode="sr_ulp")

    # lm_head / embed_out must stay standard nn.Linear
    head = model.lm_head if arch == "llama" else model.embed_out
    assert isinstance(head, nn.Linear) and not isinstance(head, SpecULPLinear)

    ctrl = SpecULPController(model, lr_2d=2e-2, lr_other=5e-3)
    mem = ctrl.memory_summary()
    assert mem["n_fused_layers"] >= 4
    assert mem["bytes_per_param"] < 2.2
    assert mem["grad"] == 0.0

    seq = torch.arange(17) % 32
    batch = torch.stack([(seq + i) % 32 for i in range(4)], dim=0)
    x, y = batch[:, :-1], batch[:, 1:]

    loss0 = None
    loss_end = None
    for _ in range(15):
        ctrl.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        if loss0 is None:
            loss0 = float(loss.item())
        loss.backward()
        ctrl.step()
        loss_end = float(loss.item())

    assert loss0 is not None and loss_end is not None
    assert loss_end < loss0 * 0.85
    assert ctrl.memory_summary()["grad"] == 0.0

    # Export round-trip parity
    exported = convert_from_speculp(model, dtype=torch.float32, inplace=False)
    assert not any(isinstance(m, SpecULPLinear) for m in exported.modules())
    model.eval()
    exported.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), exported(x), atol=1e-5)


@pytest.mark.skipif(not is_metal_available(), reason="Apple Silicon MPS Metal runtime not available")
def test_metal_hardware_parity():
    torch.manual_seed(0)
    w = torch.randn(64, 80, device="mps", dtype=torch.float32)
    _, exp_i = compute_block_e8m0_scales(w, block_size=16)

    q_m = block16_fp8_sr_ulp(w, exp_i, block_size=16, quant_mode="rtn", backend="metal")
    q_t = block16_fp8_sr_ulp(w, exp_i, block_size=16, quant_mode="rtn", backend="torch")
    assert torch.equal(q_m.view(torch.uint8), q_t.view(torch.uint8))

    d_m = block16_fp8_dequant(q_m, exp_i, block_size=16, out_dtype=torch.float32, backend="metal")
    d_t = block16_fp8_dequant(q_t, exp_i, block_size=16, out_dtype=torch.float32, backend="torch")
    assert torch.allclose(d_m, d_t, atol=1e-5)


@pytest.mark.skipif(not (is_cuda_available() and is_triton_available()), reason="CUDA + Triton runtime not available")
def test_triton_hardware_parity():
    torch.manual_seed(0)
    w = torch.randn(64, 80, device="cuda", dtype=torch.float32)
    _, exp_i = compute_block_e8m0_scales(w, block_size=16)

    q_tr = block16_fp8_sr_ulp(w, exp_i, block_size=16, quant_mode="rtn", backend="triton")
    q_to = block16_fp8_sr_ulp(w, exp_i, block_size=16, quant_mode="rtn", backend="torch")
    assert torch.equal(q_tr.view(torch.uint8), q_to.view(torch.uint8))

    d_tr = block16_fp8_dequant(q_tr, exp_i, block_size=16, out_dtype=torch.float32, backend="triton")
    d_to = block16_fp8_dequant(q_to, exp_i, block_size=16, out_dtype=torch.float32, backend="torch")
    assert torch.allclose(d_tr, d_to, atol=1e-5)


def test_shared_layer_sequential_chain_rule_and_single_update():
    """Calling the same SpecULPLinear multiple times in one step must preserve exact
    chain-rule grad_x and apply exactly one weight update on the summed dW."""
    torch.manual_seed(42)
    layer = SpecULPLinear(64, 64, bias=False, moment_dtype="fp8", subsample_frac=0.5, quant_mode="sr_ulp")
    layer.current_lr = 5e-2

    # Reference standard nn.Linear with identical initial dequantized W^(t)
    w_init = layer.dequantize_weight(out_dtype=torch.float32).clone()
    ref = nn.Linear(64, 64, bias=False)
    ref.weight.data.copy_(w_init)

    # Clone of SpecULPLinear to verify exact single-update equivalence on summed dW
    layer_single = SpecULPLinear(
        64, 64, bias=False, moment_dtype="fp8", subsample_frac=0.5, quant_mode="sr_ulp", init_weight=w_init
    )
    layer_single.weight_fp8.copy_(layer.weight_fp8)
    layer_single.scale_exp.copy_(layer.scale_exp)
    layer_single.current_lr = 5e-2

    x = torch.randn(3, 8, 64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    # Sequential reuse (e.g. looped / recurrent layer): W called twice in one forward
    y = layer(F.silu(layer(x)))
    y_ref = ref(F.silu(ref(x_ref)))
    assert torch.allclose(y, y_ref, atol=1e-5)

    y.pow(2).mean().backward()
    y_ref.pow(2).mean().backward()

    # Exact chain rule: x.grad must match unmodified-W^(t) reference
    assert x.grad is not None and x_ref.grad is not None
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5)

    # Exactly 1 update, 0 B persistent grad, clean internal counters
    assert layer.step_idx == 1
    assert layer._pending_backward == 0
    assert layer._dw_accum is None
    assert layer.persistent_memory_bytes()["grad"] == 0.0

    # Updated weight must match applying a single update with ref.weight.grad (= dW1 + dW2)
    layer_single.apply_inplace_update(ref.weight.grad.detach().float())
    assert torch.equal(layer.weight_fp8.view(torch.uint8), layer_single.weight_fp8.view(torch.uint8))
    assert torch.equal(layer.scale_exp, layer_single.scale_exp)


def test_shared_layer_parallel_branches_and_checkpointing():
    """Verify parallel reuse of the same SpecULPLinear and activation checkpointing."""
    torch.manual_seed(99)
    layer = SpecULPLinear(64, 64, bias=False, moment_dtype="fp8", subsample_frac=0.5)
    layer.current_lr = 3e-2

    w_init = layer.dequantize_weight(out_dtype=torch.float32).clone()
    ref = nn.Linear(64, 64, bias=False)
    ref.weight.data.copy_(w_init)

    x1 = torch.randn(2, 6, 64, requires_grad=True)
    x2 = torch.randn(2, 6, 64, requires_grad=True)
    x1_ref = x1.detach().clone().requires_grad_(True)
    x2_ref = x2.detach().clone().requires_grad_(True)

    (layer(x1) + layer(x2)).pow(2).mean().backward()
    (ref(x1_ref) + ref(x2_ref)).pow(2).mean().backward()

    assert torch.allclose(x1.grad, x1_ref.grad, atol=1e-5)
    assert torch.allclose(x2.grad, x2_ref.grad, atol=1e-5)
    assert layer.step_idx == 1
    assert layer.persistent_memory_bytes()["grad"] == 0.0

    # Activation checkpointing on a single-use layer
    from torch.utils.checkpoint import checkpoint

    ck_layer = SpecULPLinear(64, 64, bias=False, moment_dtype="fp8", subsample_frac=0.5)
    ck_layer.current_lr = 3e-2
    ck_ref = nn.Linear(64, 64, bias=False)
    ck_ref.weight.data.copy_(ck_layer.dequantize_weight(out_dtype=torch.float32))

    xc = torch.randn(2, 6, 64, requires_grad=True)
    xc_ref = xc.detach().clone().requires_grad_(True)
    yc = checkpoint(lambda t: F.silu(ck_layer(t)), xc, use_reentrant=False)
    yc.pow(2).mean().backward()
    F.silu(ck_ref(xc_ref)).pow(2).mean().backward()

    assert torch.allclose(xc.grad, xc_ref.grad, atol=1e-5)
    assert ck_layer.step_idx == 1
    assert ck_layer.persistent_memory_bytes()["grad"] == 0.0
