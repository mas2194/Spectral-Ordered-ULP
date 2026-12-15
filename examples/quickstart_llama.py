"""Standalone Llama Causal LM quickstart for SpecULP (Spectral Ordered-ULP).

Demonstrates:
  1. Converting a Llama-style Transformer (RMSNorm + RoPE + SwiGLU) to SpecULPLinear
  2. Verifying ~2.01 B/param persistent state and 0 B persistent weight gradients
  3. Running cosine-cooldown training and exporting back to standard nn.Linear
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from speculp import (
    SpecULPController,
    convert_from_speculp,
    convert_to_speculp,
    resolve_backend,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    _, _, t, hd = x.shape
    half = hd // 2
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = torch.outer(pos, inv)
    c, s = ang.cos()[None, None, :, :], ang.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = apply_rope(self.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2))
        k = apply_rope(self.k_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b, t, d))
        h2 = self.norm2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class TinyLlamaLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 128, n_heads: int = 4, d_ff: int = 320, n_layers: int = 2):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([LlamaBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(idx)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.norm(h))


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Resolved SpecULP kernel backend: {resolve_backend('auto', device)}")

    model = TinyLlamaLM().to(device)
    convert_to_speculp(
        model,
        block_size=16,
        subsample_frac=0.5,
        moment_dtype="fp8",
        quant_mode="sr_ulp",
        kernel_backend="auto",
    )

    base_lr_2d = 1.5e-2
    base_lr_other = 3e-3
    ctrl = SpecULPController(model, lr_2d=base_lr_2d, lr_other=base_lr_other, weight_decay=0.01)

    mem = ctrl.memory_summary()
    print(
        f"Fused layers: {int(mem['n_fused_layers'])} | "
        f"Fused params: {int(mem['n_fused_params']):,} | "
        f"Persistent: {mem['bytes_per_param']:.2f} B/param | "
        f"Persistent grad: {mem['grad']:.0f} B"
    )

    # Structured repeating-pattern sequence batch for quick convergence check
    seq_len = 32
    base = torch.arange(seq_len + 1, device=device) % 64
    batch = torch.stack([(base + i * 3) % 64 for i in range(8)], dim=0)
    x, y = batch[:, :-1], batch[:, 1:]

    steps = 40
    losses = []
    for step in range(steps):
        cos = 0.5 * (1.0 + math.cos(math.pi * step / max(steps - 1, 1)))
        scale = 0.05 + 0.95 * cos
        ctrl.set_lr(lr_2d=base_lr_2d * scale, lr_other=base_lr_other * scale)
        ctrl.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        ctrl.step()
        losses.append(float(loss.item()))

    mem_after = ctrl.memory_summary()
    print(f"Loss: {losses[0]:.4f} -> {losses[-1]:.4f} (grad after training: {mem_after['grad']:.0f} B)")

    exported = convert_from_speculp(model, dtype=torch.float32, inplace=False)
    exported.eval()
    model.eval()
    with torch.no_grad():
        max_diff = (exported(x) - model(x)).abs().max().item()
    print(f"Export round-trip max |diff|: {max_diff:.2e}")


if __name__ == "__main__":
    main()
