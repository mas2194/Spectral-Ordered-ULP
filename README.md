# SpecULP (`Spectral Ordered-ULP`)

**2-Byte/Param Masterless Autograd-Fused FP8 Training with Dion3-NorMuon & 16×16 Block Ordered-ULP Stochastic Rounding**

[日本語版 README はこちら (README.ja.md)](README.ja.md)

SpecULP is a lightweight, dependency-minimal PyTorch library (`torch>=2.3` only) for training 2D Transformer linear weights **without FP32 master weights, without a second-moment buffer `V`, and without persistent weight gradient tensors (`0 B/param` grad)**.

By combining **autograd-fused in-place backward updates**, **Dion3-style subsampled Gram Newton-Schulz orthogonalization + NorMuon row-RMS normalization**, **2D 16×16 E8M0 power-of-two block scaling**, and **exact unbiased Ordered-ULP stochastic rounding**, SpecULP brings persistent 2D weight + optimizer + gradient memory down to **~2.01 B/param** (1/8× of FP32 AdamW) while matching or outperforming FP32 AdamW and FP32 Dion3-NorMuon on Llama-style Causal LM training.

> **Important Technical Clarification (Honest Positioning)**  
> SpecULP uses **standard Backpropagation** (chain-rule activation gradient `dX` through PyTorch autograd). It is **not** a BP-free algorithm: activation tensors are still saved during forward to compute `dX` (use gradient checkpointing if activation memory is your bottleneck). What SpecULP eliminates is the **persistent weight gradient (`dW`) buffer**, **FP32 master weights**, and **AdamW's second moment (`V`)**, fusing the transient `dW` computation and in-place FP8 weight update inside `backward()`.

---

## Core Architecture

1. **Autograd-Fused 0-B Persistent Gradient (`SpecULPLinear`)**  
   Wraps matrix multiplication in a custom `torch.autograd.Function`. During `backward()`, it propagates `dX` normally through PyTorch autograd (so Llama RMSNorm+RoPE+SwiGLU, Pythia/GPT-NeoX, Qwen, ViT, and MoE work out of the box), computes `dW` transiently, updates `weight_fp8` in-place, and immediately frees `dW`.
2. **Dion3 Subsampled Gram Newton-Schulz + NorMuon Normalization**  
   Maintains a single momentum buffer `M` (stored in row-E8M0 `float8_e4m3fn` for **~2.01 B/param** or `bfloat16` for **~3.00 B/param**). Each step updates a cyclic block-aligned fraction `f` of rows (`subsample_frac=0.5` by default), orthogonalizes the update via 5-step quintic Gram Newton-Schulz iterations, and applies NorMuon row-RMS normalization.
3. **2D 16×16 E8M0 Power-of-Two Block Scaling**  
   Each 16×16 weight tile shares an `int8` exponent (`2^exp`). Power-of-two scaling eliminates mantissa rounding error during scale division/multiplication and isolates outliers locally.
4. **Exact Unbiased Ordered-ULP Stochastic Rounding (Multi-Backend)**  
   Maps raw `float8_e4m3fn` sign-magnitude bits to monotonically ordered integers via the branchless involution `Φ(s) = s ^ ((s >> 7) & 0x7F)` and performs exact ULP-step stochastic rounding with a stateless 32-bit hash PRNG—preventing late-stage cosine-cooldown swamping. Includes **Apple Silicon Metal MSL**, **NVIDIA Triton JIT**, and **vectorized PyTorch** backends with automatic dispatch.

### Persistent Memory Breakdown (2D Transformer Weights)

| Component | FP32 AdamW | SpecULP (`bf16` M) | SpecULP (`fp8` M, default) |
| :--- | :---: | :---: | :---: |
| Weight | 4.00 B | 1.00 B (`float8_e4m3fn`) | 1.00 B (`float8_e4m3fn`) |
| 16×16 E8M0 Scales | — | 0.004 B (`int8`) | 0.004 B (`int8`) |
| Momentum `M` | 4.00 B | 2.00 B (`bfloat16`) | ~1.01 B (`float8_e4m3fn` + row `int8`) |
| Second Moment `V` | 4.00 B | 0.00 B | 0.00 B |
| Persistent Grad `dW` | 4.00 B | **0.00 B** | **0.00 B** |
| **Total** | **16.00 B/param** | **~3.00 B/param** | **~2.01 B/param** |

---

## Verified Benchmark (Llama Causal LM, Cosine Cooldown)

4-layer Llama Causal LM (`d=192`, `d_ff=512`, RMSNorm + RoPE + SwiGLU, 1,869,504 params), 260 steps with cosine cooldown to `0.05× LR`, evaluated on PyTorch native `float8_e4m3fn`:

| Method | Persistent Mem | Grad Mem | Mid Val Loss | Final Val Loss | Final PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BP + AdamW (FP32, best `lr=3e-3`) | 16.00 B/p | 4.00 B/p | 2.0471 | 1.7137 | 5.55 |
| BP + Dion3-NorMuon (FP32, `f=0.5`) | 12.00 B/p | 4.00 B/p | 1.8007 | 1.4894 | 4.43 |
| SR-ULP v1 + APOLLO (Autograd FP8) | 1.58 B/p | 0.00 B/p | 2.0775 | 1.8385 | 6.29 |
| **SpecULP (`bf16` M, `f=0.5`, SR-ULP)** | **3.00 B/p** | **0.00 B/p** | **1.7891** | **1.4848** | **4.41** |
| **SpecULP (`fp8` M, `f=0.5`, SR-ULP)** | **2.01 B/p** | **0.00 B/p** | **1.7713** | **1.4972** | **4.47** |
| *Ablation: RTN (`bf16` M / `fp8` M)* | 3.00 / 2.01 B/p | 0.00 B/p | — | 1.5254 / 1.5563 | 4.60 / 4.74 |

*Ablation takeaway*: Replacing Ordered-ULP SR with round-to-nearest (`rtn`) degrades final validation loss by `+0.041` to `+0.059` nats during cosine cooldown due to sub-ULP swamping.

---

## Installation

```bash
pip install -e .
# or with dev/test dependencies:
pip install -e ".[dev]"
```

Requirements: Python `>=3.10`, PyTorch `>=2.3` (with `torch.float8_e4m3fn` support).  
Optional accelerators: NVIDIA GPU + `triton` (Triton backend) or Apple Silicon + macOS MPS (Metal MSL backend). Falls back cleanly to vectorized PyTorch on CPU or when accelerator compilers are unavailable.

---

## Quickstart

```python
import torch
import torch.nn.functional as F
from speculp import SpecULPController, convert_to_speculp, convert_from_speculp

# 1. Convert any PyTorch Transformer (Llama, Pythia, Qwen, ViT, etc.)
#    Readout heads (lm_head, embed_out) remain in high precision by default.
convert_to_speculp(
    model,
    block_size=16,
    subsample_frac=0.5,
    moment_dtype="fp8",     # ~2.01 B/param ("bf16" for ~3.00 B/param)
    quant_mode="sr_ulp",    # exact unbiased Ordered-ULP stochastic rounding
    kernel_backend="auto",  # "auto" | "metal" | "triton" | "torch"
)

# 2. Create unified controller (fused 2D FP8 layers + AdamW for norms/embeddings/lm_head)
ctrl = SpecULPController(model, lr_2d=1.5e-2, lr_other=3e-3, weight_decay=0.01)

# 3. Standard PyTorch training loop
ctrl.zero_grad()
loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))
loss.backward()   # Fused 2D FP8 weights update in-place here (0 B persistent grad)
ctrl.step()       # Updates embeddings, norms, biases, and lm_head

# 4. Inspect persistent memory & export back to standard nn.Linear for deployment
print(ctrl.memory_summary())
deploy_model = convert_from_speculp(model, dtype=torch.float16, inplace=False)
```

Run the included Llama quickstart and test suite:

```bash
python examples/quickstart_llama.py
pytest -v
```

---

## Limitations & Scope

- **Activation memory is unchanged**: Because SpecULP uses standard autograd for `dX`, activation memory scales like normal BP (pair with activation checkpointing for long contexts).
- **No naive gradient accumulation across micro-batches**: Since `backward()` applies the in-place update immediately, multi-microbatch accumulation requires increasing micro-batch size or extending `SpecULPLinear` with an optional micro-batch accumulator.
- **Scale validation**: Current empirical benchmarks are verified at small-to-medium Causal LM scale (~1.9M params); 1B+ scale wall-clock and perplexity validation on H100/B200 and Apple Silicon M-series is ongoing.

---

## Prior Art & References

SpecULP builds on and integrates ideas from:
- **LOMO** (Lv et al., ACL 2024) — fused in-place backward weight updates to eliminate persistent `dW`.
- **Dion / Dion3** ([arXiv:2504.05295](https://arxiv.org/html/2504.05295v1), [arXiv:2608.11612](https://arxiv.org/html/2608.11612v1)) — subsampled Gram Newton-Schulz polar orthogonalization.
- **NorMuon** ([arXiv:2609.39114](https://arxiv.org/html/2609.39114)) — row-wise RMS normalization of orthogonalized updates.
- **Stochastic Rounding & Block Microscaling** (Gupta et al., ICML 2015; NVFP4/MXFP4 [arXiv:2509.25149](https://arxiv.org/abs/2509.25149), [arXiv:2605.09825](https://arxiv.org/html/2605.09825v2); Quartet II [arXiv:2601.22813](https://arxiv.org/html/2601.22813v2); ECO [arXiv:2601.22101](https://arxiv.org/abs/2601.22101)).
- **SR-ULP** (`mas2194/SR-ULP_dev`) — Ordered-ULP involution `Φ(s) = s ^ ((s >> 7) & 0x7F)` and masterless FP8 training.

## License

MIT License. See [LICENSE](LICENSE).
