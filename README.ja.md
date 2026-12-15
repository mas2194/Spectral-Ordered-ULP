# SpecULP (`Spectral Ordered-ULP`)

**2 Byte/param・マスターレス・Autograd 融合型 FP8 学習エンジン（Dion3-NorMuon + 16×16 ブロック Ordered-ULP 確率的丸め）**

[English README is here (README.md)](README.md)

SpecULP は、依存関係を最小限（`torch>=2.3` のみ）に抑えた PyTorch ライブラリです。Transformer の 2D 線形層を **FP32 マスター重みなし・2次モーメント `V` なし・永続的な重み勾配テンソル `dW` なし（0 B/param）** で学習します。

**Autograd 融合型のインプレース更新**、**Dion3 方式の行サブサンプリング Gram Newton-Schulz 直交化 + NorMuon 行 RMS 正規化**、**2D 16×16 E8M0（2のべき乗）ブロックスケーリング**、**厳密不偏 Ordered-ULP 確率的丸め** を統合することで、2D 重み・オプティマイザ・勾配の永続メモリを **約 2.01 B/param**（FP32 AdamW の 1/8）まで削減しつつ、Llama 型 Causal LM 学習で FP32 AdamW や FP32 Dion3-NorMuon と同等以上の検証損失を達成します。

> **技術的な位置づけの明確化**  
> SpecULP は **標準的な誤差逆伝播（BP: Backpropagation）** を用います（PyTorch autograd による活性勾配 `dX` の連鎖律伝播）。BP-free ではなく、順伝播時の活性化テンソルは `dX` 計算のため保持されます（活性化メモリがボトルネックの場合は Gradient Checkpointing を併用してください）。SpecULP が削減するのは **永続的な重み勾配 `dW`・FP32 マスター重み・AdamW の2次モーメント `V`** であり、`backward()` 内で一時的な `dW` 計算と FP8 重みのインプレース更新を融合して即座に解放します。

---

## 4つの技術的柱

1. **Autograd 融合による永続勾配 0 B 化（`SpecULPLinear`）**  
   行列積をカスタム `torch.autograd.Function` でラップし、`backward()` 内で `dX` は通常の autograd へ返しつつ、`dW` を一時計算して `weight_fp8` をインプレース更新し即座に解放します。標準 autograd と合成できるため、Llama（RMSNorm+RoPE+SwiGLU）・Pythia/GPT-NeoX・Qwen・ViT・MoE など任意のアーキテクチャでそのまま動作します。
2. **Dion3 行サブサンプリング Gram Newton-Schulz + NorMuon 正規化**  
   1次モーメンタム `M` のみを保持（行単位 E8M0 `float8_e4m3fn` で **約 2.01 B/param**、`bfloat16` で **約 3.00 B/param**）。毎ステップ、ブロック整列された行の割合 `f`（既定 `0.5`）を巡回更新し、5反復の5次 Gram Newton-Schulz 極分解と NorMuon 行 RMS 正規化を適用します。
3. **2D 16×16 E8M0 2のべき乗ブロックスケーリング**  
   16×16 タイルごとに `int8` 指数（`2^exp`）を共有します。2のべき乗スケールにより除算・乗算時の仮数丸め誤差をゼロに抑え、外れ値の影響を局所化します。
4. **厳密不偏 Ordered-ULP 確率的丸め（マルチバックエンド対応）**  
   `float8_e4m3fn` の符号絶対値ビットを分岐なしの対合写像 `Φ(s) = s ^ ((s >> 7) & 0x7F)` で単調順序整数へ変換し、ステートレス 32-bit ハッシュ PRNG で厳密な ULP ステップ確率的丸めを行います。これによりコサイン冷却終盤のサブ ULP 消失（swamping）を防止します。**Apple Silicon Metal MSL / NVIDIA Triton JIT / ベクトル化 PyTorch** の 3 バックエンドを自動選択します。

### 永続メモリ内訳（2D Transformer 重み）

| 項目 | FP32 AdamW | SpecULP (`bf16` M) | SpecULP (`fp8` M, 既定) |
| :--- | :---: | :---: | :---: |
| 重み | 4.00 B | 1.00 B (`float8_e4m3fn`) | 1.00 B (`float8_e4m3fn`) |
| 16×16 E8M0 スケール | — | 0.004 B (`int8`) | 0.004 B (`int8`) |
| モーメンタム `M` | 4.00 B | 2.00 B (`bfloat16`) | 約 1.01 B (`float8_e4m3fn` + 行 `int8`) |
| 2次モーメント `V` | 4.00 B | 0.00 B | 0.00 B |
| 永続勾配 `dW` | 4.00 B | **0.00 B** | **0.00 B** |
| **合計** | **16.00 B/param** | **約 3.00 B/param** | **約 2.01 B/param** |

---

## 検証済みベンチマーク（Llama Causal LM・コサイン冷却）

4層 Llama Causal LM（`d=192`, `d_ff=512`, RMSNorm + RoPE + SwiGLU, 1,869,504 パラメータ）、260 ステップ・最終 `0.05× LR` コサイン冷却、PyTorch ネイティブ `float8_e4m3fn` での比較結果：

| 手法 | 永続メモリ | 永続勾配 | 中間 Val Loss | 最終 Val Loss | 最終 PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BP + AdamW (FP32, 最良 `lr=3e-3`) | 16.00 B/p | 4.00 B/p | 2.0471 | 1.7137 | 5.55 |
| BP + Dion3-NorMuon (FP32, `f=0.5`) | 12.00 B/p | 4.00 B/p | 1.8007 | 1.4894 | 4.43 |
| SR-ULP v1 + APOLLO (Autograd FP8) | 1.58 B/p | 0.00 B/p | 2.0775 | 1.8385 | 6.29 |
| **SpecULP (`bf16` M, `f=0.5`, SR-ULP)** | **3.00 B/p** | **0.00 B/p** | **1.7891** | **1.4848** | **4.41** |
| **SpecULP (`fp8` M, `f=0.5`, SR-ULP)** | **2.01 B/p** | **0.00 B/p** | **1.7713** | **1.4972** | **4.47** |
| *アブレーション: RTN (`bf16` M / `fp8` M)* | 3.00 / 2.01 B/p | 0.00 B/p | — | 1.5254 / 1.5563 | 4.60 / 4.74 |

*アブレーションの要点*: Ordered-ULP SR を最近接丸め（`rtn`）に置き換えると、コサイン冷却終盤のサブ ULP 消失により最終検証損失が `+0.041〜+0.059` nats 悪化します。

---

## インストール

```bash
pip install -e .
# テスト用依存関係も含める場合:
pip install -e ".[dev]"
```

動作要件: Python `>=3.10`、PyTorch `>=2.3`（`torch.float8_e4m3fn` 対応ビルド）。  
任意アクセラレータ: NVIDIA GPU + `triton`（Triton バックエンド）、または Apple Silicon + macOS MPS（Metal MSL バックエンド）。利用できない環境では自動的にベクトル化 PyTorch バックエンドへフォールバックします。

---

## クイックスタート

```python
import torch
import torch.nn.functional as F
from speculp import SpecULPController, convert_to_speculp, convert_from_speculp

# 1. 任意の PyTorch Transformer（Llama, Pythia, Qwen, ViT 等）を変換
#    出力ヘッド（lm_head, embed_out）は既定で高精度のまま維持されます
convert_to_speculp(
    model,
    block_size=16,
    subsample_frac=0.5,
    moment_dtype="fp8",     # 約 2.01 B/param（"bf16" で約 3.00 B/param）
    quant_mode="sr_ulp",    # 厳密不偏 Ordered-ULP 確率的丸め
    kernel_backend="auto",  # "auto" | "metal" | "triton" | "torch"
)

# 2. 統合コントローラを作成（2D FP8 層 + 正規化/埋め込み/lm_head 用の AdamW）
ctrl = SpecULPController(model, lr_2d=1.5e-2, lr_other=3e-3, weight_decay=0.01)

# 3. 通常の PyTorch 学習ループ
ctrl.zero_grad()
loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))
loss.backward()   # ここで 2D FP8 重みがインプレース更新される（永続勾配 0 B）
ctrl.step()       # 埋め込み・正規化・バイアス・lm_head を更新

# 4. メモリ内訳の確認と、推論用の標準 nn.Linear への書き戻し
print(ctrl.memory_summary())
deploy_model = convert_from_speculp(model, dtype=torch.float16, inplace=False)
```

付属の Llama サンプルとテストスイートの実行：

```bash
python examples/quickstart_llama.py
pytest -v
```

---

## 既知の制約と今後の課題

- **活性化メモリは通常の BP と同じ**: `dX` 伝播に標準 autograd を使うため、長文コンテキストでは Activation Checkpointing との併用が必要です。
- **マイクロバッチ勾配累積**: `backward()` 時に即時インプレース更新するため、複数マイクロバッチの単純累積には対応していません。
- **大規模スケール検証**: 現時点の数値検証は約 1.9M パラメータの Llama Causal LM によるものであり、1B+ スケールでの実機スループット・PPL 検証は今後の課題です。

---

## 先行研究とライセンス

SpecULP は LOMO（Lv et al., ACL 2024）、Dion / Dion3（[arXiv:2504.05295](https://arxiv.org/html/2504.05295v1), [arXiv:2608.11612](https://arxiv.org/html/2608.11612v1)）、NorMuon（[arXiv:2609.39114](https://arxiv.org/html/2609.39114)）、NVFP4/MXFP4/Quartet II/ECO（[arXiv:2509.25149](https://arxiv.org/abs/2509.25149), [arXiv:2605.09825](https://arxiv.org/html/2605.09825v2), [arXiv:2601.22813](https://arxiv.org/html/2601.22813v2), [arXiv:2601.22101](https://arxiv.org/abs/2601.22101)）、および SR-ULP（`mas2194/SR-ULP_dev`）の知見を統合して設計されています。

MIT License（詳細は [LICENSE](LICENSE) を参照）。
