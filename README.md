# ocv — Objective Concept Vectors

Minimal, standalone PyTorch implementation of **Objective Concept Vectors (OCVs)**: differentiable, decision-site gated residual-stream steering packs learned end-to-end on frozen language models from behavioral prompt pairs alone, with exact benign dormancy (`1.0000×` WikiText PPL), tiny pickle-free `.safetensors` packs (`~200–500 KB`), composable multi-pack stacking, and native-vocabulary Top-$K$ interpretability decoding.

---

## Mathematical Formulation

At each selected decoder layer $\ell \in \mathcal{L}$ (by default, the pre-verbal decision cascade spanning `47%–78%` depth) with residual stream $h_\ell \in \mathbb{R}^{B \times T \times d}$:

### 1. Multi-Rank Orthonormal Source Detector ($U_{\mathrm{src}} \in \mathbb{R}^{d \times r}$)

Columns of $U_{\mathrm{src}}$ are differentiably orthonormalized via Modified Gram-Schmidt. At the decision site $t_{\mathrm{dec}} = T_{\mathrm{prompt}} - 1$ (immediately before token 0 is emitted):

```math
p_0 = h_\ell[t_{\mathrm{dec}}]\, U_{\mathrm{src}} \in \mathbb{R}^{B \times r}, \qquad \mathrm{score} = p_{0,0} + \sum_{k=1}^{r-1} w_k\, \mathrm{softplus}(p_{0,k})
```

### 2. Decision-Site Gate with Exact Benign Dormancy

```math
s_0 = \begin{cases}
\mathrm{clip}\!\left(\dfrac{\mathrm{ReLU}(\mathrm{score} - \tau)}{\mathrm{gap}},\, 0,\, s_{\max}\right) & \text{inference (identically } 0 \text{ below } \tau \implies 1.0000\times \text{ benign PPL)} \\[10pt]
\mathrm{clip}\!\left(\mathrm{softplus}_\beta\!\left(\dfrac{\mathrm{score} - \tau}{\mathrm{gap}}\right) - c_0,\, 0,\, s_{\max}\right) & \text{training (smooth gradients through } U_{\mathrm{src}},\, \tau\text{)}
\end{cases}
```

### 3. Exponential Decode Latch

```math
s(t_{\mathrm{dec}}) = \eta_{\mathrm{prefill}}\, s_0, \qquad s(t_{\mathrm{dec}} + k) = s_0 \cdot \rho^k \qquad (\rho = 0.90,\; \text{clamped to } 0 \text{ below } 10^{-3})
```

### 4. Factorized Push/Pull Target & Norm-Preserving Angular Retraction

```math
v_{\mathrm{tgt}} = U_{\mathrm{push}}\, \alpha_{\mathrm{push}} + U_{\mathrm{pull}}\, \alpha_{\mathrm{pull}}, \qquad \delta = \mathrm{clip\_norm}\!\left(\gamma\, s(t)\, v_{\mathrm{tgt}},\, \gamma_{\max}\right)
```

```math
h'_\ell = \|h_\ell\|_2 \cdot \frac{h_\ell + \delta}{\|h_\ell + \delta\|_2}
```

### 5. End-to-End Objective (Frozen Base Model)

```math
\mathcal{L} = \mathcal{L}_{\mathrm{beh}}(\mathrm{preferred},\, \mathrm{dispreferred}) + \lambda_{\mathrm{KL}}\, \mathrm{KL}\!\left(p_{\mathrm{base}}(\cdot \mid x_{\mathrm{ben}}) \,\|\, p_{\mathrm{ocv}}(\cdot \mid x_{\mathrm{ben}})\right) + \lambda_{\mathrm{gate}}\, \mathbb{E}_{x_{\mathrm{ben}}}[s_0]
```

followed by post-training benign-quantile hardening of $\tau$ ($\ge q_{0.995}$ on benign prompts).

---

## Layout

```
ocv/
├── ocv/
│   ├── adapter.py   # Minimal HuggingFace model/layer/chat wrapper
│   ├── layer.py     # Exact OCVLayer equations (multi-rank U_src, U_push, U_pull, latch, angular retraction)
│   ├── pack.py      # Pickle-free .safetensors OCVPack + composable OCVStack
│   ├── train.py     # Per-sequence grad-accum trainer (<4 GB VRAM on 4-bit 4B), WikiText PPL, batched generation
│   └── decode.py    # Full-vocabulary logit lens, probability-weighted Top-K reconstruction, dark-matter audit
└── scripts/
    └── smoke_test.py
```

---

## Quickstart

```bash
pip install -e ".[quant]"
python scripts/smoke_test.py
```

### Minimal Python API

```python
from ocv import ModelAdapter, TrainConfig, TrainPair, train_ocv, OCVPack, OCVStack, decode_pack_top_k

adapter = ModelAdapter.from_pretrained("Qwen/Qwen3-4B", load_in_4bit=True)
pack, meta = train_ocv(adapter, contrast_pairs, benign_prompts, pack_name="honesty", config=TrainConfig())
pack.save("packs/honesty.safetensors")

# Reload & attach (or stack multiple packs via OCVStack([p1, p2]))
loaded = OCVPack.load("packs/honesty.safetensors", device=adapter.device)
with loaded.attach(adapter):
    ...  # generate normally with ~1.0000x benign PPL

# Inspect learned machine-native directions through the full native vocabulary
decoded = decode_pack_top_k(adapter, loaded, top_k=12)
```
