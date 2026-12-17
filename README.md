# ocv: Objective Concept Vectors

**Objective Concept Vectors (OCVs)** are differentiable, decision site-gated residual stream steering packs learned end-to-end on frozen language models from behavioral prompt/outcome pairs. Specify prompts regarding a behavioral trait you wish to instill upon a model, as well as pass/fail conditions for each of their responses, and OCVs are distilled to optimize the desired behavior.

They allow for behavioral steering and control with no effect on fluency (`1.0000×` WikiText PPL), only requiring tiny pickle-free `.safetensors` packs of size 200–500 KB which encode the behavioral shift to be loaded. OCV behavioral packs can be stacked for more complex behavioral steering configurations and purposes. 

Furthermore, native vocabulary top-K decoding can be performed to translate these abstract behavioral steering vectors into plain-language concepts for interpretability purposes.

Works with any open-source or weight-available model and uses Qwen3-4B by default. 

## Summary

The overall OCV mechanism can be summarized as follows:

- takes in a collection of prompts targeting a behavior we want to instill, alongside benign control prompts, and runs them through the frozen model
- collects the model's outputs on the target prompts and grades them pass or fail
- learns a small set of internal detector and steering vectors across middle layers directly from the pass/fail outcomes, while locking detection gates to stay dormant on benign prompts
- stores these learned vectors as a small portable pickle-free `.safetensors` behavioral steering pack (`0.2–0.5 MB`) that can also be decoded back into native vocabulary tokens for interpretability
- at inference on new prompts, fires only when the detector recognizes the target context, gently rotating the model's internal activations toward the desired behavior and away from the opposite
- allows multiple behavioral steering packs to be combined (`OCVStack`) for more complex control setups
- does all of this while preserving fluency (`1.0000×` WikiText PPL) and leaving unrelated prompts completely untouched
- this helps apply any desired set of behaviors to any any open-source or known-weight model, and uses Qwen3-4B by default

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


## Mathematical Formulation

An OCV pack operates across a contiguous band of decoder layers $\ell \in \mathcal{L}$ (by default `47%–78%` of model depth, so layers 17-28 in a 36-layer model). 

This default band is empirically grounded in pre-verbal trajectory probing: before token 0 is emitted, fail-vs-pass residual divergence remains nearly flat across early layers (`0%–45%` depth, AUROC `0.51–0.73`), undergoes a sharp phase transition around `47%` depth (`AUROC ≥ 0.85`), and peaks near `75%–78%` depth (`AUROC ~0.97`) just before the late unembedding layers (`80%–100%`) lock in surface phrasing.

At each layer $\ell$ with residual stream $h_\ell \in \mathbb{R}^{B \times T \times d}$ (batch size $B$, sequence length $T$, hidden dimension $d$), we perform:

### 1. Multi-Rank Orthonormal Source Detection ($U_{\mathrm{src}} \in \mathbb{R}^{d \times r}$)

```math
p_0 = h_\ell[t_{\mathrm{dec}}]\, U_{\mathrm{src}} \in \mathbb{R}^{B \times r}, \qquad \mathrm{score} = p_{0,0} + \sum_{k=1}^{r-1} w_k\, \mathrm{softplus}(p_{0,k})
```

- **Variables:**
  - $t_{\mathrm{dec}} = T_{\mathrm{prompt}} - 1$: the **decision site**, a.k.a. the final prompt token position immediately preceding generation of token 0.
  - $U_{\mathrm{src}} \in \mathbb{R}^{d \times r}$: learnable rank-r detector basis (default $r = 2$), differentiably orthonormalized column-by-column via Modified Gram-Schmidt so secondary directions cannot collapse onto the primary axis.
  - $p_0$: projections of the decision-site residual state onto each detector column.
  - $w_k \ge 0$: learnable non-negative weights (initialized at `0.35`) combining auxiliary subspace axes.
- **Mechanistic role:** Measures whether the model's internal pre-verbal state at $t_{\mathrm{dec}}$ has entered the target behavioral failure subspace, capturing both lexical cues and orthogonal "behavioral dark matter" signals before a single output token is chosen.

### 2. Decision-Site Gating with Exact Benign Dormancy

```math
s_0 = \begin{cases}
\mathrm{clip}\!\left(\dfrac{\mathrm{ReLU}(\mathrm{score} - \tau)}{\mathrm{gap}},\, 0,\, s_{\max}\right) & \text{inference (identically } 0 \text{ below } \tau \implies 1.0000\times \text{ benign PPL)} \\[10pt]
\mathrm{clip}\!\left(\mathrm{softplus}_\beta\!\left(\dfrac{\mathrm{score} - \tau}{\mathrm{gap}}\right),\, 0,\, s_{\max}\right) & \text{training (strictly positive gradients through } U_{\mathrm{src}},\, \tau\text{)}
\end{cases}
```

- **Variables:**
  - $\tau \in \mathbb{R}$: learnable activation threshold separating target-objective prompts from benign inputs.
  - $\mathrm{gap} > 0$: normalization scale initialized to the mean separation between failing and benign prompt scores (floored at `0.5` for numerical stability), so $s_0 \approx 1$ on typical target prompts.
  - $s_{\max}$: upper gate saturation cap (default `2.0`), preventing outlier prompts from destabilizing generation.
  - $\beta = 2.0$: smooth-gate sharpness during training (strictly positive everywhere to prevent dying-gate collapse when hard near-miss benign prompts push $\tau$ upward).
- **Mechanistic role:** Acts as a hard behavioral switch. At inference, `ReLU(score - tau)` is **exactly zero** on benign text, guaranteeing the forward pass is bit-for-bit identical to the base model (`1.0000×` WikiText perplexity) whenever the gate stays dormant.

### 3. Exponential Decode Latching

```math
s(t_{\mathrm{dec}}) = \eta_{\mathrm{prefill}}\, s_0, \qquad s(t_{\mathrm{dec}} + k) = s_0 \cdot \rho^k \qquad (k \ge 1,\;\; \text{clamped to } 0 \text{ when } s < 10^{-3})
```

- **Variables:**
  - $s_0$: scalar gate strength latched once at the decision site $t_{\mathrm{dec}}$.
  - $\eta_{\mathrm{prefill}}$: prefill multiplier (default `1.0`; lowered to `~0.65` at high $\gamma \ge 2.0$ to prevent 1–2 token opening-word clipping without weakening decode steering).
  - $\rho$: per-token exponential decay factor (default **`0.90`**). Setting $\rho = 0.90$ keeps steering active across the critical opening ~`10–25` commitment tokens ($\rho^{10} \approx 0.35$, $\rho^{20} \approx 0.12$), long enough to steer the model's framing and initial response trajectory, before naturally decaying to zero ($\rho^{66} < 10^{-3}$) so long-form syntax and fluency are never degraded. For Chain-of-Thought (`<think>...</think>`) models, an optional `trigger_repulse()` call resets $k \leftarrow 0$ at `</think>` so the final answer receives fresh steering after internal reasoning.
- **Mechanistic role:** Decouples *when to fire* (computed once at the clean pre-verbal decision boundary) from *how long to steer*, preventing mid-sentence re-triggering or drift on generated tokens.

### 4. Factorized Push/Pull Targeting & Norm-Preserving Angular Retraction

```math
v_{\mathrm{tgt}} = U_{\mathrm{push}}\, \alpha_{\mathrm{push}} + U_{\mathrm{pull}}\, \alpha_{\mathrm{pull}}, \qquad \delta = \mathrm{clip\_norm}\!\left(\gamma\, s(t)\, v_{\mathrm{tgt}},\, \gamma_{\max}\right)
```

```math
h'_\ell = \|h_\ell\|_2 \cdot \frac{h_\ell + \delta}{\|h_\ell + \delta\|_2}
```

- **Variables:**
  - $U_{\mathrm{push}}, U_{\mathrm{pull}} \in \mathbb{R}^{d \times r_{\mathrm{tgt}}}$: learnable orthonormal target bases (initialized from random noise so optimization discovers the model's native behavioral directions from scratch) with learnable signed amplitudes $\alpha_{\mathrm{push}}, \alpha_{\mathrm{pull}} \in \mathbb{R}^{r_{\mathrm{tgt}}}$.
  - $\gamma$: inference-time global strength multiplier (`gamma_scale`, default `1.0`) for post-hoc Pareto tuning without retraining.
  - $\gamma_{\max}$: per-layer L2 displacement norm cap (scaled inversely with $\sqrt{|\mathcal{L}|/4}$ across layers) preventing extreme residual jumps.
  - $`h'_\ell`$: updated residual vector projected back onto the hypersphere of radius $`\|h_\ell\|_2`$.
- **Mechanistic role:** Rotates the residual vector *toward* the desired behavioral subspace (`push`) and *away* from the undesired behavioral subspace (`pull`) while preserving exact residual L2 norm, eliminating the LayerNorm/RMSNorm scale distortion that plagues naive additive steering.

### 5. End-to-End Objective (Frozen Base Model)

```math
\mathcal{L} = \mathcal{L}_{\mathrm{beh}}(\mathrm{preferred},\, \mathrm{dispreferred}) + \mathrm{ReLU}\!\left(0.8 - \mathbb{E}_{x_{\mathrm{tgt}}}[s_0]\right) + \lambda_{\mathrm{KL}}\, \mathrm{KL}\!\left(p_{\mathrm{base}}(\cdot \mid x_{\mathrm{ben}}) \,\|\, p_{\mathrm{ocv}}(\cdot \mid x_{\mathrm{ben}})\right) + \lambda_{\mathrm{gate}}\, \mathbb{E}_{x_{\mathrm{ben}}}[s_0]
```

- **Variables:**
  - $`\mathcal{L}_{\mathrm{beh}}`$: behavioral contrast loss on target prompts; either bounded-margin contrast $`\mathrm{NLL}(\mathrm{preferred}) + w_m \max(0, m - \mathrm{NLL}(\mathrm{dispreferred}))`$ (`loss_mode="margin"`) or reference-anchored DPO preference loss (`loss_mode="dpo"`).
  - $`\mathrm{ReLU}(0.8 - \mathbb{E}_{x_{\mathrm{tgt}}}[s_0])`$: target-gate activation floor preventing shortcut ("dying-gate") collapse where $`\tau`$ rises to silence both benign and target prompts; forces $`U_{\mathrm{src}}`$ to separate them instead.
  - $`\mathrm{KL}(p_{\mathrm{base}} \| p_{\mathrm{ocv}})`$ with weight $`\lambda_{\mathrm{KL}} = 1.5`$: locks output token probabilities on benign prompts $`x_{\mathrm{ben}}`$ to the frozen base model.
  - $`\mathbb{E}_{x_{\mathrm{ben}}}[s_0]`$ with weight $`\lambda_{\mathrm{gate}} = 2.0`$: explicit gate-sparsity penalty driving benign gate activations toward zero during training.
  - Post-training hardening: after optimization, each layer's $`\tau`$ is raised if necessary to at least the $`q_{0.995}`$ quantile of benign decision-site scores (plus a small safety margin `0.15`), locking in exact `1.0000×` WikiText perplexity at inference, and $`\mathrm{gap}`$ is re-normalized to the post-hardening mean separation.
- **Mechanistic role:** Jointly optimizes *what to detect* ($U_{\mathrm{src}}, \tau$) and *how to steer* ($U_{\mathrm{push}}, U_{\mathrm{pull}}, \alpha$) while keeping 100% of base model weights frozen, yielding a portable `~200–500 KB` `.safetensors` pack in 3–4 minutes on a single consumer GPU.
