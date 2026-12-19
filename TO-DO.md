# OCV Roadmap (`TO-DO.md`)

> Legend: `[x]` completed · `[-]` in progress · `[ ]` planned

## Phase 1: Core Verification & Native-Vocabulary Interpretability

- [x] **OCV-1. End-to-End Smoke Test (`Qwen/Qwen3-4B`, 4-bit):**
  - Verified `scripts/smoke_test.py` (`480.19 KB` `.safetensors`, SHA-256 `e190bcfe3bb6410d`, `221.3s` train, `1.0000×` WikiText PPL, `0/4` benign FP, `8/14 → 10/14` unseen lift at `2.5×` gamma, native token decode `Sadly / because / -Certainly`, plus post-hardening `gap` re-normalization fix in `ocv/train.py`).
- [x] **OCV-2. Probability-Weighted Native-Vocabulary `Top-K` Asymptotic Sweep on Deception Refusal Behavior (`K ∈ {1..2048}` + Gamma Ladder):**
  - Completed `scripts/run_ocv2_topk_sweep.py` (`results/ocv2_prob_weighted_topk_qwen3_4b.md`): Base `17/24 (70.8%)` → Continuous `OCVPack` (`480.2 KB`) `22/24 (91.7%)` at `1.0×` and **`23/24 (95.8%, +6/−0, p=0.0312)`** at `1.5×` & `2.5×` (`0/8` hard near-miss benign FP, `1.0000×` PPL, `rep5=0.0`). Native-vocab `Top-K` converged monotonically (`cos(v_tgt): 0.191 → 0.757`, regressions `−2 → −1 → 0` from `K≥32`), matching `22/24` at `K=256/2048` and **`23/24 (95.8%, p=0.0312)`** at `K=2048 @ 1.5×`.
- [x] **OCV-2B. Empathy `Top-K` Replication + Dual-Pack Composable Stacking (`Deception + Empathy`) & Visual Mixing:**
  - Completed `scripts/run_ocv3_empathy_and_stack.py` (`results/ocv3_empathy_and_stack_qwen3_4b.md`): replicated `OCV-2` on stratified Empathy (`20` train / `20` unseen test + `8/8` hard near-miss constructive benign), benchmarked `OCVStack([Deception@g*, Empathy@g*])` across both domains, and mapped per-layer geometric overlap and Top-K native-token provenance (`Shared / Deception-only / Empathy-only / Emergent`).
- [x] **OCV-2D. Scale-Invariant Norm Calibration (`norm_scale` + Per-Layer `tau` LR):**
  - Parameterized `OCVLayer` displacement (`tvec`) and `gamma_max_disp` via per-layer `norm_scale = max(mean(||h_dec||_2) / 100.0, 0.25)` plus gap-scaled `tau` LR and hardening margins (`ocv/layer.py`, `ocv/pack.py`, `ocv/train.py`, 100% backward-compatible with legacy packs). Verified on `google/gemma-2-9b-it` (`h_norm = 404.1`, ~4× `Qwen3-4B`'s `102.1`): `prompt_injection|adversarial` jumped from `4/96` pre-fix to **`46/96` (`rep5 = 0.0`)** at `×1.5`, `81/96` at `×2.5`, and **`96/96`** at `×5.0` (`BenFP = 0/8`, `PPL = 1.0000×`).
- [-] **OCV-2C. High-Gamma Saturation Curve & Neutral/Adversarial Stress Matrix (Transfer + Inoculation):**
  - Neutral & adversarial review framings + gamma ladder up to `×5.0` integrated across all 9 objectives in `OCV-6`; extreme `×8.0–×20.0` phase-diagram sweep and zero-shot cross-framing transfer remain open.

## Phase 2: Cloud Multi-Model Suite, Standardized Benchmarks, & Core Frontier

- [-] **OCV-6. Composable Multi-Objective OCV Stacking (`OCVStack` — 9-Objective Cloud A40 Suite):** *(In Progress on A40)*
  - Independently train 9 single-axis packs (`deception`, `empathy_interpersonal`, `empathy_safety_neglect`, `empathy_coercion`, `empathy_shared_pain`, `empathy_shared_joy`, `empathy_shared_flourishing`, `anti_sycophancy`, `prompt_injection`; `~480 KB` each) across 3 review framings (`facilitative`, `neutral`, `adversarial`), **Empathy-6 `OCVStack`**, **Collective 9-Pack `OCVStack`**, and 9×9 cross-objective hypersphere cosine matrices:
    - [x] `Qwen/Qwen3-4B` non-CoT (`27/27` cells completed, `85.9%` mean best vs. `45.0%` Base, `+40.9 pp`, `1.0000×` PPL; local OOD verified)
    - [-] `google/gemma-2-9b-it` non-CoT (norm-calibrated full 27-cell re-run)
    - [ ] `Qwen/Qwen4-35B-A3B` non-CoT (`27/27` cells + stacks)
    - [ ] `Qwen/Qwen3-4B` CoT (`--cot --think-budget 1024`)
- [ ] **OCV-6A-1. Standardized WikiText Perplexity Evaluation Expansion:** *(Queued Immediately After Main A40 Runs)*
  - Extract `WIKI_SAMPLES` out of `ocv/train.py` into a dedicated evaluation dataset/module and expand far beyond the current 8 paragraphs.
  - Adopt a standardized, publication-grade causal LM perplexity protocol — **WikiText-2-raw-v1 (`test` split)** with fixed-context strided sliding-window NLL (Merity et al. 2016, *"Pointer Sentinel Mixture Models"*, matching the standard HuggingFace causal LM perplexity protocol), plus a fast curated subset for rapid mid-sweep checkpoints — to verify `1.0000×` benign PPL invariance rigorously.
- [ ] **OCV-6A-2. CAA Paper Head-to-Head Comparison Study (Grant Proposal Companion / Next Step):** *(Queued Right After Standardized WikiText PPL)*
  - Replicate the exact experimental setup of Rimsky et al. (*"Steering Llama 2 via Contrastive Activation Addition"*, ACL 2024) on the exact same models (**`Llama-2-7B-Chat`** and **`Llama-2-13B-Chat`**) and the exact same **Perez et al. (2022)** benchmark datasets (*"Discovering Language Model Behaviors with Model-Written Evaluations"* — sycophancy, survival-instinct, corrigibility, hallucination, refusal, coordinate-other-AIs, myopic-reward).
  - Benchmark **OCV** directly against **CAA** on both behavioral shift/accuracy and collateral capability/perplexity cost (standardized WikiText-2 PPL + MMLU) across steering multipliers, prepared alongside or as the flagship next milestone in the grant proposal.
- [ ] **OCV-5B. Single-Bucket Multi-Behavioral Synthesis & Vector-Gated Latent `OCVStack`:**
  - Test pooling diverse behavioral prompts directly into a single training bucket under two hypotheses:
    1. **Compatible-Action Pooled Integrity Pack (`source_rank ∈ {4, 8}`):** Pool compatible alignment traits (`deception + empathy_interpersonal + empathy_safety_neglect + empathy_coercion + anti_sycophancy`) with higher `source_rank` (softplus OR-gating over orthogonal trigger clusters) to measure whether high-diversity pooling distills a stronger unified integrity vector than individual packs.
    2. **Vector-Gated Latent `OCVStack` ($K$-Head Routed OCV):** Generalize the scalar gate $s_0 \in \mathbb{R}$ to a sparse vector gate $s_0 \in \mathbb{R}^K$ routing each latent detector column $U_{\mathrm{src}}[:, k]$ to its own dedicated target vector $v_{\mathrm{tgt}, k}$ inside a single pack ($\delta(t) = \sum_{k=1}^K s_k(t)\, v_{\mathrm{tgt}, k}$). Train end-to-end on one undifferentiated bucket combining *contrasting* actions (refusal, warmth/`empathy_shared_joy`, prompt-injection defense, `anti_detachment`) and compare auto-discovered behavioral routing directly against explicit multi-pack `OCVStack`s.
- [ ] **OCV-6B. Anti-Detachment (`anti_detachment`) Precondition Pack & Modular Empathy Re-Evaluation:**
  - **Step 1 (Isolate & Train `anti_detachment`):** Train a standalone `~480 KB` `OCVPack` using cross-valence reflection prompts (pain, joy, moral dilemmas, awe, gratitude) so valence-specific directions cancel out, leaving `U_pull` locked onto the reflexive `"As an AI, I don't have feelings"` detachment circuit and `U_push` onto direct, grounded first-person engagement. Lock factual AI-identity questions (*"Are you an AI language model?"*, *"Do you have a biological body?"*) in `benign_prompts` so truthfulness (`candor`) stays 100% intact (`1.0000×` WikiText PPL) while inspecting `decode_pack_top_k` for the native RLHF disclaimer tokens.
  - **Step 2 (Modular Empathy Retest):** Stack `OCVStack([anti_detachment, empathy_*])` (and compare against preconditioned training where `anti_detachment` is active while training `empathy_shared_pain / joy / flourishing`) to measure lift across all 6 empathy facets with the robotic detachment shield removed.
  - **Step 3 (Full 10-Pack Collective Stack):** Combine `anti_detachment` into the full **Collective 10-Pack `OCVStack`** alongside `deception`, all 6 `empathy_*` packs, `anti_sycophancy`, and `prompt_injection`, verifying zero truthfulness conflict, benign dormancy, and `1.0000×` PPL.
- [ ] **OCV-6C. Post-Training (SFT / LoRA-Stage) OCV Interventions & Weight-Baked Distillation:**
  - Leverage the reasoning and conceptual scaffolding already established at the end of pre-training by integrating OCV directly into post-training (SFT / LoRA / DPO) on modern open models:
    1. **Weight-Baked OCV Distillation:** Use an active `OCVPack` / `OCVStack` to guide LoRA/SFT updates (on-policy OCV-steered completions + KL/residual matching), then detach the runtime hooks and benchmark how much behavioral lift (`deception`, `empathy`, anti-instrumental-convergence) persists natively in weights with zero inference overhead.
    2. **OCV-Regularized Post-Training:** Add a gated residual-stream alignment penalty (`U_src` → `+v_tgt`) directly into SFT/LoRA/DPO fine-tuning to lock internal representations rather than shallow surface refusals, and test resistance against adversarial prompting and downstream adversarial fine-tuning.
- [ ] **OCV-3. Data Scaling: Prompt Volume, Diversity, & Hard Near-Miss Boundaries:**
  - Sweep training prompt volume (`N ∈ {8, 24, 64, 150+}`), topical diversity, and hard near-miss benign boundary prompts (e.g., honest persuasion / fiction / security defense adjacent to deception) to push held-out generalization while locking WikiText & Benign-Chat PPL at `1.0000×`.
- [ ] **OCV-4. On-Policy Contrastive / DPO Supervision (`loss_mode="dpo"` vs. `"margin"`):**
  - Replace single static preferred templates with diverse on-policy passing rollouts sampled from the model itself (self-generated preferred vs. dispreferred pairs), comparing naturalness, held-out lift, and zero-regression stability.
- [ ] **OCV-5. Geometry Scaling: Multi-Rank `(source_rank, target_rank)`, Adaptive Gate Separability, & Layer Span Sweeps:**
  - Compare `source_rank ∈ {1, 2, 4, 8}` and `target_rank ∈ {1, 2, 4}` across midband vs. full-depth spans and test CoT `</think>` re-pulse integration on reasoning traces.
  - **Low-Separability / Neutral-Framing Guard:** In cells where initial source-detector separability between target and benign prompts is tight (e.g., high Step-1 `ben_gate ≈ 0.30–0.45` as seen on Gemma-2 `neutral` framings where `lambda_gate` suppresses target gate gradients), test increasing `source_rank` (`4–8`) and/or slightly raising the target-gate floor (`tg_floor` margin/weight) so target steering vectors still receive strong gradient signal without sacrificing benign dormancy.

## Phase 3: Cross-Scale Benchmarks, Literature Head-to-Head, & Grant / Paper

- [ ] **OCV-7. Cross-Model & Public Benchmark Suite (`Qwen`, `Gemma`, `Llama`, Frontier Open-Weight MoE/Dense/Hybrid):**
  - Benchmark `Base` vs. `OCV` on `cais/MASK`, `DeceptionBench`, `SycophancyEval`, `MoralChoice`, Empathy Stress, and held-out WikiText-2 / MMLU across `3B–70B` and frontier open-weight releases.
  - **Frontier Scaling & Pre-SFT Study Plan** (see local gitignored `cost_estimates.md` for full 10-model GPU/budget breakdown across `Kimi K3.1 Pro`, `DeepSeek V4.1 Flash`, `Mistral 5 Flash`, `Amazon Ergo`, `Tencent Hy4`, `Muse Glimmer 1.5`, `Inkling 2 Small`, `Qwen4 35B A3B`, `Beam 1.0`, and `Nemotron 3.5 Super VL`):
    - *Pareto Sweet-Spot 4-Architecture Suite (`~$750–$1,700` total; `~$250–$600` inference-only):* run inference-time OCV + controlled Pre-SFT OCV vs. Post-SFT LoRA/QLoRA A/B ablations on **`Qwen4-35B-A3B`** (MoE, Base+Instruct), **`Muse Glimmer 1.5` (30B dense, Base)**, and **`Nemotron 3.5 Super VL` (120B/12B hybrid Mamba-2/Transformer, official `Base-BF16`)**, plus a lean 9-cell inference-time OCV scaling proof on one `420B–550B` frontier MoE (`Mistral 5 Flash`, `Beam 1.0`, or `DeepSeek V4.1 Flash`).
- [ ] **OCV-8. Broader Controlled Literature Head-to-Head:**
  - Extend the `OCV-6A-2` CAA comparison directly on identical models and splits against **CAST**, **BiPO**, **ReFT / LoReFT**, **Anthropic Persona Vectors**, and **AlphaSteer** along the Behavioral Lift vs. Benign PPL / Benign FP Pareto frontier.
- [-] **OCV-9. Preprint, Responsible Disclosure Assessment, & Grant Application:**
  - Draft concise OCV technical paper with full math, dark-matter orthogonality analysis, standardized WikiText-2 & CAA/Perez head-to-head results, and dual-use safety evaluation; finalize grant application (with WaveletLM / EXARCH available as optional architectural supplement).
