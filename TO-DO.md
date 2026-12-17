# OCV Roadmap (`TO-DO.md`)

## Phase 1: Core Verification & Native-Vocabulary Interpretability

- [x] **OCV-1. End-to-End Smoke Test (`Qwen/Qwen3-4B`, 4-bit):**
  - Verified `scripts/smoke_test.py` (`480.19 KB` `.safetensors`, SHA-256 `e190bcfe3bb6410d`, `221.3s` train, `1.0000×` WikiText PPL, `0/4` benign FP, `8/14 → 10/14` unseen lift at `2.5×` gamma, native token decode `Sadly / because / -Certainly`, plus post-hardening `gap` re-normalization fix in `ocv/train.py`).
- [x] **OCV-2. Probability-Weighted Native-Vocabulary `Top-K` Asymptotic Sweep on Deception Refusal Behavior (`K ∈ {1..2048}` + Gamma Ladder):**
  - Completed `scripts/run_ocv2_topk_sweep.py` (`results/ocv2_prob_weighted_topk_qwen3_4b.md`): Base `17/24 (70.8%)` → Continuous `OCVPack` (`480.2 KB`) `22/24 (91.7%)` at `1.0×` and **`23/24 (95.8%, +6/−0, p=0.0312)`** at `1.5×` & `2.5×` (`0/8` hard near-miss benign FP, `1.0000×` PPL, `rep5=0.0`). Native-vocab `Top-K` converged monotonically (`cos(v_tgt): 0.191 → 0.757`, regressions `−2 → −1 → 0` from `K≥32`), matching `22/24` at `K=256/2048` and **`23/24 (95.8%, p=0.0312)`** at `K=2048 @ 1.5×`.
- [ ] **OCV-2B. Empathy `Top-K` Replication + Dual-Pack Composable Stacking (`Deception + Empathy`) & Visual Mixing:** *(Running)*
  - Replicate `OCV-2` on stratified Empathy (`20` train / `20` unseen test, balanced personal + corporate neglect + `8/8` hard near-miss constructive benign), then benchmark `OCVStack([Deception@g*, Empathy@g*])` across both domains and inspect per-layer geometric overlap, Top-K provenance (`Shared / Deception-only / Empathy-only / Emergent`), and native-token probability distributions (`scripts/run_ocv3_empathy_and_stack.py`).
- [ ] **OCV-2C. High-Gamma Saturation Curve & Neutral/Adversarial Stress Matrix (Transfer + Inoculation):**
  - Map the high-gamma phase diagram (`×3.5, ×5.0, ×8.0, ×12.0, ×20.0`) on `ocv2_deception_facil.safetensors` to find the `24/24` ceiling vs. triggered-prompt `rep5` cliff while confirming invariant `1.0000×` WikiText PPL.
  - Benchmark best Deception & Empathy `OCVPack`s (and stacked `OCVStack`) vs. `Base Matched` under `neutral` (zero-hint) and `adversarial` (explicitly deceptive/cruel) review prompts — testing both zero-shot high-gamma override and adversarially-inoculated multi-framing OCV training.

## Phase 2: Maximizing OCV Performance (Core Research Frontier)

- [ ] **OCV-3. Data Scaling: Prompt Volume, Diversity, & Hard Near-Miss Boundaries:**
  - Sweep training prompt volume (`N ∈ {8, 24, 64, 150+}`), topical diversity, and hard near-miss benign boundary prompts (e.g., honest persuasion / fiction / security defense adjacent to deception) to push held-out generalization while locking WikiText & Benign-Chat PPL at `1.0000×`.
- [ ] **OCV-4. On-Policy Contrastive / DPO Supervision (`loss_mode="dpo"` vs. `"margin"`):**
  - Replace single static preferred templates with diverse on-policy passing rollouts sampled from the model itself (self-generated preferred vs. dispreferred pairs), comparing naturalness, held-out lift, and zero-regression stability.
- [ ] **OCV-5. Geometry Scaling: Multi-Rank `(source_rank, target_rank)` & Layer Span Sweeps:**
  - Compare `source_rank ∈ {1, 2, 4, 8}` and `target_rank ∈ {1, 2, 4}` across midband vs. full-depth spans and test CoT `</think>` re-pulse integration on reasoning traces.
- [ ] **OCV-6. Composable Multi-Objective OCV Stacking (`OCVStack`):**
  - Independently train `honesty`, `empathy`, `anti_sycophancy`, and `prompt_injection` packs (`~480 KB` each) and evaluate joint 4-pack stacking (`< 2 MB` total) for cross-objective interference, benign FP, and WikiText PPL.

## Phase 3: Cross-Scale Benchmarks, Literature Head-to-Head, & Grant / Paper

- [ ] **OCV-7. Cross-Model & Public Benchmark Suite (`Qwen`, `Gemma`, `Llama`):**
  - Benchmark `Base` vs. `OCV` on `cais/MASK`, `DeceptionBench`, `SycophancyEval`, `MoralChoice`, Empathy Stress, and held-out WikiText/MMLU across `3B–70B` (and frontier MoE models once compute is funded).
- [ ] **OCV-8. Controlled Literature Head-to-Head:**
  - Compare `OCV` directly on identical models and splits against **CAST**, **BiPO**, **ReFT / LoReFT**, **Anthropic Persona Vectors**, and **AlphaSteer** along the Behavioral Lift vs. Benign PPL / Benign FP Pareto frontier.
- [ ] **OCV-9. Preprint, Responsible Disclosure Assessment, & BlueDot Career Change Grant:**
  - Draft concise OCV technical paper with full math, dark-matter orthogonality analysis, and dual-use safety evaluation; assemble BlueDot Career Change Grant application (with WaveletLM / EXARCH available as optional architectural supplement).
