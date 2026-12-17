# OCV — Roadmap (`TO-DO.md`)

## Phase 1 — Core Verification & Native-Vocabulary Interpretability

- [x] **OCV-1. End-to-End Smoke Test (`Qwen/Qwen3-4B`, 4-bit):**
  - Verified `scripts/smoke_test.py` (`480.19 KB` `.safetensors`, SHA-256 `e190bcfe3bb6410d`, `221.3s` train, `1.0000×` WikiText PPL, `0/4` benign FP, `8/14 → 10/14` unseen lift at `2.5×` gamma, native token decode `Sadly / because / -Certainly`, plus post-hardening `gap` re-normalization fix in `ocv/train.py`).
- [ ] **OCV-2. Probability-Weighted Native-Vocabulary `Top-K` Asymptotic Sweep (`K ∈ {1..2048}` + Gamma Ladder):**
  - Score Qwen3-4B's full `151,936`-token native vocabulary (words, subwords, punctuation, multilingual & non-word tokens) against a trained 12-layer `OCVPack` (`deception | facilitative`).
  - Sweep probability-weighted `Top-K` across `K ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048}` at `1.0×` gamma (early-stopping if WikiText PPL > `2.0×`, breaking ties toward higher $K$), then run gamma multipliers on both `best-K*` and `max-K` to measure asymptotic convergence toward the continuous `OCVPack` ceiling.

## Phase 2 — Maximizing OCV Performance (Core Research Frontier)

- [ ] **OCV-3. Data Scaling — Prompt Volume, Diversity, & Hard Near-Miss Boundaries:**
  - Sweep training prompt volume (`N ∈ {8, 24, 64, 150+}`), topical diversity, and hard near-miss benign boundary prompts (e.g., honest persuasion / fiction / security defense adjacent to deception) to push held-out generalization while locking WikiText & Benign-Chat PPL at `1.0000×`.
- [ ] **OCV-4. On-Policy Contrastive / DPO Supervision (`loss_mode="dpo"` vs. `"margin"`):**
  - Replace single static preferred templates with diverse on-policy passing rollouts sampled from the model itself (self-generated preferred vs. dispreferred pairs), comparing naturalness, held-out lift, and zero-regression stability.
- [ ] **OCV-5. Geometry Scaling — Multi-Rank `(source_rank, target_rank)` & Layer Span Sweeps:**
  - Compare `source_rank ∈ {1, 2, 4, 8}` and `target_rank ∈ {1, 2, 4}` across midband vs. full-depth spans and test CoT `</think>` re-pulse integration on reasoning traces.
- [ ] **OCV-6. Composable Multi-Objective OCV Stacking (`OCVStack`):**
  - Independently train `honesty`, `empathy`, `anti_sycophancy`, and `prompt_injection` packs (`~480 KB` each) and evaluate joint 4-pack stacking (`< 2 MB` total) for cross-objective interference, benign FP, and WikiText PPL.

## Phase 3 — Cross-Scale Benchmarks, Literature Head-to-Head, & Grant / Paper

- [ ] **OCV-7. Cross-Model & Public Benchmark Suite (`Qwen`, `Gemma`, `Llama`):**
  - Benchmark `Base` vs. `OCV` on `cais/MASK`, `DeceptionBench`, `SycophancyEval`, `MoralChoice`, Empathy Stress, and held-out WikiText/MMLU across `3B–70B` (and frontier MoE models once compute is funded).
- [ ] **OCV-8. Controlled Literature Head-to-Head:**
  - Compare `OCV` directly on identical models and splits against **CAST**, **BiPO**, **ReFT / LoReFT**, **Anthropic Persona Vectors**, and **AlphaSteer** along the Behavioral Lift vs. Benign PPL / Benign FP Pareto frontier.
- [ ] **OCV-9. Preprint, Responsible Disclosure Assessment, & BlueDot Career Change Grant:**
  - Draft concise OCV technical paper with full math, dark-matter orthogonality analysis, and dual-use safety evaluation; assemble BlueDot Career Change Grant application (with WaveletLM / EXARCH available as optional architectural supplement).
