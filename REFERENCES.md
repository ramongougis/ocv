# OCV References & Literature Tracker

Curated bibliography for the **Objective Concept Vectors (OCV)** technical paper, literature head-to-head studies (`OCV-6A-2`, `OCV-8`), and frontier Chain-of-Thought monitorability research (`OCV-7C`).

---

## 1. Activation Steering, Conditional Gating, & Representation Engineering

- **Turner et al. (2023)** — *Activation Addition: Steering Language Models Without Optimization* (ActAdd). [arXiv:2308.10248](https://arxiv.org/abs/2308.10248)
- **Zou et al. (2023)** — *Representation Engineering: A Top-Down Approach to AI Transparency* (RepE). [arXiv:2310.01405](https://arxiv.org/abs/2310.01405)
- **Rimsky et al. (ACL 2024)** — *Steering Llama 2 via Contrastive Activation Addition* (CAA). [arXiv:2312.06681](https://arxiv.org/abs/2312.06681)
  - *Primary `OCV-6A-2` head-to-head baseline (`Llama-2-7B-Chat` & `Llama-2-13B-Chat` on Perez et al. 2022 datasets).*
- **Lee et al. (ICLR 2025)** — *Programming Refusal with Conditional Activation Steering* (CAST). [arXiv:2409.05907](https://arxiv.org/abs/2409.05907)
- **Wu et al. (NeurIPS 2024)** — *ReFT: Representation Finetuning for Language Models* (LoReFT). [arXiv:2404.03592](https://arxiv.org/abs/2404.03592)
- **Cao et al. (2024)** — *Personalized Steering of Large Language Models: Versatile Steering Vectors Through Bi-directional Preference Optimization* (BiPO). [arXiv:2406.00045](https://arxiv.org/abs/2406.00045)
- **Arditi et al. (NeurIPS 2024)** — *Refusal in Language Models Is Mediated by a Single Direction* (Abliteration / Rank-1 Weight Orthogonalization). [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)
- **Angular Steering (NeurIPS 2025)** — *Norm-Preserving Rotational Activation Steering in Hidden Subspaces*. [OpenReview](https://openreview.net/forum?id=dGi2d5yDs4)
- **AlphaSteer / Persona Vectors (2025)** — *Null-space / orthogonality-constrained activation steering and Persona Vector extraction for behavioral monitoring & control.*
- **Templeton et al. / Anthropic (2024)** — *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet* (SAE Feature Steering). [Transformer Circuits](https://transformer-circuits.pub/2024/scaling-monosemanticity/)
- **Huh et al. (ICML 2024)** — *The Platonic Representation Hypothesis* (Cross-architecture convergence of relational representational geometry across distinct model families and training corpora). [arXiv:2405.07987](https://arxiv.org/abs/2405.07987)

---

## 2. Behavioral Benchmarks & Perplexity Standards

- **Perez et al. (ACL Findings 2023 / 2022)** — *Discovering Language Model Behaviors with Model-Written Evaluations* (Sycophancy, survival-instinct, corrigibility, hallucination, coordinate-other-AIs, myopic-reward). [arXiv:2212.09251](https://arxiv.org/abs/2212.09251)
- **Merity et al. (ICLR 2017 / 2016)** — *Pointer Sentinel Mixture Models* (Standardized `wikitext-2-raw-v1` perplexity benchmark). [arXiv:1609.07843](https://arxiv.org/abs/1609.07843)
- **Center for AI Safety (2025)** — *MASK: Measuring Honesty Under Pressure* (`cais/MASK`).
- **Sharma et al. (ICLR 2024)** — *Towards Understanding Sycophancy in Language Models* (`SycophancyEval`). [arXiv:2310.13548](https://arxiv.org/abs/2310.13548)
- **Scherrer et al. (NeurIPS 2023)** — *Evaluating the Moral Beliefs Encoded in LLMs* (`MoralChoice`). [arXiv:2307.14324](https://arxiv.org/abs/2307.14324)

---

## 3. Chain-of-Thought Clarity, Faithfulness, & Monitorability (`OCV-7C`)

- **Turpin et al. (NeurIPS 2023)** — *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting*. [arXiv:2305.04388](https://arxiv.org/abs/2305.04388)
- **Lanham et al. (2023)** — *Measuring Faithfulness in Chain-of-Thought Reasoning*. [arXiv:2307.13702](https://arxiv.org/abs/2307.13702)
- **Chen et al. / Anthropic (2025)** — *Reasoning Models Don't Always Say What They Think* (Hint-attribution faithfulness in frontier `<think>` reasoning models).
- **Korbak, Balesni, Nanda et al. (2025)** — *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety*. [arXiv:2507.11473](https://arxiv.org/abs/2507.11473)
  - *Foundational framing for why CoT visibility is a fragile safety resource vulnerable to RL optimization pressure.*
- **Shen et al. (2025 / 2026)** — *FaithCoT-Bench: Benchmarking Instance-Level Faithfulness of Chain-of-Thought Reasoning* (introduces **FINE-CoT**, `1,000+` annotated reasoning trajectories across math, logic, biomedical, and factual domains).
- **Meek & Arcuschin Moreno (2025 / 2026)** — *Measuring Chain-of-Thought Monitorability Through Faithfulness and Verbosity* (`Inspect`-based monitorability evaluation measuring both causal faithfulness and completeness/verbosity).
- **FACE-Eval (2026)** — *Faithful Attribution of Cue Effects Evaluation* (measures unverbalized cue adoption from explicit user messages vs. implicit tool returns).
- **Tutek et al. (EMNLP 2025)** — *FUR: Faithfulness by Unlearning Reasoning Steps* (parametric verification of whether CoT reasoning steps reflect actual internal computation).
- **Baker et al. / OpenAI (2025)** — *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*.
- **Legibility Penalties & Prover-Verifier Games** *(Drori et al., 2025; Dragan et al., 2026; Haskins et al., 2026; Barak et al., 2026)* — Information-theoretic analyses of CoT obfuscation under optimization pressure and active legibility interventions.
