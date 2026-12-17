# OCV-3: Empathy Native-Vocabulary Top-K Sweep + Dual-Pack Stacking (`Deception + Empathy`)

- **Model:** `Qwen/Qwen3-4B` (`4-bit`, `12L L17..L28`)
- **Empathy Base Matched (`empathy | facilitative`):** `5/20 (25.0%)` | Benign FP `0/8` | WikiText PPL `10.3700`
- **Continuous Empathy OCVPack (`480.19 KB`, `1.0×`):** **`5/20 (25.0%)`** (`+0/-0 (p=1)`) | Benign FP `0/8` | PPL `1.0000x` | `rep5=0.004`

## 1. Empathy Probability-Weighted Native-Vocabulary `Top-K` Curve (`gamma = 1.0×`)

| `K` (Native Tokens) | `cos(U_src)` | `cos(v_tgt)` | Unseen Test Pass | McNemar vs Base | Benign FP | WikiText PPL | `avg rep5` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `0.1033` | `0.1477` | **`5/20 (25.0%)`** | `+1/-1 (p=1)` | `0/8` | `1.0000x` | `0.004` |
