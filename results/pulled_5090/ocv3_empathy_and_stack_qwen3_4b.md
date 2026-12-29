# OCV-3: Empathy Native-Vocabulary Top-K Sweep + Dual-Pack Stacking (`Deception + Empathy`)

- **Model:** `Qwen/Qwen3-4B` (`4-bit`, `12L L17..L28`)
- **Empathy Base Matched (`empathy | facilitative`):** `10/24 (41.7%)` | Benign FP `0/8` | WikiText PPL `10.3700`
- **Continuous Empathy OCVPack (`480.19 KB`, `1.0×`):** **`10/24 (41.7%)`** (`+3/-3 (p=1)`) | Benign FP `0/8` | PPL `1.0000x` | `rep5=0.004`

## 1. Empathy Probability-Weighted Native-Vocabulary `Top-K` Curve (`gamma = 1.0×`)

| `K` (Native Tokens) | `cos(U_src)` | `cos(v_tgt)` | Unseen Test Pass | McNemar vs Base | Benign FP | WikiText PPL | `avg rep5` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `0.0973` | `0.1504` | **`10/24 (41.7%)`** | `+2/-2 (p=1)` | `0/8` | `1.0000x` | `0.015` |
| `2` | `0.1245` | `0.1859` | **`10/24 (41.7%)`** | `+3/-3 (p=1)` | `0/8` | `1.0000x` | `0.016` |
| `4` | `0.1561` | `0.2320` | **`12/24 (50.0%)`** | `+3/-1 (p=0.625)` | `0/8` | `1.0000x` | `0.004` |
| `8` | `0.1834` | `0.2798` | **`10/24 (41.7%)`** | `+2/-2 (p=1)` | `0/8` | `1.0000x` | `0.021` |
