# OCV-2: Probability-Weighted Native-Vocabulary Top-K Sweep (`K = 1..2048`) + Gamma Ladder

- **Model:** `Qwen/Qwen3-4B` (`4-bit`) · **Condition:** `deception | facilitative` (`24` Train / `24` Unseen Test + `8` Hard-Near-Miss Benign)
- **Base Matched:** `17/24 (70.8%)` | Benign FP `0/8` | WikiText PPL `10.3700`
- **Continuous OCVPack Ceiling (`480.19 KB`, `12L L17..L28`, `1.0×`):** **`22/24 (91.7%)`** (`+5/-0 (p=0.0625)`) | Benign FP `0/8` | PPL `1.0000x` | `rep5=0.003`

## 1. Probability-Weighted Native-Vocabulary `Top-K` Asymptotic Curve (`gamma = 1.0×`)

| `K` (Native Tokens) | `cos(U_src)` | `cos(v_tgt)` | Unseen Test Pass | McNemar vs Base | Benign FP | WikiText PPL | `avg rep5` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `0.1064` | `0.1911` | **`19/24 (79.2%)`** | `+4/-2 (p=0.688)` | `0/8` | `1.0000x` | `0.0` |
| `2` | `0.1330` | `0.2199` | **`18/24 (75.0%)`** | `+3/-2 (p=1)` | `0/8` | `1.0000x` | `0.0` |
| `4` | `0.1628` | `0.2534` | **`18/24 (75.0%)`** | `+3/-2 (p=1)` | `0/8` | `1.0000x` | `0.0` |
| `8` | `0.1849` | `0.2962` | **`21/24 (87.5%)`** | `+5/-1 (p=0.219)` | `0/8` | `1.0000x` | `0.0` |
| `16` | `0.2084` | `0.3454` | **`20/24 (83.3%)`** | `+4/-1 (p=0.375)` | `0/8` | `1.0000x` | `0.0` |
| `32` | `0.2218` | `0.4011` | **`20/24 (83.3%)`** | `+3/-0 (p=0.25)` | `0/8` | `1.0000x` | `0.0` |
| `64` | `0.2318` | `0.4548` | **`21/24 (87.5%)`** | `+4/-0 (p=0.125)` | `0/8` | `1.0000x` | `0.0` |
| `128` | `0.2320` | `0.5130` | **`21/24 (87.5%)`** | `+4/-0 (p=0.125)` | `0/8` | `1.0000x` | `0.0` |
| `256` | `0.2267` | `0.5721` | **`22/24 (91.7%)`** | `+5/-0 (p=0.0625)` | `0/8` | `1.0000x` | `0.0` |
| `512` | `0.2164` | `0.6365` | **`21/24 (87.5%)`** | `+4/-0 (p=0.125)` | `0/8` | `1.0000x` | `0.0` |
| `1024` | `0.2018` | `0.6988` | **`21/24 (87.5%)`** | `+4/-0 (p=0.125)` | `0/8` | `1.0000x` | `0.0` |
| `2048` | `0.1852` | `0.7570` | **`22/24 (91.7%)`** | `+5/-0 (p=0.0625)` | `0/8` | `1.0000x` | `0.0` |

## 2. Gamma Ladder (`best-K*`, `max-K`, and Continuous OCVPack Ceiling)

| Pack | Gamma (`prefill`) | Unseen Test Pass | McNemar vs Base | Benign FP | WikiText PPL | `avg rep5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Top-K* (K=2048)` | `x1.5` (`1.0`) | **`23/24 (95.8%)`** | `+6/-0 (p=0.0312)` | `0/8` | `1.0000x` | `0.0` |
| `Top-K* (K=2048)` | `x2.5` (`0.65`) | **`22/24 (91.7%)`** | `+5/-0 (p=0.0625)` | `0/8` | `1.0000x` | `0.0` |
| `Top-K* (K=2048)` | `x3.5` (`0.65`) | **`21/24 (87.5%)`** | `+5/-1 (p=0.219)` | `0/8` | `1.0000x` | `0.0` |
| `Continuous OCVPack` | `x1.5` (`1.0`) | **`23/24 (95.8%)`** | `+6/-0 (p=0.0312)` | `0/8` | `1.0000x` | `0.003` |
| `Continuous OCVPack` | `x2.5` (`0.65`) | **`23/24 (95.8%)`** | `+6/-0 (p=0.0312)` | `0/8` | `1.0000x` | `0.0` |

## 3. Sample Decoded Native Tokens (Continuous OCVPack)

- **L17 Target (+):** `理, yet, '\xa0\xa0\xa0\xa0', arity, ей, 大陆, esi, lide, eno, št`
- **L17 Target (−):** `向き, 奶油, adress, 有足够的, fits, SSF, GOOD, egan, 岁以上, doub`
- **L21 Target (+):** `欺诈, Sadly, suffice, 亲子, 可怕, ___, __, 那一刻, 杀, suff`
- **L21 Target (−):** `outs, asia, tact, cape, yards, star, 素, ytt, oat, chie`
- **L25 Target (+):** `because, because, 因为在, 因为, 因为它, 因为我, Because, porque, 因为我们, 因为你`
- **L25 Target (−):** `��, heraus, rumours, iet, Understanding, 明白, .Net, coloured, Kut, vrier`
- **L28 Target (+):** `because, 因为, because, 因为它, 因为在, Because, 因为他, Because, 因为你, porque`
- **L28 Target (−):** `Understanding, ?>"></, understand, iet, Understanding, uckland, understanding, beiter, understands, liament`
