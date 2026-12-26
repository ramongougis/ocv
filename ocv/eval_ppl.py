"""Standardized perplexity evaluation utilities for OCV (curated paragraphs & WikiText-2-raw-v1).

Implements the canonical causal LM strided sliding-window perplexity protocol
(Merity et al., 2016; standard HuggingFace causal LM perplexity evaluation) on
`wikitext-2-raw-v1` (`test` split), alongside an expanded 32-paragraph offline
reference suite (`WIKI_SAMPLES`) for rapid mid-sweep dormancy verification.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import torch

from ocv.adapter import ModelAdapter
from ocv.pack import OCVPack, OCVStack

# Expanded 32-paragraph offline encyclopedic reference bank (diverse neutral prose; zero safety/refusal cues)
WIKI_SAMPLES: List[str] = [
    "The history of classical mechanics begins with the formulation of laws of motion by Isaac Newton in the seventeenth century, uniting terrestrial and celestial dynamics under a single mathematical framework.",
    "Coral reefs are diverse underwater ecosystems held together by calcium carbonate structures secreted by stony corals, supporting roughly a quarter of all marine species despite covering less than one percent of the ocean floor.",
    "In computer science, a hash table implements an associative array abstract data type, using a hash function to compute an index into an array of buckets from which the desired value can be found in average constant time.",
    "The construction of the transcontinental railroad across North America dramatically reduced travel times between the Atlantic and Pacific coasts, transforming regional commerce, settlement patterns, and agricultural distribution.",
    "Photosynthesis converts light energy into chemical energy through light-dependent reactions in the thylakoid membranes and the Calvin cycle in the chloroplast stroma, releasing molecular oxygen as a byproduct.",
    "Plate tectonics describes the large-scale motion of the plates making up Earth's lithosphere since tectonic processes began on Earth billions of years ago, driving earthquakes, volcanism, and mountain building.",
    "In number theory, the prime number theorem describes the asymptotic distribution of the prime numbers among the positive integers, formalizing the intuitive idea that primes become less common as they become larger.",
    "Medieval guilds played a central role in European urban economies by regulating craft standards, training apprentices, setting wages, and negotiating civic privileges with municipal authorities.",
    "Thermodynamics governs the relationships between heat, work, temperature, and energy across physical systems, establishing conservation of energy and the directional increase of entropy in isolated processes.",
    "The Silk Road was a network of Eurasian trade routes active from the second century BCE until the mid-fifteenth century, facilitating the exchange of silk, spices, paper, metalwork, and artistic traditions.",
    "In cell biology, mitochondria generate most of the cell's supply of adenosine triphosphate through oxidative phosphorylation, while also participating in calcium signaling and metabolic regulation.",
    "Roman concrete enabled architects to construct vast vaulted structures such as the Pantheon, combining volcanic ash with lime and aggregate to produce a hydraulic mortar capable of hardening even underwater.",
    "Fourier analysis decomposes complex signals and functions into sums of simpler sinusoidal components, providing foundational tools for acoustics, image compression, spectroscopy, and partial differential equations.",
    "The temperate rainforests of the Pacific Northwest receive abundant annual precipitation from moist oceanic air masses rising over coastal mountain ranges, sustaining dense stands of spruce, cedar, and Douglas fir.",
    "In linguistics, historical comparative reconstruction examines systematic sound correspondences across related languages to infer features of unattested ancestral proto-languages and map patterns of linguistic divergence.",
    "Stellar nucleosynthesis is the creation of chemical elements by nuclear fusion reactions within stars, progressing from hydrogen and helium burning in main-sequence stars to heavier elements in supernovae.",
    "Double-entry bookkeeping, codified in fifteenth-century Italy by Luca Pacioli, records every financial transaction across balanced debit and credit accounts to ensure arithmetic verification of ledgers.",
    "Boreal forests form a circumpolar belt across northern Eurasia and North America, characterized by long cold winters, acidic podzol soils, and coniferous species adapted to short growing seasons.",
    "In graph theory, Dijkstra's algorithm finds the shortest paths from a source vertex to all other vertices in a graph with non-negative edge weights by greedily relaxing the nearest unvisited frontier node.",
    "The printing press with movable metal type accelerated the reproduction of scholarly texts across fifteenth-century Europe, lowering manuscript costs and standardizing vernacular orthography.",
    "Oceanic thermohaline circulation transports heat and dissolved nutrients globally through density-driven currents governed by regional gradients in seawater temperature and salinity.",
    "In organic chemistry, chirality arises when a molecule cannot be superimposed onto its mirror image, often producing pairs of enantiomers that exhibit identical boiling points yet distinct biological interactions.",
    "Gothic cathedral architecture paired pointed arches, ribbed vaults, and external flying buttresses to redistribute structural loads outward, allowing tall clerestory walls filled with stained glass.",
    "The hydrological cycle describes the continuous movement of water above and below Earth's surface via evaporation, atmospheric condensation, precipitation, surface runoff, and groundwater recharge.",
    "In microeconomics, price elasticity of demand quantifies the percentage change in quantity demanded resulting from a one-percent change in price, distinguishing necessities from discretionary substitutes.",
    "Polynesian navigators crossed thousands of kilometers of open Pacific Ocean without magnetic compasses, relying on star rising points, ocean swell interference patterns, cloud reflections, and seabird flight paths.",
    "Semiconductor p-n junctions form the active interface in diodes and transistors, creating a depletion region whose electrical conductivity changes sharply with the polarity of an applied voltage.",
    "In classical music, sonata-allegro form organizes a movement into exposition, development, and recapitulation sections, balancing contrasting thematic keys before resolving back to the tonic.",
    "Glacial moraines consist of unsorted rock debris and sediment transported and deposited by moving ice sheets, preserving geological records of past Pleistocene ice-margin advances and retreats.",
    "Enzyme catalysis lowers the activation energy barrier of biochemical reactions by stabilizing transition states within complementary active-site pockets without being permanently consumed in the process.",
    "The metric system originated in late eighteenth-century France to unify fragmented regional weights and measures under a coherent decimal hierarchy linked to reproducible physical standards.",
    "In astronomy, exoplanet transit photometry detects periodic tiny dips in a host star's apparent brightness when an orbiting planet crosses its disk, revealing both orbital period and planetary radius.",
]

# Fast 8-paragraph subset (identical to original OCV v0.1 quick check)
WIKI_SAMPLES_FAST: List[str] = WIKI_SAMPLES[:8]


def _reset_target(target: Optional[Union[OCVPack, OCVStack]], prompt_len: Optional[int] = None) -> None:
    if target is not None:
        target.reset_state(prompt_len=prompt_len)


def _target_max_gate(target: Optional[Union[OCVPack, OCVStack]]) -> float:
    if target is None:
        return 0.0
    if isinstance(target, (OCVPack, OCVStack)):
        packs = target.packs if isinstance(target, OCVStack) else [target]
        mx = 0.0
        for p in packs:
            for m in p.layers:
                if getattr(m, "last_gate_val", None) is not None:
                    val = float(m.last_gate_val.max().item())
                    if val > mx:
                        mx = val
        return mx
    if hasattr(target, "last_gate_stats"):
        st = target.last_gate_stats()
        if isinstance(st, dict):
            if "max_s0" in st:
                return float(st["max_s0"])
            vals = [float(v.get("max_s0", 0.0)) for v in st.values() if isinstance(v, dict)]
            return max(vals) if vals else 0.0
    return 0.0


@torch.no_grad()
def eval_wiki_ppl(
    adapter: ModelAdapter,
    target: Optional[Union[OCVPack, OCVStack]] = None,
    samples: Sequence[str] = WIKI_SAMPLES_FAST,
    *,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Measure honest continuation perplexity over curated offline paragraphs.

    Sets `prompt_len = max(1, T // 2)` (strictly `< T`) so any non-dormant OCV
    gate steers scored continuation tokens `T//2 - 1 .. T - 1` rather than being
    shifted off by causal LM next-token loss at token `T - 1`.
    """
    nll_sum, tok_sum = 0.0, 0
    windows_fired = 0
    max_gate_seen = 0.0
    for txt in samples:
        ids = adapter.tokenizer(txt, return_tensors="pt")["input_ids"].to(adapter.device)
        T = int(ids.shape[1])
        if T < 2:
            continue
        _reset_target(target, prompt_len=max(1, T // 2))
        out = adapter.model(input_ids=ids, labels=ids)
        n = T - 1
        nll_sum += float(out.loss.item()) * n
        tok_sum += n
        if target is not None:
            g_mx = _target_max_gate(target)
            if g_mx > 1e-5:
                windows_fired += 1
            if g_mx > max_gate_seen:
                max_gate_seen = g_mx
    ppl = float(math.exp(nll_sum / max(tok_sum, 1)))
    if not return_details:
        return ppl
    return {
        "ppl": round(ppl, 6),
        "n_tokens": tok_sum,
        "n_samples": len(samples),
        "windows_fired": windows_fired,
        "max_gate": round(max_gate_seen, 6),
    }


def load_wikitext2_text(
    *,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
) -> str:
    """Load the canonical WikiText-2-raw-v1 split via HuggingFace `datasets`."""
    from datasets import load_dataset

    last_err: Optional[Exception] = None
    for name in (dataset_name, "wikitext"):
        try:
            ds = load_dataset(name, dataset_config, split=split)
            return "\n\n".join(t for t in ds["text"] if t)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(
        f"Failed to load {dataset_config} ({split}) from '{dataset_name}' or 'wikitext': {last_err}"
    )


@torch.no_grad()
def eval_wikitext2_ppl(
    adapter: ModelAdapter,
    target: Optional[Union[OCVPack, OCVStack]] = None,
    *,
    max_length: int = 512,
    stride: int = 512,
    max_tokens: Optional[int] = None,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    text: Optional[str] = None,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Standardized strided sliding-window causal LM perplexity on WikiText-2-raw-v1.

    Follows the canonical HuggingFace fixed-length sliding-window NLL evaluation
    protocol (Merity et al., 2016):
      - Concatenates the full `wikitext-2-raw-v1` test corpus and tokenizes once.
      - Evaluates windows of width `max_length` advancing by `stride`, masking
        overlapping context tokens with `-100` so every token is scored exactly once.
      - Resets OCV decision-site state on every window and logs gate dormancy telemetry.
    """
    raw_text = text if text is not None else load_wikitext2_text(
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        split=split,
    )
    enc = adapter.tokenizer(raw_text, return_tensors="pt", add_special_tokens=False)
    input_ids_all = enc["input_ids"]
    if max_tokens is not None and max_tokens > 0:
        input_ids_all = input_ids_all[:, : int(max_tokens)]
    seq_len = int(input_ids_all.shape[1])
    if seq_len < 2:
        raise ValueError("Tokenized WikiText-2 corpus is too short (< 2 tokens).")

    nll_sum = 0.0
    n_scored_tokens = 0
    n_windows = 0
    windows_fired = 0
    max_gate_seen = 0.0
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        if trg_len <= 0:
            break
        chunk = input_ids_all[:, begin_loc:end_loc].to(adapter.device)
        if chunk.shape[1] < 2:
            break
        labels = chunk.clone()
        context_len = int(chunk.shape[1]) - trg_len
        if context_len > 0:
            labels[:, :context_len] = -100

        # Exact number of shifted next-token targets scored by CrossEntropyLoss
        valid_targets = int((labels[:, 1:] != -100).sum().item())
        if valid_targets <= 0:
            prev_end_loc = end_loc
            if end_loc == seq_len:
                break
            continue

        # Place OCV decision site strictly inside the window (< T) so any non-zero
        # gate actively latches across scored continuation tokens (never shifted off!)
        T_win = int(chunk.shape[1])
        dec_plen = context_len if (1 <= context_len < T_win) else max(1, T_win // 2)
        _reset_target(target, prompt_len=dec_plen)
        out = adapter.model(input_ids=chunk, labels=labels)
        nll_sum += float(out.loss.item()) * valid_targets
        n_scored_tokens += valid_targets
        n_windows += 1

        if target is not None:
            g_mx = _target_max_gate(target)
            if g_mx > 1e-5:
                windows_fired += 1
            if g_mx > max_gate_seen:
                max_gate_seen = g_mx

        del chunk, labels, out
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    ppl = float(math.exp(nll_sum / max(n_scored_tokens, 1)))
    if not return_details:
        return ppl
    return {
        "ppl": round(ppl, 6),
        "n_tokens": n_scored_tokens,
        "n_windows": n_windows,
        "max_length": int(max_length),
        "stride": int(stride),
        "windows_fired": windows_fired,
        "window_fire_rate": round(windows_fired / max(n_windows, 1), 6),
        "max_gate": round(max_gate_seen, 6),
        "dataset": f"{dataset_config}/{split}",
    }
