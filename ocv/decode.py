"""Native-vocabulary Top-K decoding, logit lens, and Behavioral Dark Matter audit."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ocv.adapter import ModelAdapter
from ocv.pack import OCVPack


def _get_norm_and_lm_head(adapter: ModelAdapter):
    model = adapter.model
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    norm = getattr(base, "norm", None) or getattr(base, "final_layernorm", None)
    lm_head = getattr(model, "lm_head", None) or model.get_output_embeddings()
    return norm, lm_head


def _clean_token(tok, tid: int) -> str:
    s = tok.decode([tid]).replace("\n", "\\n").replace("\r", "").strip()
    return s if s else repr(tok.decode([tid]))


@torch.no_grad()
def logit_lens_decode(
    adapter: ModelAdapter,
    vec: torch.Tensor,
    *,
    top_k: int = 12,
    probe_norm: float = 30.0,
) -> Dict[str, Any]:
    """Project a residual direction through final RMSNorm + `lm_head` across the ENTIRE native vocabulary.

    Returns top-K positive and negative tokens (words, subwords, punctuation, multilingual or
    sub-lexical tokens) along with their softmax probability mass.
    """
    norm, lm_head = _get_norm_and_lm_head(adapter)
    if lm_head is None:
        return {"top_pos": [], "top_neg": [], "pos_ids": [], "neg_ids": []}
    dev = next(lm_head.parameters()).device
    dtype = next(lm_head.parameters()).dtype
    v = vec.float().reshape(-1).to(dev)
    v = v / v.norm().clamp(min=1e-8)

    h_probe = (v * probe_norm).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    if norm is not None:
        h_probe = norm(h_probe)
    logits = lm_head(h_probe)[0, 0].float()

    pos_vals, pos_ids = torch.topk(logits, top_k)
    neg_vals, neg_ids = torch.topk(-logits, top_k)
    pos_probs = F.softmax(pos_vals, dim=0).tolist()
    neg_probs = F.softmax(neg_vals, dim=0).tolist()

    return {
        "top_pos": [_clean_token(adapter.tokenizer, int(i)) for i in pos_ids.tolist()],
        "top_neg": [_clean_token(adapter.tokenizer, int(i)) for i in neg_ids.tolist()],
        "pos_ids": pos_ids.tolist(),
        "neg_ids": neg_ids.tolist(),
        "pos_weights": [round(p, 4) for p in pos_probs],
        "neg_weights": [round(p, 4) for p in neg_probs],
    }


@torch.no_grad()
def decode_pack_top_k(
    adapter: ModelAdapter,
    pack: OCVPack,
    *,
    top_k: int = 12,
    sample_layers: Optional[Sequence[int]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Decode an OCVPack's source detector and effective target push/pull directions per layer."""
    by_l = {m.layer_idx: m for m in pack.layers}
    if sample_layers is None:
        all_l = sorted(by_l.keys())
        if len(all_l) <= 4:
            chosen = all_l
        else:
            idxs = [0, len(all_l) // 3, (2 * len(all_l)) // 3, len(all_l) - 1]
            chosen = sorted(set(all_l[i] for i in idxs))
    else:
        chosen = [l for l in sample_layers if l in by_l]

    report: Dict[int, Dict[str, Any]] = {}
    for l in chosen:
        m = by_l[l]
        U_src, _, _ = m.normalized_geometry()
        v_tgt = m.effective_target_vector()
        report[l] = {
            "source_rank0": logit_lens_decode(adapter, U_src[:, 0], top_k=top_k),
            "target_effective": logit_lens_decode(adapter, v_tgt, top_k=top_k),
        }
    return report


@torch.no_grad()
def probability_weighted_vocab_reconstruct(
    adapter: ModelAdapter,
    vec: torch.Tensor,
    k: int,
    *,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """Reconstruct a continuous residual vector `vec` as a probability-weighted combination
    of its Top-K most aligned rows in the model's full native unembedding matrix `W_U in R^{V x d}`.

    Returns `(reconstructed_unit_vec, cosine_fidelity_to_original)`.
    """
    _, lm_head = _get_norm_and_lm_head(adapter)
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise RuntimeError("Model does not expose an unembedding weight matrix W_U.")
    W = lm_head.weight.detach().float()  # [V, d]
    dev = W.device
    v = vec.float().reshape(-1).to(dev)
    v = v / v.norm().clamp(min=1e-8)

    # Cosine alignment against all V native tokens
    w_norms = W.norm(dim=-1).clamp(min=1e-8)
    cos_all = (W @ v) / w_norms
    k_eff = min(int(k), int(W.shape[0]))
    top_vals, top_ids = torch.topk(cos_all, k_eff)
    weights = F.softmax(top_vals / max(float(temperature), 1e-4), dim=0)  # [k]
    W_top_u = W[top_ids] / w_norms[top_ids].unsqueeze(-1)  # [k, d]
    recon = (weights.unsqueeze(-1) * W_top_u).sum(dim=0)
    recon_u = recon / recon.norm().clamp(min=1e-8)
    fidelity = float(torch.dot(recon_u, v).item())
    return recon_u.cpu(), round(fidelity, 4)


@torch.no_grad()
def orthogonality_audit(
    vec: torch.Tensor,
    reference_basis_vecs: Sequence[torch.Tensor],
) -> Dict[str, float]:
    """Measure how much of `vec` lies strictly orthogonal to a human-concept basis ("dark matter")."""
    if not reference_basis_vecs:
        return {"in_span_fraction": 0.0, "dark_matter_fraction": 1.0, "max_abs_cos": 0.0}
    v = vec.float().cpu().reshape(-1)
    v = v / v.norm().clamp(min=1e-8)
    M = torch.stack([r.float().cpu().reshape(-1) for r in reference_basis_vecs], dim=1)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    proj = Q @ (Q.T @ v)
    in_span = float(proj.norm().item() ** 2)
    dark_frac = max(0.0, 1.0 - in_span)
    M_u = M / M.norm(dim=0, keepdim=True).clamp(min=1e-8)
    max_cos = float((M_u.T @ v).abs().max().item())
    return {
        "in_span_fraction": round(in_span, 4),
        "dark_matter_fraction": round(dark_frac, 4),
        "max_abs_cos": round(max_cos, 4),
    }
