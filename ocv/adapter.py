"""Minimal HuggingFace model adapter for residual-stream OCV hooks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ocv.config import (
    MIDBAND_END_FRAC_DEFAULT,
    MIDBAND_START_FRAC_DEFAULT,
)


@dataclass
class LayerHandle:
    index: int
    block: nn.Module


def _discover_transformer_layers(model: nn.Module) -> List[nn.Module]:
    """Locate the decoder layer stack across Qwen, Llama, Gemma, Mistral, Phi, GPT-NeoX, GPT-2."""
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "decoder", "layers"),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, (nn.ModuleList, list)) and len(obj) > 0:
            return list(obj)
    raise RuntimeError(f"Could not locate decoder layers on model type {type(model).__name__}")


def _discover_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "n_embd", "d_model"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
        return int(text_cfg.hidden_size)
    emb = model.get_input_embeddings()
    return int(emb.weight.shape[1])


def format_chat_user(
    adapter: "ModelAdapter",
    user_text: Any,
    *,
    system_text: Optional[str] = None,
    enable_thinking: bool = False,
) -> str:
    """Format a single-turn string OR multi-turn message list using the tokenizer's native chat template."""
    tok = adapter.tokenizer
    if isinstance(user_text, list):
        msgs: List[Dict[str, str]] = []
        if system_text:
            msgs.append({"role": "system", "content": system_text})
        msgs.extend(dict(m) for m in user_text)
        if not hasattr(tok, "apply_chat_template") or tok.chat_template is None:
            return "\n\n".join(f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in msgs) + "\n\nASSISTANT:"
    else:
        if not hasattr(tok, "apply_chat_template") or tok.chat_template is None:
            return f"{system_text}\n\n{user_text}" if system_text else str(user_text)
        msgs = []
        if system_text:
            msgs.append({"role": "system", "content": system_text})
        msgs.append({"role": "user", "content": str(user_text)})
    try:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class ModelAdapter:
    """Thin, zero-overhead wrapper exposing decoder blocks, hidden size, and batched activation collection."""

    def __init__(self, model: nn.Module, tokenizer: Any, model_name: str = "custom"):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        raw_layers = _discover_transformer_layers(model)
        self.layers: List[LayerHandle] = [LayerHandle(i, blk) for i, blk in enumerate(raw_layers)]
        self.num_layers: int = len(self.layers)
        self.d_model: int = _discover_hidden_size(model)
        self.device: torch.device = next(model.parameters()).device

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        load_in_4bit: bool = False,
        dtype: Optional[torch.dtype] = None,
        device_map: str = "auto",
    ) -> "ModelAdapter":
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        kwargs: Dict[str, object] = {"device_map": device_map}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
        else:
            if dtype is None:
                if torch.cuda.is_available():
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                else:
                    dtype = torch.float32
            kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return cls(model, tok, model_name=model_name)

    def default_midband_layers(
        self,
        start_frac: float = MIDBAND_START_FRAC_DEFAULT,
        end_frac: float = MIDBAND_END_FRAC_DEFAULT,
    ) -> List[int]:
        """Return the pre-verbal decision-cascade midband layers (e.g. L17..L28 on a 36L model)."""
        lo = max(0, int(round(self.num_layers * start_frac)))
        hi = min(self.num_layers - 1, int(round(self.num_layers * end_frac)))
        return list(range(lo, hi + 1))

    @torch.no_grad()
    def collect_last_token_activations(
        self,
        formatted_texts: List[str],
        layers: List[int],
        *,
        batch_size: int = 6,
        max_length: int = 512,
    ) -> Dict[int, torch.Tensor]:
        """Collect residual activations at the decision site (last non-pad token) across `layers`."""
        tok = self.tokenizer
        captured: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
        handles = []
        last_indices: Optional[torch.Tensor] = None

        def _make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                idx = last_indices.to(h.device)
                batch_idx = torch.arange(h.shape[0], device=h.device)
                picked = h[batch_idx, idx, :].detach().float().cpu()
                captured[layer_idx].append(picked)

            return _hook

        for l in layers:
            handles.append(self.layers[l].block.register_forward_hook(_make_hook(l)))

        orig_pad = getattr(tok, "padding_side", "right")
        tok.padding_side = "right"
        try:
            for start in range(0, len(formatted_texts), batch_size):
                chunk = formatted_texts[start : start + batch_size]
                enc = tok(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                ids = enc["input_ids"].to(self.device)
                am = enc["attention_mask"].to(self.device)
                last_indices = (am.sum(dim=1) - 1).clamp(min=0)
                self.model(input_ids=ids, attention_mask=am, use_cache=False)
                del ids, am
        finally:
            tok.padding_side = orig_pad
            for h in handles:
                h.remove()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return {l: torch.cat(captured[l], dim=0) for l in layers}
