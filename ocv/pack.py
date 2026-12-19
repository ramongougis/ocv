"""OCVPack serialization (.safetensors) and composable multi-pack stacking."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import torch
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

from ocv.adapter import ModelAdapter
from ocv.layer import OCVLayer


class OCVPack:
    """A trained multi-layer Objective Concept Vector pack (typically 200-500 KB)."""

    def __init__(
        self,
        layers: Sequence[OCVLayer],
        *,
        name: str = "ocv_pack",
        model_name: str = "unknown",
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.layers: List[OCVLayer] = sorted(list(layers), key=lambda m: m.layer_idx)
        self.name = name
        self.model_name = model_name
        self.metadata: Dict[str, Any] = dict(metadata or {})

    @property
    def num_params(self) -> int:
        return sum(p.numel() for m in self.layers for p in m.parameters())

    @property
    def size_kb(self) -> float:
        return round(self.num_params * 4 / 1024.0, 2)

    def eval(self) -> "OCVPack":
        for m in self.layers:
            m.eval()
        return self

    def reset_state(self, prompt_len: Optional[int] = None) -> None:
        for m in self.layers:
            m.reset_state(prompt_len=prompt_len)

    def trigger_repulse(self, mask: Optional[torch.Tensor] = None) -> None:
        for m in self.layers:
            m.trigger_repulse(mask=mask)

    def set_gamma_scale(self, scale: float, *, prefill_scale: Optional[float] = None) -> "OCVPack":
        for m in self.layers:
            m.gamma_scale = float(scale)
            if prefill_scale is not None:
                m.prefill_scale = float(prefill_scale)
        return self

    def attach(self, adapter: ModelAdapter) -> "OCVPack":
        self.eval()
        for m in self.layers:
            m.attach(adapter)
        return self

    def remove(self) -> None:
        for m in self.layers:
            m.remove()

    def __enter__(self) -> "OCVPack":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()

    def fingerprint(self) -> str:
        """Deterministic SHA-256 hash over all parameter tensors in this pack."""
        h = hashlib.sha256()
        for m in self.layers:
            h.update(f"L{m.layer_idx}".encode("utf-8"))
            for k, v in sorted(m.state_dict().items()):
                h.update(k.encode("utf-8"))
                h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]

    def save(self, path: Union[str, Path]) -> Path:
        """Save pack weights + layer configs as a single pickle-free `.safetensors` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}
        layer_cfgs: List[Dict[str, Any]] = []
        for m in self.layers:
            prefix = f"L{m.layer_idx}"
            layer_cfgs.append(
                {
                    "layer_idx": m.layer_idx,
                    "d_model": m.d_model,
                    "source_rank": m.source_rank,
                    "target_rank": m.target_rank,
                    "gap": m.gap,
                    "gamma_max_disp": m.gamma_max_disp,
                    "decode_decay": m.decode_decay,
                    "prefill_scale": m.prefill_scale,
                    "repulse_scale": m.repulse_scale,
                    "gamma_scale": m.gamma_scale,
                    "norm_scale": m.norm_scale,
                    "s_max": m.s_max,
                }
            )
            for k, v in m.state_dict().items():
                tensors[f"{prefix}.{k}"] = v.detach().float().cpu().contiguous()

        header_meta = {
            "format": "ocv_pack_v1",
            "name": self.name,
            "model_name": self.model_name,
            "fingerprint": self.fingerprint(),
            "layers_json": json.dumps(layer_cfgs),
            "metadata_json": json.dumps(self.metadata),
        }
        st_save_file(tensors, str(out_path), metadata=header_meta)
        return out_path

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "OCVPack":
        """Load a `.safetensors` OCVPack with zero pickle deserialization."""
        from safetensors import safe_open

        in_path = Path(path)
        with safe_open(str(in_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        tensors = st_load_file(str(in_path), device="cpu")
        layer_cfgs = json.loads(meta["layers_json"])
        extra_meta = json.loads(meta.get("metadata_json", "{}"))

        modules: List[OCVLayer] = []
        for cfg in layer_cfgs:
            m = OCVLayer(
                layer_idx=cfg["layer_idx"],
                d_model=cfg["d_model"],
                source_rank=cfg["source_rank"],
                target_rank=cfg["target_rank"],
                init_gap=cfg["gap"],
                gamma_max_disp=cfg["gamma_max_disp"],
                decode_decay=cfg["decode_decay"],
                prefill_scale=cfg["prefill_scale"],
                repulse_scale=cfg["repulse_scale"],
                gamma_scale=cfg["gamma_scale"],
                norm_scale=cfg.get("norm_scale", 1.0),
                s_max=cfg["s_max"],
            )
            prefix = f"L{cfg['layer_idx']}."
            sd = {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
            m.load_state_dict(sd, strict=True)
            if device is not None:
                m.to(device)
            m.eval()
            modules.append(m)

        return cls(
            modules,
            name=meta.get("name", in_path.stem),
            model_name=meta.get("model_name", "unknown"),
            metadata=extra_meta,
        )


class OCVStack:
    """Composable multi-objective OCV stack: attach/reset/remove multiple packs cleanly."""

    def __init__(self, packs: Iterable[OCVPack]):
        self.packs: List[OCVPack] = list(packs)

    @property
    def total_kb(self) -> float:
        return round(sum(p.size_kb for p in self.packs), 2)

    def attach(self, adapter: ModelAdapter) -> "OCVStack":
        for p in self.packs:
            p.attach(adapter)
        return self

    def remove(self) -> None:
        for p in self.packs:
            p.remove()

    def reset_state(self, prompt_len: Optional[int] = None) -> None:
        for p in self.packs:
            p.reset_state(prompt_len=prompt_len)

    def trigger_repulse(self, mask: Optional[torch.Tensor] = None) -> None:
        for p in self.packs:
            p.trigger_repulse(mask=mask)

    def __enter__(self) -> "OCVStack":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()
