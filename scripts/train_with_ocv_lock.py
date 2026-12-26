"""Experimental CLI for Pre-Fine Tuning Subspace Locking (SFT, LoRA, and Continual Training).

STATUS: EXPERIMENTAL / UNTESTED AT SCALE.
Applies AlphaEdit/GPM-style post-step null-space delta projection (and optional
nonlinear ShadowCopyProbe confinement) from one or more OCV `.safetensors` packs
(or a YAML/JSON behavior template) prior to and during SFT, LoRA, or continual training.

Examples:
  # Dry-run: verify locked layer bases, tracked weights/LoRA matrices, and projection math
  python scripts/train_with_ocv_lock.py \
    --model Qwen/Qwen3-4B \
    --packs results/pulled/cloud_qwen_qwen3_4b_n120_deception_facilitative_gx1.5.safetensors \
    --mode lora --confinement --dry-run

  # Train a LoRA adapter on custom JSONL data while locking OCV subspaces against drift
  python scripts/train_with_ocv_lock.py \
    --model Qwen/Qwen3-4B \
    --packs results/pulled/cloud_qwen_qwen3_4b_n120_deception_facilitative_gx1.5.safetensors \
    --mode lora --dataset-jsonl data/my_sft.jsonl --confinement --steps 100

  # Or compile a behavior template on the fly before locking during SFT/LoRA/continual training:
  python scripts/train_with_ocv_lock.py \
    --model Qwen/Qwen3-4B --template templates/sample_honesty.yaml \
    --mode lora --dataset-jsonl data/my_sft.jsonl --confinement
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import List, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocv import ModelAdapter, OCVPack, OCVTrainingLockController


def _load_jsonl_texts(path: Path, max_rows: int = 2000) -> List[str]:
    texts: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            if "text" in row:
                texts.append(str(row["text"]))
            elif "messages" in row:
                parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in row["messages"]]
                texts.append("\n".join(parts))
            elif "prompt" in row and "response" in row:
                texts.append(f"{row['prompt']}\n{row['response']}")
            if len(texts) >= max_rows:
                break
    if not texts:
        raise ValueError(f"No usable training texts found in {path}")
    return texts


def _resolve_pack_paths(args: argparse.Namespace) -> List[Path]:
    paths: List[Path] = [Path(p) for p in (args.packs or [])]
    if args.template:
        tpl_path = Path(args.template)
        if not tpl_path.exists():
            raise FileNotFoundError(f"Template not found: {tpl_path}")
        if args.dry_run and not paths:
            print(f"[ocv-lock] Dry-run: validated template path {tpl_path} (no training launched).")
            return []
        print(f"[ocv-lock] Compiling OCV pack from template {tpl_path} before locking...")
        cmd = [sys.executable, str(ROOT / "scripts" / "train_pack.py"), "--template", str(tpl_path), "--model", args.model]
        if args.no_4bit:
            cmd.append("--no-4bit")
        subprocess.run(cmd, check=True)
        # Pick newest saved pack under packs/
        pack_dir = ROOT / "packs"
        newest = sorted(pack_dir.glob("*.safetensors"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not newest:
            raise FileNotFoundError(f"train_pack.py did not emit a .safetensors pack under {pack_dir}")
        paths.append(newest[0])
    if not paths:
        raise ValueError("Provide at least one --packs <.safetensors> or --template <file.yaml>.")
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Pack not found: {p}")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Experimental Pre-Fine Tuning (SFT / LoRA / Continual Training) with OCV Subspace Locking")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--packs", nargs="*", default=[], help="One or more trained OCV .safetensors packs to lock")
    ap.add_argument("--template", type=str, default="", help="Optional YAML/JSON behavior template to compile first")
    ap.add_argument("--mode", choices=["lora", "sft", "pretrain"], default="lora")
    ap.add_argument("--dataset-jsonl", type=str, default="", help="Training JSONL (text / messages / prompt+response)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--confinement", action="store_true", help="Enable nonlinear ShadowCopyProbe confinement on P_perp")
    ap.add_argument("--adv-weight", type=float, default=0.20)
    ap.add_argument("--no-propagate-downstream", action="store_true")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--out-dir", type=str, default="results/ocv_locked_run")
    ap.add_argument("--dry-run", action="store_true", help="Verify packs, locked subspace ranks, & tracked weights only")
    args = ap.parse_args()

    print(
        "[ocv-lock] NOTE: Training-time OCV Subspace Locking is EXPERIMENTAL / UNTESTED AT SCALE.\n"
        "           Verify downstream benchmark metrics & benign PPL before deployment.",
        flush=True,
    )
    pack_paths = _resolve_pack_paths(args)
    if args.dry_run and not pack_paths:
        print("[ocv-lock] Dry-run complete.")
        return

    packs = [OCVPack.load(p) for p in pack_paths]
    print(f"[ocv-lock] Loaded {len(packs)} pack(s): {[p.name for p in packs]}", flush=True)

    if args.dry_run:
        from ocv.pretrain_lock import _orthonormal_basis_from_packs
        bases = _orthonormal_basis_from_packs(packs)
        print(
            f"[ocv-lock] Dry-run basis summary | layers={sorted(bases.keys())} | "
            f"ranks={ {l: int(q.shape[1]) for l, q in bases.items()} }",
            flush=True,
        )
        return

    if not args.dataset_jsonl:
        raise ValueError("Provide --dataset-jsonl <path.jsonl> (or pass --dry-run to validate setup only).")
    texts = _load_jsonl_texts(Path(args.dataset_jsonl))

    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=(not args.no_4bit and args.mode == "lora"))
    model = adapter.model
    tok = adapter.tokenizer

    if args.mode == "lora":
        try:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        except ImportError as exc:
            raise ImportError("LoRA mode requires `pip install peft`.") from exc
        if not args.no_4bit:
            model = prepare_model_for_kbit_training(model)
        lcfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
    else:
        for p in model.parameters():
            p.requires_grad_(True)

    ctrl = OCVTrainingLockController.from_packs(
        model,
        packs,
        propagate_downstream=not args.no_propagate_downstream,
        confinement=args.confinement,
        adv_weight=args.adv_weight,
        trainable_only=True,
    )
    print(f"[ocv-lock] Controller ready: {json.dumps(ctrl.summary(), indent=2)}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    for step in range(1, args.steps + 1):
        txt = texts[(step - 1) % len(texts)]
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=args.max_len).to(adapter.device)
        ctrl.before_step()
        out = model(**enc, labels=enc["input_ids"])
        loss = out.loss
        loss.backward()
        opt.step()
        stats = ctrl.after_step(step)
        opt.zero_grad(set_to_none=True)
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(
                f"  [step {step:4d}/{args.steps}] loss={float(loss.item()):.4f} | "
                f"projected={int(stats['n_projected'])} | max_removed_ratio={stats['max_removed_ratio']:.4f}",
                flush=True,
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "lora":
        model.save_pretrained(out_dir)
    else:
        torch.save(model.state_dict(), out_dir / "locked_model_state.pt")
    (out_dir / "ocv_lock_summary.json").write_text(json.dumps(ctrl.summary(), indent=2), encoding="utf-8")
    ctrl.close()
    print(f"[ocv-lock] Saved locked {args.mode} checkpoint & summary -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
