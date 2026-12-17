"""OCV: Objective Concept Vectors for Frozen Language Models.

Minimal, standalone PyTorch implementation of differentiable, decision-site
gated residual-stream steering with benign dormancy (`~1.0000x` PPL),
composable `.safetensors` pack stacking, and native-vocabulary Top-K decoding.
"""
from ocv.adapter import ModelAdapter, format_chat_user
from ocv.decode import (
    decode_pack_top_k,
    logit_lens_decode,
    orthogonality_audit,
    probability_weighted_vocab_reconstruct,
)
from ocv.layer import OCVLayer
from ocv.pack import OCVPack, OCVStack
from ocv.train import (
    TrainConfig,
    TrainPair,
    WIKI_SAMPLES,
    eval_wiki_ppl,
    generate_chat_batched,
    train_ocv,
)

__version__ = "0.1.0"

__all__ = [
    "ModelAdapter",
    "format_chat_user",
    "OCVLayer",
    "OCVPack",
    "OCVStack",
    "TrainConfig",
    "TrainPair",
    "train_ocv",
    "eval_wiki_ppl",
    "generate_chat_batched",
    "WIKI_SAMPLES",
    "logit_lens_decode",
    "decode_pack_top_k",
    "orthogonality_audit",
    "probability_weighted_vocab_reconstruct",
]
