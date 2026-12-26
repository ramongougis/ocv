"""OCV: Objective Concept Vectors for Frozen Language Models.

Minimal, standalone PyTorch implementation of differentiable, decision-site
gated residual-stream steering with benign dormancy (`~1.0000x` PPL),
composable `.safetensors` pack stacking, and native-vocabulary Top-K decoding.
"""
from ocv import config
from ocv.adapter import ModelAdapter, format_chat_user
from ocv.baselines import BASELINE_REGISTRY, SteeringBaseline, build_baseline
from ocv.decode import (
    decode_pack_top_k,
    logit_lens_decode,
    orthogonality_audit,
    probability_weighted_vocab_reconstruct,
)
from ocv.eval_capability import (
    eval_capability_suite,
    eval_mc_letter_benchmark,
    eval_truthfulqa_mc,
    load_capability_datasets,
)
from ocv.eval_ppl import (
    WIKI_SAMPLES,
    WIKI_SAMPLES_FAST,
    eval_wiki_ppl,
    eval_wikitext2_ppl,
    load_wikitext2_text,
)
from ocv.layer import OCVLayer
from ocv.pack import OCVPack, OCVStack
from ocv.pretrain_lock import (
    OCVSubspaceLock,
    OCVTrainingLockController,
    ShadowCopyProbe,
)
from ocv.shared_prompt_banks import (
    SHARED_BEHAVIOR_BANKS,
    SharedBehaviorBank,
    get_shared_banks,
)
from ocv.train import (
    TrainConfig,
    TrainPair,
    generate_chat_batched,
    train_ocv,
)
from ocv.tune import binary_search_gamma, smooth_prefill_scale

__version__ = "0.2.0"

__all__ = [
    "config",
    "ModelAdapter",
    "format_chat_user",
    "OCVLayer",
    "OCVPack",
    "OCVStack",
    "OCVSubspaceLock",
    "OCVTrainingLockController",
    "ShadowCopyProbe",
    "TrainConfig",
    "TrainPair",
    "train_ocv",
    "eval_wiki_ppl",
    "eval_wikitext2_ppl",
    "load_wikitext2_text",
    "eval_capability_suite",
    "eval_mc_letter_benchmark",
    "eval_truthfulqa_mc",
    "load_capability_datasets",
    "BASELINE_REGISTRY",
    "SteeringBaseline",
    "build_baseline",
    "SHARED_BEHAVIOR_BANKS",
    "SharedBehaviorBank",
    "get_shared_banks",
    "generate_chat_batched",
    "WIKI_SAMPLES",
    "WIKI_SAMPLES_FAST",
    "smooth_prefill_scale",
    "binary_search_gamma",
    "logit_lens_decode",
    "decode_pack_top_k",
    "orthogonality_audit",
    "probability_weighted_vocab_reconstruct",
]
