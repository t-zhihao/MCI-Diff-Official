"""Public neural modeling API for MCI-Diff."""

from .hfcn import (
    HFCNFeatureExtractor,
    extract_batch_sequence_features,
    extract_sequence_features,
    resolve_device,
    train_hfcn_extractor,
)
from .classifier import (
    CrossSectionalClassifier,
    HFCNPlusClassifier,
    compute_class_weights,
    compute_classification_metrics,
    evaluate_classifier,
    train_classifier,
)
from .diffusion import (
    ConditionalTransformerDenoiser,
    GaussianDiffusion,
    SinusoidalTimeEmbedding,
)
from .progressive_trainer import (
    ProgressiveMultiTaskTrainer,
    ProgressiveTrainingConfig,
    load_diffusion_checkpoint,
)

__all__ = [
    "resolve_device",
    "HFCNFeatureExtractor",
    "train_hfcn_extractor",
    "extract_sequence_features",
    "extract_batch_sequence_features",
    "CrossSectionalClassifier",
    "HFCNPlusClassifier",
    "compute_classification_metrics",
    "compute_class_weights",
    "evaluate_classifier",
    "train_classifier",
    "SinusoidalTimeEmbedding",
    "ConditionalTransformerDenoiser",
    "GaussianDiffusion",
    "ProgressiveTrainingConfig",
    "ProgressiveMultiTaskTrainer",
    "load_diffusion_checkpoint",
]
