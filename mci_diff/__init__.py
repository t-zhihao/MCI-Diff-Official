"""Reproduction package for MCI-Diff: Diffusion with a Linguistic Compass."""

from __future__ import annotations

import importlib
from typing import Any

from .constants import (
    BIOMARKER_PHYSIOLOGICAL_BOUNDS,
    BIOMARKER_UNITS,
    FREESURFER_BIOMARKERS,
    INT_TO_LABEL,
    LABEL_TO_INT,
    NUM_BIOMARKERS,
    NUM_TIMEPOINTS,
    PAPER_DEMOGRAPHICS,
    TIMEPOINTS_MONTHS,
    TIMEPOINT_TO_INDEX,
    CleaningConfig,
    PatientRecord,
    PreprocessConfig,
    VisitRecord,
)

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Data layer
    "ADNICohortAdapter": ("mci_diff.data.interfaces", "ADNICohortAdapter"),
    "AIBLCohortAdapter": ("mci_diff.data.interfaces", "AIBLCohortAdapter"),
    "BaseCohortAdapter": ("mci_diff.data.interfaces", "BaseCohortAdapter"),
    "PreextractedFeatureAdapter": ("mci_diff.data.interfaces", "PreextractedFeatureAdapter"),
    "FreeSurferParser": ("mci_diff.data.interfaces", "FreeSurferParser"),
    "NeuroimagingPreprocessor": ("mci_diff.data.interfaces", "NeuroimagingPreprocessor"),
    "CohortCleaner": ("mci_diff.data.cleaning", "CohortCleaner"),
    "create_standard_splits": ("mci_diff.data.cleaning", "create_standard_splits"),
    "SyntheticCohortGenerator": ("mci_diff.data.synthetic", "SyntheticCohortGenerator"),
    "SyntheticConfig": ("mci_diff.data.synthetic", "SyntheticConfig"),
    "FeatureCacheIO": ("mci_diff.data.dataset", "FeatureCacheIO"),
    "LongitudinalMCIDataset": ("mci_diff.data.dataset", "LongitudinalMCIDataset"),
    "SMRIVolumeDataset": ("mci_diff.data.dataset", "SMRIVolumeDataset"),
    "collate_longitudinal_batch": ("mci_diff.data.dataset", "collate_longitudinal_batch"),
    # Neural models & Stage 1
    "HFCNFeatureExtractor": ("mci_diff.models.hfcn", "HFCNFeatureExtractor"),
    "CrossSectionalClassifier": ("mci_diff.models.classifier", "CrossSectionalClassifier"),
    "HFCNPlusClassifier": ("mci_diff.models.classifier", "HFCNPlusClassifier"),
    "compute_classification_metrics": ("mci_diff.models.classifier", "compute_classification_metrics"),
    "ConditionalTransformerDenoiser": ("mci_diff.models.diffusion", "ConditionalTransformerDenoiser"),
    "GaussianDiffusion": ("mci_diff.models.diffusion", "GaussianDiffusion"),
    "ProgressiveTrainingConfig": ("mci_diff.models.progressive_trainer", "ProgressiveTrainingConfig"),
    "ProgressiveMultiTaskTrainer": ("mci_diff.models.progressive_trainer", "ProgressiveMultiTaskTrainer"),
    # Stage 2 Linguistic Compass & Algorithm 2
    "FeatureQuantizationAdapter": ("mci_diff.compass.adapter", "FeatureQuantizationAdapter"),
    "CompassDatasetBuilder": ("mci_diff.compass.backends", "CompassDatasetBuilder"),
    "LocalSurrogateCompass": ("mci_diff.compass.backends", "LocalSurrogateCompass"),
    "HuggingFaceLoRACompass": ("mci_diff.compass.backends", "HuggingFaceLoRACompass"),
    "OpenAICompatibleCompass": ("mci_diff.compass.backends", "OpenAICompatibleCompass"),
    "create_compass_backend": ("mci_diff.compass.backends", "create_compass_backend"),
    "SamplingConfig": ("mci_diff.compass.sampler", "SamplingConfig"),
    "SamplingOutput": ("mci_diff.compass.sampler", "SamplingOutput"),
    "LLMGuidedAutoregressiveSampler": ("mci_diff.compass.sampler", "LLMGuidedAutoregressiveSampler"),
}

__all__ = [
    "__version__",
    "TIMEPOINTS_MONTHS",
    "NUM_TIMEPOINTS",
    "TIMEPOINT_TO_INDEX",
    "FREESURFER_BIOMARKERS",
    "NUM_BIOMARKERS",
    "BIOMARKER_UNITS",
    "BIOMARKER_PHYSIOLOGICAL_BOUNDS",
    "LABEL_TO_INT",
    "INT_TO_LABEL",
    "PAPER_DEMOGRAPHICS",
    "VisitRecord",
    "PatientRecord",
    "CleaningConfig",
    "PreprocessConfig",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
