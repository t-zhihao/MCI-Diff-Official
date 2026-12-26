"""Public data preparation and loading API for MCI-Diff."""
from __future__ import annotations

from ..constants import CleaningConfig, PatientRecord, PreprocessConfig, VisitRecord
from .cleaning import (
    CohortCleaner, assert_no_patient_leakage, create_standard_splits, load_cleaned_cohort,
    load_splits, normalize_diagnosis, parse_visit_month, save_splits,
    snap_to_canonical_timepoint, verify_no_patient_leakage, write_cleaned_cohort,
)
from .dataset import (
    HAS_NIBABEL, HAS_NUMPY, HAS_SCIPY, HAS_TORCH, FeatureCacheIO, LongitudinalMCIDataset,
    SMRIVolumeDataset, collate_longitudinal_batch, load_volume_array,
)
from .interfaces import (
    ADNICohortAdapter, AIBLCohortAdapter, BaseCohortAdapter, FreeSurferParser,
    NeuroimagingPreprocessor, PreextractedFeatureAdapter,
)
from .synthetic import SyntheticCohortGenerator, SyntheticConfig

__all__ = [
    "HAS_NIBABEL", "HAS_NUMPY", "HAS_SCIPY", "HAS_TORCH",
    "CleaningConfig", "PatientRecord", "PreprocessConfig", "VisitRecord",
    "ADNICohortAdapter", "AIBLCohortAdapter", "BaseCohortAdapter", "FreeSurferParser",
    "NeuroimagingPreprocessor", "PreextractedFeatureAdapter", "CohortCleaner",
    "assert_no_patient_leakage", "create_standard_splits", "load_cleaned_cohort",
    "load_splits", "normalize_diagnosis", "parse_visit_month", "save_splits",
    "snap_to_canonical_timepoint", "verify_no_patient_leakage", "write_cleaned_cohort",
    "SyntheticCohortGenerator", "SyntheticConfig", "FeatureCacheIO", "LongitudinalMCIDataset",
    "SMRIVolumeDataset", "collate_longitudinal_batch", "load_volume_array",
]
