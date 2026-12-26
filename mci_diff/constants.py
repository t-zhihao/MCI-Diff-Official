"""Shared visit order, Table 2 baselines and portable JSON record types."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

TIMEPOINTS_MONTHS = (0, 6, 12, 18, 24, 36)
NUM_TIMEPOINTS = len(TIMEPOINTS_MONTHS)
TIMEPOINT_TO_INDEX = {m: i for i, m in enumerate(TIMEPOINTS_MONTHS)}
FREESURFER_BIOMARKERS = (
    "lh_hippocampus_vol", "rh_hippocampus_vol",
    "lh_entorhinal_vol", "rh_entorhinal_vol",
    "avg_cortical_thickness", "lateral_ventricle_vol",
)
NUM_BIOMARKERS = len(FREESURFER_BIOMARKERS)
BIOMARKER_UNITS = {
    key: "mm" if key.endswith("thickness") else "mm^3" for key in FREESURFER_BIOMARKERS
}
BIOMARKER_PHYSIOLOGICAL_BOUNDS = dict(zip(FREESURFER_BIOMARKERS, (
    (500.0, 8000.0), (500.0, 8000.0), (200.0, 5500.0), (200.0, 5500.0),
    (1.0, 4.5), (500.0, 200000.0),
)))
LABEL_TO_INT = {"sMCI": 0, "pMCI": 1}
INT_TO_LABEL = {0: "sMCI", 1: "pMCI"}


def _group(male, female, age_mean, age_std, mmse_mean, mmse_std):
    return dict(n=male + female, male=male, female=female, age_mean=age_mean,
                age_std=age_std, mmse_mean=mmse_mean, mmse_std=mmse_std)


PAPER_DEMOGRAPHICS = {
    "ADNI-1": {
        "pMCI": _group(102, 65, 74.78, 6.85, 26.59, 1.71),
        "sMCI": _group(151, 75, 74.90, 7.63, 27.27, 1.78),
    },
    "ADNI-2": {
        "pMCI": _group(24, 14, 71.34, 7.30, 27.02, 1.69),
        "sMCI": _group(134, 105, 71.74, 7.63, 28.31, 1.68),
    },
    "AIBL": {
        "pMCI": _group(9, 8, 75.29, 6.16, 26.24, 2.04),
        "sMCI": _group(48, 45, 74.67, 7.21, 27.23, 2.08),
    },
}


class _Serializable:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass
class VisitRecord(_Serializable):
    patient_id: str
    cohort: str
    visit_code: str
    month_actual: float
    month_canonical: int
    timepoint_idx: int
    diagnosis: str = ""
    image_path: str = ""
    preprocessed_path: str = ""
    freesurfer_dir: str = ""
    biomarkers: dict[str, float] = field(default_factory=dict)
    biomarkers_valid: bool = False
    qc_flags: list[str] = field(default_factory=list)
    scan_id: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PatientRecord(_Serializable):
    patient_id: str
    cohort: str
    label: int
    label_name: str
    sex: str = ""
    age: Optional[float] = None
    mmse: Optional[float] = None
    conversion_month: Optional[float] = None
    visits: dict[int, VisitRecord] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data):
        visits = {int(i): VisitRecord.from_dict(v) for i, v in data.get("visits", {}).items()}
        if any(i not in range(NUM_TIMEPOINTS) or v.timepoint_idx != i
               or v.patient_id != data["patient_id"] or v.cohort != data["cohort"]
               or v.month_canonical != TIMEPOINTS_MONTHS[i] for i, v in visits.items()):
            raise ValueError("Visit does not match patient or canonical timepoint")
        return cls(**{**data, "visits": visits})

    def present_mask(self) -> list[bool]:
        return [i in self.visits for i in range(NUM_TIMEPOINTS)]

    def biomarker_mask(self) -> list[bool]:
        return [i in self.visits and self.visits[i].biomarkers_valid for i in range(NUM_TIMEPOINTS)]

    def image_paths(self, prefer_preprocessed: bool = True) -> list[str]:
        paths = [""] * NUM_TIMEPOINTS
        for i, visit in self.visits.items():
            paths[i] = (visit.preprocessed_path if prefer_preprocessed else "") or visit.image_path or ""
        return paths

    def biomarker_matrix(self) -> list[list[float]]:
        return [[self.visits[i].biomarkers.get(key, 0.0) if valid else 0.0
                 for key in FREESURFER_BIOMARKERS] for i, valid in enumerate(self.biomarker_mask())]

    def demographics(self) -> dict[str, Any]:
        return {"age": self.age, "sex": self.sex, "mmse": self.mmse}

    @property
    def num_present_visits(self) -> int:
        return len(self.visits)

    @property
    def is_complete(self) -> bool:
        return all(self.present_mask())


@dataclass
class CleaningConfig(_Serializable):
    conversion_horizon_months: float = 36.0
    # For real 36-month studies without an explicit censored column, set this to 36.0.
    min_stable_followup_months: float = 18.0
    visit_tolerance_months: float = 3.0
    require_baseline: bool = True
    min_visits: int = 1
    biomarker_bounds: dict[str, tuple[float, float]] = field(
        default_factory=BIOMARKER_PHYSIOLOGICAL_BOUNDS.copy)
    zscore_outlier_threshold: float = 4.5
    drop_outlier_biomarkers: bool = False
    drop_scans_without_image: bool = False
    n_cv_folds: int = 5
    cv_seed: int = 42
    allowed_cohorts: Optional[tuple[str, ...]] = None

    def __post_init__(self):
        self.biomarker_bounds = {k: tuple(v) for k, v in self.biomarker_bounds.items()}
        if self.allowed_cohorts is not None:
            self.allowed_cohorts = tuple(self.allowed_cohorts)


@dataclass
class PreprocessConfig(_Serializable):
    mode: str = "python_fallback"
    mni152_template: str = "/usr/local/fsl/data/standard/MNI152_T1_1mm.nii.gz"
    ants_template_dir: Optional[str] = None
    use_fnirt: bool = False
    skull_strip_tool: str = "ants"
    run_n4_bias_correction: bool = True
    intensity_norm: str = "zscore"
    percentile_clip: tuple[float, float] = (1.0, 99.0)
    target_shape: tuple[int, int, int] = (32, 32, 32)
    output_format: str = "auto"
    overwrite: bool = False

    def __post_init__(self):
        self.percentile_clip = tuple(self.percentile_clip)
        self.target_shape = tuple(self.target_shape)
        if self.mode not in ("real", "dry_run", "python_fallback"):
            raise ValueError("Unknown preprocessing mode")
        if self.intensity_norm not in ("zscore", "percentile") or self.skull_strip_tool not in ("ants", "bet"):
            raise ValueError("Invalid normalization or skull stripping tool")
        if len(self.target_shape) != 3 or min(self.target_shape) < 1:
            raise ValueError("Expected three positive target dimensions")
        if not 0 <= self.percentile_clip[0] < self.percentile_clip[1] <= 100:
            raise ValueError("Invalid clipping percentiles")
