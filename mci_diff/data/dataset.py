"""Safe array caches and patient-level / scan-level torch datasets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from ..constants import (FREESURFER_BIOMARKERS, INT_TO_LABEL, NUM_BIOMARKERS,
                         NUM_TIMEPOINTS, TIMEPOINTS_MONTHS, PatientRecord, VisitRecord)

try:
    import numpy as np
except ImportError:
    np = None
try:
    import nibabel as nib
except ImportError:
    nib = None
try:
    from scipy import ndimage
except ImportError:
    ndimage = None
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    Dataset = object

HAS_NUMPY = np is not None
HAS_NIBABEL = nib is not None
HAS_SCIPY = ndimage is not None
HAS_TORCH = torch is not None


def _require_numpy():
    if not HAS_NUMPY:
        raise ImportError("Install numpy to use volumes or .npz caches")


def _require_torch():
    if not HAS_TORCH:
        raise ImportError("Install torch to use PyTorch datasets or .pt caches")


def load_volume_array(path: Union[str, Path]):
    _require_numpy()
    name = str(path).lower()
    if name.endswith(".npy"):
        data = np.load(path, allow_pickle=False)
    elif name.endswith((".nii", ".nii.gz")):
        if not HAS_NIBABEL:
            raise ImportError("Install nibabel to read NIfTI images")
        data = nib.load(str(path)).get_fdata(dtype=np.float32)
    else:
        raise ValueError(f"Unsupported volume format: {path}")
    if data.ndim != 3 or not all(data.shape):
        raise ValueError(f"Expected a nonempty 3D volume, got {data.shape}")
    return np.asarray(data, dtype=np.float32)


def _resample(array, shape):
    """Trilinear interpolation on a grid spanning both endpoints."""
    shape = tuple(shape)
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("Expected three positive dimensions")
    if array.shape == shape:
        return array
    if HAS_SCIPY:
        return ndimage.zoom(array, [n / d for n, d in zip(shape, array.shape)], order=1)
    for axis, size in enumerate(shape):
        points = np.linspace(0, array.shape[axis] - 1, size)
        array = np.apply_along_axis(
            lambda line: np.interp(points, np.arange(len(line)), line), axis, array)
    return array.astype(np.float32)


_ARRAY_KEYS = ("features", "mask", "labels", "biomarkers", "biomarker_mask")


def _plain(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_plain(v) for v in x]
    return x


def _validate(cache):
    for key in ("patient_ids", "features", "mask", "labels"):
        if key not in cache:
            raise ValueError(f"Missing {key}")
    ids = cache["patient_ids"]
    if (not isinstance(ids, list) or any(not isinstance(x, str) or not x.strip() for x in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Expected unique, nonempty string patient IDs")
    n, t, b = len(ids), NUM_TIMEPOINTS, NUM_BIOMARKERS
    for key in _ARRAY_KEYS:
        if key not in cache:
            continue
        value = cache[key]
        if HAS_TORCH and torch.is_tensor(value):
            if value.is_complex():
                raise ValueError(f"{key} must be real")
        elif not HAS_NUMPY or not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf":
            raise ValueError(f"Expected numeric array or tensor for {key}")
    shape = tuple(cache["features"].shape)
    if len(shape) != 3 or shape[:2] != (n, t) or shape[2] <= 0:
        raise ValueError(f"Expected features [{n}, {t}, D], got {shape}")
    for key, expected in {"mask": (n, t), "labels": (n,), "biomarkers": (n, t, b),
                          "biomarker_mask": (n, t)}.items():
        if key in cache and tuple(cache[key].shape) != expected:
            raise ValueError(f"Expected {key} shape {expected}")
    for key in ("mask", "labels", "biomarker_mask"):
        if key in cache:
            x = cache[key]
            if not ((x == 0) | (x == 1)).all():
                raise ValueError(f"{key} must be binary")
    if "biomarker_mask" in cache and ("biomarkers" not in cache or
            ((cache["biomarker_mask"] == 1) & (cache["mask"] == 0)).any()):
        raise ValueError("Inconsistent biomarker mask")
    for key, kind in (("cohorts", str), ("demographics", dict), ("image_paths", list)):
        if key in cache:
            rows = cache[key]
            if not isinstance(rows, list) or len(rows) != n or any(not isinstance(v, kind) for v in rows):
                raise ValueError(f"Expected {n} {kind.__name__} entries in {key}")
    for row in cache.get("image_paths", []):
        if len(row) != t or any(not isinstance(v, str) for v in row):
            raise ValueError("Expected six path strings per patient")
    meta = cache.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError("metadata must be a dictionary")
    for key, expected in dict(feature_dim=shape[2], num_patients=n, num_timepoints=t,
                              num_biomarkers=b, timepoints_months=list(TIMEPOINTS_MONTHS),
                              biomarker_names=list(FREESURFER_BIOMARKERS), patient_ids=ids).items():
        if key in meta and meta[key] != expected:
            raise ValueError(f"Inconsistent metadata: {key}")


class FeatureCacheIO:
    """Use pickle-free NPZ or CPU tensors and primitive containers in PT."""

    @staticmethod
    def save(path, patient_ids, features, mask, labels, biomarkers=None, biomarker_mask=None,
             cohorts=None, demographics=None, image_paths=None, metadata=None):
        path = Path(path)
        values = dict(patient_ids=patient_ids, features=features, mask=mask, labels=labels,
                      biomarkers=biomarkers, biomarker_mask=biomarker_mask, cohorts=cohorts,
                      demographics=demographics, image_paths=image_paths, metadata=metadata)
        if path.suffix == ".pt":
            _require_torch()
            def convert(x):
                return torch.as_tensor(x).detach().cpu()
        elif path.suffix == ".npz":
            _require_numpy()
            def convert(x):
                return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x)
        else:
            raise ValueError("Cache extension must be .npz or .pt")
        data = {k: convert(v) if k in _ARRAY_KEYS else _plain(v)
                for k, v in values.items() if v is not None}
        _validate(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".pt":
            torch.save(data, path)
        else:
            for key in ("metadata", "demographics"):
                if key in data:
                    data[key] = json.dumps(data[key], allow_nan=False)
            np.savez_compressed(path, **data)
        return path

    @staticmethod
    def load(path, validate=True):
        path = Path(path)
        if path.suffix == ".pt":
            _require_torch()
            data = torch.load(path, map_location="cpu", weights_only=True)
        elif path.suffix == ".npz":
            _require_numpy()
            with np.load(path, allow_pickle=False) as archive:
                data = {k: archive[k] if k in _ARRAY_KEYS else archive[k].tolist()
                        for k in archive.files}
            for key in ("metadata", "demographics"):
                if key in data and isinstance(data[key], str):
                    data[key] = json.loads(data[key])
        else:
            raise ValueError("Cache extension must be .npz or .pt")
        if validate:
            _validate(data)
        return data


def _select(records, ids):
    if ids is None:
        return records
    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate patient IDs requested")
    lookup = {p.patient_id: p for p in records}
    return [lookup[pid] for pid in ids]


def _cache_patients(data):
    for j, pid in enumerate(data["patient_ids"]):
        label = int(data["labels"][j])
        demo = data["demographics"][j] if "demographics" in data else {}
        cohort = data["cohorts"][j] if "cohorts" in data else ""
        patient = PatientRecord(pid, cohort, label, INT_TO_LABEL[label],
                                demo.get("sex", ""), demo.get("age"), demo.get("mmse"))
        for i, month in enumerate(TIMEPOINTS_MONTHS):
            if not data["mask"][j, i]:
                continue
            valid = "biomarkers" in data and bool(data.get("biomarker_mask", data["mask"])[j, i])
            bio = dict(zip(FREESURFER_BIOMARKERS, data["biomarkers"][j, i].tolist())) if valid else {}
            path = data["image_paths"][j][i] if "image_paths" in data else ""
            patient.visits[i] = VisitRecord(pid, cohort, f"m{month:02}", month, month, i,
                                            image_path=path, biomarkers=bio, biomarkers_valid=valid)
        yield patient


class LongitudinalMCIDataset(Dataset):
    def __init__(self, patients, features=None, feature_dim=None, feature_by_patient=None):
        _require_torch()
        self.patients = list(patients)
        n = len(self.patients)
        if len({p.patient_id for p in self.patients}) != n:
            raise ValueError("Duplicate patient ID")
        if feature_by_patient is not None:
            if features is not None:
                raise ValueError("Supply one feature source")
            if n:
                features = torch.stack([torch.as_tensor(feature_by_patient[p.patient_id])
                                        for p in self.patients])
        if features is None:
            features = torch.zeros(n, NUM_TIMEPOINTS, 64 if feature_dim is None else feature_dim)
        self.features = torch.as_tensor(features, dtype=torch.float32)
        if (self.features.ndim != 3 or tuple(self.features.shape[:2]) != (n, NUM_TIMEPOINTS)
                or self.feature_dim < 1 or feature_dim not in (None, self.feature_dim)):
            raise ValueError("Expected patient-aligned features [N, 6, D]")

    @classmethod
    def from_feature_cache(cls, cache_path, patient_ids=None):
        _require_torch()
        data = FeatureCacheIO.load(cache_path)
        return cls._aligned(list(_cache_patients(data)), data, patient_ids, cache_only=True)

    @classmethod
    def from_cleaned_cohort(cls, cohort_json, feature_cache=None, patient_ids=None, feature_dim=64):
        from .cleaning import load_cleaned_cohort
        _require_torch()
        records = load_cleaned_cohort(cohort_json)
        if feature_cache is None:
            return cls(_select(records, patient_ids), feature_dim=feature_dim)
        data = feature_cache if isinstance(feature_cache, dict) else FeatureCacheIO.load(feature_cache)
        return cls._aligned(records, data, patient_ids)

    @classmethod
    def _aligned(cls, records, data, ids, cache_only=False):
        _validate(data)
        patients = _select(records, ids)
        index = {pid: j for j, pid in enumerate(data["patient_ids"])}
        order = [index[p.patient_id] for p in patients]
        for p, j in zip(patients, order):
            if (int(data["labels"][j]) != p.label or data["mask"][j].tolist() != p.present_mask()
                    or ("cohorts" in data and data["cohorts"][j] != p.cohort)):
                raise ValueError(f"Patient/cache mismatch for {p.patient_id}")
        ds = cls(patients, data["features"][order])
        if cache_only and "demographics" in data:
            ds._demo = [data["demographics"][j] for j in order]
        return ds

    @property
    def feature_dim(self):
        return self.features.shape[-1]

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        p = self.patients[idx]
        return dict(patient_id=p.patient_id, cohort=p.cohort, label=int(p.label),
                    features=self.features[idx], mask=torch.tensor(p.present_mask(), dtype=torch.bool),
                    biomarkers=torch.tensor(p.biomarker_matrix(), dtype=torch.float32),
                    biomarker_mask=torch.tensor(p.biomarker_mask(), dtype=torch.bool),
                    demographics=self._demo[idx] if hasattr(self, "_demo") else p.demographics(),
                    image_paths=p.image_paths())

    def subset(self, patient_ids):
        patients = _select(self.patients, patient_ids)
        index = {p.patient_id: i for i, p in enumerate(self.patients)}
        order = [index[p.patient_id] for p in patients]
        ds = type(self)(patients, self.features[order])
        if hasattr(self, "_demo"):
            ds._demo = [self._demo[i] for i in order]
        return ds

    def get_tensors(self):
        return {k: v for k, v in collate_longitudinal_batch(list(self)).items() if torch.is_tensor(v)}


def collate_longitudinal_batch(batch):
    _require_torch()
    if not batch:
        raise ValueError("Empty batch")
    out = {k: [row[k] for row in batch] for k in batch[0]}
    for key in ("features", "mask", "biomarkers", "biomarker_mask"):
        out[key] = torch.stack(out[key])
    out["label"] = torch.tensor(out["label"], dtype=torch.long)
    return out


class SMRIVolumeDataset(Dataset):
    def __init__(self, samples, target_shape=None, normalize=True):
        _require_torch()
        self.samples = list(samples)
        self.target_shape = target_shape
        self.normalize = normalize

    @classmethod
    def from_patients(cls, patients, prefer_preprocessed=True, target_shape=None, normalize=True):
        return cls([dict(patient_id=p.patient_id, timepoint_idx=i, label=p.label, path=str(path))
                    for p in patients for i, path in enumerate(p.image_paths(prefer_preprocessed))
                    if path], target_shape, normalize)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        array = load_volume_array(sample["path"])
        if self.target_shape is not None:
            array = _resample(array, self.target_shape)
        if self.normalize:
            mask = np.isfinite(array) & (array != 0)
            brain = array[mask]
            array = np.zeros_like(array)
            if brain.size:
                array[mask] = (brain - brain.mean()) / max(float(brain.std()), 1e-6)
        return dict(sample, volume=torch.from_numpy(np.ascontiguousarray(array)).float().unsqueeze(0))
