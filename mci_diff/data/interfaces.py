"""Cohort adapters, FreeSurfer text I/O and MRI preprocessing."""
from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any, Optional

from ..constants import FREESURFER_BIOMARKERS, LABEL_TO_INT, PreprocessConfig
from .dataset import (HAS_NIBABEL, HAS_NUMPY, HAS_SCIPY, HAS_TORCH, FeatureCacheIO,
                      _cache_patients, _require_numpy, _resample, load_volume_array,
                      ndimage, nib, np)


def _key(name):
    return re.sub("[^a-z0-9]", "", str(name).lower())


def _lookup(row, *aliases):
    for name in aliases:
        value = row.get(_key(name))
        if value is not None and str(value).strip().lower() not in ("", "na", "n/a", "none", "null"):
            return str(value).strip()
    return ""


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _inline(row):
    values = {_key(k): v for k, v in row.items()}
    aliases = (
        ("Left-Hippocampus", "lh_hippocampus", "left_hippocampus_vol"),
        ("Right-Hippocampus", "rh_hippocampus", "right_hippocampus_vol"),
        ("lh_entorhinal_volume", "lh_entorhinal", "left_entorhinal", "lh_entorhinal_GrayVol"),
        ("rh_entorhinal_volume", "rh_entorhinal", "right_entorhinal", "rh_entorhinal_GrayVol"),
        ("MeanThickness", "cortical_thickness", "mean_cortical_thickness"),
        ("lateral_ventricle_volume", "ventricles", "lateral_ventricles", "lateral_ventricles_vol"),
    )
    result = {}
    for key, names in zip(FREESURFER_BIOMARKERS, aliases):
        value = _lookup(values, key, *names)
        if value:
            try:
                result[key] = float(value)
            except ValueError:
                result[key] = float("nan")
    for key, pair in (("lateral_ventricle_vol", ("Left-Lateral-Ventricle", "Right-Lateral-Ventricle")),
                      ("avg_cortical_thickness", ("lh_MeanThickness", "rh_MeanThickness"))):
        if key not in result:
            try:
                a, b = (float(_lookup(values, k)) for k in pair)
                result[key] = a + b if key.endswith("vol") else (a + b) / 2
            except ValueError:
                pass
    return result


class FreeSurferParser:
    @staticmethod
    def parse_aseg_stats(path):
        structures = {}
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if len(parts) >= 5 and not parts[0].startswith("#"):
                structures[parts[4]] = parts[3]
        return _inline(structures)

    @staticmethod
    def parse_aparc_stats(path, hemi):
        if hemi not in ("lh", "rh"):
            raise ValueError("Use lh or rh")
        result, thickness = {}, []
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if re.match(r"#\s*Measure\s+Cortex,\s*MeanThickness,", line):
                try:
                    result[f"{hemi}_mean_thickness"] = float(line.split(",")[-2])
                except (IndexError, ValueError):
                    pass
            elif line and not line.startswith("#"):
                fields = line.split()
                if len(fields) >= 5:
                    if fields[0].lower() == "entorhinal":
                        try:
                            result[f"{hemi}_entorhinal_vol"] = float(fields[3])
                        except ValueError:
                            result[f"{hemi}_entorhinal_vol"] = float("nan")
                    try:
                        thickness.append(float(fields[4]))
                    except ValueError:
                        pass
        if thickness:
            result.setdefault(f"{hemi}_mean_thickness", fmean(thickness))
        return result

    @classmethod
    def parse_subject_dir(cls, subject_dir):
        root = Path(subject_dir)
        if (root / "stats").is_dir():
            root /= "stats"
        aseg = root / "aseg.stats"
        result = cls.parse_aseg_stats(aseg) if aseg.is_file() else {}
        thickness = []
        for hemi in ("lh", "rh"):
            path = root / f"{hemi}.aparc.stats"
            if path.is_file():
                values = cls.parse_aparc_stats(path, hemi)
                key = f"{hemi}_mean_thickness"
                if key in values:
                    thickness.append(values.pop(key))
                result.update(values)
        if len(thickness) == 2:
            result["avg_cortical_thickness"] = fmean(thickness)
        return result

    @staticmethod
    def parse_csv(csv_path, id_col="patient_id", visit_col="visit_code"):
        result = {}
        for raw in _read_csv(csv_path):
            row = {_key(k): v for k, v in raw.items()}
            pid = _lookup(row, id_col, "PTID", "AIBL_ID", "RID", "subject_id")
            code = _lookup(row, visit_col, "VISCODE2", "VISCODE", "visit", "month")
            if pid:
                values = _inline(raw)
                if raw.get("biomarker") and raw.get("value"):
                    values.update(_inline({raw["biomarker"]: raw["value"]}))
                result.setdefault((pid, code), {}).update(values)
        return result

    @staticmethod
    def write_freesurfer_stats_dir(subject_dir, biomarkers, subject_id="subject"):
        root = Path(subject_dir) / "stats"
        root.mkdir(parents=True, exist_ok=True)
        header = (f"# subjectname {subject_id}\n# subject {subject_id}\n"
                  "# generating_program_version freesurfer-linux-ubuntu22_x86_64-7.4.1\n")
        text = ("# Title Segmentation Statistics\n# generating_program mri_segstats\n" + header
                + "# VoxelVolume_mm3 1.000000\n# NRows 4\n# NTableCols 10\n"
                "# ColHeaders Index SegId NVoxels Volume_mm3 StructName normMean normStdDev normMin normMax normRange\n")
        vent = biomarkers["lateral_ventricle_vol"] / 2
        for i, (seg, name, value) in enumerate((
                (4, "Left-Lateral-Ventricle", vent),
                (17, "Left-Hippocampus", biomarkers["lh_hippocampus_vol"]),
                (43, "Right-Lateral-Ventricle", vent),
                (53, "Right-Hippocampus", biomarkers["rh_hippocampus_vol"])), 1):
            voxels = int(value) if 0 < value < 1e9 else 0
            text += f"{i:3d} {seg:4d} {voxels:8d} {value:12.6f} {name:<28} 85.0 8.0 40 110 70\n"
        (root / "aseg.stats").write_text(text)
        thick = biomarkers["avg_cortical_thickness"]
        for hemi in ("lh", "rh"):
            vol = biomarkers[f"{hemi}_entorhinal_vol"]
            (root / f"{hemi}.aparc.stats").write_text(
                "# Table of FreeSurfer cortical parcellation anatomical statistics\n"
                "# generating_program mris_anatomical_stats\n" + header + f"# hemi {hemi}\n"
                f"# Measure Cortex, MeanThickness, Mean Thickness, {thick:.8f}, mm\n"
                "# NRows 1\n# NTableCols 10\n"
                "# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd MeanCurv GausCurv FoldInd CurvInd\n"
                f"entorhinal 1240 870 {vol:.6f} {thick:.8f} 0.41 0.132 0.040 14 1.3\n")
        return root


def _normalize_row(raw, cohort):
    row = {_key(k): v for k, v in raw.items()}
    def get(*names):
        return _lookup(row, *names)

    name = get("cohort", "ORIGPROT", "COLPROT") or cohort
    name = {
        "adni1": "ADNI-1", "adni2": "ADNI-2", "adnigo": "ADNI-GO",
        "adni3": "ADNI-3", "adni4": "ADNI-4", "aibl": "AIBL",
    }.get(_key(name), name)
    dx = get("diagnosis", "DXCURREN", "DX")
    # A missing follow-up diagnosis cannot be inferred from the baseline.
    code = get("visit_code", "VISCODE2", "VISCODE", "visit")
    month = get("month", "month_actual", "M", "months")
    if not dx:
        baseline = code.lower() in ("bl", "baseline", "m0", "m00", "sc", "scmri", "screening", "screen")
        # An explicit follow-up code takes precedence over a conflicting zero month.
        if not baseline and month and not re.fullmatch(r"[my]0*[1-9]\d*", code.lower()):
            try:
                baseline = float(month) == 0.0
            except ValueError:
                baseline = False
        if baseline:
            dx = get("DX_bl")
    if name == "AIBL":
        dx = {"1": "CN", "2": "MCI", "3": "AD"}.get(dx.removesuffix(".0"), dx)
    sex = get("sex", "PTGENDER", "gender")
    sex = {"1": "M", "2": "F", "male": "M", "female": "F", "m": "M", "f": "F"}.get(
        sex.lower().removesuffix(".0"), sex)
    return dict(raw, patient_id=get("patient_id", "PTID", "AIBL_ID", "RID", "subject_id"),
                cohort=name, visit_code=code, month=month, diagnosis=dx,
                sex=sex, age=get("AGE"), mmse=get("MMSE", "MMSCORE"),
                label=get("label", "group", "label_name", "conversion_status"),
                status=get("status"), conversion_status=get("conversion_status"),
                censored=get("censored", "is_censored"), ambiguous=get("ambiguous", "is_ambiguous"),
                conversion_month=get("conversion_month", "month_conversion"),
                scan_id=get("scan_id", "IMAGEUID", "image_id"),
                image_path=get("image_path", "nifti_path"), preprocessed_path=get("preprocessed_path"),
                freesurfer_dir=get("freesurfer_dir", "fs_dir"))


class BaseCohortAdapter(ABC):
    @abstractmethod
    def load_raw_metadata(self) -> list[dict[str, Any]]:
        ...

    @abstractmethod
    def resolve_image_path(self, row: dict[str, Any]) -> Optional[Path]:
        ...

    @abstractmethod
    def load_freesurfer_stats(self, row: dict[str, Any]) -> dict[str, float]:
        ...


class _CSVAdapter(BaseCohortAdapter):
    default_cohort = "ADNI-1"
    filenames = ("metadata.csv", "ADNIMERGE.csv")

    def __init__(self, root_dir=None, cohort_name=None, metadata_csv=None, images_dir=None,
                 freesurfer_dir=None, biomarker_csv=None):
        if root_dir is not None and Path(root_dir).suffix.lower() == ".csv":
            metadata_csv, root_dir = root_dir, None
        root = Path(root_dir or (Path(metadata_csv).parent if metadata_csv else ".")).resolve()
        self.root_dir = root
        self.cohort_name = cohort_name or self.default_cohort
        self.metadata_csv = self._argument_path(metadata_csv) if metadata_csv else next(
            (root / f for f in self.filenames if (root / f).is_file()), root / self.filenames[0])
        self.images_dir = self._argument_path(images_dir) if images_dir else root / "images"
        self.freesurfer_dir = self._argument_path(freesurfer_dir) if freesurfer_dir else root / "freesurfer"
        self._bio = FreeSurferParser.parse_csv(self._argument_path(biomarker_csv)) if biomarker_csv else {}

    def _argument_path(self, name):
        path = Path(name)
        if path.is_absolute() or (path.exists() and not (self.root_dir / path).exists()):
            return path.resolve()
        return self.root_dir / path

    def load_raw_metadata(self) -> list[dict[str, Any]]:
        rows = [_normalize_row(r, self.cohort_name) for r in _read_csv(self.metadata_csv)]
        for row in rows:
            if row["preprocessed_path"]:
                row["preprocessed_path"] = str(self.root_dir / row["preprocessed_path"])
            directory = self._subject(row)
            if directory:
                row["freesurfer_dir"] = str(directory)
        return rows

    def resolve_image_path(self, row: dict[str, Any]) -> Optional[Path]:
        if row.get("image_path"):
            for path in (self.root_dir / row["image_path"], self.images_dir / row["image_path"]):
                if path.is_file():
                    return path
        pid, code, scan = row["patient_id"], row["visit_code"], row.get("scan_id")
        stems = [f"{pid}/{code}", f"{pid}_{code}", f"{pid}/{code}/T1", f"{pid}/{code}/T1w"]
        if scan:
            stems[:0] = [f"{pid}/{code}/{scan}", f"{pid}/{scan}", scan]
        for base in (self.images_dir, self.root_dir):
            for stem in stems:
                for ext in (".nii.gz", ".nii", ".npy"):
                    path = base / (stem + ext)
                    if path.is_file():
                        return path
        return None

    def _subject(self, row):
        pid, code = row["patient_id"], row["visit_code"]
        paths = [self.freesurfer_dir / f"{pid}_{code}", self.freesurfer_dir / pid / code]
        if row.get("freesurfer_dir"):
            paths.insert(0, self.root_dir / row["freesurfer_dir"])
        return next((p for p in paths if p.is_dir()), None)

    def load_freesurfer_stats(self, row: dict[str, Any]) -> dict[str, float]:
        result = _inline(row)
        result.update(row.get("biomarkers") or {})
        result.update(self._bio.get((row["patient_id"], row["visit_code"]), {}))
        path = self._subject(row)
        if path:
            result.update(FreeSurferParser.parse_subject_dir(path))
        return result


class ADNICohortAdapter(_CSVAdapter):
    """ADNIMERGE or scan-level ADNI metadata, grouped by original protocol."""


class AIBLCohortAdapter(_CSVAdapter):
    default_cohort = "AIBL"
    filenames = ("metadata.csv", "AIBL.csv", "aibl.csv", "aibl_merged.csv")


class PreextractedFeatureAdapter(_CSVAdapter):
    def __init__(self, cache_path, metadata_csv=None, biomarker_csv=None, cohort_name="ADNI-1"):
        self.cache_path = Path(cache_path)
        self._has_csv = metadata_csv is not None
        super().__init__(None if metadata_csv else self.cache_path.parent, cohort_name,
                         metadata_csv, biomarker_csv=biomarker_csv)

    def load_feature_cache(self) -> dict[str, Any]:
        return FeatureCacheIO.load(self.cache_path)

    def load_raw_metadata(self) -> list[dict[str, Any]]:
        from .cleaning import parse_visit_month, snap_to_canonical_timepoint

        cache = self.load_feature_cache()
        metadata = defaultdict(list)
        if self._has_csv:
            for row in super().load_raw_metadata():
                metadata[row["patient_id"]].append(row)
        rows = []
        for patient in _cache_patients(cache):
            entries = metadata.get(patient.patient_id, [])
            summary, by_visit = {}, {}
            for row in entries:
                if not row["month"] and not row["visit_code"]:
                    summary = row
                    continue
                point = snap_to_canonical_timepoint(parse_visit_month(row["visit_code"], row["month"]))
                if point and point[1] in by_visit:
                    raise ValueError("Clean duplicate visits before joining metadata to a feature cache")
                if point:
                    by_visit[point[1]] = row
            for v in patient.visits.values():
                row = dict(v.to_dict(), **patient.demographics(), diagnosis="MCI",
                           visit_code=v.visit_code if v.month_canonical else "bl")
                for source in (summary, by_visit.get(v.timepoint_idx, {})):
                    row.update({k: x for k, x in source.items() if x is not None and x != ""})
                if patient.cohort:
                    row["cohort"] = patient.cohort
                label = row.get("label", "")
                if label and str(LABEL_TO_INT.get(label, label)).removesuffix(".0") in ("0", "1"):
                    if int(float(LABEL_TO_INT.get(label, label))) != patient.label:
                        raise ValueError(f"Conflicting labels for {patient.patient_id}")
                row["label"] = label or str(patient.label)
                rows.append(_normalize_row(row, self.cohort_name))
        return rows


def _volume_path(path, fmt, *, external=False):
    path = Path(path)
    fmt = fmt.lower().lstrip(".")
    if fmt not in ("auto", "nii", "nii.gz", "nifti", "npy"):
        raise ValueError(f"Unsupported volume format: {fmt}")
    if fmt == "auto":
        fmt = path.suffix[1:] if path.suffix in (".npy", ".nii") else "nii.gz"
    if not external and not HAS_NIBABEL:
        fmt = "npy"
    suffix = ".nii.gz" if fmt == "nifti" else "." + fmt
    return path.with_name(path.name.removesuffix(".gz").removesuffix(".nii").removesuffix(".npy") + suffix)


def _save_volume(path, array, affine=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npy":
        np.save(path, array.astype(np.float32))
    else:
        nib.save(nib.Nifti1Image(array.astype(np.float32), np.eye(4) if affine is None else affine), path)


def _smooth(x):
    if HAS_SCIPY:
        return ndimage.gaussian_filter(x, sigma=np.maximum(1, np.array(x.shape) / 7))
    for axis, size in enumerate(x.shape):
        radius = max(1, size // 5)
        kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
        x = np.apply_along_axis(
            lambda line: np.convolve(np.pad(line, radius, mode="edge"), kernel, "valid"), axis, x)
    return x


class NeuroimagingPreprocessor:
    """Plans are argv arrays. Braced operands come from the preceding fslstats call."""

    def __init__(self, config=None):
        self.config = config or PreprocessConfig()

    @staticmethod
    def check_binaries():
        return {name: shutil.which(name) is not None for name in (
            "flirt", "fnirt", "applywarp", "antsBrainExtraction.sh", "bet",
            "N4BiasFieldCorrection", "ResampleImage", "fslstats", "fslmaths")}

    def build_commands(self, input_path, output_path, work_dir=None):
        cfg = self.config
        root = Path(work_dir) if work_dir else Path(output_path).parent / "work"
        ref = str(cfg.mni152_template)
        head_ref = re.sub(r"_brain(\.nii(?:\.gz)?)$", r"\1", ref)
        aligned, mat = str(root / "aligned.nii.gz"), str(root / "affine.mat")
        cmds = [["flirt", "-in", str(input_path), "-ref", head_ref, "-out", aligned, "-omat", mat]]
        if cfg.use_fnirt:
            warp = str(root / "warp.nii.gz")
            aligned = str(root / "warped.nii.gz")
            cmds.extend([["fnirt", f"--in={input_path}", f"--ref={head_ref}", f"--aff={mat}", f"--cout={warp}"],
                         ["applywarp", f"--in={input_path}", f"--ref={head_ref}", f"--warp={warp}", f"--out={aligned}"]])
        brain = str(root / "BrainExtractionBrain.nii.gz")
        available = self.check_binaries()
        if cfg.skull_strip_tool == "bet" or (not available["antsBrainExtraction.sh"] and available["bet"]):
            cmds.append(["bet", aligned, brain, "-R"])
        else:
            if cfg.ants_template_dir:
                templates = Path(cfg.ants_template_dir)
                template = str(templates / "T_template0.nii.gz")
                mask = "T_template0_BrainCerebellumProbabilityMask.nii.gz"
            else:
                templates = Path(head_ref).parent
                template = head_ref
                mask = re.sub(r"(\.nii(?:\.gz)?)$", r"_brain_mask\1", Path(head_ref).name)
            cmds.append(["antsBrainExtraction.sh", "-d", "3", "-a", aligned, "-e", template,
                         "-m", str(templates / mask), "-o", str(root) + "/"])
        if cfg.run_n4_bias_correction:
            corrected = str(root / "corrected.nii.gz")
            cmds.append(["N4BiasFieldCorrection", "-d", "3", "-i", brain, "-o", corrected])
            brain = corrected
        resized = str(root / "resized.nii.gz")
        cmds.append(["ResampleImage", "3", brain, resized, "x".join(map(str, cfg.target_shape)), "1", "0"])
        if cfg.intensity_norm == "percentile":
            lo, hi = map(str, cfg.percentile_clip)
            cmds.append(["fslstats", resized, "-P", lo, "-P", hi])
            ops = ["-sub", "{offset}", "-max", "0", "-div", "{scale}", "-min", "1"]
        else:
            cmds.append(["fslstats", resized, "-M", "-S"])
            ops = ["-sub", "{offset}", "-div", "{scale}"]
        cmds.append(["fslmaths", resized, *ops, "-mas", resized, str(output_path), "-odt", "float"])
        return cmds

    def _fallback(self, source, output):
        cfg = self.config
        data = load_volume_array(source)
        data = np.where(np.isfinite(data), data, 0)
        positive = data[data > 0]
        if not positive.size:
            raise ValueError("No positive brain signal")
        mask = data > 0.12 * np.percentile(positive, 98)
        if HAS_SCIPY:
            mask = ndimage.binary_fill_holes(mask)
        data = np.where(mask, data, 0)
        if cfg.run_n4_bias_correction:
            field = _smooth(data) / np.maximum(_smooth(mask.astype(float)), 1e-6)
            median = np.median(field[mask])
            data *= median / np.maximum(field, max(0.2 * median, 1e-6))
        coords = np.nonzero(mask)
        box = tuple(slice(max(0, int(x.min()) - 1), int(x.max()) + 2) for x in coords)
        cropped = data[box]
        array = _resample(cropped, cfg.target_shape)
        mask = _resample(mask[box].astype(np.float32), cfg.target_shape) >= 0.5
        values = array[mask]
        if not values.size:
            raise ValueError("Empty resampled brain mask")
        if cfg.intensity_norm == "zscore":
            array = (array - values.mean()) / max(float(values.std()), 1e-6)
        else:
            lo, hi = np.percentile(values, cfg.percentile_clip)
            array = np.clip((array - lo) / max(hi - lo, 1e-6), 0, 1)
        affine = np.eye(4) if source.suffix == ".npy" else nib.load(str(source)).affine
        transform = np.diag([max(1, a - 1) / max(1, b - 1)
                             for a, b in zip(cropped.shape, cfg.target_shape)] + [1.0])
        transform[:3, 3] = [s.start for s in box]
        _save_volume(output, np.where(mask, array, 0), affine @ transform)

    def preprocess_volume(self, input_path, output_path, work_dir=None):
        cfg = self.config
        source, output = Path(input_path), Path(output_path)
        binaries = self.check_binaries()
        if cfg.mode == "python_fallback":
            _require_numpy()
            output = _volume_path(output, cfg.output_format)
            commands = []
        else:
            output = _volume_path(output, cfg.output_format, external=True)
            commands = self.build_commands(source, output, work_dir)
        info = dict(mode=cfg.mode, input_path=str(source), output_path=str(output),
                    commands=commands, binaries=binaries)
        if cfg.mode == "dry_run":
            return dict(info, status="dry_run")
        if output.exists() and not cfg.overwrite:
            return dict(info, status="skipped")
        missing = [cmd[0] for cmd in commands if not binaries[cmd[0]]]
        if missing:
            raise RuntimeError("Missing FSL/ANTs binaries: " + ", ".join(missing))
        if cfg.mode == "real" and output.suffix == ".npy" and not HAS_NIBABEL:
            raise ImportError("Install numpy and nibabel for NIfTI to .npy conversion")
        if not source.is_file():
            raise FileNotFoundError(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        if cfg.mode == "python_fallback":
            self._fallback(source, output)
        else:
            if work_dir:
                Path(work_dir).mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
                target = Path(tmp) / "normalized.nii.gz" if output.suffix == ".npy" else output
                commands = self.build_commands(source, target, tmp)
                env = dict(os.environ, FSLOUTPUTTYPE="NIFTI_GZ")
                operands = {}
                for i, cmd in enumerate(commands):
                    if cmd[0] == "fslstats":
                        stats = subprocess.check_output(cmd, env=env, text=True)
                        a, b = map(float, stats.split())
                        scale = b - a if cfg.intensity_norm == "percentile" else b
                        operands = {"{offset}": str(a), "{scale}": str(max(scale, 1e-6))}
                    else:
                        commands[i] = [operands.get(x, x) for x in cmd]
                        if cmd[0] == "fslmaths" and target.suffix == ".nii":
                            env["FSLOUTPUTTYPE"] = "NIFTI"
                        subprocess.run(commands[i], check=True, env=env)
                info["commands"] = commands
                if output != target:
                    _save_volume(output, load_volume_array(target))
        if not output.is_file():
            raise RuntimeError(f"Preprocessing produced no output at {output}")
        return dict(info, status="success")

    def preprocess_batch(self, pairs, work_dir=None):
        return [self.preprocess_volume(source, dest, work_dir) for source, dest in pairs]
