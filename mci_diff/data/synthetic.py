"""Deterministic synthetic cohorts for testing the longitudinal pipeline."""
from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..constants import FREESURFER_BIOMARKERS, PAPER_DEMOGRAPHICS, TIMEPOINTS_MONTHS
from .cleaning import _json
from .dataset import HAS_NIBABEL, HAS_NUMPY, _require_numpy, np
from .interfaces import FreeSurferParser, _save_volume, _volume_path


_COMPACT = {"ADNI-1": (24, 36), "ADNI-2": (12, 28), "AIBL": (8, 16)}


@dataclass
class SyntheticConfig:
    scale: str = "compact"
    cohort_counts: Optional[dict] = None
    seed: int = 42
    volume_shape: tuple[int, int, int] = (32, 32, 32)
    feature_dim: int = 64
    generate_volumes: bool = True
    generate_freesurfer_stats: bool = True
    volume_format: str = "auto"
    inject_messy_cases: bool = True
    missingness_profile: dict[str, float] = field(default_factory=lambda: {
        "complete": 0.4, "intermediate": 0.3, "truncated": 0.3,
    })

    def __post_init__(self):
        if self.scale not in ("compact", "paper"):
            raise ValueError("scale must be compact or paper")
        if len(self.volume_shape) != 3 or min(self.volume_shape) < 1:
            raise ValueError("Expected three positive dimensions")


def _samples(rng, n, mean, std, upper):
    """Match group sample moments while respecting bounded test scores."""
    if n < 2:
        return [mean] * n
    for _ in range(100):
        values = [-rng.gammavariate(1.5, 1) for _ in range(n)] if upper == 30 else [
            rng.gauss(0, 1) for _ in range(n)]
        center, spread = statistics.mean(values), statistics.stdev(values)
        sample = [mean + std * (v - center) / spread for v in values]
        if min(sample) >= 0 and max(sample) <= upper:
            return sample
    # A two-point distribution with the same moments for tight upper bounds.
    low = max(1, n // 3)
    high = n - low
    delta = std * math.sqrt((n - 1) / n)
    sample = [mean - delta * math.sqrt(high / low)] * low + [mean + delta * math.sqrt(low / high)] * high
    rng.shuffle(sample)
    return sample


def _schedule(rng, n, profile):
    kinds = ("complete", "intermediate", "truncated")
    weights = [profile.get(k, 0) for k in kinds]
    if sum(weights) <= 0 or min(weights) < 0 or set(profile) - set(kinds):
        raise ValueError("Expected nonnegative complete/intermediate/truncated weights")
    schedule = []
    for i in range(n):
        point = (i + 0.5) * sum(weights) / n
        if point < weights[0]:
            missing = []
        elif point < sum(weights[:2]):
            missing = rng.sample([6, 12, 18, 24], 1 + i % 2)
        else:
            missing = [36] if i % 2 else [24, 36]
        schedule.append([m for m in TIMEPOINTS_MONTHS if m not in missing])
    rng.shuffle(schedule)
    return schedule


def _trajectory(baseline, month, progressive):
    t = month / 36
    change = (0.35 * t + 0.65 * t * t) if progressive else 0.16 * t
    rates = (-0.24, -0.23, -0.29, -0.28, -0.14, 0.58)
    return {key: round(value * (1 + rate * change), 6)
            for key, rate, value in zip(FREESURFER_BIOMARKERS, rates, baseline)}


def _phantom(grid, anatomy, bio, seed):
    """Soft ellipsoids: radii scale with cube root of volume. Shell width tracks thickness."""
    x, y, z = (axis / scale for axis, scale in zip(grid, anatomy))
    rng = np.random.default_rng(seed)
    radius = np.sqrt((x / .82) ** 2 + (y / .96) ** 2 + (z / .81) ** 2)
    radius += .016 * np.cos(18 * y) * np.cos(16 * x) * np.sin(10 * z)
    outer = np.clip((1 - radius) * 32 + .5, 0, 1)
    inner = np.clip((1 - .065 * bio["avg_cortical_thickness"] - radius) * 32 + .5, 0, 1)
    data = 0.70 * outer + 0.30 * inner
    for side, hemi in ((-1, "lh"), (1, "rh")):
        def region(cx, cy, cz, ax, ay, az, ratio):
            d = np.sqrt(((x - side * cx) / ax) ** 2 + ((y - cy) / ay) ** 2 + ((z - cz) / az) ** 2)
            return np.clip(.5 + 3.5 * (max(float(ratio), 0.05) ** (1 / 3) - d), 0, 1)
        hip = region(.33, -.08, -.22, .115, .26, .10, bio[f"{hemi}_hippocampus_vol"] / 3500)
        ent = region(.30, .13, -.37, .11, .15, .083, bio[f"{hemi}_entorhinal_vol"] / 1700)
        vent = region(.126, -.06, .075, .104, .34, .14, bio["lateral_ventricle_vol"] / 31000)
        data += .38 * hip + .32 * ent - .89 * vent
    bias = 1 + rng.normal(0, .045) * x + rng.normal(0, .04) * y * z + .03 * z
    return np.where(outer > 0, np.maximum(0, data * bias + rng.normal(0, .018, data.shape)), 0)


class SyntheticCohortGenerator:
    def __init__(self, config: Optional[SyntheticConfig] = None):
        self.config = config or SyntheticConfig()

    def _counts(self, name):
        counts = (self.config.cohort_counts or {}).get(name)
        if counts is None:
            if self.config.scale == "paper":
                return {label: d["n"] for label, d in PAPER_DEMOGRAPHICS[name].items()}
            counts = _COMPACT[name]
        if isinstance(counts, dict):
            return {k: counts.get(k, counts.get(k.lower(), 0)) for k in ("pMCI", "sMCI")}
        p, s = counts
        return {"pMCI": p, "sMCI": s}

    def generate_cohort(self, cohort_name, output_dir) -> dict[str, Any]:
        cfg = self.config
        if cfg.generate_volumes:
            _require_numpy()
            grid = np.ix_(*(np.linspace(-1, 1, n, dtype=np.float32) for n in cfg.volume_shape))
        counts = self._counts(cohort_name)
        if any(not isinstance(n, int) or n < 0 for n in counts.values()):
            raise ValueError("Expected nonnegative integer class counts")
        root = Path(output_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        rng = random.Random(f"{cfg.seed}/{cohort_name}")
        rows, messy, cases = [], {}, {}
        prefix = cohort_name.replace("-", "")
        aibl = cohort_name == "AIBL"
        identifier = "AIBL_ID" if aibl else "PTID"
        patterns = {"complete": 0, "intermediate": 0, "truncated": 0}

        def emit(pid, month, dx, label="", *, suffix="", error=None):
            sex, age, mmse, baseline, anatomy = cases[pid]
            code = ("bl" if month == 0 else f"m{month:02}") + suffix
            scan = f"{pid}_{code}"
            bio = _trajectory(baseline, month, label == "pMCI")
            image_path, fs_dir = "", ""
            if cfg.generate_volumes:
                path = _volume_path(root / "images" / pid / code, cfg.volume_format)
                seed = random.Random(f"{cfg.seed}/{scan}").getrandbits(64)
                _save_volume(path, _phantom(grid, anatomy, bio, seed))
                image_path = str(path.relative_to(root))
            if error == "out_of_range":
                bio["lh_hippocampus_vol"] = -45.0
            elif error == "nonfinite":
                bio["rh_entorhinal_vol"] = float("nan")
            elif error == "outlier":
                bio["lateral_ventricle_vol"] = 192000.0
            if error:
                messy[error] = scan
            if cfg.generate_freesurfer_stats:
                fs_dir = f"freesurfer/{scan}"
                FreeSurferParser.write_freesurfer_stats_dir(root / fs_dir, bio, scan)
            row = {identifier: pid, "VISCODE": code, "Month": month,
                   "DXCURREN" if aibl else "DX": {"CN": 1, "MCI": 2, "AD": 3}[dx] if aibl else dx,
                   "PTGENDER": sex, "AGE": round(age, 6),
                   "MMSCORE" if aibl else "MMSE": round(max(0, mmse - month / 36 * (4 if label == "pMCI" else .6)), 6),
                   "COLPROT": cohort_name, "group": label, "IMAGEUID": scan,
                   "image_path": image_path, "freesurfer_dir": fs_dir}
            if not cfg.generate_freesurfer_stats:
                row.update(bio)
            rows.append(row)

        serial = 0
        for label, count in counts.items():
            stats = PAPER_DEMOGRAPHICS[cohort_name][label]
            males = round(count * stats["male"] / stats["n"])
            sexes = ["M"] * males + ["F"] * (count - males)
            rng.shuffle(sexes)
            ages = _samples(rng, count, stats["age_mean"], stats["age_std"], 100)
            scores = _samples(rng, count, stats["mmse_mean"], stats["mmse_std"], 30)
            schedules = _schedule(rng, count, cfg.missingness_profile)
            for sex, age, score, months in zip(sexes, ages, scores, schedules):
                serial += 1
                pid = f"{prefix}_{serial:04}"
                patterns["complete" if len(months) == 6 else "intermediate" if 36 in months else "truncated"] += 1
                progressive = label == "pMCI"
                base = (3440, 3530, 1670, 1720, 2.49, 31000)
                shifts = (-.10, -.09, -.10, -.10, -.04, .14)
                baseline = [v * (1 + rng.gauss(0, .045 if i == 4 else .085) + progressive * shifts[i])
                            for i, v in enumerate(base)]
                cases[pid] = sex, age, score, baseline, [rng.uniform(.96, 1.04) for _ in range(3)]
                onset = rng.choice([18, 24, 36]) if progressive else math.inf
                for j, m in enumerate(months):
                    error = None
                    if cfg.inject_messy_cases and serial == 1 and j in (1, 2, 3):
                        error = ("out_of_range", "nonfinite", "outlier")[j - 1]
                    emit(pid, m, "AD" if m >= onset else "MCI", label, error=error)
                if serial == 1 and cfg.inject_messy_cases:
                    emit(pid, 1, "MCI", label)
                    emit(pid, 30, "AD" if onset <= 30 else "MCI", label)
                    messy.update(duplicate_visit=pid + "_m01", out_of_window=pid + "_m30")

        if cfg.inject_messy_cases:
            for name, trajectory in {
                "missing_baseline": [(6, "MCI"), (24, "MCI")],
                "baseline_cn": [(0, "CN")], "baseline_ad": [(0, "AD")],
                "censored": [(0, "MCI"), (18, "MCI")],
                "short_followup": [(0, "MCI"), (6, "MCI")],
                "reversion": [(0, "MCI"), (18, "CN")],
                "late_conversion": [(0, "MCI"), (24, "MCI"), (48, "AD")],
            }.items():
                pid = f"{prefix}_QC_{name}"
                messy[name] = pid
                cases[pid] = "F", 73, 27, (3400, 3500, 1700, 1750, 2.5, 30500), (1, 1, 1)
                for m, dx in trajectory:
                    emit(pid, m, dx, "censored" if name == "censored" else "")
        path = root / "metadata.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        manifest = dict(cohort=cohort_name, root_dir=str(root), metadata_csv=str(path), seed=cfg.seed,
                        scale=cfg.scale, counts=counts, raw_patients=len(cases), raw_rows=len(rows),
                        missingness=patterns, messy_cases=messy, feature_dim=cfg.feature_dim)
        _json(root / "synthetic_manifest.json", manifest)
        return manifest

    def generate_all_cohorts(self, output_dir) -> dict[str, Any]:
        root = Path(output_dir)
        manifests = {name: self.generate_cohort(name, root / name) for name in PAPER_DEMOGRAPHICS}
        _json(root / "synthetic_manifest.json", manifests)
        return manifests
