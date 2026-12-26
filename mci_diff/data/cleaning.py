"""Clinical follow-up determines outcome before scan-window filtering."""
from __future__ import annotations

import csv
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from ..constants import (CleaningConfig, FREESURFER_BIOMARKERS, INT_TO_LABEL,
                         PatientRecord, TIMEPOINTS_MONTHS, TIMEPOINT_TO_INDEX, VisitRecord)
from .interfaces import (ADNICohortAdapter, AIBLCohortAdapter, FreeSurferParser,
                         _inline, _key, _normalize_row)


def _number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def parse_visit_month(visit_code, month_val=None):
    value = _number(month_val)
    if value is not None:
        return value
    code = str(visit_code).lower().strip()
    if code in ("bl", "baseline", "sc", "scmri", "screening", "screen"):
        return 0.0
    match = re.fullmatch(r"(month|mo|m|y|year)?[ _]?(-?\d+(?:\.\d+)?)(?:m|mo|months?)?", code)
    if match:
        return float(match[2]) * (12 if match[1] in ("y", "year") else 1)
    return None


def snap_to_canonical_timepoint(month, tolerance=3.0):
    """Return (canonical month, index) or None. Midpoints go to the earlier visit."""
    month = _number(month)
    if month is None:
        return None
    target = min(TIMEPOINTS_MONTHS, key=lambda m: abs(m - month))
    if abs(target - month) <= tolerance:
        return target, TIMEPOINT_TO_INDEX[target]
    return None


def normalize_diagnosis(dx):
    value = str(dx).strip().removesuffix(".0")
    if value.startswith("-"):
        return "UNKNOWN"
    key = _key(value)
    if key in ("mci", "emci", "lmci", "smci", "pmci", "2", "mildcognitiveimpairment",
               "earlymci", "latemci", "cntomci"):
        return "MCI"
    if key in ("cn", "nc", "normal", "control", "cognitivelynormal", "1", "mcitocn"):
        return "CN"
    if key in ("ad", "dementia", "alzheimers", "alzheimer", "alzheimersdisease",
               "3", "mcitoad", "mcitodementia"):
        return "AD"
    return "UNKNOWN"


def _outcome(rows, config):
    """Check the entire time line, including evidence outside the image buckets."""
    labels, conversions, stable = set(), [], []
    for r in rows:
        month, dx = r["_month"], r["_dx"]
        for field in ("status", "conversion_status", "group", "label", "diagnosis"):
            value = str(r.get(field, "")).strip().removesuffix(".0")
            if field in ("group", "label", "conversion_status") and value == "-1":
                return None
            key = _key(value)
            if any(s in key for s in ("ambiguous", "censor", "uncertain", "indeterminate", "revert")):
                return None
            if field not in ("diagnosis", "status") and key in ("unknown", "unconfirmed"):
                return None
            if key in ("pmci", "smci"):
                labels.add(int(key == "pmci"))
            elif field in ("label", "group", "conversion_status"):
                if key in ("1", "progressive", "converter"):
                    labels.add(1)
                elif key in ("0", "stable", "nonconverter"):
                    labels.add(0)
        if any(_key(r.get(flag, "")) in ("1", "yes", "true") for flag in ("ambiguous", "censored")):
            return None
        conversion = _number(r["conversion_month"])
        if conversion is not None and conversion > 0:
            conversions.append(conversion)
        if month > 0 and dx == "CN":
            return None
        if month > 0 and dx == "AD":
            conversions.append(month)
        if dx == "MCI":
            stable.append(month)
    if len(labels) > 1:
        return None
    if conversions:
        first = min(conversions)
        if first > config.conversion_horizon_months or 0 in labels:
            return None
        return 1, first
    if labels:
        return labels.pop(), None
    if stable and max(stable) >= config.min_stable_followup_months:
        return 0, None
    return None


def _quality(values, bounds):
    clean, flags = {}, []
    for key in FREESURFER_BIOMARKERS:
        value = _number(values.get(key))
        if key not in values:
            flags.append("missing:" + key)
        elif value is None:
            flags.append("nonfinite:" + key)
        else:
            clean[key] = value
            if key in bounds and not bounds[key][0] <= value <= bounds[key][1]:
                flags.append("out_of_range:" + key)
    return clean, flags


def _outliers(patients, config):
    cohorts = defaultdict(list)
    for p in patients:
        cohorts[p.cohort].extend(v for v in p.visits.values() if v.biomarkers_valid)
    for visits in cohorts.values():
        for key in FREESURFER_BIOMARKERS:
            values = [v.biomarkers[key] for v in visits]
            if len(values) < 2:
                continue
            mean, std = statistics.fmean(values), statistics.pstdev(values)
            if not std:
                continue
            for v, x in zip(visits, values):
                if abs(x - mean) / std > config.zscore_outlier_threshold:
                    v.qc_flags.append("zscore_outlier:" + key)
                    if config.drop_outlier_biomarkers:
                        v.biomarkers_valid = False


def _has_image(v):
    return any(path and Path(path).is_file() for path in (v.preprocessed_path, v.image_path))


def _rank(v):
    return (abs(v.month_actual - v.month_canonical), not _has_image(v),
            not v.biomarkers_valid, v.scan_id, v.visit_code)


class CohortCleaner:
    def __init__(self, config: Optional[CleaningConfig] = None):
        self.config = config or CleaningConfig()

    def clean_adapter(self, adapter, output_dir=None) -> tuple[list[PatientRecord], dict[str, Any]]:
        return self.clean_records(adapter.load_raw_metadata(), getattr(adapter, "cohort_name", "ADNI-1"),
                                  adapter.resolve_image_path, adapter.load_freesurfer_stats, output_dir)

    def clean_csv(self, metadata_csv, cohort_name="ADNI-1", images_dir=None, freesurfer_dir=None,
                  output_dir=None) -> tuple[list[PatientRecord], dict[str, Any]]:
        adapter = AIBLCohortAdapter if cohort_name == "AIBL" else ADNICohortAdapter
        return self.clean_adapter(adapter(metadata_csv=metadata_csv, cohort_name=cohort_name,
                                          images_dir=images_dir, freesurfer_dir=freesurfer_dir), output_dir)

    def clean_records(self, raw_rows, cohort_name="ADNI-1", image_resolver=None,
                      freesurfer_loader=None, output_dir=None) -> tuple[list[PatientRecord], dict[str, Any]]:
        cfg = self.config
        groups, patients = defaultdict(list), []
        dropped, rejected, log = Counter(), Counter(), []
        total = 0

        def reject(row, reason):
            rejected[reason] += 1
            log.append(dict(patient_id=row["patient_id"], visit_code=row["visit_code"],
                            scan_id=row["scan_id"], reason=reason))

        for raw in raw_rows:
            total += 1
            row = _normalize_row(raw, cohort_name)
            month = parse_visit_month(row["visit_code"], row["month"])
            if not row["patient_id"] or month is None:
                reject(row, "missing_patient_id" if not row["patient_id"] else "invalid_month")
                continue
            row.update(_month=month, _dx=normalize_diagnosis(row["diagnosis"]))
            groups[row["cohort"], row["patient_id"]].append(row)

        for (name, pid), rows in sorted(groups.items()):
            if cfg.allowed_cohorts is not None and name not in cfg.allowed_cohorts:
                dropped["excluded_cohort"] += 1
                log.append(dict(patient_id=pid, cohort=name, reason="excluded_cohort"))
                continue
            visits, sources = {}, {}
            for row in sorted(rows, key=lambda r: r["_month"]):
                point = snap_to_canonical_timepoint(row["_month"], cfg.visit_tolerance_months)
                if point is None:
                    reject(row, "out_of_window")
                    continue
                target, i = point
                path = image_resolver(row) if image_resolver else row["image_path"]
                v = VisitRecord(pid, name, row["visit_code"], row["_month"], target, i,
                                row["_dx"], str(path or ""), row["preprocessed_path"],
                                row["freesurfer_dir"], scan_id=row["scan_id"])
                if cfg.drop_scans_without_image and not _has_image(v):
                    reject(row, "missing_image")
                    continue
                if freesurfer_loader:
                    values = freesurfer_loader(row)
                else:
                    values = _inline(row)
                    values.update(row.get("biomarkers") or {})
                    if v.freesurfer_dir:
                        values.update(FreeSurferParser.parse_subject_dir(v.freesurfer_dir))
                v.biomarkers, v.qc_flags = _quality(values or {}, cfg.biomarker_bounds)
                v.biomarkers_valid = not v.qc_flags
                if i in visits:
                    keep_old = _rank(visits[i]) <= _rank(v)
                    reject(row if keep_old else sources[i], "duplicate_visit")
                    if keep_old:
                        continue
                visits[i], sources[i] = v, row

            if cfg.require_baseline and 0 not in visits:
                reason = "missing_baseline"
            elif visits and visits[min(visits)].diagnosis != "MCI":
                reason = "non_mci_baseline"
            elif len(visits) < max(1, cfg.min_visits):
                reason = "insufficient_visits"
            else:
                outcome = _outcome(rows, cfg)
                if outcome is not None:
                    label, conversion = outcome
                    baseline = sources[min(visits)]
                    patients.append(PatientRecord(pid, name, label, INT_TO_LABEL[label], baseline["sex"],
                                                  _number(baseline["age"]), _number(baseline["mmse"]),
                                                  conversion, visits))
                    continue
                reason = "ambiguous_or_censored_conversion"
            dropped[reason] += 1
            log.append(dict(patient_id=pid, reason=reason))

        _outliers(patients, cfg)
        kept = [v for p in patients for v in p.visits.values()]
        names = sorted({name for name, _ in groups})
        report = dict(cohort=names[0] if len(names) == 1 else ",".join(names) or cohort_name,
                      raw_rows=total, raw_patients=len(groups),
                      kept_patients=len(patients), kept_visits=len(kept),
                      label_counts=dict(Counter(p.label_name for p in patients)),
                      dropped_patients=dict(dropped), dropped_scans=dict(rejected),
                      invalid_biomarker_visits=sum(not v.biomarkers_valid for v in kept),
                      qc_flags=dict(Counter(flag for v in kept for flag in v.qc_flags)),
                      exclusions=log, config=cfg.to_dict())
        if output_dir is not None:
            write_cleaned_cohort(patients, report, output_dir)
        return patients, report


def _json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_cleaned_cohort(patients, report, output_dir):
    root = Path(output_dir)
    patients = list(patients)
    _json(root / "cleaned_cohort.json", [p.to_dict() for p in patients])
    _json(root / "cleaning_report.json", report)
    fields = ["patient_id", "cohort", "label", "label_name", "sex", "age", "mmse", "conversion_month",
              "timepoint_idx", "month_actual", "month_canonical", "visit_code", "diagnosis", "scan_id",
              "image_path", "preprocessed_path", "freesurfer_dir", "biomarkers_valid", "qc_flags",
              *FREESURFER_BIOMARKERS]
    with (root / "cleaned_visits.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for p in patients:
            for _, v in sorted(p.visits.items()):
                writer.writerow(dict(v.to_dict(), label=p.label, label_name=p.label_name,
                                     conversion_month=p.conversion_month, qc_flags="|".join(v.qc_flags),
                                     **p.demographics(), **v.biomarkers))


def load_cleaned_cohort(path):
    path = Path(path)
    if path.is_dir():
        path /= "cleaned_cohort.json"
    return [PatientRecord.from_dict(row) for row in json.loads(path.read_text(encoding="utf-8"))]


def verify_no_patient_leakage(train_ids, test_ids, val_ids=None) -> bool:
    train, test = set(train_ids), set(test_ids)
    val = set() if val_ids is None else set(val_ids)
    return train.isdisjoint(test) and train.isdisjoint(val) and test.isdisjoint(val)


def assert_no_patient_leakage(train_ids, test_ids, val_ids=None):
    if not verify_no_patient_leakage(train_ids, test_ids, val_ids):
        raise AssertionError("Patient leakage across train, validation or test partitions")


def create_standard_splits(patients, n_folds=5, seed=42, val_ratio=0.15) -> dict[str, Any]:
    if n_folds < 2 or not 0 <= val_ratio < 1:
        raise ValueError("Expected at least two folds and val_ratio in [0, 1)")
    rng = random.Random(seed)
    cohorts, labels = defaultdict(list), {}
    for p in patients:
        if p.patient_id in labels:
            raise ValueError(f"Duplicate patient ID across records: {p.patient_id}")
        if p.label not in INT_TO_LABEL:
            raise ValueError(f"Invalid label for {p.patient_id}: {p.label}")
        labels[p.patient_id] = p.label
        cohorts[p.cohort].append(p.patient_id)
    standard = ("ADNI-1", "ADNI-2", "AIBL")
    a, b, ext = (sorted(cohorts[c]) for c in standard)
    excluded = {name: sorted(ids) for name, ids in cohorts.items() if name not in standard}
    all_adni = a + b

    def stratify(ids):
        for label in (0, 1):
            group = [pid for pid in ids if labels[pid] == label]
            rng.shuffle(group)
            yield group

    def inner(ids):
        train, val = [], []
        for group in stratify(ids):
            n = min(len(group) - 1, max(1, round(val_ratio * len(group)))) if val_ratio and group else 0
            train.extend(group[n:])
            val.extend(group[:n])
        rng.shuffle(train)
        rng.shuffle(val)
        return train, val

    train, val = inner(a)
    assert_no_patient_leakage(a, b)
    assert_no_patient_leakage(train, b, val)
    assert_no_patient_leakage(all_adni, ext)
    folds = []
    buckets = [[] for _ in range(n_folds)]
    offset = 0
    for group in stratify(all_adni):
        for j, pid in enumerate(group):
            buckets[(offset + j) % n_folds].append(pid)
        offset += len(group)
    for fold, test in enumerate(buckets):
        held = set(test)
        tr, va = inner([pid for pid in all_adni if pid not in held])
        assert_no_patient_leakage(tr, test, va)
        folds.append(dict(fold=fold, train_ids=tr, val_ids=va, test_ids=test))
    return dict(adni_train_test=dict(train_ids=a, train_inner=train, val=val, val_ids=val, test_ids=b),
                aibl_external=dict(train_ids=a, train_all_adni=all_adni, test_ids=ext),
                adni_5fold_cv=folds, excluded_cohorts=excluded)


def save_splits(splits, output_path):
    _json(output_path, splits)


def load_splits(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
