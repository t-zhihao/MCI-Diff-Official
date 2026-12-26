#!/usr/bin/env python3
"""Clean raw ADNI / AIBL / synthetic longitudinal sMRI cohorts and build leakage-free splits.

Runs:
1. Cohort adapter loading (ADNICohortAdapter / AIBLCohortAdapter)
2. FreeSurfer 7.4.1 stats parsing (FreeSurferParser) + physiological/z-score QC
3. Visit-to-canonical-timepoint snapping ([0, 6, 12, 18, 24, 36] months), deduplication,
   and MCI conversion labeling (CohortCleaner)
4. Neuroimaging preprocessing wrapper (NeuroimagingPreprocessor: real | dry_run | python_fallback)
5. Leakage-free patient-level split generation (ADNI-1/ADNI-2, AIBL external, ADNI1+ADNI2 5-fold CV)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mci_diff.constants import CleaningConfig, PatientRecord, PreprocessConfig
from mci_diff.data.cleaning import (
    CohortCleaner,
    create_standard_splits,
    save_splits,
    write_cleaned_cohort,
)
from mci_diff.data.interfaces import (
    ADNICohortAdapter,
    AIBLCohortAdapter,
    NeuroimagingPreprocessor,
)


def _load_yaml_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    import yaml

    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _merge_reports(per_cohort: dict[str, dict[str, Any]], patients: list[PatientRecord], cfg: CleaningConfig) -> dict[str, Any]:
    label_counts = Counter(p.label_name for p in patients)
    cohort_counts = Counter(p.cohort for p in patients)
    dropped_patients: Counter[str] = Counter()
    dropped_scans: Counter[str] = Counter()
    qc_flags: Counter[str] = Counter()
    exclusions: list[dict[str, Any]] = []
    for rep in per_cohort.values():
        dropped_patients.update(rep.get("dropped_patients", {}))
        dropped_scans.update(rep.get("dropped_scans", {}))
        qc_flags.update(rep.get("qc_flags", {}))
        exclusions.extend(rep.get("exclusions", []))
    return {
        "cohort": ",".join(sorted(per_cohort.keys())),
        "raw_rows": sum(int(r.get("raw_rows", 0)) for r in per_cohort.values()),
        "raw_patients": sum(int(r.get("raw_patients", 0)) for r in per_cohort.values()),
        "kept_patients": len(patients),
        "kept_visits": sum(p.num_present_visits for p in patients),
        "cohort_counts": dict(cohort_counts),
        "label_counts": dict(label_counts),
        "dropped_patients": dict(dropped_patients),
        "dropped_scans": dict(dropped_scans),
        "invalid_biomarker_visits": sum(int(r.get("invalid_biomarker_visits", 0)) for r in per_cohort.values()),
        "qc_flags": dict(qc_flags),
        "per_cohort": {
            k: {key: val for key, val in v.items() if key != "exclusions"}
            for k, v in per_cohort.items()
        },
        "exclusions": exclusions,
        "config": cfg.to_dict(),
    }


def _resolve_adapters(
    cohort: str,
    raw_root: Path,
    metadata_csv: str | None = None,
    images_dir: str | None = None,
    freesurfer_dir: str | None = None,
    biomarker_csv: str | None = None,
) -> list[tuple[str, Any]]:
    """Build cohort adapters for ADNI, AIBL, synthetic, or explicit cohort roots."""
    if metadata_csv is not None:
        if cohort.upper() == "AIBL":
            return [
                (
                    "AIBL",
                    AIBLCohortAdapter(
                        metadata_csv=metadata_csv,
                        cohort_name="AIBL",
                        images_dir=images_dir,
                        freesurfer_dir=freesurfer_dir,
                        biomarker_csv=biomarker_csv,
                    ),
                )
            ]
        c_name = cohort if cohort in ("ADNI-1", "ADNI-2") else "ADNI-1"
        return [
            (
                c_name,
                ADNICohortAdapter(
                    metadata_csv=metadata_csv,
                    cohort_name=c_name,
                    images_dir=images_dir,
                    freesurfer_dir=freesurfer_dir,
                    biomarker_csv=biomarker_csv,
                ),
            )
        ]

    cohort_key = cohort.lower()
    adapters: list[tuple[str, Any]] = []

    if cohort_key in ("synthetic", "all"):
        for name in ("ADNI-1", "ADNI-2", "AIBL"):
            sub = raw_root / name
            if sub.is_dir():
                cls = AIBLCohortAdapter if name == "AIBL" else ADNICohortAdapter
                adapters.append((name, cls(root_dir=sub, cohort_name=name, biomarker_csv=biomarker_csv)))
        if not adapters and raw_root.is_dir():
            adapters.append(("ADNI-1", ADNICohortAdapter(root_dir=raw_root, cohort_name="ADNI-1", biomarker_csv=biomarker_csv)))
        return adapters

    if cohort_key == "adni":
        for name in ("ADNI-1", "ADNI-2"):
            sub = raw_root / name
            if sub.is_dir():
                adapters.append((name, ADNICohortAdapter(root_dir=sub, cohort_name=name, biomarker_csv=biomarker_csv)))
        if not adapters:
            adapters.append(
                (
                    "ADNI-1",
                    ADNICohortAdapter(
                        root_dir=raw_root,
                        cohort_name="ADNI-1",
                        images_dir=images_dir,
                        freesurfer_dir=freesurfer_dir,
                        biomarker_csv=biomarker_csv,
                    ),
                )
            )
        return adapters

    if cohort_key in ("adni-1", "adni-2"):
        name = "ADNI-1" if cohort_key == "adni-1" else "ADNI-2"
        sub = raw_root / name if (raw_root / name).is_dir() else raw_root
        adapters.append(
            (
                name,
                ADNICohortAdapter(
                    root_dir=sub,
                    cohort_name=name,
                    images_dir=images_dir,
                    freesurfer_dir=freesurfer_dir,
                    biomarker_csv=biomarker_csv,
                ),
            )
        )
        return adapters

    if cohort_key == "aibl":
        sub = raw_root / "AIBL" if (raw_root / "AIBL").is_dir() else raw_root
        adapters.append(
            (
                "AIBL",
                AIBLCohortAdapter(
                    root_dir=sub,
                    cohort_name="AIBL",
                    images_dir=images_dir,
                    freesurfer_dir=freesurfer_dir,
                    biomarker_csv=biomarker_csv,
                ),
            )
        )
        return adapters

    raise ValueError(f"Unsupported cohort selector: {cohort}")


def clean_and_preprocess_dataset(
    *,
    raw_root: str | Path,
    output_dir: str | Path,
    cohort: str = "synthetic",
    preprocess_mode: str = "python_fallback",
    cleaning_config: CleaningConfig | None = None,
    preprocess_config: PreprocessConfig | None = None,
    metadata_csv: str | None = None,
    images_dir: str | None = None,
    freesurfer_dir: str | None = None,
    biomarker_csv: str | None = None,
    skip_preprocess: bool = False,
    n_folds: int = 5,
    seed: int = 42,
    val_ratio: float = 0.15,
) -> tuple[list[PatientRecord], dict[str, Any], dict[str, Any]]:
    """Run cleaning, optional preprocessing, and split generation end-to-end."""
    raw_path = Path(raw_root).resolve()
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    clean_cfg = cleaning_config or CleaningConfig(n_cv_folds=n_folds, cv_seed=seed)
    cleaner = CohortCleaner(clean_cfg)

    adapters = _resolve_adapters(
        cohort=cohort,
        raw_root=raw_path,
        metadata_csv=metadata_csv,
        images_dir=images_dir,
        freesurfer_dir=freesurfer_dir,
        biomarker_csv=biomarker_csv,
    )

    all_patients: list[PatientRecord] = []
    per_cohort_reports: dict[str, dict[str, Any]] = {}
    for name, adapter in adapters:
        cohort_patients, cohort_report = cleaner.clean_adapter(adapter)
        all_patients.extend(cohort_patients)
        per_cohort_reports[name] = cohort_report

    # Deduplicate safety check on merged patient IDs
    seen_ids: set[str] = set()
    unique_patients: list[PatientRecord] = []
    for patient in all_patients:
        if patient.patient_id not in seen_ids:
            seen_ids.add(patient.patient_id)
            unique_patients.append(patient)
    all_patients = unique_patients

    report = _merge_reports(per_cohort_reports, all_patients, clean_cfg)

    # Neuroimaging preprocessing step
    prep_cfg = preprocess_config or PreprocessConfig(mode=preprocess_mode)
    prep_summary: dict[str, Any] = {
        "mode": prep_cfg.mode,
        "skipped": bool(skip_preprocess),
        "processed_scans": 0,
        "status_counts": {},
        "binaries": NeuroimagingPreprocessor.check_binaries(),
        "sample_commands": [],
    }
    if not skip_preprocess:
        preprocessor = NeuroimagingPreprocessor(prep_cfg)
        prep_root = out_path / "preprocessed"
        status_counts: Counter[str] = Counter()
        for patient in all_patients:
            for visit in patient.visits.values():
                if not visit.image_path:
                    continue
                src = Path(visit.image_path)
                if prep_cfg.mode != "dry_run" and not src.is_file():
                    status_counts["missing_source"] += 1
                    continue
                dest_stem = prep_root / patient.cohort / patient.patient_id / f"{visit.visit_code}"
                info = preprocessor.preprocess_volume(
                    src, dest_stem, work_dir=out_path / "preprocess_work" / patient.patient_id / visit.visit_code
                )
                status = info.get("status", "unknown")
                status_counts[status] += 1
                if status in ("success", "skipped"):
                    visit.preprocessed_path = str(info["output_path"])
                if info.get("commands") and len(prep_summary["sample_commands"]) < 2:
                    prep_summary["sample_commands"].append(info["commands"])
        prep_summary["processed_scans"] = sum(status_counts.values())
        prep_summary["status_counts"] = dict(status_counts)

    report["preprocessing"] = prep_summary
    write_cleaned_cohort(all_patients, report, out_path)

    # Build leakage-free patient splits
    splits = create_standard_splits(
        all_patients, n_folds=n_folds, seed=seed, val_ratio=val_ratio
    )
    save_splits(splits, out_path / "splits.json")
    return all_patients, report, splits


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean ADNI/AIBL/synthetic sMRI cohorts and save cleaned_cohort.json, cleaning_report.json, and splits.json."
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file.")
    parser.add_argument(
        "--cohort",
        choices=["ADNI", "ADNI-1", "ADNI-2", "AIBL", "synthetic", "all"],
        default="synthetic",
        help="Cohort(s) to clean.",
    )
    parser.add_argument(
        "--mode",
        choices=["real", "dry_run", "python_fallback"],
        default=None,
        help="NeuroimagingPreprocessor mode (real FSL/ANTs, dry_run command plan, or python_fallback).",
    )
    parser.add_argument("--raw-root", type=str, default=None, help="Root directory containing raw cohorts.")
    parser.add_argument("--metadata-csv", type=str, default=None, help="Explicit metadata CSV path.")
    parser.add_argument("--images-dir", type=str, default=None, help="Explicit raw images directory.")
    parser.add_argument("--freesurfer-dir", type=str, default=None, help="Explicit FreeSurfer subjects directory.")
    parser.add_argument("--biomarker-csv", type=str, default=None, help="Optional FreeSurfer biomarker CSV fallback.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for cleaned artifacts.")
    parser.add_argument("--target-shape", type=int, nargs=3, metavar=("D", "H", "W"), default=None)
    parser.add_argument("--conversion-horizon", type=float, default=None, help="MCI conversion horizon in months.")
    parser.add_argument("--visit-tolerance", type=float, default=None, help="Canonical visit snapping tolerance (months).")
    parser.add_argument("--n-folds", type=int, default=None, help="Number of stratified CV folds.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for split generation.")
    parser.add_argument("--skip-preprocess", action="store_true", help="Skip 3D volume preprocessing step.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = _load_yaml_config(args.config)
    data_cfg = cfg.get("data", {})
    prep_yaml = data_cfg.get("preprocessing", {})
    exp_cfg = cfg.get("experiment", {})

    raw_root = args.raw_root or data_cfg.get("raw_root") or "outputs/synthetic_raw"
    output_dir = args.output_dir or data_cfg.get("cleaned_dir") or "outputs/cleaned"
    mode = args.mode or prep_yaml.get("mode", "python_fallback")
    seed = int(args.seed if args.seed is not None else exp_cfg.get("seed", 42))
    n_folds = int(args.n_folds if args.n_folds is not None else data_cfg.get("cv_folds", 5))
    target_shape = tuple(args.target_shape or prep_yaml.get("target_shape", (32, 32, 32)))

    cleaning_cfg = CleaningConfig(
        conversion_horizon_months=float(
            args.conversion_horizon
            if args.conversion_horizon is not None
            else data_cfg.get("conversion_horizon_months", 36.0)
        ),
        visit_tolerance_months=float(
            args.visit_tolerance
            if args.visit_tolerance is not None
            else data_cfg.get("visit_tolerance_months", 3.0)
        ),
        require_baseline=bool(data_cfg.get("require_baseline", True)),
        min_visits=int(data_cfg.get("min_visits_per_patient", 1)),
        n_cv_folds=n_folds,
        cv_seed=seed,
    )
    preprocess_cfg = PreprocessConfig(
        mode=mode,
        target_shape=(int(target_shape[0]), int(target_shape[1]), int(target_shape[2])),
    )

    patients, report, splits = clean_and_preprocess_dataset(
        raw_root=raw_root,
        output_dir=output_dir,
        cohort=args.cohort,
        preprocess_mode=mode,
        cleaning_config=cleaning_cfg,
        preprocess_config=preprocess_cfg,
        metadata_csv=args.metadata_csv,
        images_dir=args.images_dir,
        freesurfer_dir=args.freesurfer_dir,
        biomarker_csv=args.biomarker_csv,
        skip_preprocess=args.skip_preprocess,
        n_folds=n_folds,
        seed=seed,
    )

    print(
        f"[clean_dataset] Cleaned {report['kept_patients']}/{report['raw_patients']} patients "
        f"({report['kept_visits']} visits) -> {Path(output_dir).resolve()}"
    )
    print(f"  - cohort_counts: {report['cohort_counts']}")
    print(f"  - label_counts: {report['label_counts']}")
    print(f"  - dropped_patients: {report['dropped_patients']}")
    print(f"  - dropped_scans: {report['dropped_scans']}")
    print(f"  - preprocessing: mode={report['preprocessing']['mode']} status={report['preprocessing']['status_counts']}")
    print(
        f"  - splits: ADNI train={len(splits['adni_train_test']['train_ids'])} "
        f"test={len(splits['adni_train_test']['test_ids'])} | "
        f"AIBL test={len(splits['aibl_external']['test_ids'])} | "
        f"CV folds={len(splits['adni_5fold_cv'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
