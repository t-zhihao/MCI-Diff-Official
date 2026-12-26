"""Unit and integration tests for synthetic data, CohortCleaner, FreeSurferParser,
NeuroimagingPreprocessor, leakage-free splits, and real-dataset adapters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mci_diff.constants import (
    FREESURFER_BIOMARKERS,
    NUM_BIOMARKERS,
    NUM_TIMEPOINTS,
    TIMEPOINTS_MONTHS,
    CleaningConfig,
    PreprocessConfig,
)
from mci_diff.data import (
    HAS_NIBABEL,
    ADNICohortAdapter,
    AIBLCohortAdapter,
    CohortCleaner,
    FeatureCacheIO,
    FreeSurferParser,
    LongitudinalMCIDataset,
    NeuroimagingPreprocessor,
    PreextractedFeatureAdapter,
    SMRIVolumeDataset,
    SyntheticCohortGenerator,
    SyntheticConfig,
    assert_no_patient_leakage,
    collate_longitudinal_batch,
    create_standard_splits,
    load_cleaned_cohort,
    load_splits,
    load_volume_array,
    parse_visit_month,
    save_splits,
    snap_to_canonical_timepoint,
    verify_no_patient_leakage,
)


def _generate_small_raw_cohorts(tmp_path: Path):
    cfg = SyntheticConfig(
        scale="compact",
        cohort_counts={"ADNI-1": (8, 10), "ADNI-2": (6, 8), "AIBL": (4, 6)},
        seed=42,
        volume_shape=(16, 16, 16),
        feature_dim=32,
        generate_volumes=True,
        generate_freesurfer_stats=True,
        inject_messy_cases=True,
    )
    gen = SyntheticCohortGenerator(cfg)
    raw_root = tmp_path / "raw"
    manifests = gen.generate_all_cohorts(raw_root)
    return raw_root, manifests


# ---------------------------------------------------------------------------
# 1. Visit snapping & FreeSurfer 7.4.1 stats parsing
# ---------------------------------------------------------------------------


def test_visit_month_parsing_and_canonical_snapping():
    assert TIMEPOINTS_MONTHS == (0, 6, 12, 18, 24, 36)
    assert parse_visit_month("bl") == 0.0
    assert parse_visit_month("sc") == 0.0
    assert parse_visit_month("m06") == 6.0
    assert parse_visit_month("m18") == 18.0
    assert parse_visit_month("m36") == 36.0
    assert parse_visit_month("y2") == 24.0
    assert parse_visit_month("invalid_code", month_val=12.5) == 12.5

    assert snap_to_canonical_timepoint(0.0, tolerance=3.0) == (0, 0)
    assert snap_to_canonical_timepoint(5.2, tolerance=3.0) == (6, 1)
    assert snap_to_canonical_timepoint(35.0, tolerance=3.0) == (36, 5)
    # Month 30 is 6 months from both 24 and 36 -> strictly outside +/-3m window
    assert snap_to_canonical_timepoint(30.0, tolerance=3.0) is None


def test_freesurfer_parser_exact_6_biomarkers_and_csv_fallback(tmp_path):
    gt = {
        "lh_hippocampus_vol": 3412.5,
        "rh_hippocampus_vol": 3588.25,
        "lh_entorhinal_vol": 1620.0,
        "rh_entorhinal_vol": 1710.75,
        "avg_cortical_thickness": 2.465,
        "lateral_ventricle_vol": 33420.0,
    }
    subj_dir = tmp_path / "fs_subject_001"
    FreeSurferParser.write_freesurfer_stats_dir(subj_dir, gt, subject_id="SUBJ_001")

    assert (subj_dir / "stats" / "aseg.stats").is_file()
    assert (subj_dir / "stats" / "lh.aparc.stats").is_file()
    assert (subj_dir / "stats" / "rh.aparc.stats").is_file()

    parsed = FreeSurferParser.parse_subject_dir(subj_dir)
    assert set(FREESURFER_BIOMARKERS).issubset(parsed.keys())
    for key in FREESURFER_BIOMARKERS:
        assert parsed[key] == pytest.approx(gt[key], rel=1e-4)

    # CSV fallback with ADNI-style aliases
    csv_path = tmp_path / "bio.csv"
    csv_path.write_text(
        "PTID,VISCODE2,Left-Hippocampus,Right-Hippocampus,lh_entorhinal_vol,"
        "rh_entorhinal_vol,MeanThickness,Left-Lateral-Ventricle,Right-Lateral-Ventricle\n"
        "P001,bl,3400,3500,1600,1700,2.50,15000,16000\n",
        encoding="utf-8",
    )
    csv_parsed = FreeSurferParser.parse_csv(csv_path)
    assert ("P001", "bl") in csv_parsed
    row = csv_parsed[("P001", "bl")]
    assert row["lh_hippocampus_vol"] == pytest.approx(3400.0)
    assert row["lateral_ventricle_vol"] == pytest.approx(31000.0)
    assert row["avg_cortical_thickness"] == pytest.approx(2.50)


# ---------------------------------------------------------------------------
# 2. Synthetic raw generation -> CohortCleaner QC & Real Adapters
# ---------------------------------------------------------------------------


def test_synthetic_messy_generation_and_cohort_cleaner_filtering(tmp_path):
    raw_root, manifests = _generate_small_raw_cohorts(tmp_path)

    # Confirm messy cases were genuinely injected
    for cohort in ("ADNI-1", "ADNI-2", "AIBL"):
        messy = manifests[cohort]["messy_cases"]
        for expected_key in (
            "missing_baseline",
            "baseline_cn",
            "baseline_ad",
            "censored",
            "short_followup",
            "reversion",
            "late_conversion",
            "duplicate_visit",
            "out_of_window",
        ):
            assert expected_key in messy

    cleaner = CohortCleaner(CleaningConfig(visit_tolerance_months=3.0, zscore_outlier_threshold=3.5))
    all_patients = []

    expected_clean_counts = {"ADNI-1": 18, "ADNI-2": 14, "AIBL": 10}
    for cohort in ("ADNI-1", "ADNI-2", "AIBL"):
        adapter = (
            AIBLCohortAdapter(raw_root / cohort, cohort_name="AIBL")
            if cohort == "AIBL"
            else ADNICohortAdapter(raw_root / cohort, cohort_name=cohort)
        )
        raw_rows = adapter.load_raw_metadata()
        assert len(raw_rows) > 0
        # Spot-check adapter methods directly
        first_row = raw_rows[0]
        img_path = adapter.resolve_image_path(first_row)
        assert img_path is not None and img_path.is_file()
        fs_vals = adapter.load_freesurfer_stats(first_row)
        assert set(FREESURFER_BIOMARKERS).issubset(fs_vals.keys())

        out_dir = tmp_path / "cleaned" / cohort
        patients, report = cleaner.clean_adapter(adapter, output_dir=out_dir)

        assert (out_dir / "cleaned_cohort.json").is_file()
        assert (out_dir / "cleaning_report.json").is_file()
        assert (out_dir / "cleaned_visits.csv").is_file()

        assert report["kept_patients"] == expected_clean_counts[cohort]
        assert report["dropped_patients"].get("missing_baseline", 0) >= 1
        assert report["dropped_patients"].get("non_mci_baseline", 0) >= 2
        assert report["dropped_patients"].get("ambiguous_or_censored_conversion", 0) >= 4
        assert report["dropped_scans"].get("duplicate_visit", 0) >= 1
        assert report["dropped_scans"].get("out_of_window", 0) >= 1

        # Messy biomarker rows on serial==1 were flagged
        assert report["invalid_biomarker_visits"] >= 1
        assert any(k.startswith("out_of_range:") or k.startswith("nonfinite:") for k in report["qc_flags"])

        # Round-trip cleaned_cohort.json
        reloaded = load_cleaned_cohort(out_dir)
        assert len(reloaded) == len(patients)
        assert [p.patient_id for p in reloaded] == [p.patient_id for p in patients]

        # Every kept patient must have baseline (tau=0)
        assert all(0 in p.visits for p in patients)
        all_patients.extend(patients)

    # Verify clinically coupled synthetic trajectory: pMCI loses more hippocampal volume
    # and gains more lateral ventricle volume by M36 than sMCI
    pmci_hipp_delta, smci_hipp_delta = [], []
    pmci_vent_delta, smci_vent_delta = [], []
    for p in all_patients:
        if 0 in p.visits and 5 in p.visits and p.visits[0].biomarkers_valid and p.visits[5].biomarkers_valid:
            dh = p.visits[5].biomarkers["lh_hippocampus_vol"] - p.visits[0].biomarkers["lh_hippocampus_vol"]
            dv = p.visits[5].biomarkers["lateral_ventricle_vol"] - p.visits[0].biomarkers["lateral_ventricle_vol"]
            if p.label == 1:
                pmci_hipp_delta.append(dh)
                pmci_vent_delta.append(dv)
            else:
                smci_hipp_delta.append(dh)
                smci_vent_delta.append(dv)
    assert pmci_hipp_delta and smci_hipp_delta
    assert np.mean(pmci_hipp_delta) < np.mean(smci_hipp_delta)  # stronger atrophy in pMCI
    assert np.mean(pmci_vent_delta) > np.mean(smci_vent_delta)  # stronger ventricular expansion in pMCI

    # Verify zero patient leakage across ADNI train/test, AIBL external, and 5-fold CV
    splits = create_standard_splits(all_patients, n_folds=5, seed=42, val_ratio=0.2)
    adni_split = splits["adni_train_test"]
    assert verify_no_patient_leakage(adni_split["train_ids"], adni_split["test_ids"])
    assert verify_no_patient_leakage(adni_split["train_inner"], adni_split["test_ids"], adni_split["val_ids"])
    assert_no_patient_leakage(adni_split["train_inner"], adni_split["test_ids"], adni_split["val_ids"])

    aibl_split = splits["aibl_external"]
    assert verify_no_patient_leakage(aibl_split["train_all_adni"], aibl_split["test_ids"])
    assert len(aibl_split["test_ids"]) == 10

    folds = splits["adni_5fold_cv"]
    assert len(folds) == 5
    seen_test = []
    for f in folds:
        assert verify_no_patient_leakage(f["train_ids"], f["test_ids"], f["val_ids"])
        seen_test.extend(f["test_ids"])
    assert len(seen_test) == len(set(seen_test)) == (18 + 14)

    # Save / load split JSON round-trip
    split_path = tmp_path / "splits.json"
    save_splits(splits, split_path)
    assert load_splits(split_path) == splits

    # Negative leakage check catches overlap
    assert not verify_no_patient_leakage(["P1", "P2"], ["P2", "P3"])
    with pytest.raises(AssertionError):
        assert_no_patient_leakage(["P1", "P2"], ["P3"], ["P1"])


# ---------------------------------------------------------------------------
# 3. NeuroimagingPreprocessor: dry_run & python_fallback
# ---------------------------------------------------------------------------


def test_neuroimaging_preprocessor_dry_run_and_python_fallback(tmp_path):
    src_npy = tmp_path / "scan_raw.npy"
    rng = np.random.default_rng(0)
    # Build a clean spherical brain phantom with slight bias field
    grid = np.mgrid[-1:1:20j, -1:1:20j, -1:1:20j]
    r = np.sqrt(grid[0] ** 2 + grid[1] ** 2 + grid[2] ** 2)
    phantom = np.where(r < 0.75, 100.0 * (1.0 + 0.15 * grid[0]) + rng.normal(0, 2.0, (20, 20, 20)), 0.0)
    np.save(src_npy, phantom.astype(np.float32))

    # dry_run mode verifies full FSL + ANTs command plan without needing binaries installed
    dry_cfg = PreprocessConfig(
        mode="dry_run",
        use_fnirt=True,
        run_n4_bias_correction=True,
        intensity_norm="zscore",
        target_shape=(16, 16, 16),
    )
    dry_res = NeuroimagingPreprocessor(dry_cfg).preprocess_volume(
        src_npy, tmp_path / "out_dry.nii.gz", work_dir=tmp_path / "work_dry"
    )
    assert dry_res["status"] == "dry_run"
    cmd_bins = [cmd[0] for cmd in dry_res["commands"]]
    assert "flirt" in cmd_bins
    assert "fnirt" in cmd_bins and "applywarp" in cmd_bins
    assert ("antsBrainExtraction.sh" in cmd_bins) or ("bet" in cmd_bins)
    assert "N4BiasFieldCorrection" in cmd_bins
    assert "ResampleImage" in cmd_bins
    assert "fslstats" in cmd_bins and "fslmaths" in cmd_bins

    # python_fallback mode on .npy with zscore normalization
    fb_cfg = PreprocessConfig(
        mode="python_fallback",
        intensity_norm="zscore",
        target_shape=(12, 14, 12),
        output_format="npy",
        overwrite=True,
    )
    out_npy = tmp_path / "out_fb.npy"
    fb_res = NeuroimagingPreprocessor(fb_cfg).preprocess_volume(src_npy, out_npy)
    assert fb_res["status"] == "success"
    vol = load_volume_array(fb_res["output_path"])
    assert vol.shape == (12, 14, 12)
    assert np.isfinite(vol).all()
    brain_voxels = vol[vol != 0]
    assert brain_voxels.size > 0
    assert abs(float(brain_voxels.mean())) < 0.1
    assert 0.8 < float(brain_voxels.std()) < 1.2

    # percentile normalization + NIfTI (.nii.gz) round-trip when nibabel is installed
    pct_cfg = PreprocessConfig(
        mode="python_fallback",
        intensity_norm="percentile",
        target_shape=(12, 12, 12),
        output_format="nii.gz" if HAS_NIBABEL else "npy",
        overwrite=True,
    )
    pct_res = NeuroimagingPreprocessor(pct_cfg).preprocess_volume(
        src_npy, tmp_path / ("out_pct.nii.gz" if HAS_NIBABEL else "out_pct.npy")
    )
    assert pct_res["status"] == "success"
    pct_vol = load_volume_array(pct_res["output_path"])
    assert pct_vol.shape == (12, 12, 12)
    assert pct_vol.min() >= -1e-6 and pct_vol.max() <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 4. Datasets, FeatureCacheIO (.npz & .pt), and PreextractedFeatureAdapter
# ---------------------------------------------------------------------------


def test_datasets_feature_cache_and_preextracted_adapter(tmp_path):
    raw_root, _ = _generate_small_raw_cohorts(tmp_path)
    adapter = ADNICohortAdapter(raw_root / "ADNI-1", cohort_name="ADNI-1")
    patients, _ = CohortCleaner().clean_adapter(adapter)

    # SMRIVolumeDataset loads 3D scans as [1, Dx, Dy, Dz]
    vol_ds = SMRIVolumeDataset.from_patients(patients[:3], prefer_preprocessed=False, target_shape=(16, 16, 16))
    assert len(vol_ds) > 0
    sample_vol = vol_ds[0]
    assert sample_vol["volume"].shape == (1, 16, 16, 16)
    assert torch.isfinite(sample_vol["volume"]).all()

    # LongitudinalMCIDataset contract & collate
    n, d = len(patients), 32
    feats = torch.randn(n, NUM_TIMEPOINTS, d)
    ds = LongitudinalMCIDataset(patients, features=feats)
    item = ds[0]
    assert set(item.keys()) == {
        "patient_id",
        "cohort",
        "label",
        "features",
        "mask",
        "biomarkers",
        "biomarker_mask",
        "demographics",
        "image_paths",
    }
    assert item["features"].shape == (NUM_TIMEPOINTS, d)
    assert item["mask"].shape == (NUM_TIMEPOINTS,) and item["mask"].dtype == torch.bool
    assert item["biomarkers"].shape == (NUM_TIMEPOINTS, NUM_BIOMARKERS)
    assert item["biomarker_mask"].shape == (NUM_TIMEPOINTS,) and item["biomarker_mask"].dtype == torch.bool
    assert len(item["image_paths"]) == NUM_TIMEPOINTS

    batch = collate_longitudinal_batch([ds[0], ds[1], ds[2]])
    assert batch["features"].shape == (3, NUM_TIMEPOINTS, d)
    assert batch["mask"].shape == (3, NUM_TIMEPOINTS)
    assert batch["label"].shape == (3,) and batch["label"].dtype == torch.long

    # FeatureCacheIO .npz and .pt save/load + PreextractedFeatureAdapter
    tensors = ds.get_tensors()
    common_kwargs = dict(
        patient_ids=[p.patient_id for p in patients],
        features=tensors["features"],
        mask=tensors["mask"],
        labels=tensors["label"],
        biomarkers=tensors["biomarkers"],
        biomarker_mask=tensors["biomarker_mask"],
        cohorts=[p.cohort for p in patients],
        demographics=[p.demographics() for p in patients],
        image_paths=[p.image_paths() for p in patients],
        metadata={"feature_dim": d, "num_patients": n},
    )
    for ext in (".npz", ".pt"):
        cache_path = tmp_path / f"features{ext}"
        FeatureCacheIO.save(cache_path, **common_kwargs)
        loaded = FeatureCacheIO.load(cache_path)
        assert loaded["patient_ids"] == common_kwargs["patient_ids"]
        assert tuple(loaded["features"].shape) == (n, NUM_TIMEPOINTS, d)

        pre_adapter = PreextractedFeatureAdapter(cache_path, cohort_name="ADNI-1")
        pre_meta = pre_adapter.load_raw_metadata()
        assert len(pre_meta) > 0
        ds_from_cache = LongitudinalMCIDataset.from_feature_cache(cache_path)
        assert len(ds_from_cache) == n
        assert torch.allclose(ds_from_cache[0]["features"], ds[0]["features"], atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Real-Data Audit Regressions (DX_bl, ADNIGO/ADNI3, Whole-head MNI152)
# ---------------------------------------------------------------------------


def test_real_adni_audit_regressions(tmp_path):
    # (a) DX_bl-only CSV without longitudinal DX column must NOT propagate MCI to follow-ups
    dxbl_csv = tmp_path / "dxbl_only.csv"
    dxbl_csv.write_text(
        "PTID,ORIGPROT,VISCODE2,DX_bl,PTGENDER,AGE,MMSE\n"
        "002_S_0001,ADNI1,bl,MCI,Male,74.0,27\n"
        "002_S_0001,ADNI1,m18,MCI,Male,74.0,26\n"
        "002_S_0001,ADNI1,m36,MCI,Male,74.0,26\n",
        encoding="utf-8",
    )
    adapter = ADNICohortAdapter(metadata_csv=dxbl_csv, cohort_name="ADNI-1")
    patients_dxbl, report_dxbl = CohortCleaner().clean_adapter(adapter)
    assert len(patients_dxbl) == 0
    assert report_dxbl["dropped_patients"].get("ambiguous_or_censored_conversion", 0) == 1

    # (b) Real ADNIMERGE containing ADNIGO & ADNI3 alongside ADNI1/ADNI2 must NOT crash splits
    mixed_csv = tmp_path / "adnimerge_mixed.csv"
    mixed_csv.write_text(
        "PTID,ORIGPROT,VISCODE2,DX_bl,DX,PTGENDER,AGE,MMSE\n"
        "P_A1_1,ADNI1,bl,MCI,MCI,M,74,27\n"
        "P_A1_1,ADNI1,m24,MCI,MCI,M,74,27\n"
        "P_A1_2,ADNI1,bl,MCI,MCI,F,75,26\n"
        "P_A1_2,ADNI1,m24,MCI,AD,F,75,23\n"
        "P_A2_1,ADNI2,bl,MCI,MCI,M,71,28\n"
        "P_A2_1,ADNI2,m24,MCI,MCI,M,71,28\n"
        "P_GO_1,ADNIGO,bl,MCI,MCI,F,72,27\n"
        "P_GO_1,ADNIGO,m24,MCI,MCI,F,72,27\n"
        "P_A3_1,ADNI3,bl,MCI,MCI,M,73,27\n"
        "P_A3_1,ADNI3,m24,MCI,AD,M,73,22\n",
        encoding="utf-8",
    )
    mixed_patients, _ = CohortCleaner().clean_adapter(ADNICohortAdapter(metadata_csv=mixed_csv))
    assert len(mixed_patients) == 5
    splits = create_standard_splits(mixed_patients, n_folds=2, seed=42, val_ratio=0.0)
    assert set(splits["adni_train_test"]["train_ids"]) == {"P_A1_1", "P_A1_2"}
    assert set(splits["adni_train_test"]["test_ids"]) == {"P_A2_1"}
    assert "ADNI-GO" in splits["excluded_cohorts"] and "ADNI-3" in splits["excluded_cohorts"]

    # allowed_cohorts cleanly filters out non-matching protocols
    filtered_patients, filtered_rep = CohortCleaner(
        CleaningConfig(allowed_cohorts=("ADNI-1", "ADNI-2"))
    ).clean_adapter(ADNICohortAdapter(metadata_csv=mixed_csv))
    assert len(filtered_patients) == 3
    assert filtered_rep["dropped_patients"].get("excluded_cohort", 0) == 2

    # (c) Whole-head MNI152 default template for fnirt and antsBrainExtraction.sh -e
    default_cfg = PreprocessConfig(mode="dry_run", use_fnirt=True)
    assert default_cfg.mni152_template.endswith("MNI152_T1_1mm.nii.gz")
    assert "_brain.nii.gz" not in default_cfg.mni152_template
    cmds = NeuroimagingPreprocessor(default_cfg).build_commands(
        tmp_path / "in.nii.gz", tmp_path / "out.nii.gz", work_dir=tmp_path / "work"
    )
    fnirt_cmd = next(c for c in cmds if c[0] == "fnirt")
    assert any("MNI152_T1_1mm.nii.gz" in tok for tok in fnirt_cmd)
    ants_cmds = [c for c in cmds if c[0] == "antsBrainExtraction.sh"]
    if ants_cmds:
        ants_cmd = ants_cmds[0]
        assert ants_cmd[ants_cmd.index("-e") + 1].endswith("MNI152_T1_1mm.nii.gz")
        assert ants_cmd[ants_cmd.index("-m") + 1].endswith("MNI152_T1_1mm_brain_mask.nii.gz")

