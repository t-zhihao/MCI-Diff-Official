#!/usr/bin/env python3
"""End-to-end MCI-Diff pipeline runner for synthetic or real ADNI/AIBL data.

Executes all 8 stages:
  (1) Synthetic raw cohort generation (when --generate-synthetic or synthetic raw data missing)
  (2) Cohort cleaning, FreeSurfer 7.4.1 parsing/QC, preprocessing & leakage-free splits
  (3) 3D HFCN feature extraction (or pre-extracted feature cache loading)
  (4) Cross-sectional HFCN & Longitudinal Oracle HFCN+ baselines
  (5) Stage 1 Algorithm 1 Progressive Multi-Task Diffusion training
  (6) Stage 2 Linguistic Compass fitting + HF instruction-tuning JSONL export (+ optional HF LoRA SFT)
  (7) Algorithm 2 Autoregressive Clinical Plausibility Sampling (ADNI-2 / AIBL / 5-fold CV)
  (8) Downstream HFCN+ evaluation, results_summary.json, and diagnostic PNG plots (Fig 4 & Fig 6)
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from mci_diff.compass.adapter import FeatureQuantizationAdapter
from mci_diff.compass.backends import CompassDatasetBuilder, create_compass_backend
from mci_diff.compass.sampler import (
    LLMGuidedAutoregressiveSampler,
    SamplingConfig,
    evaluate_biomarker_mae_and_stability,
    summarize_score_distribution,
)
from mci_diff.constants import (
    FREESURFER_BIOMARKERS,
    NUM_TIMEPOINTS,
    TIMEPOINTS_MONTHS,
    CleaningConfig,
    PatientRecord,
    PreprocessConfig,
)
from mci_diff.data.cleaning import (
    assert_no_patient_leakage,
    create_standard_splits,
    load_cleaned_cohort,
    load_splits,
    save_splits,
)
from mci_diff.data.dataset import (
    FeatureCacheIO,
    LongitudinalMCIDataset,
    SMRIVolumeDataset,
    collate_longitudinal_batch,
)
from mci_diff.models.classifier import (
    CrossSectionalClassifier,
    HFCNPlusClassifier,
    compute_class_weights,
    evaluate_classifier,
    train_classifier,
)
from mci_diff.models.diffusion import ConditionalTransformerDenoiser, GaussianDiffusion
from mci_diff.models.hfcn import (
    HFCNFeatureExtractor,
    extract_sequence_features,
    resolve_device,
    train_hfcn_extractor,
)
from mci_diff.models.progressive_trainer import (
    ProgressiveMultiTaskTrainer,
    ProgressiveTrainingConfig,
)
from scripts.clean_dataset import clean_and_preprocess_dataset
from scripts.generate_synthetic_data import build_synthetic_config, generate_synthetic_data


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert tensors, numpy values, Paths, and non-finite floats to strict JSON types."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def write_json(path: str | Path, payload: Any) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(to_jsonable(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return dest


def _verify_all_splits_no_leakage(splits: dict[str, Any]) -> None:
    adni = splits["adni_train_test"]
    assert_no_patient_leakage(adni["train_ids"], adni["test_ids"])
    assert_no_patient_leakage(adni["train_inner"], adni["test_ids"], adni["val_ids"])
    aibl = splits["aibl_external"]
    assert_no_patient_leakage(aibl["train_all_adni"], aibl["test_ids"])
    for fold in splits["adni_5fold_cv"]:
        assert_no_patient_leakage(fold["train_ids"], fold["test_ids"], fold["val_ids"])


def _make_longitudinal_loader(
    dataset: LongitudinalMCIDataset, batch_size: int, shuffle: bool = False
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=max(1, min(batch_size, max(1, len(dataset)))),
        shuffle=shuffle,
        collate_fn=collate_longitudinal_batch,
    )


def _evaluate_generated_trajectories(
    classifier: HFCNPlusClassifier,
    generated_features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    mask_all = torch.ones(generated_features.shape[:2], dtype=torch.bool)
    loader = DataLoader(
        TensorDataset(generated_features.detach().cpu().float(), mask_all, labels.detach().cpu().long()),
        batch_size=max(1, min(batch_size, len(labels))),
        shuffle=False,
    )
    res = evaluate_classifier(classifier, loader, device=device)
    return {k: float(res[k]) for k in ("ACC", "SEN", "SPE", "AUC")}


@torch.no_grad()
def _score_real_transitions(
    compass: Any,
    adapter: FeatureQuantizationAdapter,
    features: torch.Tensor,
    mask: torch.Tensor,
    biomarkers: torch.Tensor,
    biomarker_mask: torch.Tensor,
    max_patients: int | None = None,
) -> torch.Tensor:
    """Evaluate plausibility ratings (1-5) on real observed consecutive scan pairs."""
    n = len(features) if max_patients is None else min(len(features), max_patients)
    if n == 0:
        return torch.zeros((0,), dtype=torch.long)
    feat = features[:n]
    m = mask[:n]
    bio = biomarkers[:n]
    bmask = biomarker_mask[:n]
    collected: list[int] = []
    for tau in range(1, NUM_TIMEPOINTS):
        valid = m[:, tau - 1] & m[:, tau]
        if not valid.any():
            continue
        prev_x = feat[valid, tau - 1]
        cand_x = feat[valid, tau].unsqueeze(1)
        prev_b = bio[valid, tau - 1] if bmask[valid, tau - 1].all() else None
        step_months = TIMEPOINTS_MONTHS[tau] - TIMEPOINTS_MONTHS[tau - 1]
        rows = compass.score_candidates_batch(
            prev_x, cand_x, step_months, adapter, prev_biomarkers=prev_b
        )
        collected.extend(int(row[0].rating) for row in rows)
    return torch.tensor(collected, dtype=torch.long)


def prepare_cohort_and_features(
    cfg: dict[str, Any],
    output_dir: Path,
    *,
    generate_synthetic: bool = False,
    skip_cleaning: bool = False,
    preextracted_cache: str | Path | None = None,
    preprocess_mode: str | None = None,
    device: torch.device,
) -> dict[str, Any]:
    """Run Stages (1) Generation, (2) Cleaning/QC/Splits, and (3) 3D HFCN Feature Extraction."""
    data_cfg = cfg.get("data", {})
    exp_cfg = cfg.get("experiment", {})
    hfcn_cfg = cfg.get("hfcn", {})
    seed = int(exp_cfg.get("seed", 42))
    n_folds = int(data_cfg.get("cv_folds", 5))
    prep_cfg_dict = data_cfg.get("preprocessing", {})
    mode_prep = preprocess_mode or prep_cfg_dict.get("mode", "python_fallback")
    target_shape = tuple(int(x) for x in prep_cfg_dict.get("target_shape", (32, 32, 32)))

    raw_root = Path(data_cfg.get("raw_root", output_dir / "raw_synthetic"))
    cleaned_dir = Path(data_cfg.get("cleaned_dir", output_dir / "cleaned"))
    feature_cache_dir = Path(data_cfg.get("feature_cache_dir", output_dir / "features"))
    feature_cache_path = feature_cache_dir / "longitudinal_features.npz"

    # Branch A: Pre-extracted feature cache directly plugged in
    cache_override = preextracted_cache or (
        data_cfg.get("preextracted_dir") if data_cfg.get("use_preextracted_features") else None
    )
    if cache_override:
        cache_path = Path(cache_override)
        if cache_path.is_dir():
            candidates = list(cache_path.glob("*.npz")) + list(cache_path.glob("*.pt"))
            if not candidates:
                raise FileNotFoundError(f"No .npz/.pt feature cache found in {cache_path}")
            cache_path = sorted(candidates)[0]
        full_dataset = LongitudinalMCIDataset.from_feature_cache(cache_path)
        patients = full_dataset.patients
        splits_path = cleaned_dir / "splits.json"
        if splits_path.is_file():
            splits = load_splits(splits_path)
        else:
            splits = create_standard_splits(patients, n_folds=n_folds, seed=seed)
            save_splits(splits, splits_path)
        _verify_all_splits_no_leakage(splits)
        cleaning_report = {
            "source": "preextracted_feature_cache",
            "cache_path": str(cache_path.resolve()),
            "kept_patients": len(patients),
            "kept_visits": sum(p.num_present_visits for p in patients),
        }
        return {
            "patients": patients,
            "dataset": full_dataset,
            "splits": splits,
            "cleaning_report": cleaning_report,
            "feature_cache_path": cache_path,
            "raw_root": raw_root,
            "cleaned_dir": cleaned_dir,
            "hfcn_history": None,
            "is_preextracted": True,
        }

    # Stage (1): Synthetic raw cohort generation
    data_mode = str(data_cfg.get("mode", "synthetic")).lower()
    need_gen = generate_synthetic or (
        data_mode == "synthetic" and not (raw_root / "ADNI-1" / "metadata.csv").is_file()
    )
    if need_gen:
        syn_config = build_synthetic_config(cfg)
        print(f"[Stage 1/8] Generating raw synthetic cohorts -> {raw_root}")
        generate_synthetic_data(raw_root, syn_config)

    # Stage (2): Data cleaning, FreeSurfer QC, neuroimaging preprocessing & leakage-free splits
    cohort_json = cleaned_dir / "cleaned_cohort.json"
    splits_json = cleaned_dir / "splits.json"
    report_json = cleaned_dir / "cleaning_report.json"
    if skip_cleaning and cohort_json.is_file() and splits_json.is_file():
        print(f"[Stage 2/8] Loading existing cleaned cohort & splits from {cleaned_dir}")
        patients = load_cleaned_cohort(cohort_json)
        splits = load_splits(splits_json)
        cleaning_report = json.loads(report_json.read_text(encoding="utf-8")) if report_json.is_file() else {}
    else:
        print(f"[Stage 2/8] Cleaning cohorts (preprocess mode={mode_prep}) -> {cleaned_dir}")
        cleaning_cfg = CleaningConfig(
            conversion_horizon_months=float(data_cfg.get("conversion_horizon_months", 36.0)),
            visit_tolerance_months=float(data_cfg.get("visit_tolerance_months", 3.0)),
            require_baseline=bool(data_cfg.get("require_baseline", True)),
            min_visits=int(data_cfg.get("min_visits_per_patient", 1)),
            n_cv_folds=n_folds,
            cv_seed=seed,
        )
        preprocess_cfg = PreprocessConfig(mode=mode_prep, target_shape=target_shape)
        patients, cleaning_report, splits = clean_and_preprocess_dataset(
            raw_root=raw_root,
            output_dir=cleaned_dir,
            cohort="synthetic" if data_mode == "synthetic" else "all",
            preprocess_mode=mode_prep,
            cleaning_config=cleaning_cfg,
            preprocess_config=preprocess_cfg,
            n_folds=n_folds,
            seed=seed,
        )
    _verify_all_splits_no_leakage(splits)

    # Stage (3): 3D HFCN feature extractor training (on ADNI-1 train ONLY -> zero test leakage) & extraction
    print(f"[Stage 3/8] Training 3D HFCN extractor on ADNI-1 train split & extracting features -> {feature_cache_path}")
    adni_split = splits["adni_train_test"]
    hfcn_train_ids = adni_split["train_inner"] or adni_split["train_ids"]
    hfcn_val_ids = adni_split["val_ids"]

    full_dataset, hfcn_history = train_and_extract_hfcn_features(
        patients,
        hfcn_train_ids,
        hfcn_val_ids,
        cfg,
        device=device,
        seed=seed,
        checkpoint_path=output_dir / "checkpoints" / "hfcn_extractor.pt",
        feature_cache_path=feature_cache_path,
    )

    return {
        "patients": patients,
        "dataset": full_dataset,
        "splits": splits,
        "cleaning_report": cleaning_report,
        "feature_cache_path": feature_cache_path,
        "raw_root": raw_root,
        "cleaned_dir": cleaned_dir,
        "hfcn_history": hfcn_history,
        "is_preextracted": False,
    }


def train_and_extract_hfcn_features(
    all_patients: list[PatientRecord],
    train_ids: list[str],
    val_ids: list[str],
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    *,
    extract_ids: list[str] | None = None,
    checkpoint_path: Path | None = None,
    feature_cache_path: Path | None = None,
) -> tuple[LongitudinalMCIDataset, dict[str, Any]]:
    """Train 3D HFCN strictly on (train_ids, val_ids) and extract [N, 6, D] features."""
    data_cfg = cfg.get("data", {})
    hfcn_cfg = cfg.get("hfcn", {})
    prep_cfg_dict = data_cfg.get("preprocessing", {})
    target_shape = tuple(int(x) for x in prep_cfg_dict.get("target_shape", (32, 32, 32)))

    patient_by_id = {p.patient_id: p for p in all_patients}
    train_patients = [patient_by_id[pid] for pid in train_ids if pid in patient_by_id]
    val_patients = [patient_by_id[pid] for pid in val_ids if pid in patient_by_id]
    target_patients = (
        [patient_by_id[pid] for pid in extract_ids if pid in patient_by_id]
        if extract_ids is not None
        else list(all_patients)
    )

    train_vol_ds = SMRIVolumeDataset.from_patients(
        train_patients, prefer_preprocessed=True, target_shape=target_shape, normalize=True
    )
    if len(train_vol_ds) == 0:
        raise RuntimeError(
            "No 3D sMRI volumes found for training patients. Provide raw/preprocessed volumes or --preextracted-cache."
        )
    val_vol_ds = (
        SMRIVolumeDataset.from_patients(
            val_patients, prefer_preprocessed=True, target_shape=target_shape, normalize=True
        )
        if val_patients
        else None
    )
    hfcn_bs = int(hfcn_cfg.get("batch_size", 16))
    train_vol_loader = DataLoader(train_vol_ds, batch_size=min(hfcn_bs, len(train_vol_ds)), shuffle=True)
    val_vol_loader = (
        DataLoader(val_vol_ds, batch_size=min(hfcn_bs, len(val_vol_ds)), shuffle=False)
        if val_vol_ds and len(val_vol_ds) > 0
        else None
    )

    feature_dim = int(hfcn_cfg.get("feature_dim", 64))
    hfcn_model = HFCNFeatureExtractor(
        in_channels=1,
        feature_dim=feature_dim,
        num_classes=2,
        base_channels=int(hfcn_cfg.get("base_channels", 16)),
        dropout=float(hfcn_cfg.get("dropout", 0.1)),
    )
    scan_labels = [sample["label"] for sample in train_vol_ds.samples]
    hfcn_weights = compute_class_weights(scan_labels)
    hfcn_history = train_hfcn_extractor(
        hfcn_model,
        train_vol_loader,
        val_vol_loader,
        epochs=int(hfcn_cfg.get("epochs", 4)),
        lr=float(hfcn_cfg.get("lr", 5e-4)),
        weight_decay=float(hfcn_cfg.get("weight_decay", 1e-4)),
        class_weights=hfcn_weights,
        device=device,
        save_path=checkpoint_path,
        seed=seed,
    )

    extract_vol_ds = SMRIVolumeDataset.from_patients(
        target_patients, prefer_preprocessed=True, target_shape=target_shape, normalize=True
    )
    extract_vol_loader = DataLoader(
        extract_vol_ds, batch_size=min(hfcn_bs * 2, max(1, len(extract_vol_ds))), shuffle=False
    )
    patient_order = [p.patient_id for p in target_patients]
    extracted = extract_sequence_features(
        hfcn_model, extract_vol_loader, device=device, num_timepoints=NUM_TIMEPOINTS, patient_order=patient_order
    )

    canonical_mask = torch.tensor([p.present_mask() for p in target_patients], dtype=torch.bool)
    features = extracted["features"].clone().masked_fill(~canonical_mask.unsqueeze(-1), 0.0)

    if feature_cache_path is not None:
        labels = torch.tensor([p.label for p in target_patients], dtype=torch.long)
        biomarkers = torch.tensor([p.biomarker_matrix() for p in target_patients], dtype=torch.float32)
        biomarker_mask = (
            torch.tensor([p.biomarker_mask() for p in target_patients], dtype=torch.bool) & canonical_mask
        )
        FeatureCacheIO.save(
            feature_cache_path,
            patient_ids=patient_order,
            features=features,
            mask=canonical_mask,
            labels=labels,
            biomarkers=biomarkers,
            biomarker_mask=biomarker_mask,
            cohorts=[p.cohort for p in target_patients],
            demographics=[p.demographics() for p in target_patients],
            image_paths=[p.image_paths(prefer_preprocessed=True) for p in target_patients],
            metadata={
                "feature_dim": feature_dim,
                "num_patients": len(target_patients),
                "num_timepoints": NUM_TIMEPOINTS,
                "num_biomarkers": len(FREESURFER_BIOMARKERS),
                "timepoints_months": list(TIMEPOINTS_MONTHS),
                "biomarker_names": list(FREESURFER_BIOMARKERS),
                "patient_ids": patient_order,
            },
        )
    return LongitudinalMCIDataset(target_patients, features), hfcn_history


def train_baselines(
    full_dataset: LongitudinalMCIDataset,
    train_inner_ids: list[str],
    val_ids: list[str],
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    checkpoint_dir: Path | None = None,
) -> tuple[CrossSectionalClassifier, HFCNPlusClassifier]:
    """Stage (4): Train Cross-sectional HFCN and Longitudinal Oracle HFCN+ classifiers."""
    cls_cfg = cfg.get("classifier", {})
    feature_dim = full_dataset.feature_dim
    bs = int(cls_cfg.get("batch_size", 32))
    epochs = int(cls_cfg.get("epochs", 12))
    lr = float(cls_cfg.get("lr", 5e-4))
    wd = float(cls_cfg.get("weight_decay", 1e-4))
    use_cw = bool(cls_cfg.get("use_class_weights", True))

    train_sub = full_dataset.subset(train_inner_ids)
    val_sub = full_dataset.subset(val_ids) if val_ids else None
    train_loader = _make_longitudinal_loader(train_sub, bs, shuffle=True)
    val_loader = _make_longitudinal_loader(val_sub, bs, shuffle=False) if val_sub and len(val_sub) > 0 else None

    cross_clf = CrossSectionalClassifier(
        feature_dim=feature_dim,
        num_classes=2,
        dropout=float(cls_cfg.get("dropout", 0.1)),
    )
    train_classifier(
        cross_clf,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=wd,
        auto_class_weights=use_cw,
        device=device,
        save_path=(checkpoint_dir / "cross_sectional_hfcn.pt") if checkpoint_dir else None,
        seed=seed,
        selection_metric="AUC",
    )

    hfcn_plus = HFCNPlusClassifier(
        feature_dim=feature_dim,
        num_timepoints=NUM_TIMEPOINTS,
        num_classes=2,
        num_layers=int(cls_cfg.get("num_layers", 2)),
        nhead=int(cls_cfg.get("nhead", 8)),
        dim_feedforward=int(cls_cfg.get("dim_feedforward", 4 * feature_dim)),
        dropout=float(cls_cfg.get("dropout", 0.1)),
        pooling="cls",
    )
    train_classifier(
        hfcn_plus,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=wd,
        auto_class_weights=use_cw,
        device=device,
        save_path=(checkpoint_dir / "hfcn_plus_classifier.pt") if checkpoint_dir else None,
        seed=seed + 1,
        selection_metric="AUC",
    )
    return cross_clf, hfcn_plus


def train_stage1_diffusion(
    train_dataset: LongitudinalMCIDataset,
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    *,
    overrides: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
) -> tuple[ConditionalTransformerDenoiser, GaussianDiffusion, dict[str, Any]]:
    """Stage (5): Algorithm 1 Progressive Multi-Task Sequence Reconstruction Training."""
    diff_cfg = cfg.get("diffusion", {})
    prog_cfg = dict(cfg.get("progressive_training", {}))
    if overrides:
        prog_cfg.update(overrides)

    feature_dim = train_dataset.feature_dim
    denoiser = ConditionalTransformerDenoiser(
        feature_dim=feature_dim,
        num_timepoints=NUM_TIMEPOINTS,
        num_layers=int(diff_cfg.get("num_layers", 4)),
        nhead=int(diff_cfg.get("nhead", 8)),
        dim_feedforward=int(diff_cfg.get("dim_feedforward", 4 * feature_dim)),
        dropout=float(diff_cfg.get("dropout", 0.1)),
    )
    diffusion = GaussianDiffusion(
        num_steps=int(diff_cfg.get("num_steps", 40)),
        beta_start=float(diff_cfg.get("beta_start", 1e-4)),
        beta_end=float(diff_cfg.get("beta_end", 0.02)),
    )
    betas_raw = prog_cfg.get("betas", (0.9, 0.999))
    trainer_cfg = ProgressiveTrainingConfig(
        max_difficulty=int(prog_cfg.get("max_difficulty", 4)),
        epochs_per_phase=int(prog_cfg.get("epochs_per_phase", 3)),
        batch_size=int(prog_cfg.get("batch_size", 32)),
        grad_accum_steps=int(prog_cfg.get("grad_accum_steps", 2)),
        lr=float(prog_cfg.get("lr", 1e-4)),
        betas=(float(betas_raw[0]), float(betas_raw[1])),
        weight_decay=float(prog_cfg.get("weight_decay", 0.0)),
        warmup_ratio=float(prog_cfg.get("warmup_ratio", 0.1)),
        use_interpolation_task=bool(prog_cfg.get("use_interpolation_task", True)),
        use_interpolation_aug=bool(prog_cfg.get("use_interpolation_aug", True)),
        use_extrapolation_task=bool(prog_cfg.get("use_extrapolation_task", True)),
        use_extrapolation_aug=bool(prog_cfg.get("use_extrapolation_aug", True)),
        device=str(device),
        seed=seed,
        num_timepoints=NUM_TIMEPOINTS,
    )
    trainer = ProgressiveMultiTaskTrainer(denoiser, diffusion, trainer_cfg)
    history = trainer.train(train_dataset, verbose=False)
    if checkpoint_path is not None:
        trainer.save_checkpoint(checkpoint_path)
    return trainer.denoiser.eval(), trainer.diffusion.eval(), history


def fit_stage2_compass(
    train_dataset: LongitudinalMCIDataset,
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    *,
    backend_override: str | None = None,
    run_hf_sft: bool | None = None,
    export_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> tuple[FeatureQuantizationAdapter, Any, dict[str, Any]]:
    """Stage (6): Fit FeatureQuantizationAdapter + Compass backend and export HF SFT JSONL."""
    compass_cfg = cfg.get("compass", {})
    adapter_cfg = compass_cfg.get("adapter", {})
    backend = backend_override or str(compass_cfg.get("backend", "surrogate"))

    tensors = train_dataset.get_tensors()
    train_features = tensors["features"]
    train_mask = tensors["mask"]
    train_biomarkers = tensors["biomarkers"]
    train_bio_mask = tensors["biomarker_mask"]

    adapter = FeatureQuantizationAdapter(
        num_bins=int(adapter_cfg.get("num_bins", 64)),
        n_tokens=int(adapter_cfg.get("n_tokens", 32)),
        strategy=str(adapter_cfg.get("strategy", "quantile")),
        ablate_adaptation=False,
    ).fit(train_features, mask=train_mask)

    if checkpoint_dir is not None:
        adapter.save(checkpoint_dir / "feature_adapter.json")

    jsonl_path: Path | None = None
    jsonl_records = 0
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = export_dir / "compass_train.jsonl"
        CompassDatasetBuilder.export_jsonl(
            jsonl_path,
            train_features,
            train_biomarkers,
            adapter,
            mask=train_mask,
            biomarker_mask=train_bio_mask,
        )
        jsonl_records = len(CompassDatasetBuilder.load_jsonl(jsonl_path))

    extra_kwargs: dict[str, Any] = {}
    backend_norm = {"local_surrogate": "surrogate", "huggingface": "hf_lora", "openai": "openai_api"}.get(
        backend, backend
    )
    if backend_norm == "surrogate":
        extra_kwargs.update(device=str(device), seed=seed)
    elif backend_norm == "hf_lora":
        extra_kwargs.update(device=str(device))
        env_llm_path = os.environ.get("MCI_DIFF_LLM_PATH", "").strip()
        if env_llm_path:
            extra_kwargs["model_name_or_path"] = env_llm_path
            if Path(env_llm_path).exists():
                extra_kwargs["local_files_only"] = True
        if jsonl_path is not None:
            extra_kwargs["export_jsonl_path"] = str(jsonl_path)
        if checkpoint_dir is not None:
            extra_kwargs["adapter_save_dir"] = str(checkpoint_dir / "hf_lora_adapter")
        if run_hf_sft is not None:
            extra_kwargs["run_sft"] = bool(run_hf_sft)

    compass = create_compass_backend(backend_norm, cfg, **extra_kwargs)
    fit_info = compass.fit(
        train_features,
        train_biomarkers,
        train_mask,
        adapter,
        biomarker_mask=train_bio_mask,
        output_dir=str(export_dir) if export_dir is not None else None,
    )
    if backend_norm == "surrogate" and checkpoint_dir is not None:
        compass.save(checkpoint_dir / "surrogate_compass.pt")

    meta = {
        "backend": backend_norm,
        "jsonl_path": str(jsonl_path) if jsonl_path is not None else None,
        "jsonl_num_records": jsonl_records,
        "fit_info": fit_info,
    }
    return adapter, compass, meta


def evaluate_cohort_split(
    test_dataset: LongitudinalMCIDataset,
    cross_clf: CrossSectionalClassifier,
    hfcn_plus: HFCNPlusClassifier,
    denoiser: ConditionalTransformerDenoiser,
    diffusion: GaussianDiffusion,
    adapter: FeatureQuantizationAdapter,
    compass: Any,
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    *,
    backend_name: str = "surrogate",
    include_diagnostics: bool = True,
) -> dict[str, Any]:
    """Run Algorithm 2 sampling + downstream HFCN+ and baseline evaluation on one test cohort."""
    cls_bs = int(cfg.get("classifier", {}).get("batch_size", 32))
    compass_cfg = cfg.get("compass", {})
    num_candidates = int(compass_cfg.get("num_candidates", 20))
    use_llm = bool(compass_cfg.get("use_llm_guidance", True))
    use_adapt = bool(compass_cfg.get("use_feature_adaptation", True))

    test_loader = _make_longitudinal_loader(test_dataset, cls_bs, shuffle=False)
    cross_res = evaluate_classifier(cross_clf, test_loader, device=device)
    oracle_res = evaluate_classifier(hfcn_plus, test_loader, device=device)

    tensors = test_dataset.get_tensors()
    test_features = tensors["features"]
    test_mask = tensors["mask"]
    test_labels = tensors["label"]
    test_biomarkers = tensors["biomarkers"]
    test_bio_mask = tensors["biomarker_mask"]
    baseline_x = test_features[:, 0, :].to(device)

    sampler = LLMGuidedAutoregressiveSampler()
    guided_cfg = SamplingConfig(
        num_candidates=num_candidates,
        use_llm_guidance=use_llm,
        use_feature_adaptation=use_adapt,
        seed=seed,
        evaluate_unguided_scores=True,
    )
    guided_out = sampler.sample(
        baseline_x,
        diffusion,
        denoiser,
        adapter=adapter,
        compass=compass,
        baseline_biomarkers=None,
        config=guided_cfg,
    )
    guided_metrics = _evaluate_generated_trajectories(
        hfcn_plus, guided_out.generated_sequence, test_labels, device=device, batch_size=cls_bs
    )

    out: dict[str, Any] = {
        "num_patients": len(test_dataset),
        "metrics": {
            "cross_sectional_hfcn": {k: float(cross_res[k]) for k in ("ACC", "SEN", "SPE", "AUC")},
            "longitudinal_oracle_hfcn_plus": {k: float(oracle_res[k]) for k in ("ACC", "SEN", "SPE", "AUC")},
            "mci_diff": guided_metrics,
        },
        "plausibility": {
            "generated_llm": summarize_score_distribution(guided_out.selected_ratings),
        },
        "guided_sequence": guided_out.generated_sequence.detach().cpu(),
        "guided_ratings": guided_out.selected_ratings.detach().cpu(),
    }

    if include_diagnostics:
        # Run unguided ablation trajectory for Fig 4 (t-SNE drift) & Fig 6 (score distribution)
        score_unguided = backend_name == "surrogate"
        unguided_cfg = SamplingConfig(
            num_candidates=1 if not score_unguided else num_candidates,
            use_llm_guidance=False,
            use_feature_adaptation=use_adapt,
            seed=seed,
            evaluate_unguided_scores=score_unguided,
        )
        unguided_out = sampler.sample(
            baseline_x,
            diffusion,
            denoiser,
            adapter=adapter,
            compass=compass if score_unguided else None,
            baseline_biomarkers=None,
            config=unguided_cfg,
        )
        unguided_metrics = _evaluate_generated_trajectories(
            hfcn_plus, unguided_out.generated_sequence, test_labels, device=device, batch_size=cls_bs
        )
        out["metrics"]["mci_diff_unguided"] = unguided_metrics
        out["unguided_sequence"] = unguided_out.generated_sequence.detach().cpu()
        out["plausibility"]["generated_no_llm"] = summarize_score_distribution(
            unguided_out.selected_ratings
        )

        # Real transition plausibility scores (for Fig 6 "Real" distribution)
        active_adapter = adapter if use_adapt else adapter.as_ablated_view()
        real_ratings = _score_real_transitions(
            compass,
            active_adapter,
            test_features,
            test_mask,
            test_biomarkers,
            test_bio_mask,
            max_patients=None if backend_name == "surrogate" else 4,
        )
        out["plausibility"]["real"] = summarize_score_distribution(real_ratings)

        # Biomarker MAE & stability diagnostic (Fig 5)
        if test_bio_mask.any():
            num_trials = 30 if backend_name == "surrogate" else 2
            bio_eval_x = test_features if backend_name == "surrogate" else test_features[:4]
            bio_eval_y = test_biomarkers if backend_name == "surrogate" else test_biomarkers[:4]
            bio_eval_m = test_bio_mask if backend_name == "surrogate" else test_bio_mask[:4]
            if bio_eval_m.any():
                out["biomarker_diagnostics"] = evaluate_biomarker_mae_and_stability(
                    compass,
                    bio_eval_x,
                    bio_eval_y,
                    active_adapter,
                    mask=bio_eval_m,
                    num_trials=num_trials,
                    noise_std=0.01,
                    seed=seed,
                )
    return out


def plot_tsne_trajectory_drift(
    real_features: torch.Tensor,
    real_mask: torch.Tensor,
    guided_features: torch.Tensor,
    unguided_features: torch.Tensor,
    output_path: Path,
    *,
    perplexity: int = 15,
    seed: int = 42,
) -> Path:
    """Plot Paper Fig 4: 4-step t-SNE comparison of Real vs Generated (LLM) vs Generated (No LLM)."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    real_np = real_features.detach().cpu().numpy()
    mask_np = real_mask.detach().cpu().numpy().astype(bool)
    llm_np = guided_features.detach().cpu().numpy()
    nollm_np = unguided_features.detach().cpu().numpy()

    steps = [1, 2, 3, 4]  # Months 6, 12, 18, 24 (4 autoregressive steps matching Fig 4)
    pooled_vecs: list[np.ndarray] = []
    meta: list[tuple[int, str]] = []
    for step_idx in steps:
        valid_real = real_np[mask_np[:, step_idx], step_idx]
        if len(valid_real) > 0:
            pooled_vecs.append(valid_real)
            meta.extend([(step_idx, "real")] * len(valid_real))
        pooled_vecs.append(llm_np[:, step_idx])
        meta.extend([(step_idx, "llm")] * len(llm_np))
        pooled_vecs.append(nollm_np[:, step_idx])
        meta.extend([(step_idx, "nollm")] * len(nollm_np))

    all_x = np.concatenate(pooled_vecs, axis=0)
    n_samples = len(all_x)
    if n_samples >= 6:
        eff_perp = min(float(perplexity), max(2.0, (n_samples - 1) / 3.0))
        init_method = "pca" if all_x.shape[1] >= 2 and n_samples > 3 else "random"
        try:
            coords = TSNE(
                n_components=2,
                perplexity=eff_perp,
                init=init_method,
                learning_rate="auto",
                random_state=seed,
            ).fit_transform(all_x)
        except Exception:
            coords = PCA(n_components=2, random_state=seed).fit_transform(all_x)
    else:
        coords = np.zeros((n_samples, 2), dtype=np.float32)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0), sharex=True, sharey=True)
    styles = {
        "real": {"label": "Real", "color": "#1f77b4", "marker": "o", "alpha": 0.72, "s": 36},
        "llm": {"label": "Generated (LLM)", "color": "#2ca02c", "marker": "^", "alpha": 0.78, "s": 40},
        "nollm": {"label": "Generated (No LLM)", "color": "#d62728", "marker": "x", "alpha": 0.78, "s": 42},
    }

    for ax, step_idx in zip(axes, steps):
        for kind in ("real", "llm", "nollm"):
            idx = [i for i, (st, kd) in enumerate(meta) if st == step_idx and kd == kind]
            if not idx:
                continue
            pts = coords[idx]
            st_cfg = styles[kind]
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                label=st_cfg["label"],
                c=st_cfg["color"],
                marker=st_cfg["marker"],
                alpha=st_cfg["alpha"],
                s=st_cfg["s"],
            )
            centroid = pts.mean(axis=0)
            ax.scatter(
                centroid[0],
                centroid[1],
                c=st_cfg["color"],
                marker="D",
                edgecolors="black",
                linewidths=0.9,
                s=68,
                zorder=5,
            )
        ax.set_title(f"Step {step_idx} ({TIMEPOINTS_MONTHS[step_idx]}m)", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.set_xlabel("t-SNE 1", fontsize=9)
    axes[0].set_ylabel("t-SNE 2", fontsize=9)
    handles, labels_legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(
        "MCI-Diff Latent sMRI Trajectory Drift (Real vs. LLM-Guided vs. Unguided)",
        fontsize=12,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_plausibility_distribution(
    real_dist: dict[str, Any],
    llm_dist: dict[str, Any],
    nollm_dist: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot Paper Fig 6: Normalized LLM Clinical Plausibility Score Distributions (1-5)."""
    scores = np.arange(1, 6)
    width = 0.25

    def _freqs(dist: dict[str, Any]) -> list[float]:
        freq = dist.get("frequencies", {})
        return [float(freq.get(s, freq.get(str(s), 0.0))) for s in range(1, 6)]

    f_real = _freqs(real_dist)
    f_llm = _freqs(llm_dist)
    f_nollm = _freqs(nollm_dist)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    b1 = ax.bar(scores - width, f_real, width=width, label="Real", color="#1f77b4", alpha=0.88)
    b2 = ax.bar(scores, f_llm, width=width, label="Generated (LLM)", color="#2ca02c", alpha=0.88)
    b3 = ax.bar(scores + width, f_nollm, width=width, label="Generated (No LLM)", color="#d62728", alpha=0.85)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.01:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.012,
                    f"{h * 100:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.set_xticks(scores)
    ax.set_xticklabels([f"Score {s}" for s in scores], fontsize=10)
    ax.set_ylim(0.0, min(1.08, max(f_real + f_llm + f_nollm + [0.2]) + 0.14))
    ax.set_ylabel("Normalized Frequency", fontsize=10)
    ax.set_xlabel("Clinical Plausibility Rating (1 = Implausible, 5 = Highly Plausible)", fontsize=10)
    ax.set_title("LLM Clinical Plausibility Score Distribution", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _aggregate_cv_metrics(per_fold_records: list[dict[str, Any]]) -> dict[str, Any]:
    methods = ("cross_sectional_hfcn", "longitudinal_oracle_hfcn_plus", "mci_diff")
    summary: dict[str, Any] = {}
    for method in methods:
        method_summary: dict[str, Any] = {}
        for metric in ("ACC", "SEN", "SPE", "AUC"):
            vals = [float(f["metrics"][method][metric]) for f in per_fold_records]
            method_summary[metric] = {
                "mean": float(np.mean(vals)) if vals else 0.0,
                "std": float(np.std(vals, ddof=0)) if vals else 0.0,
            }
        summary[method] = method_summary
    summary["per_fold"] = per_fold_records
    return summary


def run_pipeline(
    cfg: dict[str, Any],
    *,
    config_path: str | Path | None = None,
    output_dir_override: str | Path | None = None,
    generate_synthetic: bool = False,
    skip_cleaning: bool = False,
    preextracted_cache: str | Path | None = None,
    preprocess_mode: str | None = None,
    compass_backend_override: str | None = None,
    run_hf_sft: bool | None = None,
    skip_cv: bool = False,
    device_override: str | None = None,
    seed_override: int | None = None,
    save_plots_override: bool | None = None,
) -> dict[str, Any]:
    """Execute the full 8-stage MCI-Diff pipeline and return results_summary dict."""
    t_start = time.monotonic()
    cfg = copy.deepcopy(cfg)
    exp_cfg = cfg.setdefault("experiment", {})
    eval_cfg = cfg.setdefault("evaluation", {})
    compass_cfg = cfg.setdefault("compass", {})

    if seed_override is not None:
        exp_cfg["seed"] = int(seed_override)
    if device_override is not None:
        exp_cfg["device"] = device_override
    if output_dir_override is not None:
        exp_cfg["output_dir"] = str(output_dir_override)
        # Always isolate generated cleaned/feature artifacts inside output_dir_override;
        # keep raw_root untouched for real datasets while isolating synthetic raw outputs.
        data_section = cfg.setdefault("data", {})
        data_section["cleaned_dir"] = str(Path(output_dir_override) / "cleaned")
        data_section["feature_cache_dir"] = str(Path(output_dir_override) / "features")
        if str(data_section.get("mode", "synthetic")).lower() == "synthetic":
            data_section["raw_root"] = str(Path(output_dir_override) / "raw_synthetic")
    if compass_backend_override is not None:
        compass_cfg["backend"] = compass_backend_override

    seed = int(exp_cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(exp_cfg.get("device", "auto"))
    output_dir = Path(exp_cfg.get("output_dir", "outputs/mci_diff_run")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    compass_dir = output_dir / "compass"
    plots_dir = output_dir / "plots"

    # Stages 1–3
    prep = prepare_cohort_and_features(
        cfg,
        output_dir,
        generate_synthetic=generate_synthetic,
        skip_cleaning=skip_cleaning,
        preextracted_cache=preextracted_cache,
        preprocess_mode=preprocess_mode,
        device=device,
    )
    full_dataset: LongitudinalMCIDataset = prep["dataset"]
    splits: dict[str, Any] = prep["splits"]

    adni_split = splits["adni_train_test"]
    aibl_split = splits["aibl_external"]
    train_ids = adni_split["train_ids"]
    train_inner_ids = adni_split["train_inner"] or train_ids
    val_ids = adni_split["val_ids"]
    adni_test_ids = adni_split["test_ids"]
    aibl_test_ids = aibl_split["test_ids"]

    if not train_ids:
        raise RuntimeError("No ADNI-1 training patients available after cleaning.")

    # Stage 4: Baselines on ADNI-1
    print(f"[Stage 4/8] Training Cross-sectional HFCN & Longitudinal Oracle HFCN+ on ADNI-1 ({len(train_inner_ids)} train / {len(val_ids)} val)")
    cross_clf, hfcn_plus = train_baselines(
        full_dataset, train_inner_ids, val_ids, cfg, device=device, seed=seed, checkpoint_dir=ckpt_dir
    )

    # Stage 5: Algorithm 1 Progressive Multi-Task Diffusion training on ADNI-1
    print(f"[Stage 5/8] Stage 1 Algorithm 1 Progressive Diffusion training on ADNI-1 ({len(train_ids)} patients)")
    adni_train_ds = full_dataset.subset(train_ids)
    diff_ckpt = ckpt_dir / "diffusion_stage1.pt"
    denoiser, diffusion, stage1_history = train_stage1_diffusion(
        adni_train_ds, cfg, device=device, seed=seed, checkpoint_path=diff_ckpt
    )

    # Stage 6: Stage 2 Compass fitting + HF instruction-tuning JSONL export
    backend_name = str(compass_cfg.get("backend", "surrogate"))
    print(f"[Stage 6/8] Stage 2 Compass fitting (backend={backend_name}) + HF JSONL export -> {compass_dir}")
    adapter, compass, compass_meta = fit_stage2_compass(
        adni_train_ds,
        cfg,
        device=device,
        seed=seed,
        backend_override=backend_name,
        run_hf_sft=run_hf_sft,
        export_dir=compass_dir,
        checkpoint_dir=ckpt_dir,
    )

    # Stage 7 & 8: Algorithm 2 Sampling & Downstream Evaluation
    print("[Stage 7/8] Running Algorithm 2 Autoregressive Clinical Plausibility Sampling & Evaluation")
    metrics_out: dict[str, Any] = {}
    plaus_out: dict[str, Any] = {}
    biomarker_diag: dict[str, Any] = {}
    plot_paths: dict[str, str] = {}
    save_plots = bool(eval_cfg.get("save_plots", True) if save_plots_override is None else save_plots_override)

    # 7a. ADNI-2 test split
    if eval_cfg.get("run_adni_split", True) and len(adni_test_ids) > 0:
        adni_test_ds = full_dataset.subset(adni_test_ids)
        adni_eval = evaluate_cohort_split(
            adni_test_ds,
            cross_clf,
            hfcn_plus,
            denoiser,
            diffusion,
            adapter,
            compass,
            cfg,
            device=device,
            seed=seed,
            backend_name=compass_meta["backend"],
            include_diagnostics=True,
        )
        metrics_out["ADNI"] = adni_eval["metrics"]
        plaus_out["ADNI"] = adni_eval["plausibility"]
        if "biomarker_diagnostics" in adni_eval:
            biomarker_diag["ADNI"] = adni_eval["biomarker_diagnostics"]

        if save_plots and "unguided_sequence" in adni_eval:
            tensors = adni_test_ds.get_tensors()
            tsne_path = plot_tsne_trajectory_drift(
                tensors["features"],
                tensors["mask"],
                adni_eval["guided_sequence"],
                adni_eval["unguided_sequence"],
                plots_dir / "tsne_trajectory_drift.png",
                perplexity=int(eval_cfg.get("tsne_perplexity", 15)),
                seed=seed,
            )
            plaus_path = plot_plausibility_distribution(
                adni_eval["plausibility"].get("real", {}),
                adni_eval["plausibility"].get("generated_llm", {}),
                adni_eval["plausibility"].get("generated_no_llm", {}),
                plots_dir / "plausibility_score_distribution.png",
            )
            plot_paths["tsne_trajectory_drift"] = str(tsne_path)
            plot_paths["plausibility_score_distribution"] = str(plaus_path)

    # 7b. AIBL external generalization
    if eval_cfg.get("run_aibl_external", True) and len(aibl_test_ids) > 0:
        aibl_test_ds = full_dataset.subset(aibl_test_ids)
        aibl_eval = evaluate_cohort_split(
            aibl_test_ds,
            cross_clf,
            hfcn_plus,
            denoiser,
            diffusion,
            adapter,
            compass,
            cfg,
            device=device,
            seed=seed + 100,
            backend_name=compass_meta["backend"],
            include_diagnostics=True,
        )
        metrics_out["AIBL"] = aibl_eval["metrics"]
        plaus_out["AIBL"] = aibl_eval["plausibility"]
        if "biomarker_diagnostics" in aibl_eval:
            biomarker_diag["AIBL"] = aibl_eval["biomarker_diagnostics"]

    # 7c. ADNI1 + ADNI2 5-fold stratified CV
    run_cv = bool(eval_cfg.get("run_5fold_cv", True)) and not skip_cv
    cv_uses_preextracted = bool(prep.get("is_preextracted", False))
    if run_cv and splits.get("adni_5fold_cv"):
        print(
            f"[Stage 7c/8] Running ADNI1+ADNI2 {len(splits['adni_5fold_cv'])}-fold stratified CV "
            f"(fold-specific 3D HFCN={not cv_uses_preextracted})"
        )
        per_fold_records: list[dict[str, Any]] = []
        for fold_info in splits["adni_5fold_cv"]:
            f_idx = int(fold_info["fold"])
            f_train_ids = fold_info["train_ids"]
            f_val_ids = fold_info["val_ids"]
            f_test_ids = fold_info["test_ids"]
            if not f_train_ids or not f_test_ids:
                continue
            assert_no_patient_leakage(f_train_ids, f_test_ids, f_val_ids)
            f_seed = seed + 1000 * (f_idx + 1)
            if cv_uses_preextracted:
                fold_dataset = full_dataset
            else:
                fold_dataset, _ = train_and_extract_hfcn_features(
                    prep["patients"],
                    f_train_ids,
                    f_val_ids,
                    cfg,
                    device=device,
                    seed=f_seed,
                    extract_ids=f_train_ids + f_val_ids + f_test_ids,
                )
            f_cross, f_hfcn_plus = train_baselines(
                fold_dataset, f_train_ids, f_val_ids, cfg, device=device, seed=f_seed
            )
            f_train_all_ds = fold_dataset.subset(f_train_ids + f_val_ids)
            f_denoiser, f_diffusion, f_s1_hist = train_stage1_diffusion(
                f_train_all_ds, cfg, device=device, seed=f_seed
            )
            f_adapter, f_compass, _ = fit_stage2_compass(
                f_train_all_ds,
                cfg,
                device=device,
                seed=f_seed,
                backend_override=compass_meta["backend"],
                run_hf_sft=run_hf_sft,
            )
            f_eval = evaluate_cohort_split(
                fold_dataset.subset(f_test_ids),
                f_cross,
                f_hfcn_plus,
                f_denoiser,
                f_diffusion,
                f_adapter,
                f_compass,
                cfg,
                device=device,
                seed=f_seed,
                backend_name=compass_meta["backend"],
                include_diagnostics=False,
            )
            per_fold_records.append(
                {
                    "fold": f_idx,
                    "num_train": len(f_train_ids) + len(f_val_ids),
                    "num_test": len(f_test_ids),
                    "metrics": f_eval["metrics"],
                    "plausibility_generated_llm": f_eval["plausibility"]["generated_llm"],
                    "imputed_interpolation": f_s1_hist["total_imputed_interpolation"],
                    "imputed_extrapolation": f_s1_hist["total_imputed_extrapolation"],
                }
            )
        if per_fold_records:
            metrics_out["ADNI1_ADNI2_5fold_CV"] = _aggregate_cv_metrics(per_fold_records)

    # Stage 8: Assemble & write results_summary.json
    elapsed = time.monotonic() - t_start
    cleaning_rep = prep["cleaning_report"]
    cleaning_summary = {
        k: v
        for k, v in cleaning_rep.items()
        if k != "exclusions"
    }
    phase_summaries = [
        {
            "difficulty": p["difficulty"],
            "working_set_before": p["working_set_before"],
            "working_set_after": p["working_set_after"],
            "imputed_interpolation": p["imputed_interpolation"],
            "imputed_extrapolation": p["imputed_extrapolation"],
            "final_interp_loss": p["interpolation_losses"][-1] if p["interpolation_losses"] else None,
            "final_extrap_loss": p["extrapolation_losses"][-1] if p["extrapolation_losses"] else None,
        }
        for p in stage1_history.get("phases", [])
    ]

    summary_path = output_dir / "results_summary.json"
    results_summary = {
        "experiment": {
            "name": exp_cfg.get("name", "mci_diff"),
            "seed": seed,
            "device": str(device),
            "config_path": str(config_path) if config_path else None,
            "compass_backend": compass_meta["backend"],
            "elapsed_seconds": round(elapsed, 2),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "data": {
            "raw_root": str(prep["raw_root"]),
            "cleaned_dir": str(prep["cleaned_dir"]),
            "feature_cache_path": str(prep["feature_cache_path"]),
            "feature_dim": full_dataset.feature_dim,
            "cleaning_summary": cleaning_summary,
            "split_sizes": {
                "adni_train": len(train_ids),
                "adni_train_inner": len(train_inner_ids),
                "adni_val": len(val_ids),
                "adni_test": len(adni_test_ids),
                "aibl_test": len(aibl_test_ids),
                "cv_folds": len(splits.get("adni_5fold_cv", [])),
            },
            "leakage_verified": True,
            "cv_uses_preextracted_features": cv_uses_preextracted,
            "cv_fold_specific_hfcn": (not cv_uses_preextracted) and run_cv,
        },
        "stage1_diffusion": {
            "imputation_counts": {
                "initial_complete_count": stage1_history["initial_complete_count"],
                "total_orig_count": stage1_history["total_orig_count"],
                "fallback_bootstrap_used": stage1_history["fallback_bootstrap_used"],
                "total_imputed_interpolation": stage1_history["total_imputed_interpolation"],
                "total_imputed_extrapolation": stage1_history["total_imputed_extrapolation"],
                "final_working_set_size": stage1_history["final_working_set_size"],
            },
            "phases": phase_summaries,
            "checkpoint_path": str(diff_ckpt),
        },
        "stage2_compass": {
            "backend": compass_meta["backend"],
            "num_candidates": int(compass_cfg.get("num_candidates", 20)),
            "use_llm_guidance": bool(compass_cfg.get("use_llm_guidance", True)),
            "use_feature_adaptation": bool(compass_cfg.get("use_feature_adaptation", True)),
            "jsonl_path": compass_meta["jsonl_path"],
            "jsonl_num_records": compass_meta["jsonl_num_records"],
            "fit_info": compass_meta["fit_info"],
            "biomarker_diagnostics": biomarker_diag,
        },
        "metrics": metrics_out,
        "plausibility_distributions": plaus_out,
        "artifacts": {
            "results_summary": str(summary_path),
            "compass_jsonl": compass_meta["jsonl_path"],
            "diffusion_checkpoint": str(diff_ckpt),
            "plots": plot_paths,
        },
    }
    write_json(summary_path, results_summary)

    print(f"[Stage 8/8] Pipeline complete in {elapsed:.1f}s -> {summary_path}")
    for split_name in ("ADNI", "AIBL"):
        if split_name in metrics_out:
            m_diff = metrics_out[split_name]["mci_diff"]
            m_cs = metrics_out[split_name]["cross_sectional_hfcn"]
            m_or = metrics_out[split_name]["longitudinal_oracle_hfcn_plus"]
            print(
                f"  [{split_name}] Cross-HFCN ACC={m_cs['ACC']:.3f} AUC={m_cs['AUC']:.3f} | "
                f"Oracle HFCN+ ACC={m_or['ACC']:.3f} AUC={m_or['AUC']:.3f} | "
                f"MCI-Diff ACC={m_diff['ACC']:.3f} SEN={m_diff['SEN']:.3f} "
                f"SPE={m_diff['SPE']:.3f} AUC={m_diff['AUC']:.3f}"
            )
    if "ADNI1_ADNI2_5fold_CV" in metrics_out:
        cv_m = metrics_out["ADNI1_ADNI2_5fold_CV"]["mci_diff"]
        print(
            f"  [5-fold CV] MCI-Diff ACC={cv_m['ACC']['mean']:.3f}±{cv_m['ACC']['std']:.3f} "
            f"AUC={cv_m['AUC']['mean']:.3f}±{cv_m['AUC']['std']:.3f}"
        )
    return results_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full 8-stage MCI-Diff training and evaluation pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/synthetic_smoke.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override experiment output directory.")
    parser.add_argument(
        "--generate-synthetic",
        action="store_true",
        help="Force regeneration of raw synthetic ADNI-1/ADNI-2/AIBL cohorts.",
    )
    parser.add_argument(
        "--skip-cleaning",
        action="store_true",
        help="Reuse existing cleaned_cohort.json and splits.json if present.",
    )
    parser.add_argument(
        "--preextracted-cache",
        type=str,
        default=None,
        help="Path to pre-extracted .npz/.pt feature cache (skips 3D HFCN volume extraction).",
    )
    parser.add_argument(
        "--preprocess-mode",
        choices=["real", "dry_run", "python_fallback"],
        default=None,
        help="Override NeuroimagingPreprocessor mode.",
    )
    parser.add_argument(
        "--compass-backend",
        choices=["surrogate", "hf_lora", "openai_api"],
        default=None,
        help="Override Stage 2 Linguistic Compass backend.",
    )
    sft_group = parser.add_mutually_exclusive_group()
    sft_group.add_argument(
        "--run-hf-sft",
        action="store_true",
        help="Force HuggingFace PEFT LoRA SFT when using --compass-backend hf_lora.",
    )
    sft_group.add_argument(
        "--no-hf-sft",
        action="store_true",
        help="Disable HuggingFace PEFT LoRA SFT even if enabled in YAML config.",
    )
    parser.add_argument("--skip-cv", action="store_true", help="Skip 5-fold cross-validation.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device (auto|cuda|cpu|mps).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving diagnostic PNG plots.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    run_pipeline(
        cfg,
        config_path=args.config,
        output_dir_override=args.output_dir,
        generate_synthetic=args.generate_synthetic,
        skip_cleaning=args.skip_cleaning,
        preextracted_cache=args.preextracted_cache,
        preprocess_mode=args.preprocess_mode,
        compass_backend_override=args.compass_backend,
        run_hf_sft=True if args.run_hf_sft else (False if args.no_hf_sft else None),
        skip_cv=args.skip_cv,
        device_override=args.device,
        seed_override=args.seed,
        save_plots_override=False if args.no_plots else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
