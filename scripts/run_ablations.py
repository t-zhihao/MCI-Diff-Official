#!/usr/bin/env python3
"""Run the MCI-Diff ablation and baseline comparisons in Tables 1 and 3 of the paper.

Evaluates all 9 comparison settings:
  - Cross-sectional HFCN
  - Longitudinal Oracle HFCN+
  - w/o Interpolation Task
  - w/o Interpolation Aug.
  - w/o Extrapolation Task
  - w/o Extrapolation Aug.
  - w/o Feature Adaptation
  - w/o LLM-Guidance
  - Full MCI-Diff

Outputs:
  - ablations_summary.md
  - ablations_summary.json
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from mci_diff.compass.sampler import (
    LLMGuidedAutoregressiveSampler,
    SamplingConfig,
    summarize_score_distribution,
)
from mci_diff.data.cleaning import assert_no_patient_leakage
from mci_diff.data.dataset import LongitudinalMCIDataset, SMRIVolumeDataset
from mci_diff.models.classifier import evaluate_classifier
from mci_diff.models.hfcn import resolve_device
from scripts.run_pipeline import (
    _evaluate_generated_trajectories,
    _make_longitudinal_loader,
    fit_stage2_compass,
    load_config,
    prepare_cohort_and_features,
    seed_everything,
    train_and_extract_hfcn_features,
    train_baselines,
    train_stage1_diffusion,
    write_json,
)

# Exact Paper Table 1 & Table 3 ablation specification
ABLATION_SPECS: list[dict[str, Any]] = [
    {
        "key": "cross_sectional_hfcn",
        "stage": "Baseline",
        "label": "Cross-sectional HFCN",
        "kind": "baseline_cross",
    },
    {
        "key": "longitudinal_oracle_hfcn_plus",
        "stage": "Baseline",
        "label": "Longitudinal Oracle HFCN+",
        "kind": "baseline_oracle",
    },
    {
        "key": "wo_interpolation_task",
        "stage": "Training",
        "label": "w/o Interpolation Task",
        "kind": "stage1",
        "stage1_overrides": {
            "use_interpolation_task": False,
            "use_interpolation_aug": False,
            "use_extrapolation_task": True,
            "use_extrapolation_aug": True,
        },
        "sampling_overrides": {"use_feature_adaptation": True, "use_llm_guidance": True},
    },
    {
        "key": "wo_interpolation_aug",
        "stage": "Training",
        "label": "w/o Interpolation Aug.",
        "kind": "stage1",
        "stage1_overrides": {
            "use_interpolation_task": True,
            "use_interpolation_aug": False,
            "use_extrapolation_task": True,
            "use_extrapolation_aug": True,
        },
        "sampling_overrides": {"use_feature_adaptation": True, "use_llm_guidance": True},
    },
    {
        "key": "wo_extrapolation_task",
        "stage": "Training",
        "label": "w/o Extrapolation Task",
        "kind": "stage1",
        "stage1_overrides": {
            "use_interpolation_task": True,
            "use_interpolation_aug": True,
            "use_extrapolation_task": False,
            "use_extrapolation_aug": False,
        },
        "sampling_overrides": {"use_feature_adaptation": True, "use_llm_guidance": True},
    },
    {
        "key": "wo_extrapolation_aug",
        "stage": "Training",
        "label": "w/o Extrapolation Aug.",
        "kind": "stage1",
        "stage1_overrides": {
            "use_interpolation_task": True,
            "use_interpolation_aug": True,
            "use_extrapolation_task": True,
            "use_extrapolation_aug": False,
        },
        "sampling_overrides": {"use_feature_adaptation": True, "use_llm_guidance": True},
    },
    {
        "key": "wo_feature_adaptation",
        "stage": "Sampling",
        "label": "w/o Feature Adaptation",
        "kind": "stage2_reuse_full",
        "stage1_overrides": {},
        "sampling_overrides": {"use_feature_adaptation": False, "use_llm_guidance": True},
    },
    {
        "key": "wo_llm_guidance",
        "stage": "Sampling",
        "label": "w/o LLM-Guidance",
        "kind": "stage2_reuse_full",
        "stage1_overrides": {},
        "sampling_overrides": {"use_feature_adaptation": True, "use_llm_guidance": False},
    },
    {
        "key": "full_mci_diff",
        "stage": "Full",
        "label": "Full MCI-Diff",
        "kind": "full",
        "stage1_overrides": {
            "use_interpolation_task": True,
            "use_interpolation_aug": True,
            "use_extrapolation_task": True,
            "use_extrapolation_aug": True,
        },
        "sampling_overrides": {"use_feature_adaptation": True, "use_llm_guidance": True},
    },
]


def _run_suite_on_split(
    full_dataset: LongitudinalMCIDataset,
    train_ids: list[str],
    train_inner_ids: list[str],
    val_ids: list[str],
    eval_sets: dict[str, list[str]],
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    backend_name: str,
    run_hf_sft: bool | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all 9 settings on one training partition and evaluate on one or more test sets."""
    cls_bs = int(cfg.get("classifier", {}).get("batch_size", 32))
    num_candidates = int(cfg.get("compass", {}).get("num_candidates", 20))

    cross_clf, hfcn_plus = train_baselines(
        full_dataset, train_inner_ids, val_ids, cfg, device=device, seed=seed
    )
    train_ds = full_dataset.subset(train_ids)
    adapter, compass, _ = fit_stage2_compass(
        train_ds,
        cfg,
        device=device,
        seed=seed,
        backend_override=backend_name,
        run_hf_sft=run_hf_sft,
    )

    # Precompute test loaders & tensors per eval cohort
    eval_payloads: dict[str, dict[str, Any]] = {}
    for cohort_key, ids in eval_sets.items():
        if not ids:
            continue
        sub = full_dataset.subset(ids)
        tensors = sub.get_tensors()
        eval_payloads[cohort_key] = {
            "dataset": sub,
            "loader": _make_longitudinal_loader(sub, cls_bs, shuffle=False),
            "baseline_x": tensors["features"][:, 0, :].to(device),
            "labels": tensors["label"],
        }

    # Train Full Stage 1 once so Stage 2 ablations reuse the exact same diffusion weights
    full_denoiser, full_diffusion, full_hist = train_stage1_diffusion(
        train_ds,
        cfg,
        device=device,
        seed=seed,
        overrides={
            "use_interpolation_task": True,
            "use_interpolation_aug": True,
            "use_extrapolation_task": True,
            "use_extrapolation_aug": True,
        },
    )

    sampler = LLMGuidedAutoregressiveSampler()
    results: dict[str, dict[str, Any]] = {}

    for spec in ABLATION_SPECS:
        key = spec["key"]
        kind = spec["kind"]
        row_out: dict[str, Any] = {
            "stage": spec["stage"],
            "label": spec["label"],
            "cohorts": {},
        }

        if kind == "baseline_cross":
            for cohort_key, pl in eval_payloads.items():
                ev = evaluate_classifier(cross_clf, pl["loader"], device=device)
                row_out["cohorts"][cohort_key] = {m: float(ev[m]) for m in ("ACC", "SEN", "SPE", "AUC")}
            results[key] = row_out
            continue

        if kind == "baseline_oracle":
            for cohort_key, pl in eval_payloads.items():
                ev = evaluate_classifier(hfcn_plus, pl["loader"], device=device)
                row_out["cohorts"][cohort_key] = {m: float(ev[m]) for m in ("ACC", "SEN", "SPE", "AUC")}
            results[key] = row_out
            continue

        if kind in ("full", "stage2_reuse_full"):
            denoiser, diffusion, hist = full_denoiser, full_diffusion, full_hist
        else:
            denoiser, diffusion, hist = train_stage1_diffusion(
                train_ds,
                cfg,
                device=device,
                seed=seed,
                overrides=spec["stage1_overrides"],
            )

        row_out["imputation"] = {
            "initial_complete_count": hist["initial_complete_count"],
            "total_imputed_interpolation": hist["total_imputed_interpolation"],
            "total_imputed_extrapolation": hist["total_imputed_extrapolation"],
            "final_working_set_size": hist["final_working_set_size"],
        }

        samp_ov = spec["sampling_overrides"]
        use_llm = bool(samp_ov["use_llm_guidance"])
        use_adapt = bool(samp_ov["use_feature_adaptation"])
        score_unguided = backend_name == "surrogate"
        s_cfg = SamplingConfig(
            num_candidates=num_candidates if (use_llm or score_unguided) else 1,
            use_llm_guidance=use_llm,
            use_feature_adaptation=use_adapt,
            seed=seed,
            evaluate_unguided_scores=score_unguided,
        )

        for idx_c, (cohort_key, pl) in enumerate(eval_payloads.items()):
            s_cfg_cohort = SamplingConfig(
                num_candidates=s_cfg.num_candidates,
                use_llm_guidance=s_cfg.use_llm_guidance,
                use_feature_adaptation=s_cfg.use_feature_adaptation,
                seed=seed + 100 * idx_c,
                evaluate_unguided_scores=s_cfg.evaluate_unguided_scores,
            )
            samp_out = sampler.sample(
                pl["baseline_x"],
                diffusion,
                denoiser,
                adapter=adapter,
                compass=compass if (use_llm or score_unguided) else None,
                baseline_biomarkers=None,
                config=s_cfg_cohort,
            )
            metrics = _evaluate_generated_trajectories(
                hfcn_plus, samp_out.generated_sequence, pl["labels"], device=device, batch_size=cls_bs
            )
            dist = summarize_score_distribution(samp_out.selected_ratings)
            row_out["cohorts"][cohort_key] = {
                **metrics,
                "high_plausibility_rate": float(dist["high_plausibility_rate"]),
                "mean_plausibility": float(dist["mean"]),
            }
        results[key] = row_out
    return results


def _format_markdown_table(summary: dict[str, Any]) -> str:
    rows = summary["settings"]
    has_adni = summary["evaluated_benchmarks"]["ADNI"]
    has_aibl = summary["evaluated_benchmarks"]["AIBL"]
    has_cv = summary["evaluated_benchmarks"]["ADNI1_ADNI2_5fold_CV"]

    headers = ["Stage", "Setting"]
    if has_adni:
        headers.extend(["ADNI ACC", "ADNI SEN", "ADNI SPE", "ADNI AUC"])
    if has_aibl:
        headers.extend(["AIBL ACC", "AIBL SEN", "AIBL SPE", "AIBL AUC"])
    if has_cv:
        headers.extend(["5-Fold ACC", "5-Fold SEN", "5-Fold SPE", "5-Fold AUC"])
    headers.extend(["Imp. Int", "Imp. Ext"])

    lines = [
        "# MCI-Diff Ablation & Baseline Comparison (Tables 1 & 3)",
        "",
        f"- **Experiment**: `{summary['metadata']['experiment_name']}`",
        f"- **Device**: `{summary['metadata']['device']}` | **Seed**: `{summary['metadata']['seed']}` | "
        f"**Compass Backend**: `{summary['metadata']['compass_backend']}` | "
        f"**Elapsed**: `{summary['metadata']['elapsed_seconds']}s`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for spec in ABLATION_SPECS:
        key = spec["key"]
        item = rows[key]
        label = f"**{item['label']}**" if key == "full_mci_diff" else item["label"]
        cols = [item["stage"], label]
        if has_adni:
            m = item.get("ADNI", {})
            cols.extend(f"{m.get(k, 0.0):.3f}" for k in ("ACC", "SEN", "SPE", "AUC"))
        if has_aibl:
            m = item.get("AIBL", {})
            cols.extend(f"{m.get(k, 0.0):.3f}" for k in ("ACC", "SEN", "SPE", "AUC"))
        if has_cv:
            m = item.get("ADNI1_ADNI2_5fold_CV", {})
            cols.extend(
                f"{m[k]['mean']:.3f} ± {m[k]['std']:.3f}" if k in m else "—"
                for k in ("ACC", "SEN", "SPE", "AUC")
            )
        imp = item.get("imputation")
        if imp:
            cols.extend([str(imp["total_imputed_interpolation"]), str(imp["total_imputed_extrapolation"])])
        else:
            cols.extend(["—", "—"])
        lines.append("| " + " | ".join(cols) + " |")

    lines.append("")
    return "\n".join(lines)


def run_ablations(
    cfg: dict[str, Any],
    *,
    config_path: str | Path | None = None,
    output_dir_override: str | Path | None = None,
    generate_synthetic: bool = False,
    preextracted_cache: str | Path | None = None,
    compass_backend_override: str | None = None,
    run_hf_sft: bool | None = None,
    run_cv_override: bool | None = None,
    device_override: str | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    t_start = time.monotonic()
    cfg = copy.deepcopy(cfg)
    exp_cfg = cfg.setdefault("experiment", {})
    eval_cfg = cfg.setdefault("evaluation", {})
    compass_cfg = cfg.setdefault("compass", {})

    if seed_override is not None:
        exp_cfg["seed"] = int(seed_override)
    if device_override is not None:
        exp_cfg["device"] = device_override
    if compass_backend_override is not None:
        compass_cfg["backend"] = compass_backend_override

    seed = int(exp_cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(exp_cfg.get("device", "auto"))

    base_out = Path(exp_cfg.get("output_dir", "outputs/mci_diff_run")).resolve()
    ablation_out = Path(output_dir_override).resolve() if output_dir_override else (base_out / "ablations")
    ablation_out.mkdir(parents=True, exist_ok=True)

    # Reuse existing feature cache under base_out when running in default location;
    # always isolate generated cleaned/feature artifacts inside ablation_out when
    # output_dir_override is set (keeping raw_root untouched for real datasets).
    existing_cache = Path(cfg.get("data", {}).get("feature_cache_dir", base_out / "features")) / "longitudinal_features.npz"
    if output_dir_override is not None:
        cache_to_use = preextracted_cache
        prep_root = ablation_out
        data_section = cfg.setdefault("data", {})
        data_section["cleaned_dir"] = str(ablation_out / "cleaned")
        data_section["feature_cache_dir"] = str(ablation_out / "features")
        if str(data_section.get("mode", "synthetic")).lower() == "synthetic":
            data_section["raw_root"] = str(ablation_out / "raw_synthetic")
    else:
        cache_to_use = preextracted_cache or (
            existing_cache if (not generate_synthetic and existing_cache.is_file()) else None
        )
        prep_root = base_out

    prep = prepare_cohort_and_features(
        cfg,
        prep_root,
        generate_synthetic=generate_synthetic,
        skip_cleaning=bool(cache_to_use),
        preextracted_cache=cache_to_use,
        device=device,
    )
    full_dataset: LongitudinalMCIDataset = prep["dataset"]
    splits: dict[str, Any] = prep["splits"]

    backend_name = str(compass_cfg.get("backend", "surrogate"))
    adni_split = splits["adni_train_test"]
    aibl_split = splits["aibl_external"]

    eval_sets: dict[str, list[str]] = {}
    if eval_cfg.get("run_adni_split", True) and adni_split["test_ids"]:
        eval_sets["ADNI"] = adni_split["test_ids"]
    if eval_cfg.get("run_aibl_external", True) and aibl_split["test_ids"]:
        eval_sets["AIBL"] = aibl_split["test_ids"]

    print(f"[run_ablations] Running 9-setting comparison on {list(eval_sets.keys())} ...")
    primary_results = _run_suite_on_split(
        full_dataset,
        train_ids=adni_split["train_ids"],
        train_inner_ids=adni_split["train_inner"] or adni_split["train_ids"],
        val_ids=adni_split["val_ids"],
        eval_sets=eval_sets,
        cfg=cfg,
        device=device,
        seed=seed,
        backend_name=backend_name,
        run_hf_sft=run_hf_sft,
    )

    run_cv = bool(eval_cfg.get("run_5fold_cv", False) if run_cv_override is None else run_cv_override)
    # Use fold-specific 3D HFCN for leak-free CV whenever volumes exist on disk
    # and we are not in explicit pre-extracted feature mode.
    explicit_preextracted = bool(
        preextracted_cache is not None or cfg.get("data", {}).get("use_preextracted_features", False)
    )
    vol_samples = SMRIVolumeDataset.from_patients(prep["patients"], prefer_preprocessed=True).samples
    can_train_fold_hfcn = (
        (not explicit_preextracted)
        and len(vol_samples) > 0
        and Path(vol_samples[0]["path"]).is_file()
    )
    cv_uses_preextracted = not can_train_fold_hfcn
    cv_per_setting: dict[str, list[dict[str, float]]] = {s["key"]: [] for s in ABLATION_SPECS}
    if run_cv and splits.get("adni_5fold_cv"):
        print(
            f"[run_ablations] Running {len(splits['adni_5fold_cv'])}-fold stratified CV across all 9 settings "
            f"(fold-specific 3D HFCN={not cv_uses_preextracted}) ..."
        )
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
            f_res = _run_suite_on_split(
                fold_dataset,
                train_ids=f_train_ids + f_val_ids,
                train_inner_ids=f_train_ids,
                val_ids=f_val_ids,
                eval_sets={"CV": f_test_ids},
                cfg=cfg,
                device=device,
                seed=f_seed,
                backend_name=backend_name,
                run_hf_sft=run_hf_sft,
            )
            for key, item in f_res.items():
                if "CV" in item["cohorts"]:
                    cv_per_setting[key].append(item["cohorts"]["CV"])

    merged_settings: dict[str, Any] = {}
    has_cv_results = any(len(v) > 0 for v in cv_per_setting.values())
    for spec in ABLATION_SPECS:
        key = spec["key"]
        item = primary_results[key]
        entry: dict[str, Any] = {
            "stage": spec["stage"],
            "label": spec["label"],
        }
        if "ADNI" in item["cohorts"]:
            entry["ADNI"] = item["cohorts"]["ADNI"]
        if "AIBL" in item["cohorts"]:
            entry["AIBL"] = item["cohorts"]["AIBL"]
        if "imputation" in item:
            entry["imputation"] = item["imputation"]
        if has_cv_results and cv_per_setting[key]:
            cv_agg: dict[str, Any] = {}
            for metric in ("ACC", "SEN", "SPE", "AUC"):
                vals = [float(r[metric]) for r in cv_per_setting[key]]
                cv_agg[metric] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                }
            entry["ADNI1_ADNI2_5fold_CV"] = cv_agg
        merged_settings[key] = entry

    elapsed = time.monotonic() - t_start
    summary = {
        "metadata": {
            "experiment_name": exp_cfg.get("name", "mci_diff_ablations"),
            "config_path": str(config_path) if config_path else None,
            "device": str(device),
            "seed": seed,
            "compass_backend": backend_name,
            "cv_uses_preextracted_features": cv_uses_preextracted,
            "cv_fold_specific_hfcn": (not cv_uses_preextracted) and has_cv_results,
            "elapsed_seconds": round(elapsed, 2),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "evaluated_benchmarks": {
            "ADNI": "ADNI" in eval_sets,
            "AIBL": "AIBL" in eval_sets,
            "ADNI1_ADNI2_5fold_CV": has_cv_results,
        },
        "settings": merged_settings,
    }

    json_path = write_json(ablation_out / "ablations_summary.json", summary)
    md_text = _format_markdown_table(summary)
    md_path = ablation_out / "ablations_summary.md"
    md_path.write_text(md_text, encoding="utf-8")

    print(f"[run_ablations] Complete in {elapsed:.1f}s -> {md_path} & {json_path}")
    print(md_text)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run structured Paper Table 1 & Table 3 ablation study for MCI-Diff."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/synthetic_smoke.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for ablations_summary.{md,json}.")
    parser.add_argument("--generate-synthetic", action="store_true", help="Force synthetic raw cohort regeneration.")
    parser.add_argument("--preextracted-cache", type=str, default=None, help="Optional .npz/.pt feature cache path.")
    parser.add_argument(
        "--compass-backend",
        choices=["surrogate", "hf_lora", "openai_api"],
        default=None,
        help="Override Stage 2 Linguistic Compass backend.",
    )
    sft_group = parser.add_mutually_exclusive_group()
    sft_group.add_argument("--run-hf-sft", action="store_true", help="Force HF LoRA SFT when using hf_lora.")
    sft_group.add_argument("--no-hf-sft", action="store_true", help="Disable HF LoRA SFT even if enabled in YAML.")
    cv_group = parser.add_mutually_exclusive_group()
    cv_group.add_argument("--with-cv", action="store_true", help="Include 5-fold CV in ablation study.")
    cv_group.add_argument("--skip-cv", action="store_true", help="Skip 5-fold CV for faster ADNI+AIBL ablations.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device (auto|cuda|cpu|mps).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    run_cv_override = True if args.with_cv else (False if args.skip_cv else None)
    run_ablations(
        cfg,
        config_path=args.config,
        output_dir_override=args.output_dir,
        generate_synthetic=args.generate_synthetic,
        preextracted_cache=args.preextracted_cache,
        compass_backend_override=args.compass_backend,
        run_hf_sft=True if args.run_hf_sft else (False if args.no_hf_sft else None),
        run_cv_override=run_cv_override,
        device_override=args.device,
        seed_override=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
