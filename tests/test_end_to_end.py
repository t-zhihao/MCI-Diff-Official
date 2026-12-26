"""End-to-end integration tests for CLI scripts, full MCI-Diff pipeline, and ablations."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import pytest
import torch
import yaml

from mci_diff.data import verify_no_patient_leakage
from scripts.clean_dataset import main as clean_main
from scripts.generate_synthetic_data import main as gen_main
from scripts.run_ablations import run_ablations
from scripts.run_pipeline import load_config, run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_valid_metrics(metrics: dict[str, float]) -> None:
    for key in ("ACC", "SEN", "SPE", "AUC"):
        assert key in metrics, f"Missing metric {key}"
        val = float(metrics[key])
        assert 0.0 <= val <= 1.0, f"{key}={val} outside [0, 1]"


def test_configs_and_server_script_integrity():
    for cfg_name in ("paper_default.yaml", "synthetic_smoke.yaml", "server_gpu_demo.yaml"):
        cfg_path = REPO_ROOT / "configs" / cfg_name
        assert cfg_path.is_file()
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert cfg["data"]["timepoints_months"] == [0, 6, 12, 18, 24, 36]

    paper_cfg = yaml.safe_load((REPO_ROOT / "configs" / "paper_default.yaml").read_text(encoding="utf-8"))
    assert paper_cfg["diffusion"]["num_steps"] == 40
    assert paper_cfg["diffusion"]["beta_start"] == pytest.approx(1e-4)
    assert paper_cfg["diffusion"]["beta_end"] == pytest.approx(0.02)
    assert paper_cfg["diffusion"]["feature_dim"] == 512
    assert paper_cfg["diffusion"]["num_layers"] == 6
    assert paper_cfg["diffusion"]["nhead"] == 8
    assert paper_cfg["progressive_training"]["max_difficulty"] == 4
    assert paper_cfg["progressive_training"]["epochs_per_phase"] == 25
    assert paper_cfg["progressive_training"]["total_epochs"] == 200
    assert paper_cfg["progressive_training"]["grad_accum_steps"] == 2
    assert paper_cfg["compass"]["num_candidates"] == 20
    assert paper_cfg["compass"]["hf_lora"]["lr"] == pytest.approx(2e-5)
    assert paper_cfg["compass"]["hf_lora"]["run_sft"] is True
    syn = paper_cfg["data"]["synthetic"]
    assert (syn["adni1_pmci"], syn["adni1_smci"]) == (167, 226)
    assert (syn["adni2_pmci"], syn["adni2_smci"]) == (38, 239)
    assert (syn["aibl_pmci"], syn["aibl_smci"]) == (17, 93)

    sh_path = REPO_ROOT / "scripts" / "run_on_server.sh"
    assert sh_path.is_file()
    res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    sh_text = sh_path.read_text(encoding="utf-8")
    assert ".venv/" in sh_text and ".tmp/" in sh_text and "'/data/'" in sh_text


def test_cli_generate_and_clean_dataset_dry_run_and_fallback(tmp_path):
    raw_dir = tmp_path / "raw_cli"
    rc_gen = gen_main([
        "--output-dir", str(raw_dir),
        "--scale", "compact",
        "--volume-shape", "16", "16", "16",
        "--seed", "42",
    ])
    assert rc_gen == 0
    assert (raw_dir / "synthetic_manifest.json").is_file()
    for cohort in ("ADNI-1", "ADNI-2", "AIBL"):
        assert (raw_dir / cohort / "metadata.csv").is_file()

    # dry_run preprocessing mode
    clean_dry = tmp_path / "clean_dry"
    rc_dry = clean_main([
        "--raw-root", str(raw_dir),
        "--output-dir", str(clean_dry),
        "--cohort", "synthetic",
        "--mode", "dry_run",
        "--target-shape", "16", "16", "16",
        "--n-folds", "5",
        "--seed", "42",
    ])
    assert rc_dry == 0
    for name in ("cleaned_cohort.json", "cleaned_visits.csv", "cleaning_report.json", "splits.json"):
        assert (clean_dry / name).is_file()
    rep_dry = json.loads((clean_dry / "cleaning_report.json").read_text(encoding="utf-8"))
    assert rep_dry["preprocessing"]["mode"] == "dry_run"
    assert rep_dry["preprocessing"]["status_counts"].get("dry_run", 0) > 0
    assert rep_dry["dropped_patients"].get("missing_baseline", 0) >= 3

    # python_fallback preprocessing mode + split leakage check
    clean_fb = tmp_path / "clean_fb"
    rc_fb = clean_main([
        "--raw-root", str(raw_dir),
        "--output-dir", str(clean_fb),
        "--cohort", "synthetic",
        "--mode", "python_fallback",
        "--target-shape", "12", "12", "12",
        "--n-folds", "5",
        "--seed", "42",
    ])
    assert rc_fb == 0
    splits = json.loads((clean_fb / "splits.json").read_text(encoding="utf-8"))
    assert verify_no_patient_leakage(
        splits["adni_train_test"]["train_inner"],
        splits["adni_train_test"]["test_ids"],
        splits["adni_train_test"]["val_ids"],
    )
    assert verify_no_patient_leakage(
        splits["aibl_external"]["train_all_adni"],
        splits["aibl_external"]["test_ids"],
    )
    assert len(splits["adni_5fold_cv"]) == 5


def test_full_pipeline_and_ablations_end_to_end(tmp_path):
    base_cfg = load_config(REPO_ROOT / "configs" / "synthetic_smoke.yaml")
    cfg = copy.deepcopy(base_cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Compact fast settings that still exercise every stage, CV, plots, and all 9 ablations
    cfg["experiment"]["device"] = device
    cfg["data"]["cv_folds"] = 3
    cfg["data"]["preprocessing"]["target_shape"] = [16, 16, 16]
    cfg["data"]["synthetic"].update({
        "adni1_pmci": 12,
        "adni1_smci": 14,
        "adni2_pmci": 6,
        "adni2_smci": 8,
        "aibl_pmci": 5,
        "aibl_smci": 7,
        "volume_shape": [16, 16, 16],
        "inject_messy_rows": True,
    })
    cfg["hfcn"].update({"feature_dim": 32, "base_channels": 4, "epochs": 2, "batch_size": 16})
    cfg["classifier"].update({"d_model": 32, "nhead": 4, "num_layers": 1, "dim_feedforward": 64, "epochs": 4})
    cfg["diffusion"].update({"num_steps": 6, "feature_dim": 32, "num_layers": 1, "nhead": 4, "dim_feedforward": 64})
    cfg["progressive_training"].update({"max_difficulty": 2, "epochs_per_phase": 2, "batch_size": 16})
    cfg["compass"].update({"num_candidates": 4, "adapter": {"num_bins": 16, "n_tokens": 12, "strategy": "quantile"}})
    cfg["compass"]["surrogate"].update({"hidden_dim": 64, "epochs": 8, "batch_size": 16})
    cfg["evaluation"].update({"run_adni_split": True, "run_aibl_external": True, "run_5fold_cv": True, "save_plots": True})

    pipe_out = tmp_path / "pipeline_run"
    summary = run_pipeline(cfg, output_dir_override=pipe_out, generate_synthetic=True)

    summary_path = Path(summary["artifacts"]["results_summary"])
    assert summary_path.is_file()
    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["data"]["leakage_verified"] is True
    assert loaded_summary["data"]["cv_uses_preextracted_features"] is False
    assert loaded_summary["data"]["cv_fold_specific_hfcn"] is True

    # Verify Algorithm 1 genuinely imputed missing intermediate & terminal visits
    imp = loaded_summary["stage1_diffusion"]["imputation_counts"]
    assert imp["total_imputed_interpolation"] > 0
    assert imp["total_imputed_extrapolation"] > 0
    assert imp["final_working_set_size"] > imp["initial_complete_count"]

    # Verify Stage 2 JSONL export & biomarker diagnostics
    jsonl_path = Path(loaded_summary["stage2_compass"]["jsonl_path"])
    assert jsonl_path.is_file() and loaded_summary["stage2_compass"]["jsonl_num_records"] > 0
    adni_bio_diag = loaded_summary["stage2_compass"]["biomarker_diagnostics"]["ADNI"]
    assert adni_bio_diag["overall_mae"] >= 0.0
    assert adni_bio_diag["stability_sd"] >= 0.0

    # Verify ACC/SEN/SPE/AUC in [0, 1] for ADNI, AIBL, and CV
    for split_key in ("ADNI", "AIBL"):
        split_metrics = loaded_summary["metrics"][split_key]
        for model_key in ("cross_sectional_hfcn", "longitudinal_oracle_hfcn_plus", "mci_diff"):
            _assert_valid_metrics(split_metrics[model_key])

    cv_mci = loaded_summary["metrics"]["ADNI1_ADNI2_5fold_CV"]["mci_diff"]
    for metric_key in ("ACC", "SEN", "SPE", "AUC"):
        assert 0.0 <= cv_mci[metric_key]["mean"] <= 1.0
        assert cv_mci[metric_key]["std"] >= 0.0

    # Verify plausibility distributions & diagnostic PNG plots (Fig 4 & Fig 6)
    plaus_adni = loaded_summary["plausibility_distributions"]["ADNI"]
    for group in ("real", "generated_llm", "generated_no_llm"):
        assert group in plaus_adni
        assert plaus_adni[group]["total"] > 0

    plots = loaded_summary["artifacts"]["plots"]
    for plot_key in ("tsne_trajectory_drift", "plausibility_score_distribution"):
        plot_path = Path(plots[plot_key])
        assert plot_path.is_file() and plot_path.stat().st_size > 1000

    # Run structured 9-setting ablation suite reusing extracted feature cache
    ablation_out = tmp_path / "ablations_run"
    cache_path = loaded_summary["data"]["feature_cache_path"]
    ablation_summary = run_ablations(
        cfg,
        output_dir_override=ablation_out,
        preextracted_cache=cache_path,
        run_cv_override=False,
    )
    assert (ablation_out / "ablations_summary.json").is_file()
    md_path = ablation_out / "ablations_summary.md"
    assert md_path.is_file() and "Full MCI-Diff" in md_path.read_text(encoding="utf-8")

    expected_settings = {
        "cross_sectional_hfcn",
        "longitudinal_oracle_hfcn_plus",
        "wo_interpolation_task",
        "wo_interpolation_aug",
        "wo_extrapolation_task",
        "wo_extrapolation_aug",
        "wo_feature_adaptation",
        "wo_llm_guidance",
        "full_mci_diff",
    }
    settings = ablation_summary["settings"]
    assert expected_settings.issubset(settings.keys())
    for key in expected_settings:
        _assert_valid_metrics(settings[key]["ADNI"])
        _assert_valid_metrics(settings[key]["AIBL"])

    # Verify Stage-1 ablation flags actually changed Algorithm 1 imputation behavior
    assert settings["wo_interpolation_aug"]["imputation"]["total_imputed_interpolation"] == 0
    assert settings["wo_extrapolation_aug"]["imputation"]["total_imputed_extrapolation"] == 0
