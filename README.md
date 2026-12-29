# MCI-Diff

PyTorch implementation of "[Diffusion with a Linguistic Compass: Steering the Generation of Clinically Plausible Future sMRI Representations for Early MCI Conversion Prediction](https://arxiv.org/abs/2506.05428)".

---

## Overview

Early prediction of Mild Cognitive Impairment (MCI) conversion to Alzheimer's disease (**pMCI** vs. **sMCI** within 36 months) faces a trade-off between *immediacy* (baseline-only cross-sectional scans) and *accuracy* (longitudinal follow-up scans). **MCI-Diff** bridges this gap by synthesizing clinically plausible future longitudinal sMRI latent representations directly from a **single baseline scan ($\tau = 0$)**:

1. **Data Cleaning & Neuroimaging Interfaces (`mci_diff/data/`)**
   - Snaps irregular clinical visits onto canonical timepoints **`[0, 6, 12, 18, 24, 36]` months**, deduplicates per-bucket scans, resolves binary pMCI/sMCI outcomes while excluding censored/reverted/non-MCI-baseline cases, and builds strictly leakage-free patient splits (ADNI-1 train / ADNI-2 test, external AIBL test, and ADNI-1+ADNI-2 5-fold stratified CV).
   - Parses **FreeSurfer 7.4.1** `aseg.stats`, `lh.aparc.stats`, and `rh.aparc.stats` for all 6 structural biomarkers (`lh_hippocampus_vol`, `rh_hippocampus_vol`, `lh_entorhinal_vol`, `rh_entorhinal_vol`, `avg_cortical_thickness`, `lateral_ventricle_vol`) with physiological bounds and z-score QC.
   - Provides a clean wrapper around **FSL MNI152 registration + ANTs skull stripping & N4 bias field correction** (`real`, `dry_run`, and `python_fallback` modes), plus a deterministic **synthetic cohort generator** matching Table 2 demographics for self-contained verification.
2. **3D HFCN Feature Extraction & Longitudinal Classification (`mci_diff/models/hfcn.py`, `classifier.py`)**
   - `HFCNFeatureExtractor`: 3D Hierarchical Fully Convolutional Network producing `[N, 6, D]` visit representations (trained strictly on training folds with zero test leakage, including fold-specific extractors in 5-fold CV).
   - `CrossSectionalClassifier` (baseline-only HFCN) and `HFCNPlusClassifier` (longitudinal Transformer classifier).
3. **Stage 1 — Multi-Task Sequence Reconstruction Diffusion (`mci_diff/models/diffusion.py`, `progressive_trainer.py`)**
   - `ConditionalTransformerDenoiser` with learned presence/absence indicators ($M_{\text{present}}, M_{\text{absent}}$), temporal positional encodings, masked anchor tokens, and linear DDPM schedule ($T=40$, $\beta \in [10^{-4}, 0.02]$).
   - **Algorithm 1 (`ProgressiveMultiTaskTrainer`)**: Progressive difficulty curriculum ($d = 1 \dots D_{\max}=4$) alternating **Interpolation** (+ intermediate gap imputation) and **Causal Extrapolation** (+ terminal imputation).
4. **Stage 2 — Linguistic Compass & Clinical Plausibility Sampling (`mci_diff/compass/`)**
   - `FeatureQuantizationAdapter`: projects & quantizes continuous sMRI features into discrete tokens fitting within a 512-token LLM prompt budget (with `ablate_adaptation=True` for `w/o Feature Adaptation`).
   - The paper's instruction templates for FreeSurfer prediction and clinical plausibility (`prompts.py`) + `CompassDatasetBuilder` JSONL export.
   - Three pluggable backends (`surrogate`, `hf_lora`, `openai_api`) powering **Algorithm 2 (`LLMGuidedAutoregressiveSampler`)**: samples $N=20$ candidate representations per future step ($\tau = 1 \dots 5$) and selects the highest clinical plausibility trajectory (1–5 scale).

---

## Repository Structure

```text
mci-diff/
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── paper_default.yaml       # Paper defaults (T=40, D_max=4, N=20, L=4, d=512, LoRA lr=2e-5)
│   ├── synthetic_smoke.yaml     # Fast end-to-end synthetic verification config
│   └── server_gpu_demo.yaml     # Table-2-scale synthetic single-GPU benchmark config
├── mci_diff/
│   ├── constants.py             # Canonical 6 timepoints, 6 FreeSurfer biomarkers, dataclasses
│   ├── data/                    # Cohort adapters, FreeSurferParser, CohortCleaner, synthetic generator, datasets
│   ├── models/                  # 3D HFCN, HFCN+, ConditionalTransformerDenoiser, GaussianDiffusion, Alg. 1
│   └── compass/                 # FeatureQuantizationAdapter, prompts, 3 LLM backends, Alg. 2 sampler
├── scripts/
│   ├── generate_synthetic_data.py
│   ├── clean_dataset.py
│   ├── run_pipeline.py
│   ├── run_ablations.py
│   └── run_on_server.sh         # Generic rsync + SSH GPU launcher (configured via .env.local or CLI flags)
└── tests/                       # Unit & end-to-end pytest suite
```

---

## Installation

```bash
pip install -r requirements.txt
# Or editable install with optional neuroimaging, LLM, and test extras:
pip install -e ".[all]"
```

- `nibabel` is optional (falls back gracefully to `.npy` when unavailable).
- `transformers`, `peft`, and `accelerate` are only required for the `hf_lora` LLM backend.

---

## Quick-Start (Synthetic End-to-End & Ablations)

You can run the complete 8-stage pipeline and Paper Tables 1 & 3 ablation suite immediately without external datasets using the built-in synthetic cohort generator:

```bash
# 1. Run unit & integration test suite
pytest -v

# 2. Optional standalone data-generation & cleaning CLIs
python scripts/generate_synthetic_data.py --config configs/synthetic_smoke.yaml
python scripts/clean_dataset.py --config configs/synthetic_smoke.yaml --cohort synthetic --mode python_fallback

# 3. Full 8-stage end-to-end pipeline (auto-generates synthetic data if missing)
python scripts/run_pipeline.py --config configs/synthetic_smoke.yaml --generate-synthetic

# 4. Full Table-2-scale single-GPU synthetic benchmark
python scripts/run_pipeline.py --config configs/server_gpu_demo.yaml --generate-synthetic

# 5. Structured 9-setting Table 1 & Table 3 ablation study
python scripts/run_ablations.py --config configs/synthetic_smoke.yaml
```

### Remote GPU Server Execution (`.env.local`)

`scripts/run_on_server.sh` syncs your local repository to a remote SSH GPU host (preserving remote `/data/`, `/.venv/`, `/.tmp/`, `/outputs/`), selects the least-loaded GPU via `nvidia-smi`, and executes any command. Configure host/path settings privately in a gitignored `.env.local` file in the repository root:

```bash
# .env.local (gitignored — do not commit)
MCI_DIFF_HOST="my-gpu-host"
MCI_DIFF_REMOTE_DIR="/path/to/remote/mci-diff"
MCI_DIFF_LLM_PATH="/path/to/local/Llama-3.1-8B-Instruct"  # Optional offline LLM mirror
```

Then run remotely:

```bash
./scripts/run_on_server.sh -- pytest -v
./scripts/run_on_server.sh --pull-outputs outputs/synthetic_smoke -- \
  python scripts/run_pipeline.py --config configs/synthetic_smoke.yaml --generate-synthetic
```

You can also override flags directly on the command line (`--host`, `--remote-dir`, `--gpu`, `--python`).

---

## Plugging In Real ADNI-1 / ADNI-2 / AIBL Data

### Option A: Raw NIfTI + FreeSurfer 7.4.1 Directory Layout

Arrange real clinical cohorts under `data/raw/` (gitignored):

```text
data/raw/
├── ADNI-1/
│   ├── ADNIMERGE.csv            # (or metadata.csv with PTID, VISCODE/Month, DX, PTGENDER, AGE, MMSE)
│   ├── images/                  # <PTID>/<VISCODE>.nii.gz or explicit `image_path` column
│   └── freesurfer/              # <PTID>_<VISCODE>/stats/{aseg.stats, lh.aparc.stats, rh.aparc.stats}
├── ADNI-2/
│   └── ...
└── AIBL/
    ├── aibl_merged.csv          # (or metadata.csv with AIBL_ID, VISCODE/Month, DXCURREN, ...)
    ├── images/
    └── freesurfer/
```

1. **Preview planned FSL/ANTs preprocessing commands (`dry_run`)**:
   ```bash
   python scripts/clean_dataset.py --config configs/paper_default.yaml \
     --cohort all --raw-root data/raw --mode dry_run
   ```
2. **Run real FSL MNI152 registration + ANTs skull stripping & N4 bias correction** (requires `flirt`, `antsBrainExtraction.sh`/`bet`, `N4BiasFieldCorrection`, `ResampleImage`, `fslstats`, `fslmaths` on `PATH`):
   ```bash
   python scripts/clean_dataset.py --config configs/paper_default.yaml \
     --cohort all --raw-root data/raw --mode real
   ```
   Use `--mode python_fallback` if scans are already registered to MNI152 and skull-stripped.
3. **Run the full MCI-Diff pipeline with the paper's hyperparameters**:
   ```bash
   python scripts/run_pipeline.py --config configs/paper_default.yaml --skip-cleaning
   ```

### Option B: Pre-Extracted Latent Features (`.npz` / `.pt`)

If you already extracted `[N, 6, D]` visit representations externally, save them with `FeatureCacheIO.save(...)` (`patient_ids`, `features`, `mask`, `labels`, `biomarkers`, `biomarker_mask`, `cohorts`) and pass `--preextracted-cache`:

```bash
python scripts/run_pipeline.py --config configs/paper_default.yaml \
  --preextracted-cache /path/to/longitudinal_features.npz
```

---

## Stage 2 Linguistic Compass Backends

Select the Stage 2 backend via YAML (`compass.backend`) or CLI (`--compass-backend`):

| Backend | Description | Configuration |
| :--- | :--- | :--- |
| `surrogate` | Fast calibrated neural biomarker regressor + clinical transition scorer (1–5 scale) for rapid experiments & ablations | Default in `synthetic_smoke.yaml` and `server_gpu_demo.yaml` |
| `hf_lora` | HuggingFace CausalLM + PEFT LoRA instruction tuning (`AdamW`, `lr=2e-5`, `max_length=512`, `epochs=3`) | Default in `paper_default.yaml` (`meta-llama/Llama-3.1-8B-Instruct`); set `MCI_DIFF_LLM_PATH=/local/model/dir` for offline clusters; toggle SFT via `--run-hf-sft` / `--no-hf-sft` |
| `openai_api` | Any OpenAI-compatible / vLLM / llama.cpp chat completions server | Configure `compass.openai_api.base_url` and `model`; reads credentials solely from the environment variable `OPENAI_API_KEY` |

> **LLM Backbone Note:** The paper uses `meta-llama/Llama-3.1-8B-Instruct` for clinical plausibility evaluation (Section 4.6), matching the default in `configs/paper_default.yaml`. You can use alternative backbones via vLLM with the `openai_api` backend without changing the code.

Every run automatically exports Stage 2 paired instruction-tuning records to `<output_dir>/compass/compass_train.jsonl`.

---

## Outputs & Diagnostics

- **`scripts/run_pipeline.py`** writes:
  - `cleaned/{cleaned_cohort.json, cleaned_visits.csv, cleaning_report.json, splits.json}`
  - `features/longitudinal_features.npz`
  - `compass/compass_train.jsonl` (LLM instruction-tuning dataset)
  - `results_summary.json` (ACC/SEN/SPE/AUC for ADNI, AIBL, and 5-fold CV; Algorithm 1 imputation counts; plausibility distributions; biomarker MAE & stability SD)
  - `plots/tsne_trajectory_drift.png` (Paper Fig. 4: 4-step t-SNE Real vs. LLM-Guided vs. Unguided)
  - `plots/plausibility_score_distribution.png` (Paper Fig. 6: Normalized 1–5 plausibility score distributions)
- **`scripts/run_ablations.py`** writes:
  - `ablations/ablations_summary.md` and `ablations/ablations_summary.json` (Paper Tables 1 & 3 9-setting comparison)

---

## Revision Notes

This note summarizes the updates incorporated into the revised manuscript (`v2`) relative to the published version. **All main findings, rankings, and conclusions remain unchanged.**

- **Tables 1 & 3 and Sections 4.2-4.3**: Recomputed single-split ROC-AUC values from continuous prediction probabilities (`y_score`) rather than thresholded binary predictions, and recomputed the five-fold CV block (Table 1) and ablation results (Table 3) under a unified single-checkpoint, single-threshold protocol per fold/split to resolve table-aggregation and summary-rounding discrepancies. Synchronized the `Improvement (%)` row, column-wise bolding, and corresponding text in Sections 4.2-4.3.
- **Section 4.6 & LLM Specification**: Synchronized the Section 4.6 percentage summary with Figure 6 (`Real`, `Generated (LLM)`, and `Generated (No LLM)` distributions) and updated the LLM reference to `Llama-3.1-8B-Instruct` (Grattafiori et al., `arXiv:2407.21783`).
- **Protocol Clarifications & Minor Fixes**: Clarified the AIBL 18-month external evaluation schedule, subject-level five-fold CV isolation, and preliminary pilot setup of Figure 1(b); added standard ADNI and AIBL data-use acknowledgements; and applied minor equation, figure-layout, and citation corrections.

Please refer to the updated manuscript ([arXiv v2](https://arxiv.org/abs/2506.05428) / [MCI-Diff_v2.pdf](MCI-Diff_v2.pdf)) for the complete corrected tables and text.
