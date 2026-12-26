"""Unit and integration tests for HFCN, HFCN+, diffusion denoiser, and Algorithm 1."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mci_diff.constants import NUM_TIMEPOINTS
from mci_diff.models import (
    ConditionalTransformerDenoiser,
    CrossSectionalClassifier,
    GaussianDiffusion,
    HFCNFeatureExtractor,
    HFCNPlusClassifier,
    ProgressiveMultiTaskTrainer,
    ProgressiveTrainingConfig,
    compute_class_weights,
    compute_classification_metrics,
    evaluate_classifier,
    extract_batch_sequence_features,
    extract_sequence_features,
    load_diffusion_checkpoint,
    resolve_device,
    train_classifier,
    train_hfcn_extractor,
)


def _test_device() -> torch.device:
    return resolve_device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. 3D HFCN Feature Extractor
# ---------------------------------------------------------------------------


def test_hfcn_3d_shapes_and_gradients():
    device = _test_device()
    model = HFCNFeatureExtractor(
        in_channels=1, feature_dim=64, num_classes=2, base_channels=8, dropout=0.1
    ).to(device)

    x_5d = torch.randn(3, 1, 32, 32, 32, device=device)
    logits, feats = model(x_5d)
    assert logits.shape == (3, 2)
    assert feats.shape == (3, 64)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(feats).all()

    # 4D [B, X, Y, Z] input is automatically unsqueezed to [B, 1, X, Y, Z]
    x_4d = torch.randn(2, 24, 28, 24, device=device)
    feats_4d = model.forward_features(x_4d)
    assert feats_4d.shape == (2, 64)

    # Non-cubic MNI-like aspect ratio works via adaptive pooling
    x_rect = torch.randn(1, 1, 24, 32, 24, device=device)
    feats_rect = model.forward_features(x_rect)
    assert feats_rect.shape == (1, 64)

    # Gradients flow through all hierarchical levels (patch, region, subject)
    loss = logits.sum() + feats.pow(2).mean()
    loss.backward()
    for block_name in ("patch", "region", "subject", "fusion", "head"):
        grads = [p.grad for p in getattr(model, block_name).parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


def test_hfcn_training_and_sequence_extraction(tmp_path):
    device = _test_device()
    torch.manual_seed(7)
    n_train, n_val = 12, 6
    vols_train = torch.randn(n_train, 1, 16, 16, 16)
    y_train = torch.tensor([0, 1] * (n_train // 2), dtype=torch.long)
    vols_train[y_train == 1] += 1.5

    vols_val = torch.randn(n_val, 1, 16, 16, 16)
    y_val = torch.tensor([0, 1] * (n_val // 2), dtype=torch.long)
    vols_val[y_val == 1] += 1.5

    train_loader = DataLoader(TensorDataset(vols_train, y_train), batch_size=4, shuffle=True)
    val_loader = DataLoader(TensorDataset(vols_val, y_val), batch_size=4, shuffle=False)

    model = HFCNFeatureExtractor(feature_dim=32, base_channels=4)
    ckpt = tmp_path / "hfcn.pt"
    history = train_hfcn_extractor(
        model,
        train_loader,
        val_loader,
        epochs=3,
        lr=2e-3,
        device=device,
        save_path=ckpt,
        seed=42,
    )
    assert ckpt.is_file()
    assert len(history["train_loss"]) == 3
    assert len(history["val_loss"]) == 3
    assert all(v >= 0.0 for v in history["train_loss"])

    # Sequence feature extraction with irregular visits & raw months
    scan_batches = [
        {
            "volume": torch.randn(3, 1, 16, 16, 16),
            "patient_id": ["P002", "P001", "P001"],
            "timepoint_idx": torch.tensor([0, 0, 3]),
            "label": torch.tensor([1, 0, 0]),
        },
        {
            "volume": torch.randn(2, 1, 16, 16, 16),
            "patient_id": ["P002", "P001"],
            "timepoint": torch.tensor([36, 12]),  # raw canonical months
            "label": torch.tensor([1, 0]),
        },
    ]
    extracted = extract_sequence_features(
        model, scan_batches, device=device, patient_order=["P001", "P002"]
    )
    assert extracted["patient_ids"] == ["P001", "P002"]
    assert extracted["features"].shape == (2, NUM_TIMEPOINTS, 32)
    assert extracted["mask"].shape == (2, NUM_TIMEPOINTS)
    assert extracted["labels"].tolist() == [0, 1]
    assert extracted["mask"][0].tolist() == [True, False, True, True, False, False]
    assert extracted["mask"][1].tolist() == [True, False, False, False, False, True]
    # Unobserved slots must remain strictly zero
    assert torch.all(extracted["features"][~extracted["mask"]] == 0.0)

    # Batch sequence extraction respects mask
    batch_vols = torch.randn(2, NUM_TIMEPOINTS, 1, 16, 16, 16, device=device)
    batch_mask = torch.tensor(
        [
            [True, True, False, False, False, False],
            [True, False, True, False, True, True],
        ],
        device=device,
    )
    batch_feats = extract_batch_sequence_features(model, batch_vols, batch_mask, device=device)
    assert batch_feats.shape == (2, NUM_TIMEPOINTS, 32)
    assert torch.all(batch_feats[~batch_mask] == 0.0)
    assert batch_feats[batch_mask].abs().sum() > 0


# ---------------------------------------------------------------------------
# 2. Classifiers (Cross-sectional HFCN & Longitudinal HFCN+) and Metrics
# ---------------------------------------------------------------------------


def test_cross_sectional_uses_baseline_only():
    torch.manual_seed(0)
    clf = CrossSectionalClassifier(feature_dim=32, hidden_dim=32, dropout=0.0).eval()
    feats_a = torch.randn(4, NUM_TIMEPOINTS, 32)
    feats_b = feats_a.clone()
    feats_b[:, 1:, :] = torch.randn(4, NUM_TIMEPOINTS - 1, 32) * 100.0
    with torch.no_grad():
        out_a = clf(feats_a)
        out_b = clf(feats_b)
    assert out_a.shape == (4, 2)
    assert torch.allclose(out_a, out_b, atol=1e-6)


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_hfcn_plus_classifier_mask_invariance_and_edge_cases(pooling):
    device = _test_device()
    torch.manual_seed(11)
    clf = HFCNPlusClassifier(
        feature_dim=32,
        num_timepoints=NUM_TIMEPOINTS,
        num_layers=2,
        nhead=4,
        dropout=0.0,
        pooling=pooling,
    ).to(device).eval()

    feats_a = torch.randn(3, NUM_TIMEPOINTS, 32, device=device)
    mask = torch.tensor(
        [
            [True, True, False, True, False, False],
            [True, False, False, False, False, True],
            [False, False, False, False, False, False],  # all-missing edge case
        ],
        device=device,
    )
    feats_b = feats_a.clone()
    # Mutate masked-out entries with extreme / NaN values; must not leak
    feats_b[~mask] = float("nan")

    with torch.no_grad():
        logits_a = clf(feats_a, mask)
        logits_b = clf(feats_b, mask)
        probs = clf.forward_probs(feats_a, mask)

    assert logits_a.shape == (3, 2)
    assert torch.isfinite(logits_a).all()
    assert torch.isfinite(logits_b).all()
    assert torch.allclose(logits_a, logits_b, atol=1e-5)
    assert probs.shape == (3,)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()


def test_metrics_and_classifier_training_pipeline():
    # Exact analytic metric checks
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_prob = [0.1, 0.2, 0.3, 0.8, 0.4, 0.7, 0.9, 0.95]
    # Threshold 0.5 -> TN=3, FP=1, FN=1, TP=3
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert set(m.keys()) == {"ACC", "SEN", "SPE", "AUC"}
    assert m["ACC"] == pytest.approx(6 / 8)
    assert m["SEN"] == pytest.approx(3 / 4)
    assert m["SPE"] == pytest.approx(3 / 4)
    assert 0.0 <= m["AUC"] <= 1.0 and m["AUC"] > 0.8

    # Single-class edge case returns finite AUC without raising
    single_m = compute_classification_metrics([0, 0, 0], [0.1, 0.4, 0.7])
    assert single_m["AUC"] == pytest.approx(0.5)

    # Imbalanced class weights (ADNI-2 / AIBL style)
    weights = compute_class_weights([0] * 80 + [1] * 20)
    assert weights.shape == (2,)
    assert weights[1] > weights[0]
    assert weights.mean().item() == pytest.approx(1.0, rel=1e-4)

    # Train and evaluate HFCNPlusClassifier on separable synthetic longitudinal features
    device = _test_device()
    torch.manual_seed(123)
    n = 40
    y = torch.tensor([0] * 28 + [1] * 12, dtype=torch.long)
    feats = torch.randn(n, NUM_TIMEPOINTS, 32) * 0.4
    trend = torch.linspace(0.0, 2.0, NUM_TIMEPOINTS).view(1, NUM_TIMEPOINTS, 1)
    feats[y == 1] += trend
    mask = torch.ones(n, NUM_TIMEPOINTS, dtype=torch.bool)
    mask[:, 2] = torch.rand(n) > 0.3

    train_loader = DataLoader(TensorDataset(feats[:30], mask[:30], y[:30]), batch_size=8, shuffle=True)
    val_loader = DataLoader(TensorDataset(feats[30:], mask[30:], y[30:]), batch_size=8, shuffle=False)

    clf = HFCNPlusClassifier(feature_dim=32, num_layers=1, nhead=4, dropout=0.0)
    hist = train_classifier(
        clf,
        train_loader,
        val_loader,
        epochs=6,
        lr=3e-3,
        auto_class_weights=True,
        device=device,
        seed=42,
        selection_metric="AUC",
    )
    assert len(hist["train_loss"]) == 6
    assert len(hist["val_metrics"]) == 6
    eval_res = evaluate_classifier(clf, val_loader, device=device)
    for k in ("ACC", "SEN", "SPE", "AUC"):
        assert 0.0 <= eval_res[k] <= 1.0


# ---------------------------------------------------------------------------
# 3. Conditional Transformer Denoiser & Gaussian Diffusion
# ---------------------------------------------------------------------------


def test_conditional_transformer_denoiser_mask_and_target_invariance():
    device = _test_device()
    torch.manual_seed(21)
    denoiser = ConditionalTransformerDenoiser(
        feature_dim=32, num_timepoints=NUM_TIMEPOINTS, num_layers=2, nhead=4, dropout=0.0
    ).to(device).eval()

    b = 4
    x_t = torch.randn(b, 32, device=device)
    cond = torch.randn(b, NUM_TIMEPOINTS, 32, device=device)
    cond_mask = torch.tensor(
        [
            [True, True, False, True, False, True],
            [True, False, True, False, True, False],
            [True, True, True, True, True, True],
            [True, False, False, False, False, False],
        ],
        device=device,
    )
    target_idx = torch.tensor([2, 3, 4, 1], device=device)
    t = torch.tensor([0, 5, 19, 39], device=device)

    with torch.no_grad():
        out_base = denoiser(x_t, cond, cond_mask, target_idx, t)
    assert out_base.shape == (b, 32)
    assert torch.isfinite(out_base).all()

    # 1. Corrupting masked-out slots (even with NaN) MUST NOT affect output
    cond_corrupt_masked = cond.clone()
    cond_corrupt_masked[~cond_mask] = float("nan")
    # 2. Corrupting the target_idx slot even when cond_mask says True MUST NOT leak
    for i in range(b):
        cond_corrupt_masked[i, target_idx[i]] = float("nan")
    with torch.no_grad():
        out_corrupt = denoiser(x_t, cond_corrupt_masked, cond_mask, target_idx, t)
    assert torch.isfinite(out_corrupt).all()
    assert torch.allclose(out_base, out_corrupt, atol=1e-5)

    # 3. Changing an observed non-target slot with a non-uniform vector MUST change output
    cond_perturbed = cond.clone()
    cond_perturbed[:, 0, :] += torch.linspace(-5.0, 5.0, 32, device=device)  # tau=0 observed & != target_idx
    with torch.no_grad():
        out_perturbed = denoiser(x_t, cond_perturbed, cond_mask, target_idx, t)
    assert not torch.allclose(out_base, out_perturbed, atol=1e-4)

    # 4. Gradients reach z_masked, pos_embedding, mask_embedding, target_pos_embedding, time_mlp
    denoiser.train()
    out_grad = denoiser(x_t, cond, cond_mask, target_idx, t)
    out_grad.pow(2).mean().backward()
    assert denoiser.z_masked.grad is not None and denoiser.z_masked.grad.abs().sum() > 0
    assert denoiser.pos_embedding.weight.grad is not None
    assert denoiser.mask_embedding.weight.grad is not None
    assert denoiser.target_pos_embedding.weight.grad is not None


def test_gaussian_diffusion_schedule_loss_and_batched_sampling():
    device = _test_device()
    diff = GaussianDiffusion(num_steps=40, beta_start=1e-4, beta_end=0.02).to(device)
    assert diff.betas.shape == (40,)
    assert diff.betas[0].item() == pytest.approx(1e-4, rel=1e-5)
    assert diff.betas[-1].item() == pytest.approx(0.02, rel=1e-5)
    assert torch.all(diff.alphas_cumprod[1:] < diff.alphas_cumprod[:-1])
    assert diff.posterior_variance[0].item() == pytest.approx(0.0, abs=1e-10)

    # Exact closed-form q_sample verification
    x_0 = torch.randn(5, 32, device=device)
    noise = torch.randn_like(x_0)
    t = torch.tensor([0, 5, 10, 20, 39], device=device)
    x_t = diff.q_sample(x_0, t, noise=noise)
    expected = (
        diff.sqrt_alphas_cumprod[t].unsqueeze(-1) * x_0
        + diff.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1) * noise
    )
    assert torch.allclose(x_t, expected, atol=1e-5)

    # p_losses gradient flow
    denoiser = ConditionalTransformerDenoiser(
        feature_dim=32, num_timepoints=NUM_TIMEPOINTS, num_layers=2, nhead=4, dropout=0.0
    ).to(device)
    cond = torch.randn(5, NUM_TIMEPOINTS, 32, device=device)
    cond_mask = torch.ones(5, NUM_TIMEPOINTS, dtype=torch.bool, device=device)
    cond_mask[:, 3:] = False
    target_idx = torch.full((5,), 3, dtype=torch.long, device=device)

    loss = diff.p_losses(denoiser, x_0, cond, cond_mask, target_idx, t=t, noise=noise)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0
    loss.backward()

    # Batched N-candidate sampling (N=1 -> [B, D], N=20 -> [B, 20, D]) & determinism
    diff_fast = GaussianDiffusion(num_steps=8, beta_start=1e-4, beta_end=0.02).to(device)
    denoiser.train()
    gen1 = torch.Generator(device="cpu").manual_seed(999)
    gen2 = torch.Generator(device="cpu").manual_seed(999)
    s_single = diff_fast.sample(denoiser, cond[:2], cond_mask[:2], target_idx=3, num_candidates=1, generator=gen1)
    assert s_single.shape == (2, 32)
    assert denoiser.training  # training state restored

    s_batch_a = diff_fast.sample(denoiser, cond[:2], cond_mask[:2], target_idx=3, num_candidates=20, generator=gen2)
    gen3 = torch.Generator(device="cpu").manual_seed(999)
    s_batch_b = diff_fast.sample(denoiser, cond[:2], cond_mask[:2], target_idx=3, num_candidates=20, generator=gen3)
    assert s_batch_a.shape == (2, 20, 32)
    assert torch.isfinite(s_batch_a).all()
    assert torch.allclose(s_batch_a, s_batch_b, atol=1e-5)
    # Candidates should be distinct stochastic draws
    assert not torch.allclose(s_batch_a[:, 0], s_batch_a[:, 1], atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Algorithm 1: ProgressiveMultiTaskTrainer
# ---------------------------------------------------------------------------


def _make_mixed_missingness_cohort(n_complete=8, feat_dim=32):
    """Build synthetic cohort with complete, intermediate-missing, and terminal-missing patients."""
    torch.manual_seed(42)
    rows_feat = []
    rows_mask = []

    def add_group(count, mask_pattern):
        for _ in range(count):
            base = torch.randn(1, feat_dim)
            steps = torch.linspace(0.0, 1.0, NUM_TIMEPOINTS).unsqueeze(-1) * torch.randn(1, feat_dim) * 0.3
            seq = base + steps
            m = torch.tensor(mask_pattern, dtype=torch.bool)
            seq[~m] = 0.0
            rows_feat.append(seq)
            rows_mask.append(m)

    # Complete sequences (all 6 timepoints)
    add_group(n_complete, [True, True, True, True, True, True])
    # 1 missing intermediate (d=1 interpolation eligible)
    add_group(3, [True, True, False, True, True, True])
    # 2 missing intermediate (d=2 interpolation eligible)
    add_group(2, [True, False, True, False, True, True])
    # 1 missing terminal (d=1 extrapolation eligible)
    add_group(3, [True, True, True, True, True, False])
    # 2 missing terminal (d=2 extrapolation eligible)
    add_group(2, [True, True, True, True, False, False])

    return {"features": torch.stack(rows_feat), "mask": torch.stack(rows_mask)}


def test_progressive_trainer_imputes_and_respects_masks(tmp_path):
    device = str(_test_device())
    data = _make_mixed_missingness_cohort(n_complete=8, feat_dim=32)

    denoiser = ConditionalTransformerDenoiser(
        feature_dim=32, num_timepoints=NUM_TIMEPOINTS, num_layers=2, nhead=4, dropout=0.0
    )
    diffusion = GaussianDiffusion(num_steps=6, beta_start=1e-4, beta_end=0.02)
    cfg = ProgressiveTrainingConfig(
        max_difficulty=3,
        epochs_per_phase=2,
        batch_size=8,
        grad_accum_steps=1,
        lr=1e-3,
        device=device,
        seed=42,
    )
    trainer = ProgressiveMultiTaskTrainer(denoiser, diffusion, cfg)

    # Verify training mask semantics directly
    int_mask, int_target = trainer._training_mask(32, "interpolation", difficulty=2, baseline_first=False)
    assert torch.all(int_mask[:, 0]) and torch.all(int_mask[:, -1])
    assert torch.all((~int_mask).sum(dim=1) == 2)
    assert torch.all((int_target >= 1) & (int_target <= NUM_TIMEPOINTS - 2))
    assert not torch.any(int_mask[torch.arange(32), int_target])

    ext_mask, ext_target = trainer._training_mask(32, "extrapolation", difficulty=3, baseline_first=True)
    for row_idx in range(32):
        ti = int(ext_target[row_idx].item())
        assert torch.all(ext_mask[row_idx, :ti])
        assert not torch.any(ext_mask[row_idx, ti:])

    # Run full Algorithm 1
    history = trainer.train(data)
    assert history["initial_complete_count"] == 8
    assert history["fallback_bootstrap_used"] is False
    # 3 (d=1) + 2 (d=2) intermediate sequences imputed
    assert history["total_imputed_interpolation"] == 5
    # 3 (d=1) + 2 (d=2) terminal sequences imputed
    assert history["total_imputed_extrapolation"] == 5
    assert history["final_working_set_size"] == 8 + 5 + 5
    assert len(history["phases"]) == 3

    working_feats, working_mask = trainer.get_working_dataset()
    assert working_feats.shape == (18, NUM_TIMEPOINTS, 32)
    assert torch.all(working_mask)
    assert torch.isfinite(working_feats).all()

    # Checkpoint save / reload round-trip
    ckpt = tmp_path / "mci_diff_ckpt.pt"
    trainer.save_checkpoint(ckpt, extra={"tag": "unit_test"})
    loaded_denoiser, loaded_diff, meta = load_diffusion_checkpoint(ckpt, map_location=device)
    assert meta["extra"] == {"tag": "unit_test"}
    assert loaded_diff.num_steps == 6

    denoiser.eval()
    probe_x = torch.randn(2, 32, device=trainer.device)
    probe_c = torch.randn(2, NUM_TIMEPOINTS, 32, device=trainer.device)
    probe_m = torch.ones(2, NUM_TIMEPOINTS, dtype=torch.bool, device=trainer.device)
    with torch.no_grad():
        assert torch.allclose(
            denoiser(probe_x, probe_c, probe_m, 2, 1),
            loaded_denoiser(probe_x, probe_c, probe_m, 2, 1),
            atol=1e-5,
        )


def test_progressive_trainer_ablation_flags_and_bootstrap():
    device = str(_test_device())
    data = _make_mixed_missingness_cohort(n_complete=6, feat_dim=24)

    def run_cfg(**overrides):
        denoiser = ConditionalTransformerDenoiser(
            feature_dim=24, num_timepoints=NUM_TIMEPOINTS, num_layers=1, nhead=4, dropout=0.0
        )
        diffusion = GaussianDiffusion(num_steps=4)
        cfg = ProgressiveTrainingConfig(
            max_difficulty=2,
            epochs_per_phase=1,
            batch_size=8,
            grad_accum_steps=1,
            device=device,
            seed=7,
            **overrides,
        )
        return ProgressiveMultiTaskTrainer(denoiser, diffusion, cfg).train(data)

    # w/o Interpolation Task & Aug
    h_no_int_aug = run_cfg(use_interpolation_aug=False)
    assert h_no_int_aug["total_imputed_interpolation"] == 0
    assert h_no_int_aug["total_imputed_extrapolation"] == 5

    h_no_int_task = run_cfg(use_interpolation_task=False, use_interpolation_aug=False)
    assert all(len(p["interpolation_losses"]) == 0 for p in h_no_int_task["phases"])
    assert all(len(p["extrapolation_losses"]) == 1 for p in h_no_int_task["phases"])

    # w/o Extrapolation Task & Aug
    h_no_ext_aug = run_cfg(use_extrapolation_aug=False)
    assert h_no_ext_aug["total_imputed_extrapolation"] == 0
    assert h_no_ext_aug["total_imputed_interpolation"] == 5

    h_no_ext_task = run_cfg(use_extrapolation_task=False, use_extrapolation_aug=False)
    assert all(len(p["extrapolation_losses"]) == 0 for p in h_no_ext_task["phases"])

    # Single-final-step extrapolation cap (Section 3.1.3)
    h_cap1 = run_cfg(max_extrap_aug_missing=1)
    assert h_cap1["total_imputed_extrapolation"] == 3  # only d=1 terminal sequences

    # Fallback bootstrap when no complete sequences exist
    incomplete_only = {
        "features": data["features"][6:],
        "mask": data["mask"][6:],
    }
    denoiser = ConditionalTransformerDenoiser(
        feature_dim=24, num_timepoints=NUM_TIMEPOINTS, num_layers=1, nhead=4, dropout=0.0
    )
    diffusion = GaussianDiffusion(num_steps=4)
    cfg = ProgressiveTrainingConfig(
        max_difficulty=2, epochs_per_phase=1, batch_size=8, grad_accum_steps=1, device=device
    )
    h_boot = ProgressiveMultiTaskTrainer(denoiser, diffusion, cfg).train(incomplete_only)
    assert h_boot["initial_complete_count"] == 0
    assert h_boot["fallback_bootstrap_used"] is True
    assert h_boot["final_working_set_size"] > 0


def test_diffusion_learns_conditional_trajectory_reconstruction():
    """Convergence regression (#29): T=40 linear-beta diffusion must converge well below
    MSE=1.0 and reconstruct held-out future visits far closer than random noise."""
    device = str(_test_device())
    torch.manual_seed(42)
    n_train, n_val, feat_dim = 48, 12, 32

    def make_smooth_trajectories(n, seed):
        g = torch.Generator().manual_seed(seed)
        base = torch.randn(n, 1, feat_dim, generator=g) * 0.6
        slope = torch.randn(n, 1, feat_dim, generator=g) * 0.12
        # Add shared progressive progression pattern for half of cohort
        shared_prog = torch.linspace(-0.25, 0.25, feat_dim).view(1, 1, feat_dim)
        is_pmci = (torch.arange(n) < (n // 2)).float().view(n, 1, 1)
        t_grid = torch.tensor([0.0, 6.0, 12.0, 18.0, 24.0, 36.0]).view(1, NUM_TIMEPOINTS, 1) / 36.0
        feats = base + (slope + is_pmci * shared_prog) * t_grid + torch.randn(n, NUM_TIMEPOINTS, feat_dim, generator=g) * 0.03
        mask = torch.ones(n, NUM_TIMEPOINTS, dtype=torch.bool)
        return feats, mask

    tr_feats, tr_mask = make_smooth_trajectories(n_train, seed=10)
    va_feats, _ = make_smooth_trajectories(n_val, seed=99)

    denoiser = ConditionalTransformerDenoiser(
        feature_dim=feat_dim, num_timepoints=NUM_TIMEPOINTS, num_layers=2, nhead=4, dropout=0.0
    )
    diffusion = GaussianDiffusion(num_steps=40, beta_start=1e-4, beta_end=0.02)
    cfg = ProgressiveTrainingConfig(
        max_difficulty=2,
        epochs_per_phase=12,
        batch_size=16,
        grad_accum_steps=1,
        lr=1e-3,
        use_interpolation_aug=False,
        use_extrapolation_aug=False,
        device=device,
        seed=42,
    )
    trainer = ProgressiveMultiTaskTrainer(denoiser, diffusion, cfg)
    history = trainer.train({"features": tr_feats, "mask": tr_mask})

    # Final training noise MSE must drop well below the unlearned ~1.0 collapse floor
    last_ext_loss = history["phases"][-1]["extrapolation_losses"][-1]
    assert last_ext_loss < 0.65, f"Diffusion failed to converge: final ext loss={last_ext_loss:.4f}"

    # Sample held-out tau=1 conditioned only on tau=0
    dev = trainer.device
    cond = torch.zeros_like(va_feats, device=dev)
    cond[:, 0] = va_feats[:, 0].to(dev)
    cond_mask = torch.zeros(n_val, NUM_TIMEPOINTS, dtype=torch.bool, device=dev)
    cond_mask[:, 0] = True
    gen = torch.Generator(device="cpu").manual_seed(42)
    sampled_t1 = diffusion.sample(denoiser, cond, cond_mask, target_idx=1, num_candidates=1, generator=gen).cpu()
    mse_gen = float((sampled_t1 - va_feats[:, 1]).pow(2).mean())
    mse_noise = float((torch.randn_like(va_feats[:, 1]) - va_feats[:, 1]).pow(2).mean())
    assert mse_gen < 0.15, f"Sampled tau=1 MSE too high: {mse_gen:.4f}"
    assert mse_gen < 0.25 * mse_noise, f"Sampled MSE {mse_gen:.4f} not much better than noise {mse_noise:.4f}"

