"""Unit and integration tests for Stage 2 Linguistic Compass & Algorithm 2 sampling."""

from __future__ import annotations

import http.server
import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from mci_diff.compass import (
    CompassDatasetBuilder,
    FeatureQuantizationAdapter,
    HuggingFaceLoRACompass,
    LLMGuidedAutoregressiveSampler,
    LocalSurrogateCompass,
    OpenAICompatibleCompass,
    PlausibilityScoreResult,
    SamplingConfig,
    build_freesurfer_instruction,
    build_freesurfer_prompt,
    build_plausibility_prompt,
    create_compass_backend,
    evaluate_biomarker_mae_and_stability,
    format_freesurfer_output,
    format_plausibility_response,
    parse_freesurfer_output,
    parse_plausibility_response,
    summarize_score_distribution,
)
from mci_diff.constants import FREESURFER_BIOMARKERS, NUM_BIOMARKERS, NUM_TIMEPOINTS
from mci_diff.models import ConditionalTransformerDenoiser, GaussianDiffusion, resolve_device


def _test_device() -> torch.device:
    return resolve_device("cuda" if torch.cuda.is_available() else "cpu")


def _make_coupled_longitudinal_data(n_patients: int = 36, feat_dim: int = 32, seed: int = 42):
    """Build synthetic longitudinal features tightly coupled to 6 FreeSurfer biomarkers."""
    g = torch.Generator().manual_seed(seed)
    base_bio = torch.tensor([3450.0, 3530.0, 1670.0, 1720.0, 2.49, 31000.0])
    bio_scale = torch.tensor([260.0, 260.0, 150.0, 150.0, 0.14, 3500.0])
    rates = torch.tensor([-0.22, -0.21, -0.26, -0.25, -0.12, 0.50])

    # Linear projection from standardized biomarkers into feature space + residual noise
    proj = torch.randn(NUM_BIOMARKERS, feat_dim, generator=g) * 0.7
    biomarkers = torch.zeros(n_patients, NUM_TIMEPOINTS, NUM_BIOMARKERS)
    features = torch.zeros(n_patients, NUM_TIMEPOINTS, feat_dim)
    mask = torch.ones(n_patients, NUM_TIMEPOINTS, dtype=torch.bool)

    for p in range(n_patients):
        progressive = p < (n_patients // 2)
        p_base = base_bio + torch.randn(NUM_BIOMARKERS, generator=g) * (bio_scale * 0.5)
        for tau in range(NUM_TIMEPOINTS):
            t_frac = [0.0, 6.0, 12.0, 18.0, 24.0, 36.0][tau] / 36.0
            change = (0.35 * t_frac + 0.65 * t_frac * t_frac) if progressive else 0.15 * t_frac
            b_val = p_base * (1.0 + rates * change)
            biomarkers[p, tau] = b_val
            z_bio = (b_val - base_bio) / bio_scale
            features[p, tau] = z_bio @ proj + torch.randn(feat_dim, generator=g) * 0.15
        if p % 5 == 0:
            mask[p, 3] = False
            features[p, 3] = 0.0

    return features, biomarkers, mask


# ---------------------------------------------------------------------------
# 1. FeatureQuantizationAdapter
# ---------------------------------------------------------------------------


def test_feature_quantization_adapter_fit_tokenize_ablate_and_serialize(tmp_path):
    features, _, mask = _make_coupled_longitudinal_data(n_patients=24, feat_dim=48)
    adapter = FeatureQuantizationAdapter(num_bins=32, n_tokens=16, strategy="quantile", projection="auto")
    adapter.fit(features, mask=mask)
    assert adapter.projection_mode_ == "pca"
    assert adapter.n_effective_tokens_ == 16

    q_ids = adapter.quantize(features[:4])
    assert q_ids.dtype == torch.long
    assert q_ids.shape == (4, NUM_TIMEPOINTS, 16)
    assert int(q_ids.min()) >= 0 and int(q_ids.max()) < 32

    deq = adapter.dequantize(q_ids)
    assert deq.shape == (4, NUM_TIMEPOINTS, 16)
    assert torch.isfinite(deq).all()

    tok_str = adapter.tokenize_to_str(features[0, 0])
    assert "<f_00:q" in tok_str and "<f_15:q" in tok_str
    # Must stay compact enough for the paper's 512-token LLM sequence budget
    assert len(tok_str.split()) == 16

    # Ablation view skips quantization and emits raw float vector string
    ablated = adapter.as_ablated_view()
    assert ablated.ablate_adaptation is True
    raw_str = ablated.tokenize_to_str(features[0, 0])
    assert raw_str.startswith("[") and raw_str.endswith("]")
    assert "<f_00:q" not in raw_str

    # Pooling fallback when M < n_tokens
    tiny_adapter = FeatureQuantizationAdapter(num_bins=16, n_tokens=16, projection="auto").fit(features[:2, 0])
    assert tiny_adapter.projection_mode_ == "pool"
    assert tiny_adapter.quantize(features[:2, 0]).shape == (2, 16)

    # Save / load round-trip for both .json and .npz
    for ext in (".json", ".npz"):
        p = tmp_path / f"adapter{ext}"
        adapter.save(p)
        loaded = FeatureQuantizationAdapter.load(p)
        assert torch.equal(adapter.quantize(features[:3, 0]), loaded.quantize(features[:3, 0]))
        assert adapter.tokenize_to_str(features[0, 0]) == loaded.tokenize_to_str(features[0, 0])


# ---------------------------------------------------------------------------
# 2. Exact Prompt Templates & Output Parsers
# ---------------------------------------------------------------------------


def test_prompts_templates_and_parsers_roundtrip():
    instr = build_freesurfer_instruction()
    for key in FREESURFER_BIOMARKERS:
        assert key in instr

    fs_prompt = build_freesurfer_prompt("<f_00:q01> <f_01:q12>")
    assert "Instruction:" in fs_prompt and "Input: <f_00:q01> <f_01:q12>" in fs_prompt and "Output:" in fs_prompt

    plaus_prompt = build_plausibility_prompt("<f_00:q01>", "<f_00:q02>", step_months=6)
    assert "6-month" in plaus_prompt
    assert "hippocampal" in plaus_prompt.lower()
    assert "ventricular" in plaus_prompt.lower()
    assert "1-5" in plaus_prompt

    prev_bio = {
        "lh_hippocampus_vol": 3400.0,
        "rh_hippocampus_vol": 3500.0,
        "lh_entorhinal_vol": 1650.0,
        "rh_entorhinal_vol": 1700.0,
        "avg_cortical_thickness": 2.48,
        "lateral_ventricle_vol": 31000.0,
    }
    cand_bio = {
        "lh_hippocampus_vol": 3320.0,
        "rh_hippocampus_vol": 3430.0,
        "lh_entorhinal_vol": 1605.0,
        "rh_entorhinal_vol": 1660.0,
        "avg_cortical_thickness": 2.45,
        "lateral_ventricle_vol": 32400.0,
    }

    formatted = format_freesurfer_output(cand_bio)
    parsed = parse_freesurfer_output(formatted)
    for key in FREESURFER_BIOMARKERS:
        assert parsed[key] == pytest.approx(cand_bio[key], abs=0.1)

    # Alias + comma-formatted number parsing
    alt_text = (
        "| Left Hippocampus Volume | 3,320.5 |\n"
        "| Right Hippocampus Volume | 3,430.2 |\n"
        "- Left Entorhinal Volume: 1605\n"
        "- Right Entorhinal Volume: 1660\n"
        "Average Cortical Thickness = 2.45\n"
        "Lateral Ventricle Volume is 32,400\n"
    )
    alt_parsed = parse_freesurfer_output(alt_text)
    assert alt_parsed["lh_hippocampus_vol"] == pytest.approx(3320.5)
    assert alt_parsed["lateral_ventricle_vol"] == pytest.approx(32400.0)
    assert alt_parsed["avg_cortical_thickness"] == pytest.approx(2.45)

    # Full plausibility response parsing MUST isolate candidate section from baseline
    resp = format_plausibility_response(
        prev_bio, cand_bio, rating=5, justification="Consistent mild atrophy and ventricular expansion.", step_months=6
    )
    rating, justification, parsed_cand = parse_plausibility_response(resp)
    assert rating == 5
    assert "atrophy" in justification.lower()
    for key in FREESURFER_BIOMARKERS:
        assert parsed_cand[key] == pytest.approx(cand_bio[key], abs=0.1)

    # Rating clamping to [1, 5] and JSON response fallback
    clamped_rating, _, _ = parse_plausibility_response("Plausibility: 9\nJustification: High")
    assert clamped_rating == 5
    low_rating, _, _ = parse_plausibility_response("Plausibility: 0\nJustification: Implausible")
    assert low_rating == 1
    json_resp = json.dumps({"Plausibility": 4, "Justification": "Plausible progression.", **cand_bio})
    jr, jj, jb = parse_plausibility_response(json_resp)
    assert jr == 4 and jj == "Plausible progression." and jb["lh_hippocampus_vol"] == pytest.approx(3320.0)

    # Audit regression: baseline-only truncated output must NOT leak baseline values into candidate
    trunc_resp = (
        f"Baseline FreeSurfer: {format_freesurfer_output(prev_bio)}\n"
        "Plausibility: 3\n"
        "Justification: Truncated before candidate section."
    )
    tr, _, tb = parse_plausibility_response(trunc_resp)
    assert tr == 3 and tb == {}
    _, _, tb_default = parse_plausibility_response(trunc_resp, defaults={"lh_hippocampus_vol": 3000.0})
    assert tb_default == {"lh_hippocampus_vol": 3000.0}


# ---------------------------------------------------------------------------
# 3. CompassDatasetBuilder JSONL Export
# ---------------------------------------------------------------------------


def test_compass_dataset_builder_jsonl_export(tmp_path):
    features, biomarkers, mask = _make_coupled_longitudinal_data(n_patients=10, feat_dim=32)
    adapter = FeatureQuantizationAdapter(num_bins=16, n_tokens=12).fit(features, mask=mask)

    jsonl_path = tmp_path / "compass_sft.jsonl"
    CompassDatasetBuilder.export_jsonl(jsonl_path, features, biomarkers, adapter, mask=mask, max_samples=25)
    assert jsonl_path.is_file()

    records = CompassDatasetBuilder.load_jsonl(jsonl_path)
    assert len(records) == 25
    for rec in records:
        assert {"instruction", "input", "output", "metadata"}.issubset(rec.keys())
        assert "lh_hippocampus_vol" in rec["instruction"]
        assert "<f_00:q" in rec["input"]
        parsed_out = parse_freesurfer_output(rec["output"])
        assert set(FREESURFER_BIOMARKERS).issubset(parsed_out.keys())


# ---------------------------------------------------------------------------
# 4. LocalSurrogateCompass Training, Scoring & Discrimination
# ---------------------------------------------------------------------------


def test_local_surrogate_compass_train_predict_score_and_save(tmp_path):
    device = str(_test_device())
    all_features, all_biomarkers, all_mask = _make_coupled_longitudinal_data(n_patients=56, feat_dim=32)
    train_idx = [i for i in range(56) if i % 4 != 3]
    test_idx = [i for i in range(56) if i % 4 == 3]
    features, biomarkers, mask = all_features[train_idx], all_biomarkers[train_idx], all_mask[train_idx]
    test_features, test_biomarkers = all_features[test_idx], all_biomarkers[test_idx]

    adapter = FeatureQuantizationAdapter(num_bins=32, n_tokens=16).fit(features, mask=mask)

    compass = LocalSurrogateCompass(hidden_dim=64, epochs=25, batch_size=32, lr=3e-3, device=device, seed=42)
    fit_info = compass.fit(features, biomarkers, mask, adapter)
    assert fit_info["num_samples"] == int(mask.sum())
    assert fit_info["num_transitions"] > 0
    assert fit_info["losses"][-1] < fit_info["losses"][0]

    # Predictions on both adapted & ablated views are finite with shape [B, 6]
    preds = compass.predict_biomarkers(test_features[:5, 0], adapter)
    assert preds.shape == (5, NUM_BIOMARKERS)
    assert torch.isfinite(preds).all()
    preds_raw = compass.predict_biomarkers(test_features[:5, 0], adapter.as_ablated_view())
    assert preds_raw.shape == (5, NUM_BIOMARKERS)
    assert torch.isfinite(preds_raw).all()

    # Held-out calibration regression (#29): unseen REAL transitions must score high (Paper Fig 6)
    heldout_res = compass.score_candidates(
        test_features[:, 0],
        test_features[:, 1],
        step_months=6,
        adapter=adapter,
        prev_biomarkers=test_biomarkers[:, 0],
    )
    heldout_dist = summarize_score_distribution([r.rating for r in heldout_res])
    assert heldout_dist["mean"] >= 3.5, f"Held-out real calibration collapsed: {heldout_dist}"
    assert heldout_dist["high_plausibility_rate"] >= 0.55, f"Low held-out high plausibility: {heldout_dist}"

    # Clinical plausibility discrimination: held-out true 6-month follow-up vs wild OOD corruption
    prev_feat = test_features[0, 0]
    true_next = test_features[0, 1]
    wild_next = test_features[0, 0] + torch.full_like(test_features[0, 0], 15.0)
    results = compass.score_candidates(
        prev_feat,
        torch.stack([true_next, wild_next], dim=0),
        step_months=6,
        adapter=adapter,
        prev_biomarkers=test_biomarkers[0, 0],
    )
    assert len(results) == 2
    assert all(isinstance(r, PlausibilityScoreResult) for r in results)
    for r in results:
        assert 1 <= r.rating <= 5
        assert set(FREESURFER_BIOMARKERS).issubset(r.predicted_biomarkers.keys())
        assert isinstance(r.justification, str) and len(r.justification) > 10
    assert results[0].rating > results[1].rating
    assert results[0].continuous_score > results[1].continuous_score

    # Checkpoint save / load round-trip
    ckpt = tmp_path / "surrogate_compass.pt"
    compass.save(ckpt)
    reloaded = LocalSurrogateCompass.load(ckpt, device=device)
    assert torch.allclose(
        compass.predict_biomarkers(features[:4, 0], adapter),
        reloaded.predict_biomarkers(features[:4, 0], adapter),
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 5. OpenAICompatibleCompass (Mock HTTP) & HuggingFaceLoRACompass Interfaces
# ---------------------------------------------------------------------------


def test_openai_compatible_and_hf_lora_interfaces(tmp_path, monkeypatch):
    features, biomarkers, mask = _make_coupled_longitudinal_data(n_patients=8, feat_dim=16)
    adapter = FeatureQuantizationAdapter(num_bins=16, n_tokens=8).fit(features, mask=mask)

    # Mock OpenAI-compatible chat completions server
    received_headers = []

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            received_headers.append(self.headers.get("Authorization"))
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            content = (
                "Baseline FreeSurfer: lh_hippocampus_vol: 3400, rh_hippocampus_vol: 3500, "
                "lh_entorhinal_vol: 1650, rh_entorhinal_vol: 1700, avg_cortical_thickness: 2.48, "
                "lateral_ventricle_vol: 31000\n"
                "6-month FreeSurfer: lh_hippocampus_vol: 3340, rh_hippocampus_vol: 3440, "
                "lh_entorhinal_vol: 1610, rh_entorhinal_vol: 1665, avg_cortical_thickness: 2.46, "
                "lateral_ventricle_vol: 32000\n"
                "Plausibility: 4\n"
                "Justification: Mild expected atrophy."
            )
            payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("MCI_DIFF_TEST_API_KEY", "dummy-ephemeral-token")
        api_compass = create_compass_backend(
            "openai_api",
            base_url=f"http://127.0.0.1:{port}/v1",
            model="mock-llm",
            api_key_env="MCI_DIFF_TEST_API_KEY",
            timeout_seconds=5.0,
            max_retries=1,
        )
        assert isinstance(api_compass, OpenAICompatibleCompass)
        api_compass.fit(features, biomarkers, mask, adapter)
        scored = api_compass.score_candidates(features[0, 0], features[:2, 1], 6, adapter)
        assert len(scored) == 2
        assert all(r.rating == 4 for r in scored)
        assert scored[0].predicted_biomarkers["lh_hippocampus_vol"] == pytest.approx(3340.0)
        assert received_headers and received_headers[0] == "Bearer dummy-ephemeral-token"
    finally:
        server.shutdown()
        server.server_close()

    # HuggingFaceLoRACompass JSONL export without loading weights
    local_llm_path = os.environ.get("MCI_DIFF_LLM_PATH", "")
    hf_compass = create_compass_backend(
        "hf_lora",
        model_name_or_path=local_llm_path or "meta-llama/Llama-3.1-8B-Instruct",
        local_files_only=True,
        run_sft=False,
        export_jsonl=True,
        max_train_samples=12,
    )
    assert isinstance(hf_compass, HuggingFaceLoRACompass)
    info = hf_compass.fit(features, biomarkers, mask, adapter, output_dir=tmp_path / "hf_out")
    assert info["num_samples"] == 12
    assert Path(info["jsonl_path"]).is_file()

    # If MCI_DIFF_LLM_PATH points to local offline weights, verify offline tokenizer loading
    if local_llm_path and Path(local_llm_path).is_dir():
        tok = hf_compass.load_tokenizer()
        sample_rec = CompassDatasetBuilder.load_jsonl(info["jsonl_path"])[0]
        ids = tok.encode(build_freesurfer_prompt(sample_rec["input"], sample_rec["output"]))
        assert 10 < len(ids) <= 512


# ---------------------------------------------------------------------------
# 6. Algorithm 2: LLMGuidedAutoregressiveSampler & Diagnostics
# ---------------------------------------------------------------------------


def test_algorithm2_guided_vs_unguided_determinism_and_diagnostics():
    device = _test_device()
    features, biomarkers, mask = _make_coupled_longitudinal_data(n_patients=30, feat_dim=32)
    adapter = FeatureQuantizationAdapter(num_bins=32, n_tokens=16).fit(features, mask=mask)
    compass = LocalSurrogateCompass(hidden_dim=64, epochs=15, batch_size=32, lr=3e-3, device=str(device), seed=42)
    compass.fit(features, biomarkers, mask, adapter)

    denoiser = ConditionalTransformerDenoiser(
        feature_dim=32, num_timepoints=NUM_TIMEPOINTS, num_layers=2, nhead=4, dropout=0.0
    ).to(device).eval()
    diffusion = GaussianDiffusion(num_steps=6, beta_start=1e-4, beta_end=0.02).to(device)

    baseline = features[:4, 0].to(device)
    baseline_bio = biomarkers[:4, 0].to(device)
    sampler = LLMGuidedAutoregressiveSampler()

    # Guided sampling (Algorithm 2) + determinism check
    cfg_guided = SamplingConfig(num_candidates=6, use_llm_guidance=True, use_feature_adaptation=True, seed=123)
    out_a = sampler.sample(baseline, diffusion, denoiser, adapter=adapter, compass=compass,
                           baseline_biomarkers=baseline_bio, config=cfg_guided)
    out_b = sampler.sample(baseline, diffusion, denoiser, adapter=adapter, compass=compass,
                           baseline_biomarkers=baseline_bio, config=cfg_guided)

    assert out_a.generated_sequence.shape == (4, NUM_TIMEPOINTS, 32)
    assert torch.allclose(out_a.generated_sequence[:, 0], baseline)
    assert out_a.selected_ratings.shape == (4, NUM_TIMEPOINTS - 1)
    assert out_a.all_candidate_ratings.shape == (4, NUM_TIMEPOINTS - 1, 6)
    assert out_a.predicted_biomarkers.shape == (4, NUM_TIMEPOINTS, NUM_BIOMARKERS)
    assert len(out_a.justifications) == 4 and len(out_a.justifications[0]) == NUM_TIMEPOINTS - 1
    assert torch.allclose(out_a.generated_sequence, out_b.generated_sequence, atol=1e-5)
    assert torch.equal(out_a.selected_ratings, out_b.selected_ratings)

    # Guided must select max rating among all N candidates at every step
    max_cand_ratings = out_a.all_candidate_ratings.max(dim=-1).values
    assert torch.equal(out_a.selected_ratings, max_cand_ratings)

    # Audit regression: Algorithm 2 passes prev_label="Baseline" at tau=1 and "Previous" at tau>1
    seen_labels = []
    orig_score_batch = compass.score_candidates_batch

    def _spy_score_batch(*args, **kwargs):
        seen_labels.append(kwargs.get("prev_label"))
        return orig_score_batch(*args, **kwargs)

    compass.score_candidates_batch = _spy_score_batch
    try:
        _ = sampler.sample(baseline, diffusion, denoiser, adapter=adapter, compass=compass,
                           baseline_biomarkers=baseline_bio, config=cfg_guided)
    finally:
        compass.score_candidates_batch = orig_score_batch
    assert seen_labels == ["Baseline", "Previous", "Previous", "Previous", "Previous"]

    # Unguided sampling (w/o LLM-Guidance ablation)
    cfg_unguided = SamplingConfig(num_candidates=6, use_llm_guidance=False, use_feature_adaptation=True, seed=123)
    out_unguided = sampler.sample(baseline, diffusion, denoiser, adapter=adapter, compass=compass,
                                  baseline_biomarkers=baseline_bio, config=cfg_unguided)
    assert out_unguided.generated_sequence.shape == (4, NUM_TIMEPOINTS, 32)
    assert torch.all(out_unguided.selected_indices == 0)
    # Guided mean score must be >= unguided mean score
    assert float(out_a.selected_ratings.float().mean()) >= float(out_unguided.selected_ratings.float().mean())

    # Unguided without compass also runs cleanly
    out_no_compass = sampler.sample(baseline, diffusion, denoiser, config=cfg_unguided)
    assert out_no_compass.generated_sequence.shape == (4, NUM_TIMEPOINTS, 32)

    # Ablated feature adaptation (w/o Feature Adaptation) runs cleanly
    cfg_no_adapt = SamplingConfig(num_candidates=4, use_llm_guidance=True, use_feature_adaptation=False, seed=123)
    out_no_adapt = sampler.sample(baseline, diffusion, denoiser, adapter=adapter, compass=compass, config=cfg_no_adapt)
    assert out_no_adapt.generated_sequence.shape == (4, NUM_TIMEPOINTS, 32)
    assert ((out_no_adapt.selected_ratings >= 1) & (out_no_adapt.selected_ratings <= 5)).all()

    # Diagnostics (Figs 5 & 6)
    dist = summarize_score_distribution(out_a.selected_ratings)
    assert dist["total"] == 4 * (NUM_TIMEPOINTS - 1)
    assert sum(dist["frequencies"].values()) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= dist["high_plausibility_rate"] <= 1.0
    assert 0.0 <= dist["low_plausibility_rate"] <= 1.0

    diag = evaluate_biomarker_mae_and_stability(
        compass, features[:8], biomarkers[:8], adapter, mask=mask[:8], num_trials=10, noise_std=0.01, seed=42
    )
    assert diag["overall_mae"] >= 0.0
    assert diag["normalized_mae"] >= 0.0
    assert set(diag["per_biomarker_mae"].keys()) == set(FREESURFER_BIOMARKERS)
    assert diag["stability_sd"] >= 0.0
    assert diag["num_trials"] == 10
