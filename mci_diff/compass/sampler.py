"""Algorithm 2 and score-stratified diagnostics for Figures 5 and 6."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from mci_diff.constants import (
    FREESURFER_BIOMARKERS as KEYS, NUM_BIOMARKERS, NUM_TIMEPOINTS, TIMEPOINTS_MONTHS,
)
from .backends import _rows, _visits


@dataclass
class SamplingConfig:
    num_candidates: int = 20
    use_llm_guidance: bool = True
    use_feature_adaptation: bool = True
    seed: int = 42
    evaluate_unguided_scores: bool = True


@dataclass
class SamplingOutput:
    generated_sequence: torch.Tensor
    selected_ratings: torch.Tensor
    all_candidate_ratings: torch.Tensor
    predicted_biomarkers: torch.Tensor
    justifications: list[list[str]]
    selected_continuous_scores: Optional[torch.Tensor] = None
    all_candidate_scores: Optional[torch.Tensor] = None
    selected_indices: Optional[torch.Tensor] = None


class LLMGuidedAutoregressiveSampler:
    def __init__(self, config: Optional[SamplingConfig] = None):
        self.config = config or SamplingConfig()

    @torch.no_grad()
    def sample(self, baseline_features, diffusion, denoiser, adapter=None, compass=None,
               baseline_biomarkers=None, config=None) -> SamplingOutput:
        cfg = config or self.config
        z = torch.as_tensor(baseline_features)
        if z.ndim != 2 or cfg.num_candidates < 1:
            raise ValueError("Expected baseline [B,D] and at least one candidate")
        if not z.is_floating_point():
            z = z.float()
        b, d = z.shape
        n, t = cfg.num_candidates, NUM_TIMEPOINTS
        device = z.device
        active = adapter
        if active is not None and not cfg.use_feature_adaptation:
            active = active.as_ablated_view()
        can_score = compass is not None and active is not None
        if cfg.use_llm_guidance and not can_score:
            raise ValueError("Guidance requires both a compass and a fitted adapter")
        evaluate = can_score and (cfg.use_llm_guidance or cfg.evaluate_unguided_scores)
        generator = torch.Generator(device=device if device.type == "cuda" else "cpu")
        generator.manual_seed(cfg.seed)
        sequence = z.new_zeros((b, t, d))
        sequence[:, 0] = z
        markers = torch.zeros((b, t, NUM_BIOMARKERS), dtype=torch.float32, device=device)
        if baseline_biomarkers is not None:
            markers[:, 0] = _rows(baseline_biomarkers, b).to(device)
        elif can_score:
            markers[:, 0] = compass.predict_biomarkers(z, active)
        ratings = torch.zeros((b, t - 1, n), dtype=torch.long, device=device)
        scores = torch.zeros_like(ratings, dtype=torch.float32)
        indices = torch.zeros((b, t - 1), dtype=torch.long, device=device)
        reasons = [[""] * (t - 1) for _ in range(b)]
        batch = torch.arange(b, device=device)
        for tau in range(1, t):
            cond = torch.zeros_like(sequence)
            cond[:, :tau] = sequence[:, :tau]
            mask = torch.zeros((b, t), dtype=torch.bool, device=device)
            mask[:, :tau] = True
            target = torch.full((b,), tau, device=device, dtype=torch.long)
            candidates = diffusion.sample(denoiser, cond, mask, target, num_candidates=n,
                                          generator=generator)
            if candidates.shape == (b * n, d):
                candidates = candidates.reshape(b, n, d)
            if candidates.shape != (b, n, d):
                raise ValueError(f"Expected candidates [{b},{n},{d}]")
            step = tau - 1
            months = TIMEPOINTS_MONTHS[tau] - TIMEPOINTS_MONTHS[step]
            if evaluate:
                prev_label = "Baseline" if tau == 1 else "Previous"
                results = compass.score_candidates_batch(
                    sequence[:, step], candidates, months, active,
                    prev_biomarkers=markers[:, step], baseline_features=z,
                    baseline_biomarkers=markers[:, 0], prev_label=prev_label,
                )
                # Compare in original precision before recording float32 diagnostics.
                best = [max(range(n), key=lambda j: (row[j].rating, row[j].continuous_score))
                        if cfg.use_llm_guidance else 0 for row in results]
                chosen = [row[j] for row, j in zip(results, best, strict=True)]
                indices[:, step] = torch.tensor(best, device=device)
                ratings[:, step] = torch.tensor([[r.rating for r in row] for row in results],
                                                device=device)
                scores[:, step] = torch.tensor([[r.continuous_score for r in row] for row in results],
                                               device=device)
                markers[:, tau] = torch.tensor(
                    [[r.predicted_biomarkers.get(k, float("nan")) for k in KEYS] for r in chosen],
                    device=device)
                for i, result in enumerate(chosen):
                    reasons[i][step] = result.justification
            sequence[:, tau] = candidates[batch, indices[:, step]]
        selected = indices.unsqueeze(-1)
        return SamplingOutput(
            generated_sequence=sequence, selected_ratings=ratings.gather(2, selected).squeeze(-1),
            all_candidate_ratings=ratings, predicted_biomarkers=markers, justifications=reasons,
            selected_continuous_scores=scores.gather(2, selected).squeeze(-1),
            all_candidate_scores=scores, selected_indices=indices,
        )

    __call__ = sample


def summarize_score_distribution(ratings) -> dict[str, Any]:
    """Ignore unscored slots (zero). High = 4–5, low = 1–2."""
    values = torch.as_tensor(ratings).detach().cpu().float().flatten()
    values = values[(values >= 1) & (values <= 5) & (values == values.round())]
    counts = {i: int((values == i).sum()) for i in range(1, 6)}
    total = len(values)
    freq = {k: v / max(1, total) for k, v in counts.items()}
    return dict(counts=counts, frequencies=freq, total=total,
                mean=float(values.mean()) if total else 0.,
                std=float(values.std(unbiased=False)) if total else 0.,
                high_plausibility_rate=freq[4] + freq[5], low_plausibility_rate=freq[1] + freq[2])


@torch.no_grad()
def evaluate_biomarker_mae_and_stability(compass, features, true_biomarkers, adapter,
                                         mask=None, ratings=None, num_trials=50,
                                         noise_std=0.01, seed=42) -> dict[str, Any]:
    """Mean absolute errors and mean within-visit prediction SD across noisy repeats.

    Normalized MAE averages the six MAEs divided by each marker's mean absolute
    reference value. All other errors and SDs use the original measurement units.
    """
    x, y, valid = _visits(features, true_biomarkers, mask, None)
    if num_trials < 1 or noise_std < 0 or not valid.any():
        raise ValueError("Need valid visits, positive trial count and nonnegative noise")
    groups = {}
    if ratings is not None:
        scores = torch.as_tensor(ratings, device="cpu")
        if valid.ndim == 2 and scores.shape == (len(valid), valid.shape[1] - 1):
            scores = torch.cat([scores.new_zeros((len(valid), 1)), scores], dim=1)
        if scores.shape == valid.shape:
            scores = scores[valid]
        if scores.shape != (int(valid.sum()),):
            raise ValueError("Ratings must align with visits or scored follow-ups")
        groups = {i: scores == i for i in range(1, 6) if (scores == i).any()}
    x, y = x[valid], y[valid]
    error = (compass.predict_biomarkers(x, adapter).cpu() - y).abs()
    mae = error.mean(0)
    generator = torch.Generator().manual_seed(seed)
    mean = torch.zeros_like(y, dtype=torch.float64)
    m2 = torch.zeros_like(mean)
    for i in range(1, num_trials + 1):
        perturbed = x + torch.randn(x.shape, generator=generator) * noise_std
        value = compass.predict_biomarkers(perturbed, adapter).cpu().double()
        delta = value - mean
        mean += delta / i
        m2 += delta * (value - mean)
    sd = (m2 / num_trials).clamp_min(0).sqrt()
    return dict(overall_mae=float(error.mean()),
                normalized_mae=float((mae / y.abs().mean(0).clamp_min(1e-8)).mean()),
                per_biomarker_mae=dict(zip(KEYS, mae.tolist())),
                per_score_mae={i: float(error[m].mean()) for i, m in groups.items()},
                stability_sd=float(sd.mean()),
                per_score_stability_sd={i: float(sd[m].mean()) for i, m in groups.items()},
                num_samples=len(x), num_trials=num_trials)
