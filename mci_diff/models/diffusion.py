"""Conditional feature-space DDPM with one target and a token per visit."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .classifier import _compatible_heads, _encoder

try:
    from mci_diff.constants import NUM_TIMEPOINTS
except ImportError:
    NUM_TIMEPOINTS = 6


def _indices(value: Tensor | int, reference: Tensor) -> Tensor:
    """Broadcast scalar visit or diffusion indices to the batch."""
    if isinstance(value, int):
        return torch.full((len(reference),), value, dtype=torch.long, device=reference.device)
    return value.to(device=reference.device, dtype=torch.long).reshape(-1).expand(len(reference))


def _observed(mask: Tensor, visits: Tensor, target: Tensor) -> Tensor:
    return mask.to(visits.device, dtype=torch.bool) & (visits != target[:, None])


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim
        half = max(1, dim // 2)
        scale = -math.log(10000.0) / max(1, half - 1)
        self.register_buffer("frequencies", torch.exp(torch.arange(half) * scale), persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        angles = t.reshape(-1, 1) * self.frequencies
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return F.pad(embedding, (0, self.dim - embedding.size(-1)))


class ConditionalTransformerDenoiser(nn.Module):
    """Predict the noise in one visit, hiding that visit in the context unconditionally."""

    def __init__(self, feature_dim: int = 512, num_timepoints: int = NUM_TIMEPOINTS,
                 num_layers: int = 4, nhead: int = 8, dim_feedforward: int | None = None,
                 dropout: float = 0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_timepoints = num_timepoints
        self.nhead = _compatible_heads(feature_dim, nhead)
        ff = dim_feedforward if dim_feedforward is not None else 4 * feature_dim
        self.config = dict(feature_dim=feature_dim, num_timepoints=num_timepoints,
                           num_layers=num_layers, nhead=self.nhead, dim_feedforward=ff,
                           dropout=dropout)
        self.z_masked = nn.Parameter(torch.randn(feature_dim) * 0.02)
        self.pos_embedding = nn.Embedding(num_timepoints, feature_dim)
        self.mask_embedding = nn.Embedding(2, feature_dim)
        self.target_pos_embedding = nn.Embedding(num_timepoints, feature_dim)
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(feature_dim), nn.Linear(feature_dim, 4 * feature_dim),
            nn.SiLU(), nn.Linear(4 * feature_dim, feature_dim),
        )
        self.encoder = _encoder(feature_dim, self.nhead, ff, dropout, num_layers)
        self.final_norm = nn.LayerNorm(feature_dim)
        visits = torch.arange(num_timepoints)
        self.rel_time_logits = nn.Parameter(-2.0 * (visits[:, None] - visits).abs())
        self.delta_proj = nn.Sequential(
            nn.Linear(2 * feature_dim, 4 * feature_dim), nn.SiLU(), nn.Linear(4 * feature_dim, feature_dim),
        )
        # A shared pair of coefficients learns the schedule across channels.
        # Per-channel offsets model differences in conditional uncertainty.
        self.time_affine = nn.Sequential(
            SinusoidalTimeEmbedding(feature_dim), nn.Linear(feature_dim, 4 * feature_dim),
            nn.LayerNorm(4 * feature_dim), nn.SiLU(), nn.Linear(4 * feature_dim, 2 + 2 * feature_dim),
        )
        self.output_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim), nn.SiLU(), nn.Linear(feature_dim, feature_dim),
        )
        for embedding in (self.pos_embedding, self.mask_embedding, self.target_pos_embedding):
            nn.init.normal_(embedding.weight, std=0.02)
        for head in (self.time_mlp, self.delta_proj):
            nn.init.normal_(head[-1].weight, std=0.02)
            nn.init.zeros_(head[-1].bias)
        nn.init.normal_(self.output_proj[-1].weight, std=0.002)
        nn.init.zeros_(self.output_proj[-1].bias)
        # Initially predict changes from differences, suppressing the large
        # shared subject component. Both halves train independently thereafter.
        with torch.no_grad():
            first = self.delta_proj[0]
            first.weight.mul_(0.25)
            first.weight[:, feature_dim:].copy_(-first.weight[:, :feature_dim])
            first.bias.zero_()
        nn.init.normal_(self.time_affine[-1].weight, std=1e-4)
        nn.init.zeros_(self.time_affine[-1].bias)

    @property
    def m_present(self) -> Tensor:
        return self.mask_embedding.weight[0]

    @property
    def m_absent(self) -> Tensor:
        return self.mask_embedding.weight[1]

    def forward(self, x_t: Tensor, cond_features: Tensor, cond_mask: Tensor,
                target_idx: Tensor | int, t: Tensor | int) -> Tensor:
        b = len(x_t)
        if cond_features.shape != (b, self.num_timepoints, self.feature_dim):
            raise ValueError("cond_features must have shape [B,num_timepoints,feature_dim]")
        if cond_mask.shape != cond_features.shape[:2] or x_t.shape != (b, self.feature_dim):
            raise ValueError("Expected cond_mask [B,T] and x_t [B,D]")
        target_idx = _indices(target_idx, x_t)
        t = _indices(t, x_t)
        visits = torch.arange(self.num_timepoints, device=x_t.device)
        present = _observed(cond_mask, visits, target_idx)
        # Select before arithmetic so even NaN-filled hidden slots cannot leak.
        context_raw = torch.where(present.unsqueeze(-1), cond_features, self.z_masked)
        context = context_raw + self.pos_embedding(visits) + self.mask_embedding((~present).long())
        target = x_t + self.target_pos_embedding(target_idx) + self.time_mlp(t)
        tokens = torch.cat((target.unsqueeze(1), context), dim=1)
        states = self.final_norm(self.encoder(tokens))
        h_target, h_ctx = states[:, 0], states[:, 1:]
        logits = (h_ctx * h_target[:, None]).sum(-1) / math.sqrt(self.feature_dim)
        logits = logits + self.rel_time_logits[target_idx]
        # A finite sentinel avoids an all -inf softmax. Empty rows have zero
        # attention mass and fall back to the learned missing descriptor.
        weights = logits.masked_fill(~present, torch.finfo(logits.dtype).min).softmax(-1)
        weights = weights.masked_fill(~present, 0).unsqueeze(-1)
        z_anchor = (weights * context_raw).sum(1)
        z_anchor = torch.where(present.any(1, keepdim=True), z_anchor, self.z_masked)
        h_anchor = (weights * h_ctx).sum(1)
        delta_x0 = self.delta_proj(torch.cat((h_target, h_anchor), dim=-1))
        x0_hat = z_anchor + delta_x0

        affine = self.time_affine(t)
        gain_offset, signal_offset = affine[:, 2:].chunk(2, dim=-1)
        # Start near gain 1.5 and signal 0.92. Give the shared schedule a
        # faster response than individual features during short training runs.
        gain = F.softplus(math.log(math.expm1(1.5)) + 8 * affine[:, :1] + gain_offset)
        signal_scale = torch.sigmoid(math.log(0.92 / 0.08) + 2 * affine[:, 1:2] + signal_offset)
        return gain * (x_t - signal_scale * x0_hat) + self.output_proj(h_target)


def _randn(shape: tuple[int, ...], device: torch.device, dtype: torch.dtype,
           generator: torch.Generator | None) -> Tensor:
    source = device if generator is None else generator.device
    return torch.randn(shape, device=source, dtype=dtype, generator=generator).to(
        device=device, dtype=dtype
    )


def _extract(buffer: Tensor, t: Tensor, x: Tensor) -> Tensor:
    values = buffer.to(x.device).gather(0, t)
    return values.to(x.dtype).reshape(len(x), *([1] * (x.ndim - 1)))


class GaussianDiffusion(nn.Module):
    """DDPM with zero-based diffusion steps and a fixed posterior variance."""

    def __init__(self, num_steps: int = 40, beta_start: float = 1e-4, beta_end: float = 0.02,
                 schedule: str = "linear", clip_denoised: float | None = None):
        super().__init__()
        if num_steps < 1 or not 0 < beta_start <= beta_end < 1:
            raise ValueError("Require num_steps >= 1 and 0 < beta_start <= beta_end < 1")
        if clip_denoised is not None and clip_denoised <= 0:
            raise ValueError("clip_denoised must be positive")
        self.num_steps = num_steps
        self.clip_denoised = clip_denoised
        self.config = dict(num_steps=num_steps, beta_start=beta_start, beta_end=beta_end,
                           schedule=schedule, clip_denoised=clip_denoised)
        # Compute in double precision on CPU before registering portable float buffers.
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float64, device="cpu")
        elif schedule == "cosine":
            t = torch.linspace(0, 1, num_steps + 1, dtype=torch.float64, device="cpu")
            curve = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
            betas = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        else:
            raise ValueError("schedule must be 'linear' or 'cosine'")
        alphas = 1 - betas
        cumulative = alphas.cumprod(0)
        prev = F.pad(cumulative[:-1], (1, 0), value=1.0)
        variance = betas * (1 - prev) / (1 - cumulative)
        buffers = {
            "betas": betas,
            "alphas": alphas,
            "alphas_cumprod": cumulative,
            "alphas_cumprod_prev": prev,
            "sqrt_alphas_cumprod": cumulative.sqrt(),
            "sqrt_one_minus_alphas_cumprod": (1 - cumulative).sqrt(),
            "sqrt_recip_alphas": alphas.rsqrt(),
            "posterior_variance": variance,
            "posterior_log_variance_clipped": variance.clamp_min(1e-20).log(),
            "posterior_mean_coef1": betas * prev.sqrt() / (1 - cumulative),
            "posterior_mean_coef2": alphas.sqrt() * (1 - prev) / (1 - cumulative),
        }
        for name, values in buffers.items():
            self.register_buffer(name, values.float())

    def q_sample(self, x_0: Tensor, t: Tensor | int, noise: Tensor | None = None,
                 generator: torch.Generator | None = None) -> Tensor:
        t = _indices(t, x_0)
        if noise is None:
            noise = _randn(x_0.shape, x_0.device, x_0.dtype, generator)
        signal = _extract(self.sqrt_alphas_cumprod, t, x_0)
        sigma = _extract(self.sqrt_one_minus_alphas_cumprod, t, x_0)
        return signal * x_0 + sigma * noise.to(x_0)

    def p_losses(self, denoiser: nn.Module, x_0: Tensor, cond_features: Tensor,
                 cond_mask: Tensor, target_idx: Tensor | int, t: Tensor | int | None = None,
                 noise: Tensor | None = None) -> Tensor:
        if t is None:
            t = torch.randint(self.num_steps, (len(x_0),), device=x_0.device)
        t = _indices(t, x_0)
        noise = torch.randn_like(x_0) if noise is None else noise.to(x_0)
        x_t = self.q_sample(x_0, t, noise)
        predicted = denoiser(x_t, cond_features, cond_mask, target_idx, t)
        return F.mse_loss(predicted, noise)

    @torch.no_grad()
    def p_sample(self, denoiser: nn.Module, x_t: Tensor, cond_features: Tensor,
                 cond_mask: Tensor, target_idx: Tensor | int, t: Tensor | int,
                 generator: torch.Generator | None = None) -> Tensor:
        steps = _indices(t, x_t)
        eps = denoiser(x_t, cond_features, cond_mask, target_idx, steps)
        sigma = _extract(self.sqrt_one_minus_alphas_cumprod, steps, x_t)
        x_0 = (x_t - sigma * eps) / _extract(self.sqrt_alphas_cumprod, steps, x_t)
        if self.clip_denoised is not None:
            x_0 = x_0.clamp(-self.clip_denoised, self.clip_denoised)
        mean = (_extract(self.posterior_mean_coef1, steps, x_t) * x_0
                + _extract(self.posterior_mean_coef2, steps, x_t) * x_t)
        if isinstance(t, int) and t == 0:
            return mean
        noise = _randn(x_t.shape, x_t.device, x_t.dtype, generator)
        std = _extract(self.posterior_variance, steps, x_t).sqrt()
        return mean + std * noise  # posterior_variance[0] is exactly zero

    @torch.no_grad()
    def sample(self, denoiser: nn.Module, cond_features: Tensor, cond_mask: Tensor,
               target_idx: Tensor | int, num_candidates: int = 1,
               generator: torch.Generator | None = None) -> Tensor:
        if num_candidates < 1:
            raise ValueError("num_candidates must be positive")
        b, length, dim = cond_features.shape
        target = _indices(target_idx, cond_features)
        visits = torch.arange(length, device=cond_features.device)
        present = _observed(cond_mask, visits, target)
        distance = (visits - target[:, None]).abs().masked_fill(~present, length)
        # argmin breaks equidistant ties in favor of the earlier visit.
        nearest = distance.argmin(1)
        prior = cond_features[torch.arange(b, device=cond_features.device), nearest]
        prior = torch.where(present.any(1, keepdim=True), prior, 0.0)
        targets = target.repeat_interleave(num_candidates)
        features = cond_features.repeat_interleave(num_candidates, dim=0)
        mask = cond_mask.to(features.device).repeat_interleave(num_candidates, dim=0)
        was_training = denoiser.training
        try:
            denoiser.eval()
            # For short schedules the terminal marginal still contains signal.
            x = self.q_sample(prior.repeat_interleave(num_candidates, dim=0),
                              self.num_steps - 1, generator=generator)
            for step in reversed(range(self.num_steps)):
                x = self.p_sample(denoiser, x, features, mask, targets, step, generator)
            return x if num_candidates == 1 else x.reshape(b, num_candidates, dim)
        finally:
            denoiser.train(was_training)
