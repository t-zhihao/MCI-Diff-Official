"""Clinical compass backends. Optional LLM dependencies are loaded on demand."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import warnings
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
from torch import nn
from torch.nn import functional as F

from mci_diff.constants import (
    BIOMARKER_PHYSIOLOGICAL_BOUNDS, FREESURFER_BIOMARKERS as KEYS,
    NUM_BIOMARKERS as K, TIMEPOINTS_MONTHS,
)
from .prompts import (
    build_freesurfer_instruction, build_freesurfer_prompt, build_plausibility_prompt,
    format_freesurfer_output, format_plausibility_response, parse_freesurfer_output,
    parse_plausibility_response,
)


def _device(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def _visits(features, biomarkers, mask, biomarker_mask):
    x, y = (torch.as_tensor(t).detach().cpu().float() for t in (features, biomarkers))
    if x.ndim not in (2, 3) or y.shape != (*x.shape[:-1], K):
        raise ValueError("Expected matching features [...,D] and biomarkers [...,6]")
    valid = x.isfinite().all(-1) & y.isfinite().all(-1)
    for source in (mask, biomarker_mask):
        if source is not None:
            m = torch.as_tensor(source, dtype=torch.bool, device="cpu")
            if m.shape == y.shape:
                m = m.all(-1)
            if m.shape != valid.shape:
                raise ValueError("Invalid visit mask")
            valid &= m
    return x, y, valid


def _rows(values, count):
    if values is None:
        return None
    if isinstance(values, Mapping):
        values = [values[k] for k in KEYS]
    t = torch.as_tensor(values).detach()
    if t.ndim == 1:
        t = t.unsqueeze(0)
    if t.ndim != 2 or len(t) not in (1, count):
        raise ValueError(f"Expected one row or {count} rows")
    return t.expand(count, -1)


def _mapping(row):
    return dict(zip(KEYS, map(float, row), strict=True))


@dataclass
class PlausibilityScoreResult:
    rating: int
    continuous_score: float
    predicted_biomarkers: dict[str, float]
    justification: str
    raw_response: str = ""

    def to_dict(self):
        return asdict(self)


class BaseClinicalCompass(ABC):
    @abstractmethod
    def fit(self, train_features, train_biomarkers, train_mask, adapter,
            biomarker_mask=None, **kwargs) -> dict[str, Any]:
        ...

    @abstractmethod
    def predict_biomarkers(self, features, adapter) -> torch.Tensor:
        ...

    @abstractmethod
    def score_candidates(self, prev_features, cand_features, step_months, adapter,
                         prev_biomarkers=None, baseline_features=None,
                         baseline_biomarkers=None,
                         prev_label: str = "Baseline") -> list[PlausibilityScoreResult]:
        ...

    def score_candidates_batch(self, prev_features, cand_features, step_months, adapter,
                               prev_biomarkers=None, baseline_features=None,
                               baseline_biomarkers=None,
                               prev_label: str = "Baseline") -> list[list[PlausibilityScoreResult]]:
        cand = torch.as_tensor(cand_features)
        b, n, d = cand.shape

        def expand(t):
            return None if t is None else _rows(t, b).repeat_interleave(n, dim=0)

        results = self.score_candidates(
            expand(prev_features), cand.reshape(b * n, d), step_months, adapter,
            prev_biomarkers=expand(prev_biomarkers), baseline_features=expand(baseline_features),
            baseline_biomarkers=expand(baseline_biomarkers), prev_label=prev_label,
        )
        if len(results) != b * n:
            raise ValueError("Expected one score per candidate")
        return [results[i * n:(i + 1) * n] for i in range(b)]


class CompassDatasetBuilder:
    @staticmethod
    def build_records(features, biomarkers, adapter, mask=None, biomarker_mask=None,
                      max_samples=None) -> list[dict[str, Any]]:
        x, y, valid = _visits(features, biomarkers, mask, biomarker_mask)
        if max_samples is not None and max_samples < 0:
            raise ValueError("max_samples must be nonnegative")
        indices = valid.nonzero()[:max_samples].tolist()
        inputs = adapter.tokenize_batch(x[valid][:max_samples])
        records = []
        for idx, tokens in zip(indices, inputs, strict=True):
            metadata = {"sample_idx": idx[0]}
            if len(idx) == 2:
                metadata.update(patient_idx=idx[0], timepoint_idx=idx[1],
                                month=TIMEPOINTS_MONTHS[idx[1]])
            records.append(dict(instruction=build_freesurfer_instruction(), input=tokens,
                                output=format_freesurfer_output(y[tuple(idx)]), metadata=metadata))
        return records

    @staticmethod
    def export_jsonl(output_path, features, biomarkers, adapter, mask=None, biomarker_mask=None,
                     max_samples=None) -> Path:
        records = CompassDatasetBuilder.build_records(
            features, biomarkers, adapter, mask, biomarker_mask, max_samples)
        return CompassDatasetBuilder._write(output_path, records)

    @staticmethod
    def _write(output_path, records):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return path

    @staticmethod
    def load_jsonl(path) -> list[dict[str, Any]]:
        with Path(path).open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]


class _TokenRegressor(nn.Module):
    def __init__(self, bins, tokens, width, heads, layers, dropout):
        super().__init__()
        d_emb = min(width, 64)
        if not 1 <= heads <= d_emb:
            raise ValueError("Expected 1 <= heads <= min(width, 64)")
        d_emb -= d_emb % heads
        dropout = max(dropout, 0.2)
        self.bins = bins
        self.ordinal_proj = nn.Linear(tokens, K)
        self.embedding = nn.Embedding(bins, d_emb)
        self.position = nn.Embedding(tokens, d_emb)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_emb, heads, 2 * d_emb, dropout, activation="gelu", batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_emb), nn.Linear(d_emb, K))
        nn.init.normal_(self.head[-1].weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, ids):
        if ids.dtype != torch.long or ids.ndim != 2 or ids.size(1) != self.position.num_embeddings:
            raise ValueError("Expected quantized LongTensor [batch, tokens]")
        x = self.dropout(self.embedding(ids) + self.position.weight)
        u = (ids.float() + 0.5) * (2.0 / self.bins) - 1.0
        return self.ordinal_proj(u) + self.head(self.encoder(x).mean(dim=1))


class _RawRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        width = min(hidden_dim, 128)
        self.norm = nn.LayerNorm(input_dim)
        self.skip = nn.Linear(input_dim, K)
        self.residual = nn.Sequential(nn.Linear(input_dim, width), nn.GELU(),
                                      nn.Dropout(max(dropout, 0.2)), nn.Linear(width, K))
        nn.init.normal_(self.residual[-1].weight, std=0.01)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        x = self.norm(x)
        return self.skip(x) + self.residual(x)


class _LegacyTokenRegressor(nn.Module):
    """Inference only, for checkpoints saved before patient-level calibration."""

    def __init__(self, bins, tokens, width, heads, layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(bins, width)
        self.position = nn.Embedding(tokens, width)
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(width, K))

    def forward(self, ids):
        x = self.embedding(ids) + self.position.weight
        return self.head(self.encoder(x).mean(dim=1))


def _split_visits(valid, seed):
    """Hold out whole patients before flattening. Ignore fully masked rows."""
    longitudinal = valid.ndim == 2
    eligible = (valid.any(1) if longitudinal else valid).nonzero().flatten()
    n = len(eligible)
    val = torch.zeros_like(valid)
    if n >= (6 if longitudinal else 10):
        n_val = max(2, round(n * (0.25 if longitudinal and n < 100 else 0.2)))
        order = eligible[torch.randperm(n, generator=torch.Generator().manual_seed(seed))]
        if longitudinal:
            paired = valid[order].sum(1) >= 2
            order = torch.cat((order[paired], order[~paired]))
        held_out = order[:n_val]
        val[held_out] = valid[held_out]
    return valid & ~val, val


def _transitions(valid):
    """Pair adjacent observed visits, including gaps and the 24 to 36 month interval."""
    if valid.ndim != 2:
        return None
    p, t = valid.nonzero(as_tuple=True)
    consecutive = p[1:] == p[:-1]
    if not consecutive.any():
        return None
    months = torch.tensor(TIMEPOINTS_MONTHS)[t]
    scale = (months[1:] - months[:-1])[consecutive].float() / 6
    return torch.where(consecutive)[0], scale


class LocalSurrogateCompass(BaseClinicalCompass):
    """Neural estimator plus empirical transition scoring for offline experiments."""

    def __init__(self, hidden_dim: int = 256, epochs: int = 50, batch_size: int = 32,
                 lr: float = 1e-3, weight_decay: float = 1e-4, dropout: float = 0.1,
                 num_layers: int = 2, nhead: int = 4, device: str = "auto", seed: int = 42):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.num_layers = num_layers
        self.nhead = nhead
        self.device = _device(device)
        self.seed = seed
        self.models = {}
        self.step_axis = None

    def _new_model(self, raw):
        h = self.hidden_dim
        if raw:
            model = _RawRegressor(self.input_dim, h, self.dropout)
        else:
            model = _TokenRegressor(self.num_bins, self.num_tokens, h, self.nhead,
                                    self.num_layers, self.dropout)
        return model.to(self.device)

    def _train(self, inputs, targets, val_inputs, val_targets, raw):
        model = self._new_model(raw)
        self.models[raw] = model
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr,
                                weight_decay=max(self.weight_decay, 1e-2))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
        inputs, targets = inputs.to(self.device), targets.to(self.device)
        val_inputs, val_targets = val_inputs.to(self.device), val_targets.to(self.device)
        best_loss, best_state, stale = float("inf"), None, 0
        history = []
        for _ in range(self.epochs):
            model.train()
            total = torch.zeros((), device=self.device)
            for idx in torch.randperm(len(inputs), device=self.device).split(self.batch_size):
                opt.zero_grad(set_to_none=True)
                pred, y = model(inputs[idx]), targets[idx]
                loss = F.smooth_l1_loss(pred, y) + F.mse_loss(pred, y)
                loss.backward()
                opt.step()
                total += loss.detach() * len(idx)
            history.append(float(total / len(inputs)))
            scheduler.step()
            if len(val_inputs):
                model.eval()
                with torch.no_grad():
                    pred = torch.cat([model(batch) for batch in val_inputs.split(self.batch_size)])
                    val_loss = float(F.smooth_l1_loss(pred, val_targets) + F.mse_loss(pred, val_targets))
                if val_loss < best_loss:
                    best_loss, best_state, stale = val_loss, deepcopy(model.state_dict()), 0
                else:
                    stale += 1
                    if stale >= 8:
                        break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return history

    def fit(self, train_features, train_biomarkers, train_mask, adapter,
            biomarker_mask=None, **kwargs) -> dict[str, Any]:
        x, y, valid = _visits(train_features, train_biomarkers, train_mask, biomarker_mask)
        train, val = _split_visits(valid, self.seed)
        val_x, val_y = x[val], y[val]
        x, y = x[train], y[train]
        if not len(x):
            raise ValueError("No valid training visits")
        self.input_dim = x.shape[-1]
        self.num_tokens, self.num_bins = adapter.n_effective_tokens_, adapter.num_bins
        self.feature_mean = x.mean(0)
        self.feature_std = x.std(0, unbiased=False).clamp_min(1e-6)
        self.biomarker_mean = y.mean(0)
        self.biomarker_std = y.std(0, unbiased=False).clamp_min(1e-6)
        target = (y - self.biomarker_mean) / self.biomarker_std
        val_target = (val_y - self.biomarker_mean) / self.biomarker_std
        self.models = {}
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            # Train an independent raw model so switching sampler ablations never
            # passes continuous vectors through a fitted token embedding.
            losses = self._train(x, target, val_x, val_target, True)
            if not adapter.ablate_adaptation:
                losses = self._train(adapter.quantize(x), target, adapter.quantize(val_x),
                                     val_target, False)

        transitions = _transitions(train)
        self.thresholds = torch.tensor([0.7, 1.5, 3., 6.])
        self._calibration = {}
        self._prediction_error = {}
        self.step_axis = None
        if transitions is None:
            # Approximate half-year volume trends from Holland et al., PNAS 2009,
            # Table 2. Thickness and noise tolerances are heuristic priors.
            rates = torch.tensor([-.0098, -.0098, -.0127, -.0127, -.004, .03735])
            self.delta_mean = self.biomarker_mean * rates
            self.delta_std = self.biomarker_mean.abs() * torch.tensor(
                [.025, .025, .04, .04, .012, .065])
            self.step_norm_mean = 0.0
            self.step_norm_std = max(1e-6, float(self.feature_std.norm()))
        else:
            i, scale = transitions
            delta = (y[i + 1] - y[i]) / scale[:, None]
            steps = x[i + 1] - x[i]
            norms = steps.norm(dim=-1) / scale
            self.delta_mean = delta.mean(0)
            self.delta_std = delta.std(0, unbiased=False)
            self.step_norm_mean = float(norms.mean())
            self.step_norm_std = float(norms.std(unbiased=False))
            self._fit_step_direction(steps, scale)
        # No training residuals or training pairs enter the calibration. Keep
        # the fixed cutoffs when too few held-out pairs support quantiles.
        pairs = _transitions(val)
        if len(val_x):
            for raw in self.models:
                view = adapter.as_ablated_view() if raw else adapter
                pred = self.predict_biomarkers(val_x, view)
                self._prediction_error[raw] = (pred - val_y).square().mean(0).sqrt()
                if pairs is None or len(pairs[0]) < 4:
                    continue
                i, scale = pairs
                for measured, prior in ((False, pred), (True, val_y)):
                    energy = self._penalty(val_x[i], val_x[i + 1], prior[i], pred[i + 1],
                                           scale, raw, measured)
                    cuts = torch.quantile(energy, torch.tensor([.58, .90, .96, .985]))
                    # Keep the tail resolvable even with tied or sparse observations.
                    for j, margin in enumerate((.10, .15, .20), start=1):
                        previous = cuts[j - 1]
                        cuts[j] = torch.maximum(cuts[j], previous + margin * previous.clamp_min(1.))
                    self._calibration[raw, measured] = cuts
        self.thresholds = self._calibration.get((adapter.ablate_adaptation, False), self.thresholds)
        count = len(x) + len(val_x) - int(valid.any(1).sum()) if valid.ndim == 2 else 0
        return dict(num_samples=len(x) + len(val_x), num_transitions=count, losses=losses,
                    thresholds=self.thresholds.tolist())

    def _fit_step_direction(self, steps, scale):
        """Separate variation in progression speed from off-axis feature noise."""
        if len(steps) < 4 or self.input_dim < 2:
            return
        rates = steps / scale[:, None]
        mean = rates.mean(0)
        # Skip an unstable direction when the mean is within two standard errors of zero.
        if mean.square().sum() <= 4 * rates.var(0).sum() / len(steps):
            return
        self.step_axis = F.normalize(mean, dim=0)
        along = steps @ self.step_axis
        residual_sq = (steps - along[:, None] * self.step_axis).square().sum(-1)
        # Patient-specific directions diverge with progression. Estimate a
        # noise floor plus variance proportional to squared forward movement.
        forward_sq = along.relu().square()
        centered = forward_sq - forward_sq.mean()
        covariance = centered @ (residual_sq - residual_sq.mean())
        slope = covariance / centered.square().sum().clamp_min(1e-12)
        self.direction_variance = max(0., float(slope))
        self.noise_variance = float((residual_sq - self.direction_variance * forward_sq).mean())
        if self.noise_variance <= 0:
            self.direction_variance = 0.
            self.noise_variance = max(float(residual_sq.mean()), 1e-12)
        expected = self.noise_variance + self.direction_variance * forward_sq
        relative_noise = (residual_sq / expected).sqrt()
        self.residual_mean = float(relative_noise.mean())
        self.residual_std = max(float(relative_noise.std()), 1e-6)
        # Estimate single-axis noise from the remaining dimensions, allowing
        # for genuine backward fluctuations seen in the training patients.
        backward = along[along < 0]
        self.backward_std = max((self.noise_variance / (self.input_dim - 1)) ** .5,
                                float(backward.square().mean().sqrt()) if len(backward) else 0., 1e-6)

    @torch.no_grad()
    def predict_biomarkers(self, features, adapter) -> torch.Tensor:
        x = torch.as_tensor(features)
        raw = adapter.ablate_adaptation
        if raw not in self.models:
            raise RuntimeError("Fit the surrogate for this adaptation mode first")
        flat = x.reshape(-1, self.input_dim)
        inputs = flat.float() if raw else adapter.quantize(flat)
        z = torch.cat([self.models[raw](part.to(self.device))
                       for part in inputs.split(self.batch_size)])
        y = z * self.biomarker_std.to(self.device) + self.biomarker_mean.to(self.device)
        return y.reshape(*x.shape[:-1], K).to(x.device)

    def _penalty(self, prev_x, x, prev_y, y, scale, raw, measured):
        delta = (y - prev_y) / scale[:, None]
        # A noise floor prevents tiny training sets from ruling out stable MCI.
        noise = self.biomarker_mean.abs() * torch.tensor([.008, .008, .012, .012, .004, .02])
        sigma = torch.maximum(self.delta_std, noise.clamp_min(1e-6))
        if raw in self._prediction_error:
            # Independent prediction variances add; convert the resulting
            # visit-level standard deviation to a six-month rate.
            measured = torch.as_tensor(measured, dtype=torch.bool)
            factor = torch.where(measured, 1., 2. ** .5) / scale.clamp_min(0.5)
            sigma = torch.hypot(sigma, factor[:, None] * self._prediction_error[raw])
        z = (delta - self.delta_mean) / sigma
        # Within one standard deviation, a slower or faster rate is compatible
        # with the observed uncertainty. Still penalize wrong signs separately.
        rate = (z.abs() - 1.).relu().square().mean(-1)
        wrong = delta * torch.tensor([1, 1, 1, 1, 1, -1])
        direction = ((wrong - noise) / sigma).relu().square().mean(-1)
        symmetry = (z[:, :4:2] - z[:, 1:4:2]).square().mean(-1)

        low, high = torch.tensor([BIOMARKER_PHYSIOLOGICAL_BOUNDS[k] for k in KEYS]).T
        violation = (low - y).relu() + (y - high).relu()
        bounds = ((violation > 0).float() + violation / sigma).sum(-1)
        cross = ((y - self.biomarker_mean).abs() / self.biomarker_std - 3).relu().square().mean(-1)
        latent = ((x - self.feature_mean) / self.feature_std).square().mean(-1)
        step = x - prev_x
        distance = step.norm(dim=-1) / scale
        spread = max(self.step_norm_std, self.step_norm_mean * .1, 1e-6)
        jump_z = (distance - self.step_norm_mean) / spread
        feature_noise = 0.
        if self.step_axis is not None:
            # Once direction and residuals are scored, only count unusually
            # large steps here to avoid penalizing ordinary fast progression twice.
            jump_z = jump_z - 2.
            # A reversed step has exactly the same length as the original.
            along = step @ self.step_axis
            residual = (step - along[:, None] * self.step_axis).norm(dim=-1)
            expected = self.noise_variance + self.direction_variance * along.relu().square()
            # Acquisition noise varies even in stable patients. Score deviations
            # on both sides, but cap the penalty for unusually small changes.
            deviation = (residual / expected.sqrt() - self.residual_mean) / self.residual_std
            backward = along.neg().relu() / self.backward_std
            feature_noise = deviation.clamp_min(-2.).square() + backward.square()
        clinical = rate + 2 * direction + .15 * symmetry + cross
        return ((clinical + feature_noise) * (.5 if raw else 1.) + 8 * bounds +
                (.1 if raw else .35) * (latent + jump_z.relu().square()))

    @torch.no_grad()
    def score_candidates(self, prev_features, cand_features, step_months, adapter,
                         prev_biomarkers=None, baseline_features=None, baseline_biomarkers=None,
                         prev_label: str = "Baseline"):
        if step_months <= 0:
            raise ValueError("step_months must be positive")
        x = torch.as_tensor(cand_features).float().cpu()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        prev = _rows(prev_features, len(x)).float().cpu()
        estimated, after = self.predict_biomarkers(torch.cat((prev, x)), adapter).chunk(2)
        before = (estimated if prev_biomarkers is None else
                  _rows(prev_biomarkers, len(x)).float().cpu())
        measured = ~torch.isclose(before, estimated).all(-1)
        scale = torch.full((len(x),), step_months / 6.)
        mode = adapter.ablate_adaptation
        energy = self._penalty(prev, x, before, after, scale, mode, measured)
        thresholds = torch.where(measured[:, None],
                                 self._calibration.get((mode, True), self.thresholds),
                                 self._calibration.get((mode, False), self.thresholds))
        ratings = 5 - (energy[:, None] > thresholds).sum(-1)
        results = []
        for a, b, e, r in zip(before, after, energy.tolist(), ratings.tolist()):
            d = (b - a).tolist()
            reason = (f"Estimated {step_months}-month changes: hippocampal L/R "
                      f"{d[0]:+.1f}/{d[1]:+.1f} mm³, entorhinal L/R {d[2]:+.1f}/{d[3]:+.1f} mm³, "
                      f"cortical thickness {d[4]:+.3f} mm, ventricular volume {d[5]:+.1f} mm³. "
                      f"Combined transition and feature penalty {e:.3g}.")
            markers = _mapping(b)
            raw = format_plausibility_response(_mapping(a), markers, r, reason, step_months,
                                               prev_label=prev_label)
            results.append(PlausibilityScoreResult(r, r + .5 / (1 + e), markers, reason, raw))
        return results

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v for k, v in vars(self).items() if k not in ("models", "device")}
        torch.save(dict(state=state, models={r: m.state_dict() for r, m in self.models.items()}), path)

    @classmethod
    def load(cls, path, device="auto"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(device=device)
        vars(obj).update(checkpoint["state"])
        if "0.weight" in checkpoint["models"].get(True, {}):
            warnings.warn("Legacy surrogate uses in-sample calibration. Refit before evaluating ratings.",
                          stacklevel=2)
        for raw, weights in checkpoint["models"].items():
            if raw and "0.weight" in weights:
                h = obj.hidden_dim
                model = nn.Sequential(nn.Linear(obj.input_dim, h), nn.GELU(), nn.Dropout(obj.dropout),
                                      nn.Linear(h, h), nn.GELU(), nn.Linear(h, K))
            elif not raw and "head.4.weight" in weights:
                model = _LegacyTokenRegressor(obj.num_bins, obj.num_tokens, obj.hidden_dim,
                                              obj.nhead, obj.num_layers, obj.dropout)
            else:
                model = obj._new_model(raw)
            model.load_state_dict(weights)
            obj.models[raw] = model.to(obj.device).eval()
        return obj


class _TextCompass(BaseClinicalCompass):
    """Shared prompt layout and parsing for local and hosted language models."""

    @abstractmethod
    def _generate(self, prompts: list[str]) -> list[str]:
        ...

    def _set_defaults(self, x, y, mask, biomarker_mask):
        _, y, valid = _visits(x, y, mask, biomarker_mask)
        if not valid.any():
            raise ValueError("No valid training visits")
        self.defaults = _mapping(y[valid].mean(0))
        return int(valid.sum())

    def predict_biomarkers(self, features, adapter) -> torch.Tensor:
        x = torch.as_tensor(features)
        prompts = [build_freesurfer_prompt(s) for s in adapter.tokenize_batch(x)]
        answers = self._generate(prompts)
        rows = [parse_freesurfer_output(s, getattr(self, "defaults", None)) for s in answers]
        return torch.tensor([[row.get(k, float("nan")) for k in KEYS] for row in rows],
                            device=x.device, dtype=torch.float32).reshape(*x.shape[:-1], K)

    def score_candidates(self, prev_features, cand_features, step_months, adapter,
                         prev_biomarkers=None, baseline_features=None, baseline_biomarkers=None,
                         prev_label: str = "Baseline"):
        cand_tensor = torch.as_tensor(cand_features)
        if cand_tensor.ndim == 1:
            cand_tensor = cand_tensor.unsqueeze(0)
        n = len(cand_tensor)
        prev = adapter.tokenize_batch(_rows(prev_features, n))
        cand = adapter.tokenize_batch(cand_tensor)
        known = _rows(prev_biomarkers, n)
        priors = [_mapping(row) for row in known.cpu()] if known is not None else [None] * n
        prompts = [build_plausibility_prompt(a, b, step_months, prior, prev_label=prev_label)
                   for a, b, prior in zip(prev, cand, priors, strict=True)]
        results = []
        for raw, prior in zip(self._generate(prompts), priors, strict=True):
            rating, why, markers = parse_plausibility_response(
                raw, prior or getattr(self, "defaults", None))
            results.append(PlausibilityScoreResult(rating, float(rating), markers, why, raw))
        return results


@dataclass
class HuggingFaceLoRACompass(_TextCompass):
    model_name_or_path: str = field(
        default_factory=lambda: os.environ.get("MCI_DIFF_LLM_PATH") or "meta-llama/Llama-3.1-8B-Instruct"
    )
    local_files_only: bool = True
    lr: float = 2e-5
    betas: tuple[float, float] = (0.9, 0.999)
    batch_size: int = 8
    max_length: int = 512
    epochs: int = 3
    max_train_samples: Optional[int] = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    device: str = "auto"
    torch_dtype: str = "auto"
    max_new_tokens: int = 192
    temperature: float = 0.0
    adapter_save_dir: Optional[str] = None
    export_jsonl_path: Optional[str] = None
    export_jsonl: bool = True
    run_sft: bool = True

    def __post_init__(self):
        self.tokenizer = None
        self.model = None
        self._lora = False

    def load_tokenizer(self):
        if self.tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise ImportError("Install transformers for Hugging Face tokenization") from exc
            tok = AutoTokenizer.from_pretrained(self.model_name_or_path,
                                                local_files_only=self.local_files_only)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            self.tokenizer = tok
        return self.tokenizer

    def load_model(self, attach_lora=False):
        if self.model is None:
            try:
                from transformers import AutoModelForCausalLM
            except ImportError as exc:
                raise ImportError("Install transformers to run hf_lora") from exc
            self.load_tokenizer()
            dtype = "auto" if self.torch_dtype == "auto" else getattr(torch, self.torch_dtype)
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path, local_files_only=self.local_files_only, dtype=dtype
                ).to(_device(self.device))
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path, local_files_only=self.local_files_only,
                    torch_dtype=dtype,
                ).to(_device(self.device))
            if (not attach_lora and self.adapter_save_dir
                    and (Path(self.adapter_save_dir) / "adapter_config.json").is_file()):
                try:
                    from peft import PeftModel
                except ImportError as exc:
                    raise ImportError("Install peft to load saved LoRA adapters") from exc
                self.model = PeftModel.from_pretrained(self.model, self.adapter_save_dir)
                self._lora = True
        if attach_lora and not self._lora:
            try:
                from peft import LoraConfig, get_peft_model
            except ImportError as exc:
                raise ImportError("Install peft for LoRA fine-tuning") from exc
            config = LoraConfig(r=self.lora_r, lora_alpha=self.lora_alpha,
                                target_modules=list(self.target_modules),
                                lora_dropout=self.lora_dropout, task_type="CAUSAL_LM")
            self.model = get_peft_model(self.model, config)
            self._lora = True
        return self.model

    def _training_pair(self, record):
        tok = self.tokenizer
        prompt = tok.encode(build_freesurfer_prompt(record["input"]), add_special_tokens=True)
        answer = tok.encode(record["output"], add_special_tokens=False)
        if tok.eos_token_id is not None:
            answer.append(tok.eos_token_id)
        if len(answer) >= self.max_length:
            raise ValueError("max_length too small for the FreeSurfer target")
        # Preserve all target labels and the feature sequence nearest the output cue.
        prompt = prompt[-(self.max_length - len(answer)):]
        return prompt + answer, [-100] * len(prompt) + answer

    def fit(self, train_features, train_biomarkers, train_mask, adapter, biomarker_mask=None,
            run_sft=None, output_dir=None, **kwargs) -> dict[str, Any]:
        if run_sft is None:
            run_sft = self.run_sft
        self._set_defaults(train_features, train_biomarkers, train_mask, biomarker_mask)
        records = CompassDatasetBuilder.build_records(
            train_features, train_biomarkers, adapter, train_mask, biomarker_mask,
            self.max_train_samples)
        info = dict(num_samples=len(records), run_sft=run_sft)
        path = self.export_jsonl_path
        if not path and output_dir and self.export_jsonl:
            path = Path(output_dir) / "compass_train.jsonl"
        if path:
            info["jsonl_path"] = str(CompassDatasetBuilder._write(path, records))
        if not run_sft:
            return info
        if not records:
            raise ValueError("Need at least one record for SFT")
        model = self.load_model(attach_lora=True)
        pairs = [self._training_pair(record) for record in records]
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                lr=self.lr, betas=tuple(self.betas))
        device = _device(self.device)
        losses = []
        model.train()
        try:
            for _ in range(self.epochs):
                for indices in torch.randperm(len(pairs)).split(self.batch_size):
                    rows = [pairs[i] for i in indices.tolist()]
                    width = max(len(ids) for ids, _ in rows)
                    inputs = torch.full((len(rows), width), self.tokenizer.pad_token_id,
                                        dtype=torch.long)
                    attention = torch.zeros_like(inputs)
                    labels = torch.full_like(inputs, -100)
                    for i, (ids, targets) in enumerate(rows):
                        inputs[i, :len(ids)] = torch.tensor(ids)
                        labels[i, :len(ids)] = torch.tensor(targets)
                        attention[i, :len(ids)] = 1
                    opt.zero_grad(set_to_none=True)
                    loss = model(input_ids=inputs.to(device), attention_mask=attention.to(device),
                                 labels=labels.to(device), use_cache=False).loss
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.detach()))
        finally:
            model.eval()
        info["losses"] = losses
        destination = self.adapter_save_dir or output_dir
        if destination:
            model.save_pretrained(destination)
            self.tokenizer.save_pretrained(destination)
            info["adapter_save_dir"] = str(destination)
        return info

    @torch.no_grad()
    def _generate(self, prompts):
        tok = self.load_tokenizer()
        model = self.load_model().eval()
        options = dict(max_new_tokens=self.max_new_tokens, do_sample=self.temperature > 0,
                       pad_token_id=tok.pad_token_id)
        if self.temperature > 0:
            options["temperature"] = self.temperature
        answers = []
        for start in range(0, len(prompts), self.batch_size):
            # Paired visits can exceed the single-visit SFT length. Keep both intact.
            batch = tok(prompts[start:start + self.batch_size], padding=True,
                        return_tensors="pt", truncation=False)
            batch = {k: v.to(_device(self.device)) for k, v in batch.items()}
            generated = model.generate(**batch, **options)
            new_ids = generated[:, batch["input_ids"].shape[1]:]
            answers.extend(tok.batch_decode(new_ids, skip_special_tokens=True))
        return answers


@dataclass
class OpenAICompatibleCompass(_TextCompass):
    base_url: str = "http://localhost:8000/v1"
    model: str = "Llama-3.1-8B-Instruct"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = 30.0
    max_retries: int = 2
    circuit_breaker_threshold: int = 3
    temperature: float = 0.0
    max_tokens: int = 256
    system_prompt: str = "Follow the requested FreeSurfer report format exactly."

    def __post_init__(self):
        self._failures = 0
        self._retry_at = 0.

    def fit(self, train_features, train_biomarkers, train_mask, adapter, biomarker_mask=None,
            **kwargs) -> dict[str, Any]:
        count = self._set_defaults(train_features, train_biomarkers, train_mask, biomarker_mask)
        return dict(num_samples=count, fine_tuned=False)

    def _request(self, prompt):
        if time.monotonic() < self._retry_at:
            raise RuntimeError("Clinical compass circuit breaker open")
        body = dict(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens,
                    messages=[dict(role="system", content=self.system_prompt),
                              dict(role="user", content=prompt)])
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions",
                                         data=json.dumps(body).encode(), headers=headers)
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    value = json.loads(response.read())["choices"][0]["message"]["content"]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Empty chat completion")
                self._failures = 0
                self._retry_at = 0.
                return value
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                permanent = (isinstance(exc, urllib.error.HTTPError)
                             and 400 <= exc.code < 500 and exc.code not in (408, 429))
                if permanent or attempt == self.max_retries:
                    self._failures += 1
                    if self._failures >= self.circuit_breaker_threshold:
                        self._retry_at = time.monotonic() + self.timeout_seconds
                    raise RuntimeError("Clinical compass chat completion failed") from exc
                time.sleep(min(.25 * 2 ** attempt, 4.))

    def _generate(self, prompts):
        return [self._request(p) for p in prompts]


def create_compass_backend(backend: str, config: Optional[Mapping[str, Any]] = None,
                           **kwargs) -> BaseClinicalCompass:
    aliases = {"local_surrogate": "surrogate", "huggingface": "hf_lora", "openai": "openai_api"}
    key = aliases.get(backend, backend)
    classes = {"surrogate": LocalSurrogateCompass, "hf_lora": HuggingFaceLoRACompass,
               "openai_api": OpenAICompatibleCompass}
    if key not in classes:
        raise ValueError(f"Unknown compass backend: {backend}")
    cfg = config or {}
    cfg = cfg.get("compass", cfg)
    options = dict(cfg.get(key, cfg.get(backend, {} if "backend" in cfg else cfg)))
    options.update(kwargs)
    return classes[key](**options)
