"""Progressive interpolation and causal extrapolation of longitudinal features."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from .diffusion import ConditionalTransformerDenoiser, GaussianDiffusion
from .hfcn import resolve_device

try:
    from mci_diff.constants import NUM_TIMEPOINTS
except ImportError:
    NUM_TIMEPOINTS = 6


@dataclass
class ProgressiveTrainingConfig:
    max_difficulty: int = 4
    epochs_per_phase: int = 25
    batch_size: int = 32
    grad_accum_steps: int = 2
    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    use_interpolation_task: bool = True
    use_interpolation_aug: bool = True
    use_extrapolation_task: bool = True
    use_extrapolation_aug: bool = True
    max_extrap_aug_missing: int | None = None
    device: str = "auto"
    seed: int = 42
    num_timepoints: int = NUM_TIMEPOINTS


def _pair(batch) -> tuple[Tensor, Tensor]:
    if isinstance(batch, Mapping):
        return torch.as_tensor(batch["features"]), torch.as_tensor(batch["mask"])
    return torch.as_tensor(batch[0]), torch.as_tensor(batch[1])


def _materialize(dataset: Dataset | Mapping | tuple) -> tuple[Tensor, Tensor]:
    """Retain the original cohort on CPU and only move minibatches to the accelerator."""
    if isinstance(dataset, (Mapping, tuple)):
        features, mask = _pair(dataset)
    else:
        if not len(dataset):
            raise ValueError("Empty dataset")
        rows = [_pair(dataset[i]) for i in range(len(dataset))]
        features, mask = (torch.stack(items) for items in zip(*rows))
    if features.ndim != 3 or mask.shape != features.shape[:2] or not len(features):
        raise ValueError("Expected nonempty features [N,T,D] and mask [N,T]")
    return features.detach().cpu().float(), mask.detach().cpu().bool()


def _bootstrap(features: Tensor, mask: Tensor) -> Tensor:
    """Linearly fill internal gaps and extend the nearest observed endpoint."""
    result = features.clone()
    for row, valid in zip(result, mask):
        known = valid.nonzero(as_tuple=True)[0]
        if not len(known):
            row.zero_()
            continue
        missing = (~valid).nonzero(as_tuple=True)[0]
        right = torch.searchsorted(known, missing)
        lo = known[(right - 1).clamp_min(0)]
        hi = known[right.clamp_max(len(known) - 1)]
        alpha = (missing - lo) / (hi - lo).clamp_min(1)
        row[missing] = torch.lerp(row[lo], row[hi], alpha[:, None].clamp(0, 1))
    return result


class ProgressiveMultiTaskTrainer:
    """Alternate reconstruction training and admission of newly completed sequences."""

    def __init__(self, denoiser: ConditionalTransformerDenoiser, diffusion: GaussianDiffusion,
                 config: ProgressiveTrainingConfig | None = None):
        self.config = config or ProgressiveTrainingConfig(num_timepoints=denoiser.num_timepoints)
        cfg = self.config
        if cfg.num_timepoints != denoiser.num_timepoints or cfg.num_timepoints < 2:
            raise ValueError("Trainer and denoiser must agree on at least two timepoints")
        if min(cfg.max_difficulty, cfg.batch_size, cfg.grad_accum_steps) < 1 or cfg.epochs_per_phase < 0:
            raise ValueError("Invalid difficulty, batch size, accumulation or epoch count")
        if not 0 <= cfg.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0,1)")
        self.device = resolve_device(cfg.device)
        self.denoiser = denoiser.to(self.device)
        self.diffusion = diffusion.to(self.device)
        self.history: dict = {}
        self._working: Tensor | None = None

    def _training_mask(self, size: int, task: str, difficulty: int,
                       baseline_first: bool) -> tuple[Tensor, Tensor]:
        cfg = self.config
        t = cfg.num_timepoints
        if task == "interpolation":
            # The first element of a random ordering is uniform among the hidden visits.
            hidden = torch.rand(size, t - 2, device=self.device).argsort(dim=1)[:, :difficulty] + 1
            mask = torch.ones(size, t, device=self.device, dtype=torch.bool)
            mask.scatter_(1, hidden, False)
            return mask, hidden[:, 0]
        horizon = min(difficulty, t - 1)
        if difficulty == cfg.max_difficulty and difficulty >= t - 2:
            horizon = t - 1
        target = torch.randint(t - horizon, t, (size,), device=self.device)
        if baseline_first and horizon == t - 1:
            # Guarantee baseline-only conditioning even for a single tiny minibatch.
            target[0] = 1
        return torch.arange(t, device=self.device) < target[:, None], target

    def _step_lr(self, progress: float, step_size: float) -> float:
        warmup = self.config.warmup_ratio
        if progress < warmup:
            factor = min(1.0, (progress + step_size) / warmup)
        else:
            fraction = (progress - warmup) / (1 - warmup)
            factor = 0.5 * (1 + math.cos(math.pi * fraction))
        return self.config.lr * factor

    def _train_phase(self, task: str, difficulty: int, optimizer: torch.optim.Optimizer,
                     start_epoch: int, total_epochs: int) -> list[float]:
        cfg = self.config
        working = self._working
        assert working is not None
        self.denoiser.train()
        losses = []
        effective_batch = cfg.batch_size * cfg.grad_accum_steps
        updates = math.ceil(len(working) / effective_batch)
        for epoch in range(cfg.epochs_per_phase):
            total = torch.zeros((), device=self.device)
            order = torch.randperm(len(working))
            for step, group in enumerate(order.split(effective_batch)):
                # Fractional epochs keep the schedule continuous as the cohort grows.
                progress = (start_epoch + epoch + step / updates) / total_epochs
                lr = self._step_lr(progress, 1 / (updates * total_epochs))
                for params in optimizer.param_groups:
                    params["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                for micro, rows in enumerate(group.split(cfg.batch_size)):
                    x = working[rows].to(self.device)
                    visible, target = self._training_mask(
                        len(x), task, difficulty, baseline_first=(epoch == step == micro == 0)
                    )
                    x_0 = x[torch.arange(len(x), device=self.device), target]
                    loss = self.diffusion.p_losses(self.denoiser, x_0, x, visible, target)
                    # Normalize by actual subject count, including the last partial group.
                    (loss * (len(x) / len(group))).backward()
                    total += loss.detach() * len(x)
                nn.utils.clip_grad_norm_(self.denoiser.parameters(), cfg.max_grad_norm)
                optimizer.step()
            losses.append(total.item() / len(working))
        return losses

    @torch.no_grad()
    def _augment(self, features: Tensor, mask: Tensor, eligible: Tensor, causal: bool) -> int:
        indices = (eligible & ~self.in_working_set).nonzero(as_tuple=True)[0]
        if not len(indices):
            return 0
        assert self._working is not None
        completed = []
        for rows in indices.split(self.config.batch_size):
            visible = mask[rows].clone()
            x = features[rows].masked_fill(~visible.unsqueeze(-1), 0).to(self.device)
            for visit in range(1, self.config.num_timepoints):
                missing = (~visible[:, visit]).nonzero(as_tuple=True)[0]
                if not len(missing):
                    continue
                context = visible[missing]
                if causal:
                    context[:, visit:] = False
                selected = missing.to(self.device)
                x[selected, visit] = self.diffusion.sample(
                    self.denoiser, x[selected], context.to(self.device), visit
                )
                visible[missing, visit] = True
            completed.append(x.cpu())
        self._working = torch.cat([self._working, *completed])
        self.in_working_set[indices] = True
        return len(indices)

    def train(self, dataset: Dataset | Mapping | tuple, verbose: bool = False) -> dict:
        cfg = self.config
        torch.manual_seed(cfg.seed)
        features, mask = _materialize(dataset)
        t = cfg.num_timepoints
        if features.shape[1:] != (t, self.denoiser.feature_dim):
            raise ValueError("Dataset timepoints or feature dimension disagree with denoiser")
        self.in_working_set = mask.all(dim=1)
        initial = int(self.in_working_set.sum())
        if initial:
            self._working = features[self.in_working_set]
        else:
            counts = mask.sum(1)
            self.in_working_set = counts == counts.max()
            self._working = _bootstrap(features[self.in_working_set], mask[self.in_working_set])
        history = {
            "initial_complete_count": initial, "total_orig_count": len(features),
            "fallback_bootstrap_used": initial == 0, "config": asdict(cfg),
            "total_imputed_interpolation": 0, "total_imputed_extrapolation": 0,
            "phases": [],
        }
        optimizer = torch.optim.AdamW(self.denoiser.parameters(), lr=cfg.lr,
                                      betas=cfg.betas, weight_decay=cfg.weight_decay)
        use_int = cfg.use_interpolation_task and t > 2
        total_epochs = (int(use_int) + int(cfg.use_extrapolation_task)) * (
            cfg.max_difficulty * cfg.epochs_per_phase
        )
        elapsed = 0
        for d in range(1, cfg.max_difficulty + 1):
            phase = {"difficulty": d, "working_set_before": len(self._working)}
            d_int, d_ext = min(d, t - 2), min(d, t - 1)
            int_losses, ext_losses = [], []
            n_int = n_ext = 0
            if use_int:
                int_losses = self._train_phase("interpolation", d_int, optimizer, elapsed, total_epochs)
                elapsed += cfg.epochs_per_phase
            if cfg.use_interpolation_aug and d_int:
                gaps = (~mask[:, 1:-1]).sum(1)
                eligible = mask[:, 0] & mask[:, -1] & (gaps == d_int)
                n_int = self._augment(features, mask, eligible, causal=False)
            if cfg.use_extrapolation_task:
                ext_losses = self._train_phase("extrapolation", d, optimizer, elapsed, total_epochs)
                elapsed += cfg.epochs_per_phase
            cap = cfg.max_extrap_aug_missing
            if cfg.use_extrapolation_aug and (cap is None or d_ext <= cap):
                eligible = mask[:, :-d_ext].all(1) & ~mask[:, -d_ext:].any(1)
                n_ext = self._augment(features, mask, eligible, causal=True)
            phase.update(interpolation_losses=int_losses, extrapolation_losses=ext_losses,
                         imputed_interpolation=n_int, imputed_extrapolation=n_ext,
                         working_set_after=len(self._working))
            history["total_imputed_interpolation"] += n_int
            history["total_imputed_extrapolation"] += n_ext
            history["phases"].append(phase)
            if verbose:
                print(f"Difficulty {d}: +{n_int} interpolation, +{n_ext} extrapolation, "
                      f"{len(self._working)} total")
        history["final_working_set_size"] = len(self._working)
        self.history = history
        return history

    def get_working_dataset(self) -> tuple[Tensor, Tensor]:
        if self._working is None:
            raise RuntimeError("Run train() before requesting the completed dataset")
        return self._working, torch.ones(self._working.shape[:2], dtype=torch.bool)

    def save_checkpoint(self, path: str | Path, extra: dict | None = None) -> Path:
        """Save model states and training metadata without embedding patient features."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "denoiser_config": self.denoiser.config,
            "diffusion_config": self.diffusion.config,
            "denoiser_state_dict": self.denoiser.state_dict(),
            "diffusion_state_dict": self.diffusion.state_dict(),
            "training_config": asdict(self.config),
            "history": self.history,
            "extra": extra,
        }, path)
        return path

    def load_checkpoint(self, path: str | Path, map_location: str | torch.device | None = None) -> dict:
        checkpoint = torch.load(path, map_location=map_location or self.device, weights_only=True)
        if (checkpoint["denoiser_config"] != self.denoiser.config
                or checkpoint["diffusion_config"] != self.diffusion.config):
            raise ValueError("Model configuration mismatch. Use load_diffusion_checkpoint to reconstruct.")
        self.denoiser.load_state_dict(checkpoint["denoiser_state_dict"])
        self.diffusion.load_state_dict(checkpoint["diffusion_state_dict"])
        self.history = checkpoint["history"]
        return checkpoint


def load_diffusion_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu",
) -> tuple[ConditionalTransformerDenoiser, GaussianDiffusion, dict]:
    """Reconstruct both modules for inference and return the full checkpoint metadata."""
    device = resolve_device(map_location)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    denoiser = ConditionalTransformerDenoiser(**checkpoint["denoiser_config"]).to(device)
    diffusion = GaussianDiffusion(**checkpoint["diffusion_config"]).to(device)
    denoiser.load_state_dict(checkpoint["denoiser_state_dict"])
    diffusion.load_state_dict(checkpoint["diffusion_state_dict"])
    return denoiser.eval(), diffusion.eval(), checkpoint
