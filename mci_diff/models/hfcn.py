"""Hierarchical 3D scan encoder and longitudinal feature assembly."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from mci_diff.constants import NUM_TIMEPOINTS
except ImportError:
    NUM_TIMEPOINTS = 6


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _block(in_channels: int, channels: int) -> nn.Sequential:
    groups = math.gcd(8, channels)
    return nn.Sequential(
        nn.Conv3d(in_channels, channels, 3, stride=2, padding=1, bias=False),
        nn.GroupNorm(groups, channels),
        nn.GELU(),
        nn.Conv3d(channels, channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, channels),
        nn.GELU(),
    )


class HFCNFeatureExtractor(nn.Module):
    """Fuse local patch, regional and subject descriptors from one scan."""

    def __init__(self, in_channels: int = 1, feature_dim: int = 512,
                 num_classes: int = 2, base_channels: int = 16, dropout: float = 0.2):
        super().__init__()
        self.feature_dim = feature_dim
        c = base_channels
        self.patch = _block(in_channels, c)
        self.region = _block(c, 2 * c)
        self.subject = _block(2 * c, 4 * c)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fusion = nn.Sequential(
            nn.Linear(7 * c, feature_dim), nn.LayerNorm(feature_dim), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, num_classes))

    def forward_features(self, x_3d: Tensor) -> Tensor:
        if x_3d.ndim == 4:
            x_3d = x_3d.unsqueeze(1)
        if x_3d.ndim != 5:
            raise ValueError("Expected [B,C,X,Y,Z] or [B,X,Y,Z]")
        patch = self.patch(x_3d)
        region = self.region(patch)
        subject = self.subject(region)
        descriptors = [self.pool(level).flatten(1) for level in (patch, region, subject)]
        return self.fusion(torch.cat(descriptors, dim=1))

    def forward(self, x_3d: Tensor) -> tuple[Tensor, Tensor]:
        features = self.forward_features(x_3d)
        return self.head(features), features


def _field(batch: Mapping, *names: str):
    for key in names:
        if key in batch:
            return batch[key]
    raise KeyError(f"Expected one of {names}")


def _fit_supervised(
    model: nn.Module, train_loader: Iterable, val_loader: Iterable | None, *,
    forward_batch: Callable, validate: Callable, epochs: int, lr: float,
    weight_decay: float, class_weights: Tensor | Sequence[float] | None,
    device: str | torch.device, save_path: str | Path | None, seed: int | None,
    selection_metric: str = "loss",
) -> dict:
    """Shared optimizer and checkpoint handling for the two supervised tasks."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if seed is not None:
        torch.manual_seed(seed)
    dev = resolve_device(device)
    model.to(dev)
    weights = None if class_weights is None else torch.as_tensor(
        class_weights, dtype=torch.float32, device=dev
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if val_loader is None:
        selection_metric = "loss"
    minimize = selection_metric == "loss"
    best = math.inf if minimize else -math.inf
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_metrics": [],
               "lr": [], "selection_metric": selection_metric}
    for epoch in range(1, epochs + 1):
        model.train()
        total = count = 0
        history["lr"].append(optimizer.param_groups[0]["lr"])
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits, labels = forward_batch(model, batch, dev)
            loss = F.cross_entropy(logits, labels, weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * labels.numel()
            count += labels.numel()
        if not count:
            raise ValueError("Empty training loader")
        scheduler.step()
        history["train_loss"].append(total / count)
        if val_loader is None:
            score = total / count
        else:
            model.eval()
            with torch.no_grad():
                result = validate(model, val_loader, dev)
            history["val_loss"].append(result["loss"])
            history["val_metrics"].append(result.get("metrics", {}))
            score = result[selection_metric]
        if (score < best if minimize else score > best):
            best = score
            history.update(best_epoch=epoch, best_score=score)
            if val_loader is not None:
                history["best_metrics"] = result.get("metrics", {})
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Training produced no valid checkpoint")
    model.load_state_dict(best_state)
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, path)
    return history


def _scan_batch(model: HFCNFeatureExtractor, batch, device: torch.device) -> tuple[Tensor, Tensor]:
    if isinstance(batch, Mapping):
        volume = _field(batch, "volume", "image", "x")
        label = _field(batch, "label", "y")
    else:
        volume, label = batch[:2]
    logits, _ = model(volume.to(device=device, dtype=torch.float32))
    return logits, torch.as_tensor(label, device=device, dtype=torch.long).reshape(-1)


def _scan_validation(model: HFCNFeatureExtractor, loader: Iterable, device: torch.device) -> dict:
    total = count = 0
    for batch in loader:
        logits, labels = _scan_batch(model, batch, device)
        total += F.cross_entropy(logits, labels, reduction="sum").item()
        count += labels.numel()
    if not count:
        raise ValueError("Empty validation loader")
    return {"loss": total / count}


def train_hfcn_extractor(
    model: HFCNFeatureExtractor, train_loader: Iterable, val_loader: Iterable | None = None,
    *, epochs: int = 10, lr: float = 1e-3, weight_decay: float = 1e-4,
    class_weights: Tensor | Sequence[float] | None = None, device: str | torch.device = "auto",
    save_path: str | Path | None = None, seed: int | None = None,
) -> dict:
    return _fit_supervised(
        model, train_loader, val_loader, forward_batch=_scan_batch, validate=_scan_validation,
        epochs=epochs, lr=lr, weight_decay=weight_decay, class_weights=class_weights,
        device=device, save_path=save_path, seed=seed,
    )


def _items(values) -> list:
    if isinstance(values, Tensor):
        return values.detach().cpu().reshape(-1).tolist()
    if isinstance(values, str) or not isinstance(values, Iterable):
        return [values]
    return list(values)


@torch.no_grad()
def extract_sequence_features(
    model: HFCNFeatureExtractor, volume_loader: Iterable, device: str | torch.device = "auto",
    num_timepoints: int = NUM_TIMEPOINTS, patient_order: Sequence[str] | None = None,
) -> dict:
    """Assemble CPU tensors in requested or first-seen order. Unknown labels are -1."""
    dev = resolve_device(device)
    model.to(dev).eval()
    scans: dict[str, dict[int, Tensor]] = {}
    labels: dict[str, int] = {}
    months = (0, 6, 12, 18, 24, 36)
    for batch in volume_loader:
        if isinstance(batch, Mapping):
            volumes = _field(batch, "volume", "image", "x")
            ids = batch["patient_id"]
            visits = _field(batch, "timepoint_idx", "visit_idx", "timepoint")
            targets = batch.get("label")
            raw_time = "timepoint_idx" not in batch and "visit_idx" not in batch
        else:
            volumes, ids, visits = batch[:3]
            targets = batch[3] if len(batch) > 3 else None
            raw_time = False
        vectors = model.forward_features(volumes.to(dev, dtype=torch.float32)).cpu()
        targets = [-1] * len(vectors) if targets is None else _items(targets)
        for pid, visit, label, vector in zip(_items(ids), _items(visits), targets, vectors, strict=True):
            pid, idx, label = str(pid), int(visit), int(label)
            if raw_time and idx >= num_timepoints and idx in months:
                idx = months.index(idx)
            if not 0 <= idx < num_timepoints:
                raise ValueError(f"Invalid visit {visit} for patient {pid}")
            scans.setdefault(pid, {})[idx] = vector
            if label >= 0:
                if pid in labels and labels[pid] != label:
                    raise ValueError(f"Inconsistent labels for patient {pid}")
                labels[pid] = label
    order = list(scans) if patient_order is None else [str(pid) for pid in _items(patient_order)]
    features = torch.zeros(len(order), num_timepoints, model.feature_dim, dtype=torch.float32)
    mask = torch.zeros(len(order), num_timepoints, dtype=torch.bool)
    for row, pid in enumerate(order):
        for idx, vector in scans.get(pid, {}).items():
            features[row, idx] = vector
            mask[row, idx] = True
    return {"features": features, "mask": mask, "patient_ids": order,
            "labels": torch.tensor([labels.get(pid, -1) for pid in order], dtype=torch.long),
            "feature_dim": model.feature_dim}


@torch.no_grad()
def extract_batch_sequence_features(
    model: HFCNFeatureExtractor, volumes: Tensor, mask: Tensor | None = None,
    device: str | torch.device | None = None,
) -> Tensor:
    """Encode only observed visits, leaving all other feature vectors zero."""
    if volumes.ndim not in (5, 6):
        raise ValueError("Expected [B,T,X,Y,Z] or [B,T,C,X,Y,Z]")
    dev = next(model.parameters()).device if device is None else resolve_device(device)
    model.to(dev).eval()
    b, t = volumes.shape[:2]
    if mask is None:
        mask = torch.ones(b, t, dtype=torch.bool, device=volumes.device)
    if mask.shape != (b, t):
        raise ValueError("mask must have shape [B,T]")
    valid = mask.to(device=volumes.device, dtype=torch.bool)
    features = torch.zeros(b, t, model.feature_dim, device=dev)
    if valid.any():
        features[valid.to(dev)] = model.forward_features(volumes[valid].to(dev, dtype=torch.float32))
    return features
