"""Baseline and longitudinal sMCI/pMCI classifiers and binary evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .hfcn import _field, _fit_supervised, resolve_device

try:
    from mci_diff.constants import NUM_TIMEPOINTS
except ImportError:
    NUM_TIMEPOINTS = 6


def _head(dim: int, hidden: int, classes: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, classes))


class CrossSectionalClassifier(nn.Module):
    """Classify the baseline scan only, even when follow-ups are supplied."""

    def __init__(self, feature_dim: int = 512, num_classes: int = 2,
                 hidden_dim: int | None = None, dropout: float = 0.2):
        super().__init__()
        self.feature_dim = feature_dim
        self.head = _head(feature_dim, hidden_dim or feature_dim, num_classes, dropout)

    def forward(self, features: Tensor, mask: Tensor | None = None) -> Tensor:
        if features.ndim == 3:
            features = features[:, 0, :]
        if features.ndim != 2:
            raise ValueError("Expected [B,D] or [B,T,D]")
        if mask is not None:
            valid = mask[:, 0] if mask.ndim == 2 else mask
            features = features.masked_fill(~valid.to(features.device).bool()[:, None], 0)
        return self.head(features)


def _compatible_heads(dim: int, nhead: int) -> int:
    if dim < 1 or nhead < 1:
        raise ValueError("feature_dim and nhead must be positive")
    return next(h for h in range(min(nhead, dim), 0, -1) if dim % h == 0)


def _encoder(dim: int, heads: int, ff: int, dropout: float, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        dim, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True,
    )
    encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
    # TransformerEncoder clones a single layer, including its initial weights.
    for parameter in encoder.parameters():
        if parameter.ndim > 1:
            nn.init.xavier_uniform_(parameter)
    return encoder


class HFCNPlusClassifier(nn.Module):
    """Temporal transformer over visit vectors and learned absence tokens."""

    def __init__(self, feature_dim: int = 512, num_timepoints: int = NUM_TIMEPOINTS,
                 num_classes: int = 2, num_layers: int = 2, nhead: int = 8,
                 dim_feedforward: int | None = None, dropout: float = 0.1,
                 pooling: str = "cls"):
        super().__init__()
        if pooling not in ("cls", "mean"):
            raise ValueError("pooling must be 'cls' or 'mean'")
        self.feature_dim = feature_dim
        self.num_timepoints = num_timepoints
        self.nhead = _compatible_heads(feature_dim, nhead)
        self.pooling = pooling
        self.pos_embedding = nn.Parameter(torch.randn(1, num_timepoints, feature_dim) * 0.02)
        self.missing_token = nn.Parameter(torch.randn(1, 1, feature_dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, feature_dim) * 0.02) if pooling == "cls" else None
        self.encoder = _encoder(feature_dim, self.nhead, dim_feedforward or 4 * feature_dim,
                                dropout, num_layers)
        self.norm = nn.LayerNorm(feature_dim)
        self.head = _head(feature_dim, feature_dim, num_classes, dropout)

    def forward(self, features: Tensor, mask: Tensor | None = None) -> Tensor:
        if features.ndim != 3 or not 1 <= features.size(1) <= self.num_timepoints:
            raise ValueError(f"Expected [B,T,D] with 1 <= T <= {self.num_timepoints}")
        b, t, _ = features.shape
        if mask is None:
            mask = torch.ones(b, t, device=features.device, dtype=torch.bool)
        if mask.shape != (b, t):
            raise ValueError("mask must have shape [B,T]")
        valid = mask.to(features.device, dtype=torch.bool).unsqueeze(-1)
        tokens = torch.where(valid, features, self.missing_token) + self.pos_embedding[:, :t]
        # Absence tokens are informative keys. Keeping them visible also prevents
        # an empty attention softmax when a subject has no observations.
        if self.cls_token is not None:
            tokens = torch.cat((self.cls_token.expand(b, -1, -1), tokens), dim=1)
            pooled = self.encoder(tokens)[:, 0]
        else:
            states = self.encoder(tokens)
            pooled = states.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)
        return self.head(self.norm(pooled))

    def forward_probs(self, features: Tensor, mask: Tensor | None = None) -> Tensor:
        return self(features, mask).softmax(dim=-1)[:, 1]


def _numpy(data) -> np.ndarray:
    if isinstance(data, Tensor):
        data = data.detach().cpu().numpy()
    return np.asarray(data)


def _rank_auc(positive: np.ndarray, scores: np.ndarray) -> float:
    # Within a tied group every score receives the group's mean one-based rank.
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = counts.cumsum() - (counts - 1) / 2
    n = int(positive.sum())
    u = ranks[inverse[positive]].sum() - n * (n + 1) / 2
    return float(u / (n * (len(scores) - n)))


def compute_classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    labels = _numpy(y_true).reshape(-1)
    scores = _numpy(y_prob)
    if scores.ndim == 2 and scores.shape[1] == 2:
        scores = scores[:, 1]
    scores = scores.reshape(-1)
    if len(labels) != len(scores) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected paired binary labels and pMCI probabilities")
    if not np.isfinite(scores).all():
        raise ValueError("Probabilities must be finite")
    positive = labels == 1
    pred = scores >= threshold
    p = int(positive.sum())
    n = len(labels) - p
    auc = 0.5
    if p and n:
        try:
            from sklearn.metrics import roc_auc_score
        except ImportError:
            auc = _rank_auc(positive, scores)
        else:
            auc = float(roc_auc_score(labels, scores))
    return {
        "ACC": float((pred == positive).sum() / max(1, len(labels))),
        "SEN": float((pred & positive).sum() / max(1, p)),
        "SPE": float((~pred & ~positive).sum() / max(1, n)),
        "AUC": auc,
    }


def compute_class_weights(labels, num_classes: int = 2) -> Tensor:
    """Mean-one inverse frequencies with a one-count floor for absent classes."""
    values = torch.as_tensor(labels, dtype=torch.long, device="cpu").reshape(-1)
    if num_classes < 1 or ((values < 0) | (values >= num_classes)).any():
        raise ValueError("Expected labels in [0,num_classes)")
    weights = torch.bincount(values, minlength=num_classes).clamp_min(1).float().reciprocal()
    return weights / weights.mean()


def _unpack(batch) -> tuple[Tensor, Tensor | None, Tensor]:
    if isinstance(batch, Mapping):
        return _field(batch, "features", "x"), batch.get("mask"), _field(batch, "label", "y")
    if len(batch) == 2:
        return batch[0], None, batch[1]
    # Support both (features, mask, label) and (features, label, mask).
    if batch[1].ndim == 2 and batch[1].shape == batch[0].shape[:2]:
        return batch[0], batch[1], batch[2]
    return batch[0], batch[2], batch[1]


def _classifier_batch(model: nn.Module, batch, device: torch.device) -> tuple[Tensor, Tensor]:
    features, mask, label = _unpack(batch)
    logits = model(features.to(device, dtype=torch.float32), None if mask is None else mask.to(device))
    return logits, torch.as_tensor(label, device=device, dtype=torch.long).reshape(-1)


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module, data_loader: Iterable, device: str | torch.device = "auto",
    threshold: float = 0.5,
) -> dict:
    dev = resolve_device(device)
    model.to(dev).eval()
    y_true, y_prob = [], []
    loss = 0.0
    for batch in data_loader:
        logits, labels = _classifier_batch(model, batch, dev)
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        y_true.extend(labels.tolist())
        y_prob.extend(logits.softmax(-1)[:, 1].tolist())
    if not y_true:
        raise ValueError("Empty evaluation loader")
    metrics = compute_classification_metrics(y_true, y_prob, threshold)
    return {"loss": loss / len(y_true), **metrics, "metrics": metrics, "y_true": y_true,
            "y_prob": y_prob, "y_pred": [int(p >= threshold) for p in y_prob]}


def train_classifier(
    model: nn.Module, train_loader: Iterable, val_loader: Iterable | None = None, *,
    epochs: int = 50, lr: float = 1e-3, weight_decay: float = 1e-4,
    class_weights: Tensor | Sequence[float] | None = None, auto_class_weights: bool = False,
    threshold: float = 0.5, device: str | torch.device = "auto",
    save_path: str | Path | None = None, seed: int | None = None, selection_metric: str = "AUC",
) -> dict:
    metric = "loss" if selection_metric.lower() == "loss" else selection_metric.upper()
    if metric not in ("loss", "ACC", "SEN", "SPE", "AUC"):
        raise ValueError(f"Unknown selection metric {selection_metric}")
    if class_weights is None and auto_class_weights:
        if seed is not None:
            torch.manual_seed(seed)
        labels = [torch.as_tensor(_unpack(batch)[2]).reshape(-1).cpu() for batch in train_loader]
        if not labels:
            raise ValueError("Empty training loader")
        class_weights = compute_class_weights(torch.cat(labels))

    def validate(net, loader, dev):
        return evaluate_classifier(net, loader, dev, threshold)

    return _fit_supervised(
        model, train_loader, val_loader, forward_batch=_classifier_batch, validate=validate,
        epochs=epochs, lr=lr, weight_decay=weight_decay, class_weights=class_weights,
        device=device, save_path=save_path, seed=seed, selection_metric=metric,
    )
