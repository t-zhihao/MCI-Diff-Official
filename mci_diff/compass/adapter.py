"""Fit the feature vocabulary on training visits only."""
from __future__ import annotations

import json
from copy import copy
from pathlib import Path

import numpy as np
import torch


def _array(value):
    if torch.is_tensor(value):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        return value.numpy()
    return np.asarray(value)


def _restore(array, source):
    if torch.is_tensor(source):
        dtype = source.dtype if source.is_floating_point() else torch.float32
        return torch.as_tensor(array, device=source.device, dtype=dtype)
    return array


class FeatureQuantizationAdapter:
    def __init__(self, num_bins: int = 64, n_tokens: int = 32, strategy: str = "quantile",
                 projection: str = "auto", ablate_adaptation: bool = False,
                 token_format: str = "tagged", raw_decimals: int = 3):
        if num_bins < 2 or n_tokens < 1 or raw_decimals < 0:
            raise ValueError("Invalid bin count, token count or precision")
        if strategy not in ("quantile", "uniform") or token_format not in ("tagged", "compact"):
            raise ValueError("Unknown quantization strategy or token format")
        if projection not in ("auto", "pca", "pool", "none"):
            raise ValueError("Unknown projection")
        self.num_bins = num_bins
        self.n_tokens = n_tokens
        self.strategy = strategy
        self.projection = projection
        self.ablate_adaptation = ablate_adaptation
        self.token_format = token_format
        self.raw_decimals = raw_decimals

    def fit(self, train_features, mask=None) -> FeatureQuantizationAdapter:
        x = _array(train_features).astype(np.float64, copy=False)
        if x.ndim not in (2, 3) or not x.shape[-1]:
            raise ValueError("Expected [M,D] or [B,T,D]")
        if mask is not None:
            valid = _array(mask).astype(bool)
            if valid.shape != x.shape[:-1]:
                raise ValueError("Mask must match leading feature dimensions")
            x = x[valid]
        x = x.reshape(-1, x.shape[-1])
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Need nonempty finite training visits")
        m, d = x.shape
        self.input_dim_ = d
        self.feature_mean_ = x.mean(0)
        self.feature_std_ = x.std(0)
        k = self.n_effective_tokens_ = d if self.projection == "none" else min(self.n_tokens, d)
        self.components_ = None
        self.projection_mode_ = "none"
        if k < d:
            if ((self.projection == "auto" and m >= max(2, k)) or
                    (self.projection == "pca" and m >= 2)):
                self.projection_mode_ = "pca"
                # A full right basis also supports explicit PCA when m < k.
                _, _, vt = np.linalg.svd(x - self.feature_mean_, full_matrices=m < k)
                self.components_ = vt[:k].copy()
                pivots = np.abs(self.components_).argmax(1)
                self.components_ *= np.sign(self.components_[np.arange(k), pivots])[:, None]
            else:
                self.projection_mode_ = "pool"
        z = self._project(x)
        if self.strategy == "quantile":
            bounds = np.quantile(z, np.linspace(0, 1, self.num_bins + 1), axis=0).T
        else:
            bounds = np.linspace(z.min(0), z.max(0), self.num_bins + 1).T
        bounds = np.maximum.accumulate(bounds, axis=1)
        if not np.isfinite(bounds).all():
            raise ValueError("Non-finite quantization range")
        self.bin_edges_ = bounds[:, 1:-1].copy()
        self.bin_centers_ = bounds[:, :-1] / 2 + bounds[:, 1:] / 2
        return self

    def _project(self, x):
        if not hasattr(self, "input_dim_"):
            raise RuntimeError("Fit the adapter first")
        if not x.ndim or x.shape[-1] != self.input_dim_:
            raise ValueError(f"Expected last dimension {self.input_dim_}")
        k = self.n_effective_tokens_
        if self.ablate_adaptation:
            return x[..., :k]
        if self.projection_mode_ == "pca":
            return (x - self.feature_mean_) @ self.components_.T
        if self.projection_mode_ == "pool":
            return np.stack([part.mean(-1) for part in np.array_split(x, k, axis=-1)], -1)
        return x

    def project(self, features) -> np.ndarray | torch.Tensor:
        return _restore(self._project(_array(features).astype(np.float64, copy=False)), features)

    def quantize(self, features) -> torch.LongTensor:
        z = self._project(_array(features).astype(np.float64, copy=False))
        if not np.isfinite(z).all():
            raise ValueError("Cannot quantize non-finite features")
        if self.ablate_adaptation:
            ids = ((z.clip(-1, 1) + 1) * (self.num_bins / 2)).astype(np.int64)
            ids = ids.clip(0, self.num_bins - 1)
        else:
            ids = np.stack([np.searchsorted(edges, z[..., i], side="right")
                            for i, edges in enumerate(self.bin_edges_)], axis=-1)
        device = features.device if torch.is_tensor(features) else "cpu"
        return torch.as_tensor(ids, device=device, dtype=torch.long)

    def dequantize(self, token_ids) -> np.ndarray | torch.Tensor:
        ids = _array(token_ids)
        if (ids.shape[-1] != self.n_effective_tokens_ or ids.dtype.kind not in "iu"
                or (ids < 0).any() or (ids >= self.num_bins).any()):
            raise ValueError("Invalid token IDs")
        if self.ablate_adaptation:
            z = (ids + 0.5) * (2 / self.num_bins) - 1
        else:
            z = self.bin_centers_[np.arange(self.n_effective_tokens_), ids]
        return _restore(z, token_ids)

    def tokenize_to_str(self, feature_vec) -> str:
        x = _array(feature_vec)
        if x.ndim == 1:
            x = x[None]
        if x.ndim != 2 or len(x) != 1:
            raise ValueError("Expected [D] or [1,D]")
        return self.tokenize_batch(x)[0]

    def tokenize_batch(self, features) -> list[str]:
        x = _array(features)
        x = x.reshape(-1, x.shape[-1])
        if self.ablate_adaptation:
            return ["[" + ", ".join(f"{v:.{self.raw_decimals}f}" for v in row) + "]"
                    for row in self._project(x)]
        ids = self.quantize(x).tolist()
        if self.token_format == "compact":
            return [" ".join(f"q{v:02d}" for v in row) for row in ids]
        return [" ".join(f"<f_{i:02d}:q{v:02d}>" for i, v in enumerate(row)) for row in ids]

    def as_ablated_view(self) -> FeatureQuantizationAdapter:
        view = copy(self)
        view.ablate_adaptation = True
        return view

    def to_dict(self) -> dict:
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

    @classmethod
    def from_dict(cls, data) -> FeatureQuantizationAdapter:
        obj = cls(**{k: v for k, v in data.items() if not k.endswith("_")})
        for k, v in data.items():
            if k.endswith("_") and not k.startswith("_"):
                setattr(obj, k, np.asarray(v) if isinstance(v, list) else v)
        return obj

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".json":
            path.write_text(json.dumps(self.to_dict(), allow_nan=False), encoding="utf-8")
        elif path.suffix.lower() == ".npz":
            arrays = {k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)}
            meta = {k: v for k, v in vars(self).items() if k not in arrays}
            with path.open("wb") as stream:
                np.savez_compressed(stream, metadata=json.dumps(meta), **arrays)
        else:
            raise ValueError("Expected .json or .npz")

    @classmethod
    def load(cls, path) -> FeatureQuantizationAdapter:
        path = Path(path)
        if path.suffix.lower() == ".json":
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(data["metadata"].item())
                return cls.from_dict({**meta, **{k: data[k] for k in data if k != "metadata"}})
        raise ValueError("Expected .json or .npz")
