"""Text mapping and visual imputation using source training statistics."""

import numpy as np


def fit_projection(multilingual, original):
    q = np.asarray(multilingual, dtype=float)
    x = np.asarray(original, dtype=float)
    if (
        q.shape != x.shape
        or q.ndim != 2
        or q.shape[1] != 384
        or len(q) < 2
        or not np.isfinite([q, x]).all()
    ):
        raise ValueError("Use aligned source training vectors of shape (n, 384)")
    m = q.mean(0)
    base = x.mean(0)
    gram = (q - m).T @ (q - m)
    if np.trace(gram) == 0:
        raise ValueError("Constant multilingual embeddings")
    w = np.linalg.solve(
        gram + 0.001 * np.trace(gram) * np.eye(384), (q - m).T @ (x - base)
    )
    return m, w, base


def project(v, mapping):
    m, w, base = mapping
    a = (np.asarray(v) - m) @ w + base
    return (a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-10)).astype(
        "float32"
    )


def impute_visual(v, source_mean):
    mean = np.asarray(source_mean).reshape(-1)
    v = np.asarray(v, dtype="float32")
    if (
        v.ndim != 2
        or v.shape[1] != 885
        or mean.shape != (885,)
        or np.isinf(v).any()
        or not np.isfinite(mean).all()
    ):
        raise ValueError(
            "Expected visual features (n, 885) and a finite source training mean"
        )
    return np.where(np.isnan(v), mean, v)
