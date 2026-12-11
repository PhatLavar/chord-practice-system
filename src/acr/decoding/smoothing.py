"""Gaussian smoothing of frame posteriors along time, then argmax."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def smooth_argmax(logits, sigma, mode="nearest", truncate=4.0):
    """Argmax of Gaussian-smoothed softmax posteriors; logits are T x K. Sigma in frames."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or not np.isfinite(logits).all() or not sigma >= 0:
        raise ValueError("Expected finite T x K logits and a nonnegative sigma")
    probabilities = np.exp(logits - logits.max(1, keepdims=True))
    probabilities /= probabilities.sum(1, keepdims=True)
    if sigma > 0:
        probabilities = gaussian_filter1d(
            probabilities, sigma, axis=0, mode=mode, truncate=truncate
        )
    return probabilities.argmax(1).astype(np.int64)
