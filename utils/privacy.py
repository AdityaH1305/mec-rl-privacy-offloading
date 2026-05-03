"""
privacy.py — Differential privacy utilities for MEC offloading.
"""

import numpy as np


def laplace_noise(sensitivity: float = 1.0, epsilon: float = 1.0,
                  rng: np.random.Generator = None) -> float:
    """
    Generate Laplace noise for differential privacy.

    Parameters
    ----------
    sensitivity : float
        The sensitivity of the query (max change one record can cause).
    epsilon : float
        Privacy budget. Smaller → more noise → more privacy.
    rng : np.random.Generator, optional
        NumPy random generator. If None, uses default.

    Returns
    -------
    float
        A single sample from Laplace(0, sensitivity/epsilon).
    """
    scale = sensitivity / epsilon
    if rng is not None:
        return float(rng.laplace(0.0, scale))
    return float(np.random.laplace(0.0, scale))


def add_dp_noise(value: float, epsilon: float = 1.0,
                 clip_low: float = 0.0, clip_high: float = 1.0,
                 rng: np.random.Generator = None) -> float:
    """
    Add calibrated Laplace noise to a value and clip to valid range.

    Parameters
    ----------
    value : float
        Original value to protect.
    epsilon : float
        Privacy budget.
    clip_low, clip_high : float
        Bounds for the output.
    rng : np.random.Generator, optional
        NumPy random generator.

    Returns
    -------
    float
        Noisy, clipped value.
    """
    noise = laplace_noise(sensitivity=1.0, epsilon=epsilon, rng=rng)
    return float(np.clip(value + noise, clip_low, clip_high))


def privacy_loss(original: float, noisy: float) -> float:
    """Compute the absolute privacy loss between original and noisy values."""
    return abs(original - noisy)
