"""
metrics.py — MEC system metric computations.

These functions mirror the models described in the paper for
computing data size, latency, energy, and accuracy.
"""

import numpy as np


def data_size(frame_rate: float, resolution: float) -> float:
    """
    Compute data size in MB.

    data = fr × res² / 1e6

    Parameters
    ----------
    frame_rate : float
        Frames per second (10–30).
    resolution : float
        Resolution in pixels (240–720).

    Returns
    -------
    float
        Data size in MB.
    """
    return (frame_rate * (resolution ** 2)) / 1e6


def latency(z: float, data: float, bandwidth: float,
            edge_cpu: float, local_cpu: float = 10.0) -> float:
    """
    Compute total processing latency (seconds).

    local       = (1 − z) × data / local_cpu
    transmission = z × data / (bandwidth × 10)
    edge        = z × data / (edge_cpu × 10)
    total       = max(local, transmission + edge)

    Parameters
    ----------
    z : float
        Offloading ratio (0–1).
    data : float
        Data size in MB.
    bandwidth : float
        Channel bandwidth (Mbps).
    edge_cpu : float
        Edge server CPU frequency (GHz).
    local_cpu : float
        Local CPU frequency, default 10.

    Returns
    -------
    float
        Latency in seconds.
    """
    local_lat = (1.0 - z) * data / local_cpu
    trans_lat = z * data / (bandwidth * 10.0)
    edge_lat = z * data / (edge_cpu * 10.0)
    return max(local_lat, trans_lat + edge_lat)


def energy(z: float, data: float) -> float:
    """
    Compute energy consumption (Joules).

    local_energy    = (1 − z) × data × 0.1
    transmit_energy = z × data × 0.2
    total           = local + transmit

    Parameters
    ----------
    z : float
        Offloading ratio (0–1).
    data : float
        Data size in MB.

    Returns
    -------
    float
        Energy in Joules.
    """
    local_eng = (1.0 - z) * data * 0.1
    trans_eng = z * data * 0.2
    return local_eng + trans_eng


def accuracy(resolution: float) -> float:
    """
    Compute video analysis accuracy.

    acc = 0.988 − 4.469 × exp(−res / 200)

    Parameters
    ----------
    resolution : float
        Resolution in pixels (240–720).

    Returns
    -------
    float
        Accuracy score (roughly 0.29 to 0.96).
    """
    return 0.988 - 4.469 * np.exp(-resolution / 200.0)
