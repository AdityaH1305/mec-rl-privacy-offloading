"""
MECEnv — Mobile Edge Computing Environment for Video Stream Offloading
======================================================================
Gymnasium-compatible environment for training RL agents (PPO) to learn
optimal video offloading policies in a Mobile Edge Computing scenario.

Paper: "Personalized and Differential Privacy-Aware Video Stream
        Offloading in Mobile Edge Computing"

Design decisions:
  - Action space is normalized to [-1, 1]^3 for numerical stability.
    Actions are rescaled internally to physical quantities.
  - Observation space is normalized to [0, 1]^3 for the same reason.
  - Reward is scaled to stay roughly in [-2, +2] to prevent exploding
    value losses in PPO.
  - Episodes have a fixed length (MAX_STEPS) so that PPO receives
    proper truncation signals.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MECEnv(gym.Env):
    """
    Custom Gymnasium environment for MEC video offloading with
    differential privacy.

    State (normalized to [0, 1]):
        [bandwidth_norm, edge_cpu_norm, distance_norm]

    Action (raw from PPO in [-1, 1], rescaled internally):
        [frame_rate, resolution, offloading_ratio]
        - frame_rate  : 10–30 FPS
        - resolution  : 240–720 pixels
        - offload ratio: 0–1

    Reward:
        accuracy − α·latency_norm − β·energy_norm − γ·privacy_loss
        where α=0.3, β=0.3, γ=0.4
    """

    # ---- Physical parameter ranges ----
    BW_LOW, BW_HIGH = 0.5, 1.0         # bandwidth (Mbps)
    CPU_LOW, CPU_HIGH = 5.0, 10.0       # edge CPU (GHz)
    DIST_LOW, DIST_HIGH = 100.0, 1000.0 # distance (m)

    # ---- Action rescaling ranges ----
    FR_LOW, FR_HIGH = 10.0, 30.0        # frame rate (FPS)
    RES_LOW, RES_HIGH = 240.0, 720.0    # resolution (pixels)
    Z_LOW, Z_HIGH = 0.0, 1.0            # offloading ratio

    # ---- Reward weights ----
    ALPHA = 0.3   # latency weight
    BETA = 0.3    # energy weight
    GAMMA = 0.4   # privacy loss weight

    # ---- Differential privacy ----
    EPSILON = 1.0  # privacy budget

    # ---- Episode length ----
    MAX_STEPS = 200

    # ---- Normalization constants (derived from worst-case analysis) ----
    # Max data size: fr=30, res=720 → 30*720²/1e6 = 15.552
    MAX_DATA = 16.0
    # Max latency ≈ MAX_DATA / min_denominator ≈ 16/(0.5*10) = 0.32
    #   (conservative upper bound for normalization)
    MAX_LATENCY = 0.5
    # Max energy: data * 0.2 = 16 * 0.2 = 3.2
    MAX_ENERGY = 4.0

    def __init__(self):
        super().__init__()

        # --- Action space: [-1, 1]^3 (PPO-friendly) ---
        # PPO works best with symmetric, normalized action spaces.
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

        # --- Observation space: [0, 1]^3 (normalized state) ---
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32,
        )

        # Internal state (will be set in reset)
        self.bandwidth = 0.0
        self.edge_cpu = 0.0
        self.distance = 0.0
        self.current_step = 0

    # ------------------------------------------------------------------ #
    #                          RESET                                       #
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        """Reset environment to a new random state."""
        super().reset(seed=seed)

        self.bandwidth = self.np_random.uniform(self.BW_LOW, self.BW_HIGH)
        self.edge_cpu = self.np_random.uniform(self.CPU_LOW, self.CPU_HIGH)
        self.distance = self.np_random.uniform(self.DIST_LOW, self.DIST_HIGH)
        self.current_step = 0

        return self._get_obs(), {}

    # ------------------------------------------------------------------ #
    #                          STEP                                        #
    # ------------------------------------------------------------------ #
    def step(self, action):
        """
        Execute one time-step.

        Parameters
        ----------
        action : np.ndarray, shape (3,)
            Raw action from PPO in [-1, 1]^3.

        Returns
        -------
        obs        : np.ndarray, shape (3,)
        reward     : float
        terminated : bool
        truncated  : bool
        info       : dict
        """
        self.current_step += 1

        # ---- 1. Safely extract and rescale actions ----
        action = np.asarray(action, dtype=np.float32).flatten()

        # Clip to [-1, 1] for safety (PPO can occasionally exceed bounds)
        action = np.clip(action, -1.0, 1.0)

        # Rescale from [-1, 1] to physical ranges
        fr = self._rescale(action[0], self.FR_LOW, self.FR_HIGH)
        res = self._rescale(action[1], self.RES_LOW, self.RES_HIGH)
        z = self._rescale(action[2], self.Z_LOW, self.Z_HIGH)

        # ---- 2. Apply differential privacy noise to offloading ratio ----
        z_noisy = self._add_dp_noise(z)

        # ---- 3. Compute MEC metrics ----
        data = self._data_size(fr, res)
        latency = self._latency(z_noisy, data)
        energy = self._energy(z_noisy, data)
        accuracy = self._accuracy(res)
        privacy_loss = abs(z - z_noisy)

        # ---- 4. Normalize metrics for reward computation ----
        latency_norm = np.clip(latency / self.MAX_LATENCY, 0.0, 1.0)
        energy_norm = np.clip(energy / self.MAX_ENERGY, 0.0, 1.0)
        # privacy_loss is already in [0, 1] since both z and z_noisy ∈ [0, 1]

        # ---- 5. Compute reward (well-scaled, roughly in [-2, +2]) ----
        # accuracy ∈ [~0.29, ~0.96]
        # latency_norm, energy_norm, privacy_loss ∈ [0, 1]
        reward = float(
            accuracy
            - self.ALPHA * latency_norm
            - self.BETA * energy_norm
            - self.GAMMA * privacy_loss
        )

        # ---- 6. Transition to next state ----
        self.bandwidth = self.np_random.uniform(self.BW_LOW, self.BW_HIGH)
        self.edge_cpu = self.np_random.uniform(self.CPU_LOW, self.CPU_HIGH)
        self.distance = self.np_random.uniform(self.DIST_LOW, self.DIST_HIGH)

        # ---- 7. Episode termination ----
        terminated = False  # no natural terminal state
        truncated = self.current_step >= self.MAX_STEPS

        # ---- 8. Info dict (useful for logging / evaluation) ----
        info = {
            "frame_rate": fr,
            "resolution": res,
            "offload_ratio": z,
            "offload_ratio_noisy": z_noisy,
            "data_size": data,
            "latency": latency,
            "energy": energy,
            "accuracy": accuracy,
            "privacy_loss": privacy_loss,
            "latency_norm": latency_norm,
            "energy_norm": energy_norm,
        }

        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    #                     INTERNAL HELPERS                                  #
    # ------------------------------------------------------------------ #
    def _get_obs(self):
        """Return the current state as a normalized observation."""
        return np.array([
            (self.bandwidth - self.BW_LOW) / (self.BW_HIGH - self.BW_LOW),
            (self.edge_cpu - self.CPU_LOW) / (self.CPU_HIGH - self.CPU_LOW),
            (self.distance - self.DIST_LOW) / (self.DIST_HIGH - self.DIST_LOW),
        ], dtype=np.float32)

    @staticmethod
    def _rescale(x, low, high):
        """Rescale x from [-1, 1] to [low, high]."""
        return low + (x + 1.0) * 0.5 * (high - low)

    def _data_size(self, fr, res):
        """Data size in MB:  fr × res² / 1e6."""
        return (fr * (res ** 2)) / 1e6

    def _latency(self, z, data):
        """
        Total latency (seconds).
        local processing  = (1-z) × data / local_cpu  (local_cpu fixed at 10)
        transmission      = z × data / (bandwidth × 10)
        edge processing   = z × data / (edge_cpu × 10)
        total             = max(local, transmission + edge)
        """
        local_lat = (1.0 - z) * data / 10.0
        trans_lat = z * data / (self.bandwidth * 10.0)
        edge_lat = z * data / (self.edge_cpu * 10.0)
        return max(local_lat, trans_lat + edge_lat)

    def _energy(self, z, data):
        """
        Energy consumption (Joules).
        local  = (1-z) × data × 0.1
        transmit = z × data × 0.2
        total  = local + transmit
        """
        local_eng = (1.0 - z) * data * 0.1
        trans_eng = z * data * 0.2
        return local_eng + trans_eng

    @staticmethod
    def _accuracy(res):
        """
        Video analysis accuracy as a function of resolution.
        acc = 0.988 − 4.469 × exp(−res / 200)
        Range: ~0.29 (res=240) to ~0.96 (res=720)
        """
        return 0.988 - 4.469 * np.exp(-res / 200.0)

    def _add_dp_noise(self, z):
        """
        Add Laplace noise for differential privacy.
        Sensitivity = 1, noise scale = 1/epsilon.
        Result is clipped to [0, 1].
        """
        noise = self.np_random.laplace(0.0, 1.0 / self.EPSILON)
        return float(np.clip(z + noise, 0.0, 1.0))