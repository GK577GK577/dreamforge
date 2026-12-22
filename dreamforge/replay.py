import numpy as np
import torch

KEYS = ("obs", "action", "reward", "first", "terminal")


class Replay:
    """Stores whole streams per environment and samples contiguous windows. `action[t]` is the
    action that *led to* obs[t]. Windows may span episodes; `first` resets the recurrent state."""

    def __init__(self, steps, n, size=32, seed=0):
        self.cap, self.n, self.len = steps, n, 0
        self.rng = np.random.default_rng(seed)
        self.obs = np.zeros((steps, n, size, size, 3), np.uint8)
        self.action = np.zeros((steps, n), np.int64)
        self.reward = np.zeros((steps, n), np.float32)
        self.first = np.zeros((steps, n), bool)
        self.terminal = np.zeros((steps, n), bool)

    def add(self, action, tr):
        assert self.len < self.cap, "replay is sized for the full run"
        self.action[self.len] = action
        for k in ("obs", "reward", "first", "terminal"):
            getattr(self, k)[self.len] = tr[k]
        self.len += 1

    def sample(self, batch, length):
        t = self.rng.integers(0, self.len - length + 1, batch)[None] + np.arange(length)[:, None]
        e = self.rng.integers(0, self.n, batch)[None]
        return {k: torch.from_numpy(getattr(self, k)[t, e]) for k in KEYS}  # (T, B, ...)
