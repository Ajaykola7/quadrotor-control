"""Wind: a steady part plus gusts that wander with a time scale (first-order Gauss-Markov on each axis)."""

from __future__ import annotations

import numpy as np


class Wind:
    def __init__(self, steady=(0.0, 0.0, 0.0), gust=0.0, time_scale=2.0, seed=0):
        self.steady, self.gust, self.time_scale = np.asarray(steady, float), gust, time_scale
        self.rng = np.random.default_rng(seed)
        self.state = self.rng.normal(0, gust, 3) * np.array([1, 1, 0.3])

    def __call__(self, dt):
        a = np.exp(-dt / self.time_scale)
        self.state = a * self.state + np.sqrt(1 - a * a) * self.rng.normal(0, self.gust, 3) * np.array([1, 1, 0.3])
        return self.steady + self.state
