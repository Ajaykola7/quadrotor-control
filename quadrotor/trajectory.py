"""Smooth paths through waypoints: piecewise polynomials that minimise the squared acceleration, jerk or snap.

Minimum snap (Mellinger and Kumar, 2011) suits quadrotors: snap (the fourth derivative of position) is what the
rotors' torques have to produce, so a path with little snap asks little of the motors. Each axis is solved on its
own as a quadratic program with equality constraints: pass through every waypoint, start and end at rest, and keep
the first four derivatives continuous. Each segment uses its own time running from 0 to 1, which keeps the matrices
well conditioned however long the segments are.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np

DEGREE = 7
CONTINUOUS = 4                      # derivatives kept continuous at inner waypoints


def _row(derivative, s, duration):
    """Coefficients of the derivative-th time derivative at local time s in [0, 1] of a segment of this duration."""
    row = np.zeros(DEGREE + 1)
    for k in range(derivative, DEGREE + 1):
        row[k] = factorial(k) / factorial(k - derivative) * s ** (k - derivative)
    return row / duration ** derivative


def _cost(order, duration):
    """Matrix Q with c Q c = integral over the segment of (order-th derivative)^2 dt."""
    Q = np.zeros((DEGREE + 1, DEGREE + 1))
    for j in range(order, DEGREE + 1):
        for k in range(order, DEGREE + 1):
            a = factorial(j) / factorial(j - order) * factorial(k) / factorial(k - order)
            Q[j, k] = a / (j + k - 2 * order + 1)
    return Q / duration ** (2 * order - 1)


def solve_axis(points, durations, order=4):
    """Polynomial coefficients (segments, 8) for one axis, minimising the integral of the squared order-th derivative."""
    n = len(durations)
    size = n * (DEGREE + 1)
    Q = np.zeros((size, size))
    rows, values = [], []

    def constrain(pairs, value):
        row = np.zeros(size)
        for segment, coefficients in pairs:
            row[segment * (DEGREE + 1):(segment + 1) * (DEGREE + 1)] += coefficients
        rows.append(row)
        values.append(value)

    for i, T in enumerate(durations):
        Q[i * 8:(i + 1) * 8, i * 8:(i + 1) * 8] = _cost(order, T)
        constrain([(i, _row(0, 0.0, T))], points[i])
        constrain([(i, _row(0, 1.0, T))], points[i + 1])
    for d in range(1, 4):                                                       # at rest at both ends
        constrain([(0, _row(d, 0.0, durations[0]))], 0.0)
        constrain([(n - 1, _row(d, 1.0, durations[-1]))], 0.0)
    for i in range(n - 1):
        for d in range(1, CONTINUOUS + 1):
            constrain([(i, _row(d, 1.0, durations[i])), (i + 1, -_row(d, 0.0, durations[i + 1]))], 0.0)
    A, b = np.array(rows), np.array(values)
    kkt = np.block([[2 * Q, A.T], [A, np.zeros((len(A), len(A)))]])
    solution = np.linalg.solve(kkt, np.concatenate([np.zeros(size), b]))
    return solution[:size].reshape(n, DEGREE + 1)


@dataclass
class Trajectory:
    coefficients: np.ndarray          # (3, segments, 8)
    durations: np.ndarray
    yaw: float = 0.0

    @property
    def duration(self):
        return float(self.durations.sum())

    def at(self, t, derivative=0):
        """The derivative-th time derivative of position at time t (clamped to the ends)."""
        t = min(max(t, 0.0), self.duration)
        starts = np.concatenate([[0.0], np.cumsum(self.durations)])
        i = min(int(np.searchsorted(starts, t, side="right")) - 1, len(self.durations) - 1)
        T = self.durations[i]
        return self.coefficients[:, i] @ _row(derivative, (t - starts[i]) / T, T)

    def cost(self, order=4, samples=4000):
        times = np.linspace(0, self.duration, samples)
        values = np.array([np.sum(self.at(t, order) ** 2) for t in times])
        return float(np.sum((values[1:] + values[:-1]) / 2 * np.diff(times)))


def plan(waypoints, durations, order=4, yaw=0.0):
    waypoints, durations = np.asarray(waypoints, float), np.asarray(durations, float)
    return Trajectory(np.stack([solve_axis(waypoints[:, k], durations, order) for k in range(3)]), durations, yaw)


def proportional_times(waypoints, total):
    """Each segment gets time in proportion to its length."""
    lengths = np.linalg.norm(np.diff(np.asarray(waypoints, float), axis=0), axis=1)
    return total * lengths / lengths.sum()


def snap_cost(waypoints, durations):
    """The exact integral of squared snap, summed over axes, from the coefficients."""
    total = 0.0
    for k in range(3):
        c = solve_axis(np.asarray(waypoints, float)[:, k], durations, 4)
        total += sum(c[i] @ _cost(4, T) @ c[i] for i, T in enumerate(durations))
    return float(total)


def optimise_times(waypoints, total, iterations=200, step=0.02):
    """Share a fixed total time among the segments so that the snap is smallest (Mellinger and Kumar's gradient
    descent, with the gradient by finite differences and every step keeping the total fixed)."""
    durations = proportional_times(waypoints, total)
    n = len(durations)
    cost = snap_cost(waypoints, durations)
    for _ in range(iterations):
        gradient = np.zeros(n)
        for i in range(n):
            direction = np.full(n, -1.0 / (n - 1))
            direction[i] = 1.0                                                  # more time here, the same total
            h = 1e-4 * total
            gradient[i] = (snap_cost(waypoints, durations + h * direction) - cost) / h
        move = -(gradient - gradient.mean())
        move /= np.abs(move).max() + 1e-12
        trial = durations + step * total / n * move
        if trial.min() <= 0.05 * total / n:
            break
        trial_cost = snap_cost(waypoints, trial)
        if trial_cost < cost:
            durations, cost = trial, trial_cost
        else:
            step /= 2
            if step < 1e-4:
                break
    return durations


class FigureEight:
    """A figure eight (Gerono lemniscate) flown at a steady altitude: x = A sin(wt), y = A sin(2wt) / 2. Its peak
    speed, A w sqrt(2), is at the crossing."""

    def __init__(self, size, peak_speed, laps=2, height=2.0, yaw=0.0):
        self.size, self.height, self.yaw = size, height, yaw
        self.frequency = peak_speed / (size * np.sqrt(2))
        self.duration = laps * 2 * np.pi / self.frequency

    def at(self, t, derivative=0):
        A, w = self.size, self.frequency
        # d^n/dt^n sin(kwt) = (kw)^n sin(kwt + n pi / 2)
        x = A * w ** derivative * np.sin(w * t + derivative * np.pi / 2)
        y = A / 2 * (2 * w) ** derivative * np.sin(2 * w * t + derivative * np.pi / 2)
        return np.array([x, y, self.height if derivative == 0 else 0.0])
