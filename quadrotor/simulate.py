"""Fly a controller along a reference and record what happens."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import flatness, mixer, model, rotation
from .wind import Wind


@dataclass
class Flight:
    t: np.ndarray
    position: np.ndarray
    reference: np.ndarray
    attitude_error: np.ndarray         # radians, between the actual and the reference attitude
    tilt_error: np.ndarray             # radians, between the actual and the reference thrust axis (yaw left out)
    rotors: np.ndarray                 # commanded, before limits
    rates: np.ndarray
    crashed: bool

    def rmse(self, after=0.0):
        keep = self.t >= after
        return float(np.sqrt(np.mean(np.sum((self.position[keep] - self.reference[keep]) ** 2, 1))))


def fly(params, controller, reference, duration, start=None, wind=None, mix=mixer.prioritised, physics_dt=0.001, control_every=2, floor=-np.inf):
    """reference(t) gives a flatness.Reference. The controller runs at 500 Hz, the physics at 1 kHz."""
    s = start.copy() if start is not None else model.State()
    if s.rotors is None:
        s.rotors = np.full(4, params.hover_thrust())
    wind = wind or Wind()
    steps = int(round(duration / physics_dt))
    keys = ("t", "position", "reference", "attitude_error", "tilt_error", "rotors", "rates")
    log = {k: [] for k in keys}
    command, crashed = np.full(4, params.hover_thrust()), False
    for k in range(steps):
        t = k * physics_dt
        if k % control_every == 0:
            ref = reference(t)
            thrust, torque = controller(s, ref, physics_dt * control_every)
            wanted = np.linalg.solve(params.allocation(), np.concatenate([[thrust], torque]))
            command = mix(params, thrust, torque)
            for key, value in (("t", t), ("position", s.position.copy()), ("reference", ref.position), ("rotors", wanted), ("rates", s.rate.copy()),
                               ("attitude_error", rotation.angle_between(s.attitude, ref.attitude)),
                               ("tilt_error", float(np.arccos(np.clip(s.attitude[:, 2] @ ref.attitude[:, 2], -1, 1))))):
                log[key].append(value)
        s = model.step(params, s, command, wind(physics_dt), physics_dt)
        if not np.all(np.isfinite(s.position)) or s.position[2] < floor or np.linalg.norm(s.position) > 1e3:
            crashed = True
            break
    return Flight(*(np.array(log[k]) for k in keys), crashed)


def follow(params, trajectory, hold=1.0):
    """A reference function that follows the trajectory and then hovers at its end."""
    end = trajectory.at(trajectory.duration)

    def reference(t):
        if t > trajectory.duration:
            return flatness.hover(end, trajectory.yaw)
        return flatness.reference(params, trajectory, t)
    return reference
