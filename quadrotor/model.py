"""A quadrotor as a rigid body: four rotors whose thrust lags the command and has limits, air drag, and wind.

World frame: x east, y north, z up. Body frame: x forward, y left, z along the thrust. Rotors in an X: front-left,
front-right, back-right, back-left, spinning alternately so their drag torques cancel in hover.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import rotation

GRAVITY = 9.81
E3 = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Params:
    mass: float = 1.5                                   # kg
    inertia: tuple = (0.029, 0.029, 0.055)              # kg m^2, about body x, y, z
    arm: float = 0.23                                   # m, centre to each rotor
    yaw_torque: float = 0.016                           # m: yaw torque per newton of rotor thrust
    max_thrust: float = 8.0                             # N per rotor: thrust to weight about 2.2
    min_thrust: float = 0.0
    motor_time: float = 0.02                            # s: rotor thrust follows the command with this lag
    drag: float = 0.25                                  # N per m/s of airspeed

    @property
    def J(self):
        return np.diag(self.inertia)

    def allocation(self):
        """(4, 4) matrix from rotor thrusts to (total thrust, roll, pitch and yaw torques)."""
        d, c = self.arm / np.sqrt(2), self.yaw_torque
        return np.array([[1.0, 1.0, 1.0, 1.0],
                         [d, -d, -d, d],                 # roll (about x): left rotors push up
                         [-d, -d, d, d],                 # pitch (about y; positive tips the nose down): front rotors lift the nose
                         [-c, c, -c, c]])                # yaw: alternate spin directions

    def hover_thrust(self):
        return self.mass * GRAVITY / 4


@dataclass
class State:
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    attitude: np.ndarray = field(default_factory=lambda: np.eye(3))       # body to world
    rate: np.ndarray = field(default_factory=lambda: np.zeros(3))         # body angular velocity
    rotors: np.ndarray = None                                             # actual rotor thrusts

    def copy(self):
        return State(self.position.copy(), self.velocity.copy(), self.attitude.copy(), self.rate.copy(), None if self.rotors is None else self.rotors.copy())


def derivative(params, s, rotors, command, wind):
    """Time derivatives of (position, velocity, attitude, rate, rotors)."""
    thrust, *torque = params.allocation() @ rotors
    force = thrust * s.attitude @ E3 - params.mass * GRAVITY * E3 - params.drag * (s.velocity - wind)
    J = params.J
    rate_dot = np.linalg.solve(J, np.array(torque) - np.cross(s.rate, J @ s.rate))
    rotors_dot = (np.clip(command, params.min_thrust, params.max_thrust) - rotors) / params.motor_time
    return s.velocity, force / params.mass, s.attitude @ rotation.hat(s.rate), rate_dot, rotors_dot


def step(params, s, command, wind, dt):
    """One fourth-order Runge-Kutta step. The command is held over the step; the rotors follow it with their lag."""
    rotors = s.rotors if s.rotors is not None else np.full(4, params.hover_thrust())

    def moved(k, h):
        return State(s.position + h * k[0], s.velocity + h * k[1], s.attitude + h * k[2], s.rate + h * k[3]), rotors + h * k[4]

    k1 = derivative(params, s, rotors, command, wind)
    k2 = derivative(params, *moved(k1, dt / 2), command, wind)
    k3 = derivative(params, *moved(k2, dt / 2), command, wind)
    k4 = derivative(params, *moved(k3, dt), command, wind)
    total = [a + 2 * b + 2 * c + d for a, b, c, d in zip(k1, k2, k3, k4)]
    out, new_rotors = moved(total, dt / 6)
    out.attitude = rotation.nearest_rotation(out.attitude)
    out.rotors = new_rotors
    return out
