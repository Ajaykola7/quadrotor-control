"""Controllers: each takes the measured state and a reference, and returns total thrust and body torques."""

from __future__ import annotations

import numpy as np

from . import rotation
from .model import E3, GRAVITY


class Geometric:
    """Tracking control on SE(3) (Lee, Leok and McClamroch, 2010). Attitude errors are measured on the rotation group
    itself, with no angles, so it works for any attitude except exactly upside down from the target, where it still
    turns the right way after the smallest disturbance.

    feedforward: use the reference's body rates and their derivative (from flatness). disturbance: estimate the
    outside force (wind, a wrong mass) with an observer and cancel it.

    tilt_first: split the attitude error into tilt (where the thrust points) and heading, as Brescianini and
    D'Andrea (2018) do. The plain error vector mixes the two and shrinks like the sine of the whole error angle, so a
    craft spinning about its thrust axis keeps getting tilt commands that flip sign each half turn. Split, the tilt is
    corrected by its full angle at full gain, and the heading, which the rotors can barely turn anyway, more gently.
    """

    def __init__(self, params, feedforward=True, disturbance=False, tilt_first=False, position_frequency=3.0, attitude_frequency=15.0,
                 heading_frequency=5.0, damping=0.9):
        m, J = params.mass, params.J
        self.params, self.feedforward, self.disturbance, self.tilt_first = params, feedforward, disturbance, tilt_first
        self.kx, self.kv = m * position_frequency ** 2, 2 * damping * m * position_frequency
        self.kR, self.kw = J * attitude_frequency ** 2, J * 2 * 0.8 * attitude_frequency
        self.k_heading = J[2, 2] * heading_frequency ** 2
        self.observer_gain = 8.0                                               # 1/s: how fast the force estimate follows
        self.estimated_velocity, self.outside_force, self.last_thrust = None, np.zeros(3), None

    def observe(self, s, dt):
        """Compare the measured velocity with what the commanded thrust and known drag would give; the difference is
        an outside force. (Second-order observer on velocity.)"""
        p = self.params
        if self.estimated_velocity is None or self.last_thrust is None:
            self.estimated_velocity = s.velocity.copy()
            return
        predicted = (self.last_thrust * s.attitude @ E3 - p.mass * GRAVITY * E3 - p.drag * s.velocity + self.outside_force) / p.mass
        error = s.velocity - self.estimated_velocity
        self.estimated_velocity += dt * (predicted + 2 * self.observer_gain * error)
        self.outside_force += dt * p.mass * self.observer_gain ** 2 * error

    def __call__(self, s, ref, dt):
        p = self.params
        if self.disturbance:
            self.observe(s, dt)
        wanted = (-self.kx * (s.position - ref.position) - self.kv * (s.velocity - ref.velocity)
                  + p.mass * (ref.acceleration + GRAVITY * E3) + p.drag * ref.velocity - self.outside_force)
        thrust = float(wanted @ s.attitude @ E3)
        b3 = wanted / np.linalg.norm(wanted)
        b2 = np.cross(b3, [np.cos(ref.yaw), np.sin(ref.yaw), 0.0])
        b2 /= np.linalg.norm(b2)
        Rd = np.column_stack([np.cross(b2, b3), b2, b3])
        R, w = s.attitude, s.rate
        wd, wd_dot = (ref.rate, ref.rate_dot) if self.feedforward else (np.zeros(3), np.zeros(3))
        relative = R.T @ Rd
        ew = w - relative @ wd
        J = p.J
        if self.tilt_first:
            tilt, heading = tilt_and_heading(R, Rd)
            correction = np.concatenate([self.kR[:2, :2] @ tilt[:2], [self.k_heading * heading]])
        else:
            correction = -self.kR @ (0.5 * rotation.vee(Rd.T @ R - R.T @ Rd))
        torque = correction - self.kw @ ew + np.cross(w, J @ w) - J @ (rotation.hat(w) @ relative @ wd - relative @ wd_dot)
        self.last_thrust = max(thrust, 0.0)
        return max(thrust, 0.0), torque


def tilt_and_heading(R, Rd):
    """The rotation still needed, split in two: tilting the thrust axis onto the desired one by the shortest way
    (a body-frame rotation vector with no z part), then turning about the thrust axis (an angle in (-pi, pi])."""
    b3, b3d = R[:, 2], Rd[:, 2]
    axis = np.cross(b3, b3d)
    sine, cosine = np.linalg.norm(axis), float(b3 @ b3d)
    angle = np.arctan2(sine, cosine)
    if sine < 1e-9:
        axis = R[:, 0] if cosine < 0 else np.zeros(3)                         # exactly upside down: any level axis will do
    else:
        axis = axis / sine
    tilted = rotation.exp(axis * angle) @ R
    E = tilted.T @ Rd
    body = R.T @ (axis * angle)                                                # level in the body: axis is at right angles to b3
    return np.array([body[0], body[1], 0.0]), float(np.arctan2(E[1, 0], E[0, 0]))


class CascadedPID:
    """The classic small-angle design: a position PID asks for roll and pitch angles, an attitude PID on Euler angles
    produces torques. Tilt is limited to 45 degrees, as in common autopilots."""

    def __init__(self, params, position_frequency=3.0, attitude_frequency=15.0, damping=0.9, max_tilt=np.radians(45)):
        self.params, self.max_tilt = params, max_tilt
        self.kp, self.kd, self.ki = position_frequency ** 2, 2 * damping * position_frequency, 0.5
        self.ka, self.kr = attitude_frequency ** 2, 2 * 0.8 * attitude_frequency
        self.integral = np.zeros(3)

    def __call__(self, s, ref, dt):
        p = self.params
        error = ref.position - s.position
        self.integral = np.clip(self.integral + error * dt, -2, 2)
        a = ref.acceleration + self.kp * error + self.kd * (ref.velocity - s.velocity) + self.ki * self.integral + p.drag * ref.velocity / p.mass
        yaw = ref.yaw
        roll = np.clip((a[0] * np.sin(yaw) - a[1] * np.cos(yaw)) / GRAVITY, -self.max_tilt, self.max_tilt)
        pitch = np.clip((a[0] * np.cos(yaw) + a[1] * np.sin(yaw)) / GRAVITY, -self.max_tilt, self.max_tilt)
        now = rotation.to_euler(s.attitude)
        thrust = p.mass * (GRAVITY + a[2]) / max(np.cos(now[0]) * np.cos(now[1]), 0.3)
        angle_error = (np.array([roll, pitch, yaw]) - now + np.pi) % (2 * np.pi) - np.pi
        torque = p.J @ (self.ka * angle_error - self.kr * s.rate)
        return max(thrust, 0.0), torque
