"""Differential flatness: from a path's position derivatives to the attitude, body rates and thrust that fly it
(Mellinger and Kumar, 2011), including the linear air drag of the model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import E3, GRAVITY


@dataclass
class Reference:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    attitude: np.ndarray
    rate: np.ndarray                 # body angular velocity
    rate_dot: np.ndarray
    thrust: float
    yaw: float


def attitude_and_thrust(params, velocity, acceleration, yaw):
    force = params.mass * (acceleration + GRAVITY * E3) + params.drag * velocity
    thrust = float(np.linalg.norm(force))
    z = force / thrust
    y = np.cross(z, [np.cos(yaw), np.sin(yaw), 0.0])
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z]), thrust


def body_rate(params, velocity, acceleration, jerk, yaw, yaw_rate):
    R, thrust = attitude_and_thrust(params, velocity, acceleration, yaw)
    force_rate = params.mass * jerk + params.drag * acceleration
    h = (force_rate - (R[:, 2] @ force_rate) * R[:, 2]) / thrust
    x, y = -h @ R[:, 1], h @ R[:, 0]
    # The rate about the thrust axis, worked out for this file's yaw convention (y_b = z_b x x_c, normalised):
    # w_z = (w_x (x_c . z_b) + yaw_rate (y_c . y_b)) / |z_b x x_c|. The often quoted yaw_rate (z_w . z_b) only
    # holds for a different convention, and is wrong here whenever the craft is tilted.
    x_c, y_c = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    z = (x * (x_c @ R[:, 2]) + yaw_rate * (y_c @ R[:, 1])) / np.linalg.norm(np.cross(R[:, 2], x_c))
    return np.array([x, y, z])


def reference(params, trajectory, t, h=1e-4):
    p, v, a, j = (trajectory.at(t, d) for d in range(4))
    R, thrust = attitude_and_thrust(params, v, a, trajectory.yaw)
    rate = body_rate(params, v, a, j, trajectory.yaw, 0.0)
    ahead = body_rate(params, trajectory.at(t + h, 1), trajectory.at(t + h, 2), trajectory.at(t + h, 3), trajectory.yaw, 0.0)
    behind = body_rate(params, trajectory.at(t - h, 1), trajectory.at(t - h, 2), trajectory.at(t - h, 3), trajectory.yaw, 0.0)
    return Reference(p, v, a, R, rate, (ahead - behind) / (2 * h), thrust, trajectory.yaw)


def hover(position, yaw=0.0, mass=None):
    return Reference(np.asarray(position, float), np.zeros(3), np.zeros(3), np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]]),
                     np.zeros(3), np.zeros(3), 0.0, yaw)
