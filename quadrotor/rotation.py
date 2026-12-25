"""Rotation matrices and the maps between them and vectors."""

from __future__ import annotations

import numpy as np


def hat(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def vee(M):
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


def exp(w):
    angle = np.linalg.norm(w)
    if angle < 1e-10:
        return np.eye(3) + hat(w)
    K = hat(w / angle)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def euler(roll, pitch, yaw):
    """Body to world for z-y-x angles (yaw, then pitch, then roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def to_euler(R):
    """(roll, pitch, yaw) of R; pitch in [-pi/2, pi/2]."""
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def nearest_rotation(M):
    """The rotation closest to M, to undo the drift numerical integration adds."""
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def angle_between(A, B):
    return float(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))
