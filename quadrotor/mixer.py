"""From total thrust and torques to the four rotor thrusts, when the rotors cannot give everything asked."""

from __future__ import annotations

import numpy as np


def clip(params, thrust, torque):
    """Solve exactly, then clip each rotor to its limits. Simple, but clipping one rotor changes every torque."""
    rotors = np.linalg.solve(params.allocation(), np.concatenate([[thrust], torque]))
    return np.clip(rotors, params.min_thrust, params.max_thrust)


def prioritised(params, thrust, torque):
    """Keep roll and pitch torques first (they keep the craft upright), then total thrust, then yaw.

    1. Roll and pitch torques alone need a spread of rotor thrusts; if the spread is wider than the rotors' range,
       both torques shrink together.
    2. The collective thrust moves the whole set up or down to fit inside the limits, as close as it can to the
       thrust asked for.
    3. Yaw gets whatever room is left.
    """
    inverse = np.linalg.inv(params.allocation())
    low, high = params.min_thrust, params.max_thrust
    tilt = inverse[:, 1:3] @ torque[:2]
    spread = tilt.max() - tilt.min()
    if spread > high - low:
        tilt *= (high - low) / spread
    collective = np.clip(thrust / 4, low - tilt.min(), high - tilt.max())
    rotors = collective + tilt
    yaw = inverse[:, 3] * torque[2]
    room = [((high - r) / y if y > 0 else (low - r) / y) for r, y in zip(rotors, yaw) if abs(y) > 1e-12]
    scale = min([1.0] + room)
    return np.clip(rotors + max(scale, 0.0) * yaw, low, high)
