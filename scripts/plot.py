"""The figure in the README.

    python3 scripts/plot.py        (after scripts/benchmark.py recovery)
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark import CONTROLLERS, PARAMS, start_on  # noqa: E402
from quadrotor import control, flatness, mixer, model, simulate, trajectory  # noqa: E402

COLOURS = {"Cascaded PID (Euler angles)": "#d93025", "Geometric, no feed-forward": "#e8710a", "Geometric + flatness feed-forward": "#1a73e8"}
BAR_COLOURS = {**COLOURS, "Geometric, tilt first": "#188038"}


def main():
    figure, (eight, bars, jump) = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    path = trajectory.FigureEight(4.0, 8.0, laps=1)
    reference = lambda t: flatness.reference(PARAMS, path, t)                                  # noqa: E731
    times = np.linspace(0, path.duration, 600)
    track = np.array([path.at(t) for t in times])
    eight.plot(track[:, 0], track[:, 1], color="black", lw=4, alpha=0.2, label="Reference, 8 m/s at the crossing")
    for name, colour in COLOURS.items():
        flight = simulate.fly(PARAMS, CONTROLLERS[name](PARAMS), reference, path.duration, start=start_on(reference))
        eight.plot(flight.position[:, 0], flight.position[:, 1], color=colour, lw=1.3, label=name)
    eight.set_aspect("equal")
    eight.set_xlabel("x (m)")
    eight.set_ylabel("y (m)")
    eight.set_title("Figure eight at 8 m/s, one lap")
    eight.set_ylim(-3.6, 4.2)
    eight.legend(fontsize=7.5, loc="upper center", ncol=2)

    recovery = json.loads((ROOT / "results/recovery.json").read_text())
    width = 0.27
    for k, (name, rows) in enumerate(recovery.items()):
        x = np.arange(len(rows)) + (k - 1) * width
        bars.bar(x, [100 * r["recovered"] for r in rows], width, color=BAR_COLOURS[name], label=name)
    bars.set_xticks(range(len(rows)), [f"{r['tilt_deg'][0]}-{r['tilt_deg'][1]}°" for r in rows])
    bars.set_xlabel("starting tilt from upright")
    bars.set_ylabel("upright and within 1 m after 4 s (%)")
    bars.set_ylim(0, 130)
    bars.set_yticks(range(0, 101, 20))
    bars.set_title("Recovery from any attitude, 40 starts per band")
    bars.legend(fontsize=7.5, loc="upper center", ncol=2)

    target = np.array([6.0, 0.0, 3.0])
    jump_reference = lambda t: flatness.hover(target, yaw=np.pi * 0.999)                       # noqa: E731
    for label, mix, colour in (("Clip each rotor", mixer.clip, "#d93025"), ("Roll and pitch first", mixer.prioritised, "#1a73e8")):
        flight = simulate.fly(PARAMS, control.Geometric(PARAMS, feedforward=False), jump_reference, 6.0, start=model.State(position=np.array([0, 0, 3.0])), mix=mix, floor=0.0)
        jump.plot(flight.t, flight.position[:, 2], color=colour, label=f"{label}: height")
        jump.plot(flight.t, flight.position[:, 0], color=colour, ls="--", label=f"{label}: x")
    jump.axhline(0, color="black", lw=0.8)
    jump.set_xlabel("time (s)")
    jump.set_ylabel("m")
    jump.set_title("6 m jump and 180° turn at once")
    jump.legend(fontsize=7.5)
    figure.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    figure.savefig(ROOT / "docs/overview.png", dpi=130, bbox_inches="tight", metadata={"Software": None})
    print("wrote docs/overview.png")


if __name__ == "__main__":
    main()
