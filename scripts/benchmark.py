"""Every number in the README.

    python3 scripts/benchmark.py tracking      a figure eight at rising speeds
    python3 scripts/benchmark.py recovery      starting at any attitude, even upside down
    python3 scripts/benchmark.py disturbance   steady wind with gusts, and a heavier craft than the controller assumes
    python3 scripts/benchmark.py saturation    asking for more than the rotors can give
    python3 scripts/benchmark.py planning      minimum acceleration, jerk and snap through the same waypoints
    python3 scripts/benchmark.py all
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from quadrotor import control, flatness, mixer, model, rotation, simulate, trajectory  # noqa: E402
from quadrotor.wind import Wind  # noqa: E402

PARAMS = model.Params()
CONTROLLERS = {
    "Cascaded PID (Euler angles)": lambda p: control.CascadedPID(p),
    "Geometric, no feed-forward": lambda p: control.Geometric(p, feedforward=False),
    "Geometric + flatness feed-forward": lambda p: control.Geometric(p),
    "Geometric + feed-forward + force observer": lambda p: control.Geometric(p, disturbance=True),
    "Geometric, tilt first": lambda p: control.Geometric(p, tilt_first=True),
}
COURSE = np.array([[0, 0, 1], [4, 0, 2.5], [6, 4, 3], [3, 7, 2], [-1, 6, 1.5], [-3, 2, 3], [0, 0, 1]], float)


def start_on(reference_fn, params=PARAMS):
    """The craft starts exactly on the reference: position, velocity, attitude, body rates and rotor thrusts."""
    ref = reference_fn(0.0)
    rotors = np.linalg.solve(params.allocation(), np.concatenate([[ref.thrust or params.mass * model.GRAVITY], np.zeros(3)]))
    return model.State(ref.position.copy(), ref.velocity.copy(), ref.attitude.copy(), ref.rate.copy(), rotors)


def tracking():
    rows = []
    for speed in (2, 4, 6, 8):
        path = trajectory.FigureEight(4.0, speed)
        reference = lambda t, path=path: flatness.reference(PARAMS, path, t)                     # noqa: E731
        peak = max(np.linalg.norm(path.at(t, 2)) for t in np.linspace(0, path.duration, 400))
        row = {"peak_speed": speed, "peak_acceleration": float(peak)}
        for name in list(CONTROLLERS)[:3]:
            flight = simulate.fly(PARAMS, CONTROLLERS[name](PARAMS), reference, path.duration, start=start_on(reference))
            row[name] = {"rmse": flight.rmse(after=1.0), "max_tilt_error_deg": float(np.degrees(flight.tilt_error.max())),
                         "max_attitude_error_deg": float(np.degrees(flight.attitude_error.max())), "crashed": flight.crashed,
                         "share_of_time_rotors_short": float(np.mean(flight.rotors.max(1) > PARAMS.max_thrust))}
        rows.append(row)
        print(f"{speed} m/s (peak acceleration {peak:.1f} m/s^2): " + ", ".join(f"{n} {row[n]['rmse'] * 100:.1f} cm" for n in list(CONTROLLERS)[:3]), flush=True)
    return rows


def random_attitude(rng, low, high):
    """A random attitude whose body z axis is tilted between low and high radians from straight up."""
    while True:
        axis = rng.normal(size=3)
        R = rotation.exp(axis / np.linalg.norm(axis) * rng.uniform(0, np.pi))
        tilt = np.arccos(np.clip(R[2, 2], -1, 1))
        if low <= tilt < high:
            return R


def recovery(runs=40):
    bins = [(0, 45), (45, 90), (90, 135), (135, 180)]
    names = ["Cascaded PID (Euler angles)", "Geometric + flatness feed-forward", "Geometric, tilt first"]
    out = {name: [] for name in names}
    target = np.array([0.0, 0.0, 20.0])
    for low, high in bins:
        rng = np.random.default_rng(low)
        starts = [model.State(target.copy(), rng.normal(0, 1, 3), random_attitude(rng, np.radians(low), np.radians(high)), rng.normal(0, 2, 3), np.full(4, PARAMS.hover_thrust()))
                  for _ in range(runs)]
        for name in names:
            ok, drops = 0, []
            for s in starts:
                flight = simulate.fly(PARAMS, CONTROLLERS[name](PARAMS), lambda t: flatness.hover(target), 5.0, start=s, floor=0.0)
                last = flight.t >= 4.0
                settled = (not flight.crashed and np.all(np.linalg.norm(flight.position[last] - target, axis=1) < 1.0)
                           and np.all(flight.tilt_error[last] < np.radians(10)))           # upright and in place; heading may still be turning
                ok += settled
                drops.append(float(target[2] - flight.position[:, 2].min()))
            out[name].append({"tilt_deg": [low, high], "recovered": ok / runs, "median_height_lost": float(np.median(drops))})
            print(f"tilt {low}-{high} deg, {name}: {100 * ok / runs:.0f}% recovered, median height lost {np.median(drops):.1f} m", flush=True)
    return out


def disturbance(seeds=10):
    path = trajectory.FigureEight(4.0, 3.0)
    reference = lambda t: flatness.reference(PARAMS, path, t)                                    # noqa: E731
    cases = {"Steady 6 m/s wind with 2 m/s gusts": (PARAMS, dict(steady=(6.0, 0.0, 0.0), gust=2.0)),
             "20% heavier than the controller thinks": (dataclasses.replace(PARAMS, mass=1.2 * PARAMS.mass), dict())}
    out = {}
    for case, (actual, wind) in cases.items():
        out[case] = {}
        for name in ("Cascaded PID (Euler angles)", "Geometric + flatness feed-forward", "Geometric + feed-forward + force observer"):
            errors = [simulate.fly(actual, CONTROLLERS[name](PARAMS), reference, path.duration, start=start_on(reference), wind=Wind(seed=seed, **wind)).rmse(after=2.0)
                      for seed in range(seeds if wind.get("gust") else 1)]
            out[case][name] = float(np.mean(errors))
            print(f"{case}, {name}: {100 * np.mean(errors):.1f} cm", flush=True)
    return out


def saturation():
    """Jump 6 m sideways while turning 180 degrees in yaw: far more than the rotors can give at once."""
    out = {}
    target = np.array([6.0, 0.0, 3.0])
    reference = lambda t: flatness.hover(target if t > 0.0 else np.array([0, 0, 3.0]), yaw=np.pi * 0.999)     # noqa: E731
    for name, mix in (("Clip each rotor", mixer.clip), ("Roll and pitch first, then thrust, then yaw", mixer.prioritised)):
        flight = simulate.fly(PARAMS, control.Geometric(PARAMS, feedforward=False), reference, 6.0, start=model.State(position=np.array([0, 0, 3.0])), mix=mix, floor=0.0)
        settled = np.flatnonzero(np.linalg.norm(flight.position - target, axis=1) > 0.1)
        out[name] = {"crashed": flight.crashed, "height_lost": float(3.0 - flight.position[:, 2].min()),
                     "time_to_10cm": float(flight.t[settled[-1]]) if len(settled) and not flight.crashed else None,
                     "peak_rotor_demand": float(flight.rotors.max())}
        print(name, out[name], flush=True)
    return out


def planning(total=12.0):
    out = {}
    plans = {"Minimum acceleration": (2, trajectory.proportional_times(COURSE, total)),
             "Minimum jerk": (3, trajectory.proportional_times(COURSE, total)),
             "Minimum snap": (4, trajectory.proportional_times(COURSE, total)),
             "Minimum snap, times optimised": (4, trajectory.optimise_times(COURSE, total))}
    for name, (order, durations) in plans.items():
        path = trajectory.plan(COURSE, durations, order)
        reference = simulate.follow(PARAMS, path)
        row = {"snap_integral": path.cost(4), "durations": durations.tolist()}
        for controller in ("Geometric, no feed-forward", "Geometric + flatness feed-forward"):
            flight = simulate.fly(PARAMS, CONTROLLERS[controller](PARAMS), reference, total, start=start_on(reference))
            row[controller] = flight.rmse()
            if controller.endswith("feed-forward"):
                row["peak_rotor_demand"] = float(flight.rotors.max())
                row["peak_body_rate_deg"] = float(np.degrees(np.abs(flight.rates).max()))
        out[name] = row
        print(name, {k: v for k, v in row.items() if k != "durations"}, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("tracking", "recovery", "disturbance", "saturation", "planning", "all"))
    arguments = parser.parse_args()
    jobs = {"tracking": tracking, "recovery": recovery, "disturbance": disturbance, "saturation": saturation, "planning": planning}
    (ROOT / "results").mkdir(exist_ok=True)
    for name in (jobs if arguments.what == "all" else [arguments.what]):
        begin = time.time()
        result = jobs[name]()
        (ROOT / f"results/{name}.json").write_text(json.dumps(result, indent=1) + "\n")
        print(f"[{name}: {time.time() - begin:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
