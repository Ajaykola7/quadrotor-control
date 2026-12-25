# quadrotor-control

A quadrotor simulated as a rigid body (rotor lag, thrust limits, air drag, gusty wind), flown by a geometric
controller on SE(3) with differential-flatness feed-forward, a force observer and a tilt-first attitude error, and
compared with the cascaded PID design most hobby autopilots use. Paths come from a minimum-snap planner, solved as a
quadratic program, with optimised time allocation.

![Fast figure eight, recovery from any attitude, and a manoeuvre beyond the rotors' limits](docs/overview.png)

## Results

The craft: 1.5 kg, 0.23 m arms, four rotors of up to 8 N each (thrust to weight about 2.2) that follow their command
with a 20 ms lag. Controllers run at 500 Hz, the physics at 1 kHz (fourth-order Runge-Kutta). The controllers see
the true state; there is no sensor noise or estimator here.

### Tracking a figure eight

Two laps of a 8 m by 4 m figure eight, starting on the path. Position error (RMS, after the first second) and the
largest tilt error:

| Peak speed | Peak acceleration | Cascaded PID | Geometric, no feed-forward | Geometric + flatness feed-forward |
|---|---|---|---|---|
| 2 m/s | 1.1 m/s² | 0.6 cm, 0.4° | 0.6 cm, 0.4° | **0.0 cm**, 0.0° |
| 4 m/s | 4.2 m/s² | 4.4 cm, 3.1° | 4.2 cm, 3.1° | **0.1 cm**, 0.0° |
| 6 m/s | 9.6 m/s² | 14.7 cm, 9.8° | 11.8 cm, 9.9° | **0.5 cm**, 0.5° |
| 8 m/s | 17.0 m/s² | 171.5 cm, 92.8° | 29.5 cm, 18.8° | **5.0 cm**, 30.1° |

Feed-forward is what makes the difference: flatness turns the path's acceleration, jerk and snap into the attitude,
body rates and angular accelerations needed to fly it, so the feedback only has to correct small errors. At 8 m/s
the path needs 93% of all four rotors' thrust at its peak (drag included), and some rotor is asked for more than it has 99% of the
time. The mixer gives up heading first (below), so the feed-forward controller's heading drifts by up to 131°, while
its position stays within 5 cm. The PID, whose small-angle design caps tilt at 45°, cannot follow at all.

### Recovery from any attitude

Hovering at 20 m, the craft is thrown into a random attitude with random body rates (2 rad/s per axis) and velocity
(1 m/s per axis). Recovered means upright (tilt under 10°) and within 1 m of the hover point for the whole fifth
second. 40 starts per band:

| Starting tilt | Cascaded PID | Geometric (Lee et al.) | Geometric, tilt first |
|---|---|---|---|
| 0-45° | 85% | 95% | **100%** |
| 45-90° | 48% | 78% | **92%** |
| 90-135° | 32% | 90% | **100%** |
| 135-180° (nearly upside down) | 30% | 82% | **100%** |

The PID works with Euler angles, which break down near 90° of pitch and have no sensible meaning upside down. The
geometric controller measures attitude error on the rotation group itself and recovers from most starts, but its
single error vector mixes tilt with heading and shrinks with the sine of the whole error angle. When the craft starts
spinning about its thrust axis (which the rotors can barely slow: per newton, their yaw torque is a tenth of their
roll torque), the tilt commands flip with each half turn of heading error and it tumbles. Splitting the error into tilt
first, then heading (Brescianini and D'Andrea, 2018) removes that: tilt is corrected by its full angle at full gain,
heading more gently. Median height lost on the way: 0.1 m from small tilts, 2.8 m from nearly upside down.

### Wind and a wrong mass

The figure eight at 3 m/s. Position error (RMS), mean of 10 wind seeds:

| | Cascaded PID | Geometric + feed-forward | + force observer |
|---|---|---|---|
| Steady 6 m/s wind with 2 m/s gusts | 8.1 cm | 12.3 cm | **1.5 cm** |
| Craft 20% heavier than the controller thinks | 13.7 cm | 22.1 cm | **0.9 cm** |

The plain geometric controller has no integral action, so a steady push leaves a steady error; here it does worse
than the PID, whose integral term removes some of it. The observer compares the measured velocity with what the
commanded thrust and known drag should produce, and attributes the difference to an outside force, which the
controller then cancels. It removes both kinds of error without knowing which one it is facing.

### Asking for more than the rotors can give

A 6 m sideways jump and a 180° turn commanded at the same instant. The controller asks for up to 166 N from one rotor
that can give 8 N:

| Mixer | Result | Height lost | Within 10 cm after |
|---|---|---|---|
| Clip each rotor to its limits | **crashes** | 3.0 m (all of it) | - |
| Roll and pitch first, then thrust, then yaw | flies | 0.5 m | 2.6 s |

Clipping each rotor on its own changes every torque at once, and the craft loses its roll and pitch control in the
struggle over heading. The prioritising mixer keeps the roll and pitch torques (shrinking both together if needed),
fits the collective thrust into what remains, and gives heading whatever is left.

### Planning: minimum acceleration, jerk or snap

The same seven waypoints (a 3-D loop) in 12 s, with the same time per segment unless optimised:

| Path | Integral of squared snap | Peak body rate | Peak rotor command | Error, no feed-forward | Error, with feed-forward |
|---|---|---|---|---|---|
| Minimum acceleration | 3,422 | 61°/s | 5.16 N | 2.9 cm | 0.33 cm |
| Minimum jerk | 1,629 | 43°/s | 4.87 N | 2.9 cm | 0.33 cm |
| Minimum snap | 1,108 | 50°/s | 4.72 N | 3.8 cm | 0.36 cm |
| Minimum snap, times optimised | **128** | **18°/s** | **4.37 N** | **2.3 cm** | **0.22 cm** |

Minimum snap has the least snap for the same segment times, as it must, though not the lowest peak body rate: minimum
jerk is lower there on this course. What matters far more is how the time is shared between segments: moving time
from short segments to long ones, with the same 12 s in total, cuts the snap 8.6 times and the peak body rate 2.7
times.

## How it works

| Part | File | What it does |
|---|---|---|
| Rigid body | [`quadrotor/model.py`](quadrotor/model.py) | Rotor thrusts to total thrust and torques (X layout, alternate spin directions), first-order rotor lag, thrust limits, linear drag against the air (wind included), Euler's equations; fourth-order Runge-Kutta with the attitude projected back onto the rotation group each step |
| Minimum-snap planner | [`quadrotor/trajectory.py`](quadrotor/trajectory.py) | 7th-degree polynomial per segment and axis, an equality-constrained QP solved through its KKT system, every segment on its own 0 to 1 time scale for good conditioning; gradient descent on segment times with the total fixed |
| Differential flatness | [`quadrotor/flatness.py`](quadrotor/flatness.py) | From position derivatives (with drag) to attitude, thrust and body rates; body angular acceleration by central differences |
| Controllers | [`quadrotor/control.py`](quadrotor/control.py) | Geometric tracking control (Lee, Leok and McClamroch, 2010) with optional feed-forward, a second-order force observer and the tilt-first error; the cascaded PID |
| Mixers | [`quadrotor/mixer.py`](quadrotor/mixer.py) | Clip, or prioritise roll and pitch, then thrust, then yaw |
| Wind | [`quadrotor/wind.py`](quadrotor/wind.py) | Steady wind plus first-order Gauss-Markov gusts |

Two details the tests caught:

- The minimum-snap solution keeps the 5th and 6th derivatives continuous at the waypoints even though only the first
  four are asked for, which is what optimality predicts. The test checks this, so a planner that only satisfies its
  constraints would fail it.
- The body rate about the thrust axis is often quoted as yaw rate times the vertical part of the thrust axis. That
  holds for a different heading convention, not the one used here (and in many implementations), where it is wrong
  whenever the craft is tilted. The formula in `flatness.py` is derived for this convention, and a test compares all
  three body rates against finite differences of the attitude, with the heading turning.

## Limits

- **Perfect state knowledge.** The controllers see the true position, velocity, attitude and body rates. A real
  craft estimates them from noisy sensors (see the `gnss-imu-fusion` project for that part), and the gains here would
  need to come down.
- **A simple aerodynamic model**: linear drag, no blade flapping, no ground effect, no rotor-to-rotor interaction, and
  rotor thrust is commanded directly rather than through motor speed and voltage.
- **The PID is a fair version of a common design**, with the same position gains as the geometric controller, an
  integral term and a 45° tilt limit, but production autopilots add much more (quaternion attitude control, rate
  loops, feed-forward), and would do better than this one.
- The gains were chosen once by hand (position natural frequency 3 rad/s, attitude 15 rad/s, heading 5 rad/s) and
  not tuned on the results.

## Run it

Python 3.9 or later. No data needed.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 scripts/benchmark.py all        # about 15 minutes; or one of: tracking recovery disturbance saturation planning
python3 scripts/plot.py
```

Results are written to `results/`, the figure to `docs/`.

## Tests

21 tests: rotations; free fall, still hover, rotor torques as cross products, motor lag and limits; angular momentum
kept while tumbling; minimum-snap waypoints, rest at both ends, continuity up to the 6th derivative, the exact snap
integral and time allocation; figure-eight derivatives; flatness attitude and body rates against finite differences,
also while turning; tracking a path, recovery from upside down and from a fast spin; the tilt-and-heading split; the
observer against steady wind, and not mistaking its own drag for wind; the PID; both mixers; gust statistics.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE).
