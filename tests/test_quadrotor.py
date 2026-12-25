import dataclasses
import unittest

import numpy as np

from quadrotor import control, flatness, mixer, model, rotation, simulate, trajectory
from quadrotor.wind import Wind

P = model.Params()
WAYPOINTS = np.array([[0, 0, 1], [3, 0, 2], [3, 4, 2], [0, 4, 1], [0, 0, 1]], float)


def coast(params, state, seconds, command, dt=0.001):
    for _ in range(int(round(seconds / dt))):
        state = model.step(params, state, command, np.zeros(3), dt)
    return state


class Rotations(unittest.TestCase):
    def test_round_trips(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            w = rng.normal(0, 1, 3)
            np.testing.assert_allclose(rotation.vee(rotation.hat(w)), w)
            R = rotation.exp(w)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
            angles = rng.uniform([-3, -1.5, -3], [3, 1.5, 3])
            np.testing.assert_allclose(rotation.to_euler(rotation.euler(*angles)), angles, atol=1e-9)
        noisy = rotation.exp([0.3, -0.2, 1.0]) + 1e-3 * rng.normal(size=(3, 3))
        fixed = rotation.nearest_rotation(noisy)
        np.testing.assert_allclose(fixed @ fixed.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(rotation.angle_between(np.eye(3), rotation.exp([0, 0, 0.7])), 0.7)


class Body(unittest.TestCase):
    def test_free_fall(self):
        still = dataclasses.replace(P, drag=0.0)
        s = coast(still, model.State(rotors=np.zeros(4)), 1.0, np.zeros(4))
        np.testing.assert_allclose(s.position, [0, 0, -model.GRAVITY / 2], atol=1e-9)

    def test_hover_is_still(self):
        s = coast(P, model.State(rotors=np.full(4, P.hover_thrust())), 2.0, np.full(4, P.hover_thrust()))
        np.testing.assert_allclose(s.position, 0, atol=1e-9)
        np.testing.assert_allclose(s.attitude, np.eye(3), atol=1e-9)

    def test_rotor_torques_are_cross_products(self):
        d = P.arm / np.sqrt(2)
        for column, (x, y) in zip(P.allocation().T, [(d, d), (d, -d), (-d, -d), (-d, d)]):
            np.testing.assert_allclose(column[1:3], np.cross([x, y, 0], [0, 0, 1])[:2])

    def test_motor_lag(self):
        s = coast(P, model.State(rotors=np.zeros(4)), P.motor_time, np.full(4, 4.0))
        np.testing.assert_allclose(s.rotors, 4 * (1 - np.exp(-1)), rtol=1e-3)
        s = coast(P, model.State(rotors=np.zeros(4)), 0.2, np.full(4, 50.0))
        self.assertLessEqual(s.rotors.max(), P.max_thrust + 1e-9)               # commands beyond the limit are cut

    def test_spinning_keeps_its_angular_momentum(self):
        """No torque: the angular momentum, seen from the world, stays the same even while the body tumbles."""
        lopsided = dataclasses.replace(P, inertia=(0.02, 0.035, 0.05))
        s = model.State(rate=np.array([3.0, 0.2, -1.0]), rotors=np.zeros(4))
        before = s.attitude @ lopsided.J @ s.rate
        s = coast(lopsided, s, 2.0, np.zeros(4))
        np.testing.assert_allclose(s.attitude @ lopsided.J @ s.rate, before, atol=1e-8)


class Paths(unittest.TestCase):
    def test_minimum_snap(self):
        durations = trajectory.proportional_times(WAYPOINTS, 10.0)
        path = trajectory.plan(WAYPOINTS, durations)
        ends = np.concatenate([[0], np.cumsum(durations)])
        for i, t in enumerate(ends):
            np.testing.assert_allclose(path.at(t), WAYPOINTS[i], atol=1e-9)
        for d in (1, 2, 3):
            np.testing.assert_allclose(path.at(0, d), 0, atol=1e-9)
            np.testing.assert_allclose(path.at(10.0, d), 0, atol=1e-9)
        for t in ends[1:-1]:
            for d in range(1, 7):                                               # 5 and 6 are not asked for: optimality gives them
                np.testing.assert_allclose(path.at(t - 1e-9, d), path.at(t + 1e-9, d), atol=1e-4 * max(1, np.abs(path.at(t, d)).max()))
        self.assertAlmostEqual(trajectory.snap_cost(WAYPOINTS, durations), path.cost(4), delta=1e-3 * path.cost(4))
        jerk = trajectory.plan(WAYPOINTS, durations, order=3)
        self.assertLess(path.cost(4), jerk.cost(4))                             # it is the least-snap path

    def test_time_allocation(self):
        durations = trajectory.proportional_times(WAYPOINTS, 10.0)
        better = trajectory.optimise_times(WAYPOINTS, 10.0)
        self.assertAlmostEqual(better.sum(), 10.0)
        self.assertLess(trajectory.snap_cost(WAYPOINTS, better), 0.7 * trajectory.snap_cost(WAYPOINTS, durations))

    def test_figure_eight_derivatives(self):
        path, h = trajectory.FigureEight(3.0, 5.0), 1e-5
        for d in range(4):
            np.testing.assert_allclose((path.at(1.3 + h, d) - path.at(1.3 - h, d)) / (2 * h), path.at(1.3, d + 1), rtol=1e-5, atol=1e-6)
        self.assertAlmostEqual(np.linalg.norm(path.at(0, 1)), 5.0)


class Flatness(unittest.TestCase):
    def test_attitude_and_rates(self):
        path = trajectory.FigureEight(3.0, 5.0)
        ref = flatness.reference(P, path, 0.8)
        force = P.mass * (ref.acceleration + model.GRAVITY * model.E3) + P.drag * ref.velocity
        np.testing.assert_allclose(ref.attitude[:, 2], force / np.linalg.norm(force), atol=1e-12)
        h = 1e-5
        ahead, behind = flatness.reference(P, path, 0.8 + h).attitude, flatness.reference(P, path, 0.8 - h).attitude
        np.testing.assert_allclose(rotation.vee(ref.attitude.T @ (ahead - behind) / (2 * h)), ref.rate, atol=1e-5)
        self.assertAlmostEqual(flatness.attitude_and_thrust(P, np.zeros(3), np.zeros(3), 0.0)[1], P.mass * model.GRAVITY)

    def test_rates_while_turning(self):
        """Tilted and turning at once: the rate about the thrust axis is where simple formulas go wrong."""
        path, h = trajectory.FigureEight(3.0, 5.0), 1e-5
        attitude = lambda t: flatness.attitude_and_thrust(P, path.at(t, 1), path.at(t, 2), 0.4 * t)[0]          # noqa: E731
        for t in (0.3, 1.7):
            rate = flatness.body_rate(P, path.at(t, 1), path.at(t, 2), path.at(t, 3), 0.4 * t, 0.4)
            np.testing.assert_allclose(rotation.vee(attitude(t).T @ (attitude(t + h) - attitude(t - h)) / (2 * h)), rate, atol=1e-6)


class Control(unittest.TestCase):
    def test_tracks_a_path_exactly_with_feedforward(self):
        path = trajectory.FigureEight(3.0, 4.0, laps=1)
        reference = lambda t: flatness.reference(P, path, t)                       # noqa: E731
        ref = reference(0.0)
        rotors = np.linalg.solve(P.allocation(), np.concatenate([[ref.thrust], np.zeros(3)]))
        start = model.State(ref.position.copy(), ref.velocity.copy(), ref.attitude.copy(), ref.rate.copy(), rotors)
        flight = simulate.fly(P, control.Geometric(P), reference, path.duration, start=start)
        self.assertLess(flight.rmse(), 0.01)

    def test_recovers_from_upside_down(self):
        start = model.State(np.array([0, 0, 20.0]), attitude=rotation.exp([np.radians(170), 0, 0]), rotors=np.full(4, P.hover_thrust()))
        flight = simulate.fly(P, control.Geometric(P), lambda t: flatness.hover([0, 0, 20.0]), 5.0, start=start)
        self.assertFalse(flight.crashed)
        self.assertLess(flight.attitude_error[-1], np.radians(2))
        self.assertLess(np.linalg.norm(flight.position[-1] - [0, 0, 20]), 0.2)

    def test_tilt_and_heading_split(self):
        R = rotation.exp([0.0, 0.0, 2.5]) @ rotation.exp([0.3, 0.0, 0.0])          # tilted 0.3 rad, heading off by 2.5 rad
        tilt, heading = control.tilt_and_heading(R, np.eye(3))
        self.assertAlmostEqual(np.linalg.norm(tilt), 0.3)
        self.assertAlmostEqual(heading, -2.5)
        small = rotation.exp([0.01, -0.02, 0.015])                                    # for small errors: the plain error, negated
        tilt, heading = control.tilt_and_heading(small, np.eye(3))
        np.testing.assert_allclose(np.concatenate([tilt[:2], [heading]]), -rotation.vee(0.5 * (small - small.T)), atol=5e-4)

    def test_spinning_start(self):
        """Tilted 70 degrees and spinning about the thrust axis at 3.5 rad/s, which the rotors can barely slow."""
        start = model.State(np.array([0, 0, 20.0]), attitude=rotation.exp([0, 0, 2.0]) @ rotation.exp([np.radians(70), 0, 0]),
                            rate=np.array([0.0, 1.0, -3.5]), rotors=np.full(4, P.hover_thrust()))
        flight = simulate.fly(P, control.Geometric(P, tilt_first=True), lambda t: flatness.hover([0, 0, 20.0]), 5.0, start=start)
        self.assertLess(flight.tilt_error[flight.t > 2.0].max(), np.radians(10))

    def test_observer_cancels_a_steady_wind(self):
        wind = Wind(steady=(5.0, -2.0, 0.0))
        controller = control.Geometric(P, disturbance=True)
        flight = simulate.fly(P, controller, lambda t: flatness.hover([0, 0, 2.0]), 8.0, wind=wind)
        self.assertLess(np.linalg.norm(flight.position[-1] - [0, 0, 2.0]), 0.01)
        np.testing.assert_allclose(controller.outside_force, P.drag * np.array([5.0, -2.0, 0.0]), atol=0.02)
        plain = simulate.fly(P, control.Geometric(P), lambda t: flatness.hover([0, 0, 2.0]), 8.0, wind=Wind(steady=(5.0, -2.0, 0.0)))
        self.assertGreater(np.linalg.norm(plain.position[-1] - [0, 0, 2.0]), 0.05)

    def test_observer_does_not_take_its_own_drag_for_wind(self):
        velocity = np.array([4.0, 0.0, 0.0])
        R, thrust = flatness.attitude_and_thrust(P, velocity, np.zeros(3), 0.0)
        cruise = lambda t: flatness.Reference(np.array([0, 0, 2.0]) + velocity * t, velocity, np.zeros(3), R, np.zeros(3), np.zeros(3), thrust, 0.0)   # noqa: E731
        controller = control.Geometric(P, disturbance=True)
        start = model.State(np.array([0, 0, 2.0]), velocity=velocity.copy(), attitude=R)
        simulate.fly(P, controller, cruise, 6.0, start=start)
        self.assertGreater(P.drag * 4.0, 0.2)                                         # the drag at this speed is far above the bound below
        self.assertLess(np.linalg.norm(controller.outside_force), 0.02)

    def test_pid_hovers(self):
        flight = simulate.fly(P, control.CascadedPID(P), lambda t: flatness.hover([0.5, -0.5, 2.0]), 8.0, start=model.State(position=np.array([0, 0, 2.0])))
        self.assertLess(np.linalg.norm(flight.position[-1] - [0.5, -0.5, 2.0]), 0.05)


class Mixing(unittest.TestCase):
    def test_exact_when_possible(self):
        torque = np.array([0.1, -0.2, 0.01])
        expected = np.linalg.solve(P.allocation(), np.concatenate([[16.0], torque]))
        np.testing.assert_allclose(mixer.prioritised(P, 16.0, torque), expected)
        np.testing.assert_allclose(mixer.clip(P, 16.0, torque), expected)

    def test_keeps_roll_and_pitch_when_short(self):
        rotors = mixer.prioritised(P, 30.0, np.array([3.0, 1.5, 0.5]))
        self.assertTrue(np.all(rotors >= P.min_thrust - 1e-12) and np.all(rotors <= P.max_thrust + 1e-12))
        _, roll, pitch, _ = P.allocation() @ rotors
        self.assertAlmostEqual(roll / pitch, 2.0)                                # direction kept, size cut
        rotors = mixer.prioritised(P, 20.0, np.array([0.2, 0.0, 2.0]))         # yaw gives way first
        _, roll, _, yaw = P.allocation() @ rotors
        self.assertAlmostEqual(roll, 0.2)
        self.assertLess(yaw, 2.0)


class Gusts(unittest.TestCase):
    def test_statistics(self):
        wind = Wind(steady=(3.0, 0.0, 0.0), gust=1.5, time_scale=0.5, seed=1)
        samples = np.array([wind(0.01) for _ in range(100000)])
        self.assertAlmostEqual(samples[:, 0].mean(), 3.0, delta=0.15)
        self.assertAlmostEqual(samples[:, 1].std(), 1.5, delta=0.15)


if __name__ == "__main__":
    unittest.main()
