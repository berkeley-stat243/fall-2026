"""Train the CartPole policies shown in the reinforcement learning section.

Run `python3 cartpole.py results` to save the policy weights, the three video
trajectories, and the held-out returns. Training uses only the standard library.
To turn a trajectory into a video, run, for example,
`python3 render_cartpole.py results/round_1.csv round_1.mp4 --title "After one update"`.

The simulator uses the CartPole-v1 dynamics and episode limits described in
https://gymnasium.farama.org/environments/classic_control/cart_pole/.
"""

import argparse
import csv
import math
import random
import statistics
from pathlib import Path


TIME_STEP = 0.02  # seconds
MAX_STEPS = 500
ANGLE_LIMIT = math.radians(12)
POSITION_LIMIT = 2.4  # meters from the center of the track
VIDEO_START = (0.0, 0.0, math.radians(3), 0.0)


def advance(state, action):
    """Advance one Euler step. Positive angles lean right and +1 pushes right."""
    position, velocity, angle, angular_velocity = state
    cart_mass, pole_mass, half_length = 1.0, 0.1, 0.5
    total_mass = cart_mass + pole_mass
    pole_mass_length = pole_mass * half_length
    force = 10 * action
    cosine, sine = math.cos(angle), math.sin(angle)

    acceleration_term = (force + pole_mass_length * angular_velocity**2 * sine) / total_mass
    angular_acceleration = (9.8 * sine - cosine * acceleration_term) / (
        half_length * (4 / 3 - pole_mass * cosine**2 / total_mass)
    )
    acceleration = acceleration_term - pole_mass_length * angular_acceleration * cosine / total_mass
    return (
        position + TIME_STEP * velocity,
        velocity + TIME_STEP * acceleration,
        angle + TIME_STEP * angular_velocity,
        angular_velocity + TIME_STEP * angular_acceleration,
    )


def rollout(weights, start, record=False):
    """Run one policy. One reward per step makes the return the episode length."""
    state = start
    trajectory = []
    for steps in range(1, MAX_STEPS + 1):
        score = sum(weight * value for weight, value in zip(weights, state))
        action = 1 if score > 0 else -1
        if record:
            trajectory.append((*state, action))

        state = advance(state, action)
        position, _, angle, _ = state
        if abs(position) > POSITION_LIMIT or abs(angle) > ANGLE_LIMIT:
            break
    if record:
        trajectory.append((*state, None))  # No further action after the last state.
    return steps, trajectory


def draw_starts(rng, count):
    return [tuple(rng.uniform(-0.05, 0.05) for _ in range(4)) for _ in range(count)]


def train():
    rng = random.Random(243)
    means = [0.0] * 4
    standard_deviations = [1.0] * 4
    policies = [means]

    for _ in range(2):
        starts = draw_starts(rng, 6)  # All candidates face the same starts this round.
        candidates = [
            [rng.gauss(mean, sd) for mean, sd in zip(means, standard_deviations)]
            for _ in range(20)
        ]

        def total_return(weights):
            return sum(rollout(weights, start)[0] for start in starts)

        best_five = sorted(candidates, key=total_return, reverse=True)[:5]
        means = [statistics.mean(values) for values in zip(*best_five)]
        # A small floor keeps each weight open to further exploration.
        standard_deviations = [max(0.08, statistics.pstdev(values)) for values in zip(*best_five)]
        policies.append(means)
    return policies


def write_table(path, header, rows):
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def make_data(directory):
    directory.mkdir(parents=True, exist_ok=True)
    test_starts = draw_starts(random.Random(2026), 100)
    scores = []
    checkpoints = []
    for training_round, weights in enumerate(train()):
        name = "untrained" if training_round == 0 else f"round_{training_round}"
        for start_id, start in enumerate(test_starts, 1):
            steps, _ = rollout(weights, start)
            scores.append((training_round, start_id, steps, round(TIME_STEP * steps, 2)))

        steps, trajectory = rollout(weights, VIDEO_START, record=True)
        rows = [
            (round(step * TIME_STEP, 2), position, angle, action)
            for step, (position, _, angle, _, action) in enumerate(trajectory)
        ]
        filename = f"{name}.csv"
        write_table(directory / filename, ["time", "x", "theta", "action"], rows)

        position, _, angle, _, _ = trajectory[-1]
        if abs(angle) > ANGLE_LIMIT:
            reason = "pole tipped"
        elif abs(position) > POSITION_LIMIT:
            reason = "track limit"
        else:
            reason = "time limit"
        checkpoints.append(
            (training_round, name, filename, steps, round(TIME_STEP * steps, 2), reason, *weights)
        )

    write_table(
        directory / "checkpoints.csv",
        ["round", "name", "file", "steps", "seconds", "end_reason", "w_x", "w_v", "w_theta", "w_omega"],
        checkpoints,
    )
    write_table(directory / "held_out_returns.csv", ["round", "start_id", "steps", "seconds"], scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the trajectory and evaluation CSVs")
    make_data(parser.parse_args().output)
