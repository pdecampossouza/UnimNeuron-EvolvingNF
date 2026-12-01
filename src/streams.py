"""Synthetic streams for the experiments.

Complexity levels (point 4): two Gaussian classes in 2-D; only the distance
between the class centres changes.
Concepts A and B: recurring streams (points 6 to 8) and drift types (point 5).
"""

from math import erf, sqrt

import numpy as np

# distance between the two class centres
COMPLEXITY_LEVELS = {"simple": 6.0, "medium": 2.0, "overlap": 0.5}


def bayes_accuracy(separation):
    """Best accuracy any classifier can reach for this distance."""
    return 0.5 * (1 + erf(separation / 2 / sqrt(2)))


def gaussian_clouds(size, separation, seed):
    """Stationary stream with two balanced classes, in random order."""
    if size <= 0:
        raise ValueError("size must be positive")
    if separation < 0:
        raise ValueError("separation must be non-negative")

    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=size)
    sign = np.where(y == 1, 1.0, -1.0)[:, None]
    centres = sign * (separation / 2) * np.array([1, 1]) / sqrt(2)
    x = centres + rng.standard_normal((size, 2))
    return x, y

# Concepts A and B (points 5 to 8).
# x1 lives in a different range in each concept and the class boundary moves.
# Both features already lie in [0, 1], so no scaling is needed.
CONCEPTS = {
    "A": {"x1_range": (0.0, 0.6), "threshold": 0.8},
    "B": {"x1_range": (0.4, 1.0), "threshold": 1.2},
}
SCENARIOS = ("AAA", "ABB", "ABA", "ABABA")


def concept_samples(concept, size, rng):
    low, high = CONCEPTS[concept]["x1_range"]
    x1 = rng.uniform(low, high, size)
    x2 = rng.uniform(0.0, 1.0, size)
    y = (x1 + x2 > CONCEPTS[concept]["threshold"]).astype(int)
    return np.column_stack([x1, x2]), y


def recurring_stream(scenario, phase_size, seed):
    """Concepts follow the letters of the scenario, with abrupt changes.

    Returns x, y and the list of phases as (concept, first index, last index + 1).
    """
    if any(c not in CONCEPTS for c in scenario):
        raise ValueError(f"unknown concept in scenario: {scenario}")
    if phase_size <= 0:
        raise ValueError("phase_size must be positive")

    rng = np.random.default_rng(seed)
    xs, ys, phases = [], [], []
    for i, concept in enumerate(scenario):
        x, y = concept_samples(concept, phase_size, rng)
        xs.append(x)
        ys.append(y)
        phases.append((concept, i * phase_size, (i + 1) * phase_size))
    return np.vstack(xs), np.concatenate(ys), phases


# Drift types (point 5): one change from A to B that starts at `position`.
#   abrupt       everything is B from `position` on
#   gradual      during the transition each example is A or B, with B more and
#                more likely; after it, everything is B
#   incremental  during the transition the concept itself slides from A to B
#                (x1 range and class boundary move a little at every example)
DRIFT_TYPES = ("abrupt", "gradual", "incremental")


def drift_stream(kind, size, position, width, seed):
    if kind not in DRIFT_TYPES:
        raise ValueError(f"unknown drift type: {kind}")
    if not 0 < position < size:
        raise ValueError("position must be inside the stream")
    if kind != "abrupt" and (width <= 0 or position + width > size):
        raise ValueError("the transition must fit inside the stream")

    # The same random numbers are drawn for every drift type, so with the same
    # seed the three streams differ only in how the change happens.
    rng = np.random.default_rng(seed)
    u_mix, u1, u2 = rng.uniform(size=(3, size))

    t = np.arange(size)
    if kind == "abrupt":
        share_b = (t >= position).astype(float)
    else:
        share_b = np.clip((t - position) / width, 0.0, 1.0)

    a, b = CONCEPTS["A"], CONCEPTS["B"]
    if kind == "incremental":
        weight = share_b
    else:
        weight = (u_mix < share_b).astype(float)

    low = a["x1_range"][0] + weight * (b["x1_range"][0] - a["x1_range"][0])
    high = a["x1_range"][1] + weight * (b["x1_range"][1] - a["x1_range"][1])
    threshold = a["threshold"] + weight * (b["threshold"] - a["threshold"])
    x1 = low + (high - low) * u1
    x2 = u2
    y = (x1 + x2 > threshold).astype(int)
    return np.column_stack([x1, x2]), y
