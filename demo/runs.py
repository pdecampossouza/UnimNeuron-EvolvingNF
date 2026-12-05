"""Runs used by the Streamlit demo.

Each run is the same test-then-train loop as the rule videos (experiments/rule_videos.py):
the instrumented Safe model with the eviction policies of point 8, seed 0, and a
snapshot of the rules every STEP samples.
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from rule_videos import PHASE, SEED, record  # noqa: E402
from src.streams import drift_stream, recurring_stream  # noqa: E402

CACHE = ROOT / "results" / "demo" / "runs.pkl"
STEP = 50
DRIFT_SIZE = 6000  # drift at 2,000, transition of 2,000 samples, as in the videos

SCENARIOS = {"Abrupto": "abrupt", "Gradual": "gradual", "Incremental": "incremental",
             "A–B–A": "ABA"}
LIMITS = {"5": 5, "10": 10, "20": 20, "Sem limite": None}
POLICIES = {"Suporte (original)": "support", "LRU": "lru", "FIFO": "fifo"}


def stream(scenario):
    """x, y and the first sample of each concept as (sample, label)."""
    kind = SCENARIOS[scenario]
    if kind == "ABA":
        x, y, _ = recurring_stream("ABA", PHASE, SEED)
        return x, y, [(0, "A"), (PHASE, "B"), (2 * PHASE, "A (regressa)")]
    position = width = DRIFT_SIZE // 3
    x, y = drift_stream(kind, DRIFT_SIZE, position, width, seed=SEED)
    if kind == "abrupt":
        return x, y, [(0, "A"), (position, "B")]
    return x, y, [(0, "A"), (position, "transição"), (position + width, "B")]


def key(scenario, limit, policy):
    # The policy only matters when there is a limit.
    return scenario, limit, policy if LIMITS[limit] is not None else "Suporte (original)"


def run(scenario, limit, policy):
    x, y, _ = stream(scenario)
    first_phase_end = PHASE if SCENARIOS[scenario] == "ABA" else None
    return record(x, y, LIMITS[limit], STEP, policy=POLICIES[policy],
                  first_phase_end=first_phase_end)


def all_keys():
    for scenario in SCENARIOS:
        for limit, value in LIMITS.items():
            for policy in (POLICIES if value is not None else ["Suporte (original)"]):
                yield scenario, limit, policy


def load_cache():
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    return {}
