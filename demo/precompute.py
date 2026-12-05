"""Run every combination of the demo once and save it, so the app opens without waiting.

Run: python demo/precompute.py   (a few minutes)
"""

import pickle
from time import perf_counter

from runs import CACHE, all_keys, run


def main():
    results = {}
    for scenario, limit, policy in all_keys():
        start = perf_counter()
        results[(scenario, limit, policy)] = run(scenario, limit, policy)
        print(f"{scenario:12} {limit:11} {policy:19} {perf_counter() - start:5.1f}s", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(results, f)
    print("saved", CACHE)


if __name__ == "__main__":
    main()
