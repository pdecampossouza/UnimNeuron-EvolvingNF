
"""WF1: explain why stored relevance fails to recover after drift.

Reads existing WF3 per-rule exports. Does not train or modify models.
S1 open, seeds 0-9; abrupt drift after sample 10000.
"""

import csv
from pathlib import Path
from statistics import mean

ROOT = Path("results_wf3/s1_gauss_abrupt/open")
OUT = Path("wf1_adaptation/rule_mechanism_by_seed.csv")
DRIFT = 10000
FINAL = 20000
NEW_FEATURES = {5, 6, 7}
N_FEATURES = 10
TOL = 1e-9


def top3(weights):
    order = sorted(range(len(weights)), key=lambda j: -weights[j])
    # Do not silently break a tie at the third position.
    if abs(weights[order[2]] - weights[order[3]]) <= TOL:
        return None
    return set(order[:3])


def weighted_mean(rules):
    total = sum(r["support"] for r in rules)
    if total <= 0:
        raise ValueError("Non-positive rule support")
    return [
        sum(r["support"] * r["weights"][j] for r in rules) / total
        for j in range(N_FEATURES)
    ]


def analyze_seed(seed):
    path = ROOT / f"seed_{seed}" / "per_rule.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    initial_weights = {}
    birth_times = {}
    final_rules = {}
    observations = 0
    changed_rules = set()
    max_t = 0

    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            t = int(row["t"])
            uid = int(row["uid"])
            birth = int(row["birth_t"])
            support = float(row["support"])
            weights = tuple(
                float(row[f"w{j}"]) for j in range(N_FEATURES)
            )

            observations += 1
            max_t = max(max_t, t)

            if uid not in initial_weights:
                initial_weights[uid] = weights
                birth_times[uid] = birth
            else:
                if birth_times[uid] != birth:
                    raise ValueError(f"Seed {seed}: inconsistent birth {uid}")
                if any(
                    abs(a - b) > TOL
                    for a, b in zip(initial_weights[uid], weights)
                ):
                    changed_rules.add(uid)

            if t == FINAL:
                if uid in final_rules:
                    raise ValueError(f"Seed {seed}: duplicate final UID {uid}")
                final_rules[uid] = {
                    "birth": birth,
                    "support": support,
                    "weights": weights,
                }

    if max_t != FINAL or not final_rules:
        raise ValueError(f"Seed {seed}: missing final checkpoint")

    rules = list(final_rules.values())
    old = [r for r in rules if r["birth"] <= DRIFT]
    new = [r for r in rules if r["birth"] > DRIFT]

    if not old or not new:
        raise ValueError(f"Seed {seed}: missing old/new rules")

    old_support = sum(r["support"] for r in old)
    new_support = sum(r["support"] for r in new)
    total_support = old_support + new_support

    new_rankings = [top3(r["weights"]) for r in new]
    ambiguous = sum(r is None for r in new_rankings)
    correct = sum(r == NEW_FEATURES for r in new_rankings)

    result = {
        "seed": seed,
        "observations": observations,
        "rules_final": len(rules),
        "old_rules": len(old),
        "new_rules": len(new),
        "changed_weight_rules": len(changed_rules),
        "old_support": old_support,
        "new_support": new_support,
        "new_support_pct": 100 * new_support / total_support,
        "new_correct": correct,
        "new_ambiguous": ambiguous,
        "new_correct_pct": 100 * correct / len(new),
        "old_aggregate_top3": str(sorted(top3(weighted_mean(old)) or [])),
        "new_aggregate_top3": str(sorted(top3(weighted_mean(new)) or [])),
        "all_aggregate_top3": str(sorted(top3(weighted_mean(rules)) or [])),
    }
    return result


def main():
    rows = [analyze_seed(seed) for seed in range(10)]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSeed | New correct | New support | Changed weights | All R4 top-3")
    for r in rows:
        print(
            f"{r['seed']:>4} | "
            f"{r['new_correct_pct']:>10.1f}% | "
            f"{r['new_support_pct']:>10.1f}% | "
            f"{r['changed_weight_rules']:>15} | "
            f"{r['all_aggregate_top3']}"
        )

    print("\nSUMMARY")
    print("Mean new-rule correct %:",
          round(mean(r["new_correct_pct"] for r in rows), 2))
    print("Mean new-rule support %:",
          round(mean(r["new_support_pct"] for r in rows), 2))
    print("Seeds with new-rule aggregate top-3 [5, 6, 7]:",
          sum(r["new_aggregate_top3"] == "[5, 6, 7]" for r in rows))
    print("Seeds with old-rule aggregate top-3 [0, 1, 2]:",
          sum(r["old_aggregate_top3"] == "[0, 1, 2]" for r in rows))
    print("Seeds with overall R4 top-3 [0, 1, 2]:",
          sum(r["all_aggregate_top3"] == "[0, 1, 2]" for r in rows))
    print("Total rules with observed weight changes:",
          sum(r["changed_weight_rules"] for r in rows))
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
