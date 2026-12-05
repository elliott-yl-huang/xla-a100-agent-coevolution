#!/usr/bin/env python3
"""Draw the fixed per-group order of KernelBench level 3 problems for the model suite.

The order is drawn once, before any eligibility check, and recorded in
config/experiment.json (references/MODEL_SUITE.md section 3). Re-running this
script reproduces the same order; it never decides eligibility.

  draw_model_suite_order.py            print the order as JSON
"""
import json
import random
import sys

SEED = 20261123
# Fixed architecture groups (problem numbers), decided 2026-11-23 before any outcome.
GROUPS = [
    ("mlp", [1, 2, 3]),
    ("classic_cnn", [4, 5, 6, 7, 11, 12, 17, 18]),
    ("residual_dense_cnn", [8, 9, 10, 13, 14, 15, 16, 27]),
    ("lightweight_cnn", [19, 20, 21, 22, 23, 24, 25, 26]),
    ("transformer_attention", [28, 29, 30, 31, 32, 43, 44, 50]),
    ("rnn", [33, 34, 35, 36, 37, 38, 39, 40, 41, 42]),
    ("other", [45, 46, 47, 48, 49]),
]


def draw():
    allp = sorted(p for _, ps in GROUPS for p in ps)
    if allp != list(range(1, 51)):
        raise SystemExit("groups must cover problems 1..50 exactly once")
    out = {}
    for name, ps in GROUPS:
        rng = random.Random(f"{SEED}:{name}")
        order = list(ps)
        rng.shuffle(order)
        out[name] = order
    return out


if __name__ == "__main__":
    json.dump({"seed": SEED, "order": draw()}, sys.stdout, indent=1)
    print()
