"""Export the previous two-moons inputs and exact trace for PixelFlow parity.

Pipe stdout to the boolean_moons example. Use --coverage instead to
inspect the support of the fixed input encoding on the same splits.
No trained weights enter the PixelFlow fit. Held-out outputs also check ties.
"""
import argparse

import boolean_moons as bm


def coverage(split, seed, trace, train):
    # Union the active key bits at each active query row. Both score
    # planes see this support. No weight changes are evaluated here.
    support = [0] * bm.AXIS
    for x, y, _ in train:
        q, a, b = bm.encode(x, y)
        while q:
            support[(q & -q).bit_length() - 1] |= a | b
            q &= q - 1
    possible = bm.BITS * sum(row.bit_count() for row in support)
    model, _, _ = trace[-1]
    ones = sum(row.bit_count() for plane in model for row in plane)
    print(split, seed, possible, ones)


def export(split, seed, trace, train, test):
    print(split, seed, len(trace))
    for model, loss, move in trace:
        print(loss, *(move if move else (0, 0, 0, 0, "stop")))
    for group in (train, test):
        for x, y, label in group:
            print(x, y, label)
    model, _, _ = trace[-1]
    for x, y, _ in test:
        a, b = bm.scores(model, *bm.encode(x, y))
        print(a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", action="store_true", help="report support instead of exporting fixtures")
    args = parser.parse_args()
    if args.coverage:
        print("split seed supported_bits learned_ones")
    for kind in ("points", "cells"):
        for trial in range(21, 26):
            steps, training, held_out = bm.experiment(trial, kind)
            if args.coverage:
                coverage(kind, trial, steps, training)
            else:
                export(kind, trial, steps, training, held_out)
