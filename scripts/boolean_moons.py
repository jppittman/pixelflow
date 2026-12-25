"""Factored Boolean backward pass for a pairwise attention head.

Run python3 scripts/boolean_moons.py from the workspace root. Standard
library only. Masks pack feature indices, never trial copies of the model.
"""
from collections import Counter
from random import Random
from typing import NamedTuple

BITS = 2
BINS = 16
AXIS = 2 * BINS - 1  # nodes of a complete binary tree


def moons(count, seed, excluded=(), cells=None):
    """Balanced integer half-annuli with jitter, sampled without replacement."""
    rng = Random(seed)
    seen = set(excluded)
    result = []
    for _ in range(1000 * count):
        x, y = rng.randint(-115, 115), rng.randint(0, 115)
        if not 85**2 <= x * x + y * y <= 115**2:
            continue
        label = len(result) % 2
        if label:
            x, y = 100 - x, 50 - y
        point = x + rng.randint(-15, 15), y + rng.randint(-15, 15)
        if point in seen or (cells is not None and cell(*point) not in cells):
            continue
        seen.add(point)
        result.append((*point, label))
        if len(result) == count:
            return result
    raise RuntimeError(f"could only sample {len(result)} of {count} points")


def intervals(index):
    """One bit per dyadic interval containing the bin, from leaf to root."""
    if not 0 <= index < BINS:
        raise ValueError(f"bin {index} outside the input domain")
    mask = 0
    node = BINS + index
    while node:
        mask |= 1 << (node - 1)
        node >>= 1
    return mask


def cell(x, y):
    return (x + 150) * BINS // 400, (y + 110) * BINS // 270


def encode(x, y):
    i, j = cell(x, y)
    query, key = intervals(i), intervals(j)
    shared = key << (2 * AXIS)
    return query, key | shared, (key << AXIS) | shared


def scores(model, query, left, right):
    """Compute A^T q once per plane, then two parity dot products."""
    a = b = 0
    for bit, rows in enumerate(model):
        active = query
        h = 0
        while active:
            h ^= rows[(active & -active).bit_length() - 1]
            active &= active - 1
        a |= ((h & left).bit_count() & 1) << bit
        b |= ((h & right).bit_count() & 1) << bit
    return a, b


def backward(a, b, u, v, width):
    """Yield (plane, right factor) for error [a >= b]. The left factor is q."""
    # Lower planes cannot change the most significant disagreement.
    first = max(0, (a ^ b).bit_length() - 1)
    for bit in range(first, width):
        low = (1 << bit) - 1
        lower_less = int((a & low) < (b & low))
        r = u & v  # joint term for shared keys
        if ((b >> bit) & 1) ^ lower_less:
            r ^= u
        if ((a >> bit) & 1) == lower_less:
            r ^= v
        if r:
            yield bit, r


def peak(votes):
    """Select a highest-vote active index, using bit-sliced signed counts.

    Each (weight, mask) votes for every member of the mask. Complementing
    a negative mask adds a constant to every active count, preserving order.
    """
    weights = Counter()
    active = 0
    for weight, mask in votes:
        weights[mask] += weight
        active |= mask
    if not active:
        raise ValueError("empty projection")
    planes = []
    for mask, weight in weights.items():
        if weight < 0:
            mask ^= active
        magnitude = abs(weight)
        carry = bit = 0
        while magnitude or carry:
            if bit == len(planes):
                planes.append(0)
            a, b = planes[bit], mask if magnitude & 1 else 0
            planes[bit] = a ^ b ^ carry
            carry = (a & b) ^ (carry & (a ^ b))
            magnitude >>= 1
            bit += 1
    winners = active
    for plane in reversed(planes):
        if winners & plane:
            winners &= plane
    return winners & -winners  # stable tie break


class Move(NamedTuple):
    gain: int
    bit: int
    row: int
    column: int
    source: str


def direction(factors, bit, row, col, source):
    gain = sum(s for s, q, r in factors if q & row and r & col)
    return Move(gain, bit, row.bit_length() - 1, col.bit_length() - 1, source)


def project(factors):
    """Pick a row by total gain, then a column conditional on that row."""
    row = peak((s * r.bit_count(), q) for s, q, r in factors)
    col = peak((s, r) for s, q, r in factors if q & row)
    return row, col


def decision(model, batch):
    """Return strict ranking loss and one proposed move, or the incumbent."""
    planes = [[] for _ in model]
    loss = 0
    for q, u, v in batch:
        a, b = scores(model, q, u, v)
        error = int(a >= b)
        loss += error
        for bit, r in backward(a, b, u, v, len(model)):
            planes[bit].append((2 * error - 1, q, r))

    best = None
    for bit, factors in enumerate(planes):
        if not factors:
            continue
        i, j = project(factors)
        k, h = project([(s, r, q) for s, q, r in factors])
        for row, col in ((i, j), (h, k)):
            move = direction(factors, bit, row, col, "projection")
            if move.gain > 0 and (best is None or move.gain > best.gain):
                best = move
    if best is not None or loss == 0:
        return loss, best

    # Ask one remaining mistake for a direction. The highest active bits
    # encode the finest available intervals. Test its batch gain and stop
    # if it fails. Never scan other coordinates for a better move.
    for bit, factors in enumerate(planes):
        for sign, q, r in factors:
            if sign > 0:
                row, col = 1 << (q.bit_length() - 1), 1 << (r.bit_length() - 1)
                move = direction(factors, bit, row, col, "mistake")
                return loss, move if move.gain > 0 else None
    return loss, None  # every remaining error has zero sensitivity


def fit(points):
    """Yield the trace. Verify every predicted improvement on the next pass."""
    batch = []
    for x, y, label in points:
        q, u, v = encode(x, y)
        batch.append((q, v, u) if label else (q, u, v))
    if not batch:
        raise ValueError("empty training set")
    model = [[0] * AXIS for _ in range(BITS)]
    expected = None
    while True:
        loss, move = decision(model, batch)
        if expected is not None and loss != expected:
            raise ArithmeticError(f"expected {expected} errors, got {loss}")
        yield tuple(map(tuple, model)), loss, move
        if move is None:
            return
        model[move.bit][move.row] ^= 1 << move.column
        expected = loss - move.gain


def evaluate(model, points):
    """Classification chooses class zero on ties. Report ties separately."""
    correct = ties = 0
    for x, y, label in points:
        a, b = scores(model, *encode(x, y))
        correct += int((b < a) == label)
        ties += int(a == b)
    return correct, ties


def experiment(seed, split):
    train_cells = test_cells = None
    if split == "cells":
        grid = [(i, j) for i in range(BINS) for j in range(BINS)]
        test_cells = set(Random(seed + 20000).sample(grid, len(grid) // 5))
        train_cells = set(grid) - test_cells
    elif split != "points":
        raise ValueError(f"unknown split {split}")
    train = moons(512, seed, cells=train_cells)
    trace = list(fit(train))
    test = moons(1024, seed + 10000, {(x, y) for x, y, _ in train}, test_cells)
    return trace, train, test


def projected(trace):
    """State at the first stall, before asking an individual mistake."""
    for model, _, move in trace:
        if move is None or move.source == "mistake":
            return model
    raise ValueError("incomplete trace")


if __name__ == "__main__":
    print(f"{BITS} planes x {AXIS} rows x {3 * AXIS} columns")
    print("Each trial has 512 training and 1,024 test points.")
    for split in ("points", "cells"):
        print(f"Hold out {split}. Correct counts include class-zero tie breaking.")
        print("seed   steps   train errors   projected   final   final ties")
        prior = total = 0
        for seed in range(21, 26):
            trace, _, test = experiment(seed, split)
            model, loss, _ = trace[-1]
            before, _ = evaluate(projected(trace), test)
            correct, ties = evaluate(model, test)
            prior += before
            total += correct
            print(f"{seed:4} {len(trace)-1:7} {loss:14} {before:11} {correct:7} {ties:12}")
        print(f"Out of 5,120 tests, projected {prior}, final {total}")
