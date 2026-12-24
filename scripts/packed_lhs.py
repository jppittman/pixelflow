"""Generate fixed, disjoint Latin hypercubes for the packed CPU benchmark."""
import random

rng = random.Random(1660)
seen = set()

widths = [128*i for i in range(3, 33) if i & (i-1)]


def design(split, count, irregular):
    for trial in range(10000):
        axes = [rng.sample(range(count), count) for _ in range(5)]
        block = []
        for row in zip(*axes):
            x, y, z, a, b = [(i + rng.random()) / count for i in row]
            shape = (128 * (1 + int(8*x)), 256 * (1 + int(16*y)),
                     widths[int(len(widths)*z)] if irregular else 2 ** (8 + int(5*z)))
            if shape in seen or any(c[1:4] == shape for c in block):
                break
            block.append((split, *shape, .01 + .98*a, .01 + .98*b))
        else:
            seen.update(c[1:4] for c in block)
            return block
    else:
        raise RuntimeError('could not find a disjoint design')


for irregular, train, held in [(False, 96, 32), (True, 64, 24)]:
    cases = design('train', train, irregular) + design('held', held, irregular)
    rng.shuffle(cases)
    for case in cases:
        print(*case)
