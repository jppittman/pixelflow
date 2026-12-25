"""Report how setting a pair of selectors changes the recorded Boolean loss."""
from collections import Counter
import json
from pathlib import Path
import sys

from audit import require
from decision_registry import policy_schema


def explain(directory, x, y):
    training = json.loads((directory / 'training.json').read_text())
    full = json.loads((directory / 'dag-unconstrained.json').read_text())
    rows = training['rows']
    names = {i: r for r, i in rows.items()}
    require(policy_schema(full).indices == rows, 'missing or inconsistent decision rows')
    xi, yi = rows[x], rows[y]
    require(xi != yi, 'two distinct decision rows required')
    if xi > yi:
        xi, yi = yi, xi
    key = f'{names[xi]} × {names[yi]}'
    factors = training['unary'] + training['mixed']
    improved = 0
    for name, i in training['index'].items():
        q = training['queries'][i]
        prediction = {}
        for row, col in full['columns'].items():
            score = sum((a & b).bit_count() for a, b in zip(q, col['bits'], strict=True))
            prediction[rows[row]] = col['bias'] ^ (score % 2)

        def cost(selectors):
            by_pair = Counter()
            for case, u, v, bad, weight in factors:
                if case != i or not {u, v}.intersection({xi, yi}):
                    continue
                position = selectors[u] + (0 if v is None else 2 * selectors[v])
                label = names[u] + (' × ' + names[v] if v is not None else '')
                by_pair[label] += weight * ((bad >> position) & 1)
            return by_pair

        before = cost(prediction)
        after = cost({**prediction, xi: 1, yi: 1})
        if before[key] > after[key]:
            improved += 1
            print(name, 'selected', prediction[xi], prediction[yi],
                  'direct gain', before[key] - after[key],
                  'overall gain', before.total() - after.total())
            print('  other changes', sorted((before[k] - after[k], k) for k in before
                                            if before[k] != after[k] and k != key))
    if not improved:
        print('No case improved on the direct pair term when both were selected', key)


if __name__ == '__main__':
    directory, x, y = sys.argv[1:]
    explain(Path(directory), x, y)
