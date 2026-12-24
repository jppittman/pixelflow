"""Score the actual predicted schedule at each budget and memory price."""
import csv
import statistics
import sys
from collections import defaultdict

groups = defaultdict(list)
train = set()
densities = set()
for r in csv.DictReader(sys.stdin):
    shape = tuple(int(r[k]) for k in ('m', 'k', 'n'))
    if r['split'] == 'train':
        train.add(shape)
        densities.update([r['a'], r['b']])
    else:
        assert r['split'] == 'held'
        groups[shape].append(r)
assert not train.intersection(groups)
assert not densities.intersection(v for g in groups.values() for v in (g[0]['a'], g[0]['b']))


def frontier(rows, key):
    best = float('inf')
    points = set()
    for row in sorted(rows, key=lambda r: (int(r['scratch_bytes']), int(r[key]))):
        if int(row[key]) < best:
            points.add((row['depth'], row['panel']))
            best = int(row[key])
    return points


def cost(r, key, price):
    return float(r[key]) + price * 1e6 * int(r['scratch_bytes']) / 2**20


def pick(rows, key, price):
    return min(rows, key=lambda r: (cost(r, key, price), int(r['scratch_bytes'])))


def report(name, cases):
    if not cases:
        return
    metrics = defaultdict(list)
    tp = actual = predicted = exact = depth_exact = 0
    for rows in cases:
        a, p = (frontier(rows, key) for key in ('ns', 'predicted'))
        actual += len(a)
        predicted += len(p)
        tp += len(a & p)
        exact += a == p
        depth_exact += {i for i, _ in a} == {i for i, _ in p}
        for r in rows:
            metrics['absolute percentage error'].append(abs(int(r['predicted']) / int(r['ns']) - 1))
        for price in (0, 0.25, 1, 4, 16):
            best = pick(rows, 'ns', price)
            chosen = pick(rows, 'predicted', price)
            metrics[f'{price} ms/MiB'].append(cost(chosen, 'ns', price) / cost(best, 'ns', price))
        for key in ('predicted', 'score'):
            for cap in sorted({int(r['scratch_bytes']) for r in rows}):
                feasible = [r for r in rows if int(r['scratch_bytes']) <= cap]
                chosen = pick(feasible, key, 0)
                best = pick(feasible, 'ns', 0)
                ratio = int(chosen['ns']) / int(best['ns'])
                metrics[key+' all caps'].append(ratio)
                if cap == 0:
                    metrics[key+' zero scratch'].append(ratio)
            metrics[key+' fastest'].append(int(pick(rows, key, 0)['ns']) / int(pick(rows, 'ns', 0)['ns']))
    print(name, len(cases), 'exact frontiers', exact, 'exact depth sets', depth_exact,
          'true positives', tp, 'predicted', predicted, 'actual', actual)
    print('median absolute percentage error', round(100*statistics.median(metrics.pop('absolute percentage error')), 2))
    for k, v in metrics.items():
        print(k, len(v), 'exact', v.count(1), 'within 5%', sum(x <= 1.05 for x in v),
              'geomean', round(statistics.geometric_mean(v), 4),
              'p95', round(sorted(v)[int(.95*len(v))], 4), 'worst', round(max(v), 4))


report('all', list(groups.values()))
for lo, hi in [(0, .25), (.25, .75), (.75, 1)]:
    report(f'A in [{lo}, {hi})', [g for g in groups.values() if lo <= float(g[0]['a']) < hi])
for regular in (True, False):
    report(f'power-of-two width {regular}', [g for (_, _, n), g in groups.items() if (n & (n-1) == 0) == regular])
