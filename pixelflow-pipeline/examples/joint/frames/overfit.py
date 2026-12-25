"""Check whether deployed GF(2) gates can memorize measured image choices.

Use the reuse.py data contract and frozen controls. The cohort uses only
training measurements. A fill is a complete producer execution.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from reuse import (GateSearch, benefit, bits, calibrate, costs, gate, inputs, load, mask, project,
                   train, training_data)


def cohort(ids, windows, fills, pairs):
    """Select by agreement and margin before inspecting any model."""
    if pairs < 1:
        raise ValueError("positive pair count required")
    selected = []
    for sign in (1, -1):
        ranked = sorted(((min(sign * benefit(r, fills) for r in pair), i)
                         for i, pair in zip(ids, zip(*windows, strict=True), strict=True)),
                        reverse=True)
        winners = [i for score, i in ranked if score > 0]
        if len(winners) < pairs:
            raise ValueError(f"only {len(winners)} stable labels for direction {sign}")
        selected.extend(winners[:pairs])
    return sorted(selected)


def capacity(columns, target):
    """Rank and membership on examples, independent of the update heuristic."""
    pivots = {}
    for value in columns:
        while value:
            pivot = value.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = value
                break
            value ^= pivots[pivot]
    for pivot in sorted(pivots, reverse=True):
        if (target >> pivot) & 1:
            target ^= pivots[pivot]
    return len(pivots), target == 0


def actions(path, graphs, rows):
    """Replay the priced image rows with one measured resident representative."""
    if len(graphs) != len(rows):
        raise ValueError('need one decision graph per row')
    checkpoint = load(path)
    for name, fields in [('calls.materialize', ('setup', 'linked_nodes', 'calls')),
                         ('calls.reuse', ('calls', 'bytes', 'duplicated'))]:
        columns = [v[1] for v in checkpoint['template']['values'] if v[0] == name]
        if any(columns.count(f) != 1 for f in fields):
            raise ValueError(f'invalid image schema for {name}')
    enabled = {}
    for g in checkpoint['gates']:
        if g['scope'] != 'row':
            continue
        if g['row'] in enabled:
            raise ValueError('duplicate gate')
        if any(
                any(not 0 <= port <= 65535 for port in key['path']) or len(key['path']) > 64
                for key in g['keys']):
            raise ValueError('invalid ordered path')
        support = (1 << len(rows)) - 1 if g['bias'] else 0
        for key in g['keys']:
            support ^= mask(graphs, (key['path'], key['token']))
        enabled[g['row']] = support

    def price(i, row, data):
        on = (enabled.get(row, 0) >> i) & 1
        return sum(
            data.get(k, 0) * (new if on else old)
            for site, k, old, new in checkpoint['template']['values'] if site == row)

    result = 0
    for i, record in enumerate(rows):
        fresh, reuse = inputs(record)
        if price(i, 'calls.materialize', fresh) <= price(i, 'calls.reuse', reuse):
            result |= 1 << i
    return result


def diagnostic(data, ids, fills, out, variants):
    source, docs, windows, graphs = data
    positions = [source.index(i) for i in ids]
    docs = [docs[i] for i in positions]
    graphs = [graphs[i] for i in positions]
    windows = [[window[i] for i in positions] for window in windows]
    if any(r['tie'] for w in windows for r in w):
        raise ValueError("this diagnostic needs two distinct image programs per case")
    gains = [[benefit(r, fills) for r in w] for w in windows]
    target = sum(1 << j for j, v in enumerate(gains[0]) if v > 0)
    if any(x * y <= 0 for x, y in zip(*gains, strict=True)):
        raise ValueError("ambiguous supervision")
    columns, states = project(graphs)
    if any(mask(graphs, k) != v for v, k in columns.items()):
        raise ValueError("DAG projection disagrees with direct gate evaluation")
    rank, reachable = capacity(columns, target)
    summary = dict(ids=ids,
                   fills=fills,
                   fresh=[ids[j] for j in bits(target)],
                   states=states,
                   supports=len(columns),
                   rank=rank,
                   reachable=reachable)

    def score(path):
        chosen = actions(path, graphs, windows[0])
        regret = []
        for window in windows:
            timings = [costs(r, fills)[:2] for r in window]
            regret.append(sum(t[(chosen >> j) & 1] - min(t) for j, t in enumerate(timings)))
        if (chosen == target) != (regret == [0, 0]):
            raise AssertionError("label and timing regret disagree")
        return dict(misses=[ids[j] for j in bits(chosen ^ target)], regret_ns=regret)

    out.mkdir()
    active, keys, trace = train(gains, docs, columns)
    structural = load('fresh.json')
    if structural['gates'] != load('local.json')['gates'] + [gate([None])]:
        raise ValueError("wrong intervention")
    structural['gates'][-1] = gate([columns[v] for v in keys])
    path = out / 'structural.json'
    path.write_text(json.dumps(structural, indent=1) + '\n')
    if actions(path, graphs, windows[0]) != active:
        raise AssertionError("unexpected structural decisions")
    summary['structural'] = dict(**score(path), steps=trace)
    for name, search in variants.items():
        dest = out / name
        dest.mkdir()
        result = calibrate(windows, docs, columns, fills, dest, search)
        (dest / 'fit.json').write_text(json.dumps(result, indent=1) + '\n')
        if 'static' not in summary:
            summary['static'] = score(dest / 'static.json')
        outcome = score(dest / 'learned.json')
        summary[name] = dict(**outcome, search=asdict(search), updates=len(result['steps']))
        print(len(ids), name, outcome)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fills', type=int, required=True)
    parser.add_argument('--pairs', type=int, nargs='+', required=True)
    parser.add_argument('--all-pairs',
                        action='store_true',
                        help='also disable the marginal shortlist')
    args = parser.parse_args()
    data = training_data(args.first, args.second, args.fills)
    variants = dict(default=GateSearch(),
                    longer=GateSearch(updates=8),
                    unguarded=GateSearch(withhold_best=False),
                    memorize=GateSearch(updates=8, withhold_best=False))
    if args.all_pairs:
        variants.update(wide=GateSearch(shortlist=False),
                        wide_unguarded=GateSearch(withhold_best=False, shortlist=False))
    args.output.mkdir()
    for count in args.pairs:
        ids = cohort(data[0], data[2], args.fills, count)
        diagnostic(data, ids, args.fills, args.output / str(len(ids)), variants)
