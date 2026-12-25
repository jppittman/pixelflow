"""Fit sparse local GF(2) gates to paired reuse and recompilation measurements.

Run in an experiment directory with the manifest and windows described in
../guide.md. No test measurements are inputs. The calibrated horizon counts
full producer executions, not frames that only read a previously filled plane.
"""
import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("reuse training requires checked assertions")


def project(graphs, max_depth=64):
    if not graphs or not 0 <= max_depth <= 64:
        raise ValueError('need rooted DAGs and a supported probe depth')
    for graph in graphs:
        size = len(graph['ops'])
        if not size or size != len(graph['edges']):
            raise ValueError('missing root or mismatched DAG arrays')
        if any(not 0 <= k < size for children in graph['edges'] for k in children):
            raise ValueError('unknown operand')
    # Merge paths only when they land on the same node in every live DAG.
    # Keep traversing past constant columns, since their children may differ.
    roots = tuple((i, 0) for i in range(len(graphs)))
    states = {roots}
    queue = deque([(roots, ())])
    columns = {(1 << len(graphs)) - 1: None}
    while queue:
        state, path = queue.popleft()
        incidence = {}
        next_states = []
        for i, j in state:
            term = graphs[i]
            op = term['ops'][j]
            incidence[op] = incidence.get(op, 0) | (1 << i)
            if len(path) == max_depth: continue
            for port, node in enumerate(term['edges'][j]):
                if port == len(next_states): next_states.append([])
                next_states[port].append((i, node))
        for op, bits in sorted(incidence.items()):
            columns.setdefault(bits, (path, op))
        for port, next_state in enumerate(next_states):
            signature = tuple(next_state)
            if signature not in states:
                states.add(signature)
                queue.append((signature, path + (port, )))
    return columns, len(states)


def mask(graphs, key):
    if key is None: return (1 << len(graphs)) - 1
    path, op = key
    result = 0
    for i, g in enumerate(graphs):
        at = 0
        for p in path:
            kids = g['edges'][at]
            if p >= len(kids): break
            at = kids[p]
        else:
            if g['ops'][at] == op: result |= 1 << i
    return result


def load(name):
    with open(name) as f:
        return json.load(f)


def trials(name, ids):
    with open(name) as f:
        r = [json.loads(s) for s in f]
    d = {x['id']: x for x in r}
    if not ids or len(set(ids)) != len(ids) or sorted(d) != sorted(ids) or len(r) != len(d):
        raise ValueError(f'incomplete window {name}')
    for x in r:
        if x['padded'][:2] != [True, False]:
            raise ValueError('lost price control')
        if not all(
                len(x[field]) == len(x['padded'])
                for field in ('samples', 'setup', 'sizes', 'bytes')):
            raise ValueError('incomplete control pair')
        if any(len(samples) < 2 for samples in x['samples']):
            raise ValueError('repeated measurements required')
    return [d[i] for i in ids]


def median(xs):
    if not xs or min(xs) <= 0: raise ValueError('timing must be positive')
    ordered = sorted(xs)
    mid = len(xs) // 2
    return (ordered[mid] + ordered[~mid]) // 2


def costs(r, h):
    return [median(x) + h * median(y) for x, y in zip(r['setup'], r['samples'], strict=True)]


def benefit(r, h):
    a, b = costs(r, h)[:2]
    if r['tie']:
        # One timing pool for a common executable, separate compilation costs.
        common = h * median(r['samples'][0] + r['samples'][1])
        a, b = (median(v) + common for v in r['setup'][:2])
    return (a - b) * 1_000_000 // a


def bits(m):
    while m:
        bit = m & -m
        yield bit.bit_length() - 1
        m ^= bit


def grad(weights, mask):
    return sum(weights[i] for i in bits(mask))


def mixed(weights, x, y):
    # Inclusion twice cancels at the Boolean gate. The mixed finite
    # difference of the integer gain has a signed carry on those samples.
    return -2 * grad(weights, x & y)


def margins(u, mask, docs):
    per = defaultdict(int)
    for i in bits(mask):
        per[docs[i]] += u[i]
    total = sum(per.values())
    return total, total - max([0, *per.values()])


@dataclass(frozen=True)
class GateSearch:
    """Control the gate update budget and document checks at each selection stage."""

    updates: int = 2
    withhold_best: bool = True
    shortlist: bool = True
    withhold_profile: bool = True

    def __post_init__(self):
        if self.updates < 1:
            raise ValueError('positive gate update limit required')


def train(D, docs, columns, search=GateSearch()):
    """Choose single or paired gate edits profitable in both timing windows.

    The default also requires gain after withholding the strongest document.
    Overfit diagnostics can relax that constraint and search longer.
    """
    if len(D) != 2 or any(len(window) != len(docs) for window in D):
        raise ValueError('two complete windows required')
    chosen = set()
    active = 0
    log = []
    masks = list(columns)
    for _ in range(search.updates):
        d = [[(-x if active >> i & 1 else x) for i, x in enumerate(w)] for w in D]
        # Equal support is represented by its shortest path. The next
        # direction must improve confirmed profit under live decisions.
        values = {m: [grad(w, m) for w in d] for m in masks}
        shortlist = masks
        if search.shortlist:
            shortlist = sorted(masks, key=lambda m: min(values[m]), reverse=True)[:24]
            # Also take the most negative projections, whose overlap may
            # cancel costly errors when two edits are committed together.
            shortlist += sorted(masks, key=lambda m: max(values[m]))[:8]
            shortlist = list(dict.fromkeys(shortlist))
        actions = [(m, ) for m in shortlist] + list(combinations(shortlist, 2))
        best = None
        for action in actions:
            x = action[0]
            y = action[1] if len(action) > 1 else 0
            support = x ^ y
            mixed_gains = [mixed(w, x, y) for w in d]
            joint = [
                values[x][j] + (values[y][j] if y else 0) + mixed_gains[j] for j in range(len(d))
            ]
            direct = [margins(w, support, docs) for w in d]
            if joint != [r[0] for r in direct]: raise AssertionError('joint gain mismatch')
            robust = min(r[1] for r in direct)
            rank = (robust if search.withhold_best else min(joint), min(joint), -len(action))
            if rank[0] <= 0: continue
            if best is None or rank > best[0]:
                best = (rank, action, support, joint, mixed_gains, robust)
        if best is None: break
        _, action, support, joint, interaction, robust = best
        before = active
        active ^= support
        chosen.symmetric_difference_update(action)
        assert joint == [grad(w, active) - grad(w, before) for w in D]
        log.append(
            dict(keys=[columns[m] for m in action],
                 affected=support.bit_count(),
                 gains=joint,
                 mixed=interaction,
                 confirmed_without_top_document=robust))
    return active, sorted(chosen), log


def gate(keys):
    return dict(scope='row',
                row='calls.reuse',
                bias=None in keys,
                keys=[dict(path=k[0], token=k[1]) for k in keys if k is not None])


def inputs(row):
    w, h = row['grid']

    def visits(tile):
        x, y = tile
        return ((w + x - 1) // x) * ((h + y - 1) // y)

    loaded = row['sizes'][0][0]
    x, y = loaded
    z = visits(loaded)
    # Fresh setup and program counts are both one. Use one representative.
    return ({
        'setup': 1,
        'linked_nodes': row['nodes'],
        'calls': visits(row['sizes'][1][0])
    }, {
        'calls': z,
        'bytes': row['bytes'][0],
        'duplicated': z * x * y - w * h
    })


def prices(rows):
    measures = [inputs(row) for row in rows]
    options = {}
    for f in measures[0][0]:
        for r in measures[0][1]:
            thresholds = {}
            for j, (a, b) in enumerate(measures):
                if b[r]: thresholds.setdefault(Fraction(a[f], b[r]), []).append(j)
            mask = 0
            for limit, entries in sorted(thresholds.items()):
                for j in entries:
                    mask |= 1 << j
                # On a tie the fresh candidate wins. Thresholds retain the
                # reduced integer ratio at each observed breakpoint.
                options.setdefault(mask, (f, r, limit.denominator, limit.numerator))
    return options


def policy(profile, selected):
    f, r, u, v = profile
    p = load('local.json')
    if any(g['scope'] == 'row' and g['row'] in ('calls.reuse', 'calls.materialize')
           for g in p['gates']):
        raise ValueError("base checkpoint already contains a row cache intervention")
    if max(u, v) > 2**32 - 1: raise OverflowError('image coefficient exceeds u32')
    for row, col in [('calls.materialize', f), ('calls.reuse', r)]:
        if sum(d[:2] == [row, col] for d in p['template']['values']) != 1:
            raise ValueError(f'missing or ambiguous coefficient {row}.{col}')
        edits = 0
        for d in p['template']['values']:
            if d[0] == row:
                d[3] = (u if row == 'calls.materialize' else v) if d[1] == col else 0
                edits += d[2] != d[3]
        if edits == 0: raise ValueError("empty intervention in " + row)
        g = gate(selected if row == 'calls.reuse' else [None])
        g['row'] = row
        p['gates'].append(g)
    return p


def calibrate(windows, docs, cols, horizon, output, search=GateSearch()):
    D = [[benefit(row, horizon) for row in window] for window in windows]
    candidates = prices(windows[0])
    if any(
            inputs(x) != inputs(y) or x['sizes'] != y['sizes']
            for x, y in zip(*windows, strict=True)):
        raise ValueError("the loaded inventory or grid changed between windows")

    def rank(m):
        gains = [margins(w, m, docs) for w in D]
        total = min(z[0] for z in gains)
        return (min(z[1] for z in gains) if search.withhold_profile else total), total

    static = max(candidates, key=rank)
    # Reuse stays eligible even if every static price loses. A gate may
    # still isolate a profitable subset in precisely this situation.
    if rank(static)[0] <= 0: static = 0
    # Keep the two extreme policies and sixteen high-margin matrices.
    # Fit the sparse Boolean direction on the actually affected samples.
    baseline = (1 << len(docs)) - 1
    retained = sorted(candidates, key=rank, reverse=True)[:16]
    if baseline not in retained: retained.append(baseline)
    best = None
    for eligible in retained:
        masked = [[v if eligible >> j & 1 else 0 for j, v in enumerate(w)] for w in D]
        for initial in (True, False):
            signed = [[-v for v in w] for w in masked] if initial else masked
            changes, selection, trace = train(signed, docs, cols, search)
            keyset = set(selection) ^ ({baseline} if initial else set())
            chosen = eligible & (~changes if initial else changes)
            criterion = (*rank(chosen), -len(keyset - {baseline}))
            if best is None or criterion > best[0]:
                best = criterion, chosen, trace, keyset, candidates[eligible]
    _, fitted, steps, keyset, prof = best

    def metric(m):
        return [grad(w, m) // len(docs) for w in D]

    if rank(fitted)[0] <= 0:
        fitted, steps, prof = 0, [], None
    for name, profile, keys in [('static', candidates.get(static), [None]),
                                ('learned', prof, [cols[k] for k in sorted(keyset)])]:
        record = load('local.json') if profile is None else policy(profile, keys)
        (output / (name + '.json')).write_text(json.dumps(record, indent=1) + '\n')
    return dict(static=metric(static),
                conditioned=metric(fitted),
                static_count=static.bit_count(),
                conditioned_count=fitted.bit_count(),
                profile=prof,
                static_profile=candidates.get(static),
                steps=steps,
                candidates=len(candidates))


def training_data(first, second, horizon):
    if first.samefile(second):
        raise ValueError('two independent timing windows required')
    if horizon < 1: raise ValueError('positive horizon required')
    ids = load('train.json')
    cases = load('corpus.json')
    held = load('test.json')
    if not held or any(not 0 <= i < len(cases) for i in ids + held):
        raise ValueError('invalid split')
    docs = [cases[i]['doc'] for i in ids]
    for field in ('doc', 'key'):
        if {cases[i][field] for i in ids} & {cases[i][field] for i in held}:
            raise ValueError(f'validation {field} leaked into training')
    windows = [trials(f, ids) for f in (first, second)]
    with open('graphs.jsonl') as stream:
        source = [json.loads(line) for line in stream]
    if [r['id'] for r in source] != ids:
        raise ValueError('DAG order must match training manifest')
    graphs = [r['keys'] for r in source]
    return ids, docs, windows, graphs


def fit(first, second, output, horizon, search=GateSearch()):
    ids, docs, windows, graphs = training_data(first, second, horizon)
    cols, states = project(graphs)
    if not all(mask(graphs, k) == m for m, k in cols.items()):
        raise ValueError('gate and DAG disagree')
    gains = [[benefit(r, horizon) for r in w] for w in windows]
    active, selection, log = train(gains, docs, cols, search)
    checkpoint = load('fresh.json')
    prior = load('local.json')
    if (prior['applications'] != checkpoint['applications']
            or checkpoint['gates'] != prior['gates'] + [gate([None])]):
        raise ValueError('incompatible intervention or application budget')
    output.mkdir(exist_ok=False)
    summary = calibrate(windows, docs, cols, horizon, output, search)
    checkpoint['gates'][-1] = gate([cols[x] for x in selection])
    (output / 'structural.json').write_text(json.dumps(checkpoint, indent=1) + '\n')
    summary.update(structural_count=active.bit_count(),
                   structural_steps=log,
                   ordered_states=states,
                   horizon=horizon,
                   columns=len(cols))
    (output / 'fit.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(
        f"{horizon} fills, {len(ids)} producers, {len(cols)} supports, {summary['conditioned_count']} fresh choices"
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fills", type=int, required=True)
    parser.add_argument("--gate-updates",
                        type=int,
                        default=2,
                        help="maximum edits of one or two probes")
    parser.add_argument(
        "--document-check",
        choices=("both", "profile", "none"),
        default="both",
        help=
        "withhold the strongest training document during both gate and profile selection, only for profiles, or neither"
    )
    args = parser.parse_args()
    search = GateSearch(updates=args.gate_updates,
                        withhold_best=args.document_check == "both",
                        withhold_profile=args.document_check != "none")
    fit(args.first, args.second, args.output, args.fills, search)
