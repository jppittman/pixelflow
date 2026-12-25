"""Fit sparse decision-site queries on large compiled frames. Standard library only.

Run with the joint_credit binary, the zero-column frame prior and a new
output directory. Frames 0..7 fit columns. Frames 8 and 9 are replay only.
"""
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

TRAIN = range(8)
ROWS = {
    'index': ('index', 'calls.materialize'),
    'plane': ('plane', 'calls.materialize'),
    'evict': ('eviction', 'allocation.evict'),
    'tie': ('retie', 'allocation.retie'),
    'skip': ('peel', 'exploration.peel.skip'),
    'pair': ('emit', 'interleave.pair'),
    'single': ('emit', 'interleave.single'),
    'guard': ('emit', 'guards.separate'),
}
PAIRS = [('pair', 'single'), ('index', 'evict'), ('index', 'skip'),
         ('evict', 'tie'), ('plane', 'index'), ('guard', 'evict')]


def gate(name, key=None, invert=True):
    scope, row = ROWS[name]
    return dict(scope=scope, row=row, bias=invert, keys=[] if key is None else [key])


def record(path, obj):
    path.write_text(json.dumps(obj, indent=1) + '\n')


class Trials:
    def __init__(self, engine, log):
        self.engine, self.log = engine, log
        self.seed = 0

    def run(self, stage, i, arms, rounds=24):
        req = dict(case=i, arms=arms, rounds=rounds, seed=self.seed)
        self.seed += 1
        self.engine.stdin.write(json.dumps(req) + '\n')
        self.engine.stdin.flush()
        line = self.engine.stdout.readline()
        if not line:
            raise RuntimeError(f'trainer stopped at {stage} on {req}')
        v = json.loads(line)
        ids, times = v['ids'], v['samples']
        if len(set(ids)) == 1:
            gain = [0] * len(ids)
        else:
            if not all(len(s) == rounds and min(s) > 0 for s in times):
                raise ValueError('missing timing samples')
            # Identical executable plans must have identical credit.
            med = {j: st.median(x for k, group in enumerate(times)
                                if ids[k] == j for x in group) for j in set(ids)}
            gain = [round(1_000_000 * (1 - med[j] / med[0])) for j in ids]
        data = dict(stage=stage, request=req, result=v, ppm=gain)
        if len(gain) == 4:
            _, a, b, ab = gain
            data.update(mixed=int(a > 20000) ^ int(b > 20000) ^ int(ab > 20000),
                        interaction=ab-a-b)
        print(json.dumps(data, separators=(',', ':')), file=self.log, flush=True)
        return data

    def compare(self, stage, arms, cases=TRAIN, rounds=24):
        data = [self.run(stage, i, arms, rounds) for i in cases]
        return [round(st.mean(g)) for g in zip(*(d['ppm'] for d in data))]


def keys(census, name, signal):
    """Rank exact coordinates by their support on measured training gains.

    Collapse redundant support vectors for screening only. Recompile and
    time the real programs before accepting any coordinate.
    """
    scope, _ = ROWS[name]
    stats = {}
    for i, c in enumerate(census):
        rows = c['groups'][scope]
        total = sum(n for key, n in rows if not key['path'])
        for key, n in rows:
            entry = (tuple(key['path']), key['token'])
            stats.setdefault(entry, [0] * len(census))[i] = n/total
    options = {}
    for path, token in sorted(stats, key=lambda k: (len(k[0]), k)):
        for invert in [False, True]:
            frac = tuple(1-x if invert else x for x in stats[path, token])
            if not any(0 < f < 1 for f in frac):
                continue
            options.setdefault(frac, dict(path=list(path), token=token, invert=invert))
    if not options:
        raise RuntimeError('no site-selective coordinate for '+name)
    def score(v):
        return sum(x*y for x, y in zip(v, signal))
    # Include both high-gain and high-contrast directions. Sparse changes
    # can help even when a constant column regresses on every input.
    order = sorted(options, key=score, reverse=True)
    contrast = sorted(options, key=lambda f: (sum(x*(1-x) for x in f), score(f)), reverse=True)
    chosen = list(dict.fromkeys(order[:2]+contrast[:2]))
    return [gate(name, dict(path=k['path'], token=k['token']), k['invert'])
            for k in (options[v] for v in chosen)]


def fit(t, prior, output):
    census = [t.run('inventory', i, [], 0)['result']['census'] for i in TRAIN]
    log = []
    incumbent = []
    for a, b in PAIRS:
        # Every corner sees the SAME earlier decisions, with the same cap.
        # Revisited rows are toggled relative to the current fit by parity.
        def merge(extra):
            result = {(g['scope'], g['row']): g for g in incumbent}
            for g in extra:
                k = (g['scope'], g['row'])
                if k in result:
                    old = result[k]
                    bits = [x for x in old['keys'] if x not in g['keys']]
                    bits += [x for x in g['keys'] if x not in old['keys']]
                    g = dict(g, keys=bits, bias=g['bias'] ^ old['bias'])
                result[k] = g
            return [x for x in result.values() if x['bias'] or x['keys']]

        label = a+'+'+b
        def square(x, y):
            return [incumbent, merge([x]), merge([y]), merge([x, y])]
        constant = [t.run('screen/'+label, i, square(gate(a), gate(b))) for i in TRAIN]
        # For a positive Boolean mixed difference, include the gain that
        # becomes reachable only with the other column enabled.
        def signals(j):
            def strength(d):
                p = d['ppm']
                return max(p[j], p[3]-p[3-j]) if d['mixed'] and d['interaction'] > 0 else p[j]
            return list(map(strength, constant))
        xa = keys(census, a, signals(1))
        xb = keys(census, b, signals(2))
        proposals = []
        for j in range(max(len(xa), len(xb))):
            arms = square(xa[j % len(xa)], xb[j % len(xb)])
            scores = t.compare('local/'+label, arms)
            proposals.extend(zip(scores[1:], arms[1:]))
        score, candidate = max(proposals, key=lambda pair: pair[0])
        # Recheck the selected actual combination twice, freshly interleaved.
        checks = [t.compare('confirm/'+label, [incumbent, candidate], rounds=40)[1]
                  for _ in range(2)] if score > 5000 else []
        accept = bool(checks) and min(checks) > 5000
        if accept:
            incumbent = candidate
        entry = dict(pair=label, screen_ppm=score, confirmation_ppm=checks, accepted=accept,
                     mixed=sum(d['mixed'] for d in constant), gates=incumbent)
        print(label, score, checks, accept, len(incumbent), flush=True)
        log.append(entry)
        record(output/'steps.json', log)
    checkpoint = dict(local_revision=1, applications=768, template=prior, gates=incumbent)
    record(output/'local.json', checkpoint)
    # Never refit after this point. A constant-on replay tests the effect
    # of switching off subgraph conditioning on the fitted rows.
    fixed = [dict(g, bias=True, keys=[]) for g in incumbent]
    for i in range(10):
        arms = [[], incumbent, fixed, []]
        r = t.run('frozen', i, arms, 64)
        print('replay', i, r['ppm'], flush=True)


def main(binary, prior, directory):
    output = Path(directory)
    output.mkdir()
    with (output/'trials.jsonl').open('x') as log, subprocess.Popen(
        [binary, 'local-trials', prior], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as engine:
        try:
            fit(Trials(engine, log), json.loads(Path(prior).read_text()), output)
        finally:
            engine.stdin.close()
        if engine.wait() != 0:
            raise RuntimeError('trial engine failed')


if __name__ == '__main__':
    main(*sys.argv[1:])
