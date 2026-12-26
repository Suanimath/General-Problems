"""Post-selection counts of distinct successful designs on a single budget.

Strict F cutoffs. Cross-seed rows are deduplicated disjoint-union queries,
never additional independent trials. Equal-size rarefaction uses the exact
finite-sample expectation, no Monte Carlo and no changes to a nomination.
"""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from math import comb
from pathlib import Path
import csv

from base_dg import DATA, ROOT, read, save, require
from gpu_runtime import digest
from gpu_compare import optical_descriptor, describe


def materialize(pair):
    p = read(pair/'paired.json')
    a, b, c = (DATA/p['groups'][key] for key in ('author', 'prefix', 'branch'))
    for file, label in ((a/'records.json','author_input'), (b/'first.json','common'),
                        (c/'candidates.json','joint_prescriptions'), (c/'config.json','joint_setup')):
        require(digest(file) == p['artifacts'][label], 'source '+label)
    rec = read(a/'records.json')
    orig = [v['after'] for v in rec['records']]
    joint = [v['after'] for v in read(b/'first.json')['first']]
    require(len(joint) == 25 and joint == orig[:25], 'paid shared inputs')
    for k, item in read(c/'candidates.json').items():
        final = read(c/'author'/(k+'.json'))
        require(all(final[key] == item[key] for key in ('ids','q','free','f')), 'F input')
        joint.append(dict(item, F=final['F']))
    template = rec['meta']['baseline_loss']
    values = dict(original=orig, joint=joint)
    for key, items in values.items():
        require(describe(items, template) == p['diversity'][key], 'archive reconstruction')
        require(min(x['F'] for x in items) == p[key]['F'], 'original winner retained')
    require(p['training_caps_pass'], 'comparable budgets')
    return p, values, template


def expected_count(multiplicities, n, draw):
    # Each successful key is hit unless all K draws avoid its m copies.
    require(0 <= draw <= n and sum(multiplicities) <= n and
            all(m > 0 for m in multiplicities), 'subset sizes')
    denom = comb(n, draw)
    num = sum(ct*(denom - comb(n-m, draw)) for m, ct in Counter(multiplicities).items())
    return num / denom


def census(rows, physical, thresholds, draw):
    scores = defaultdict(list)
    for item in rows:
        scores[optical_descriptor(item, physical)].append(item['F'])
    for test, cutoff in thresholds.items():
        passing = {k:sum(cutoff is None or t < cutoff for t in v) for k, v in scores.items()
                   if cutoff is None or min(v) < cutoff}
        hits = sum(passing.values())
        all_signs = {k[:10] for k in passing}
        all_glasses = {k[10:] for k in passing}
        expectation = expected_count(list(passing.values()), len(rows), draw)
        require(0. <= expectation <= len(passing) and
                (draw != len(rows) or expectation == len(passing)), 'subset expectation')
        yield dict(descriptor='sign+ior' if physical else 'sign+id', cutoff=test, strict_F=cutoff,
                   submitted=len(rows), hits=hits, unique=len(passing), sign_patterns=len(all_signs),
                   glass_sequences=len(all_glasses), draw=draw, expected_unique=expectation)


def run(dest, pairs):
    ref = DATA/'GD00ref/reference.json'
    local = read(ref)['minimum']
    require(local == .00007274623520826801, 'recalibration')
    rows, merged, sources = [], dict(original=[], joint=[]), {}
    check = None
    for pair in pairs:
        p, series, template = materialize(pair)
        this = (p['development'], p['budget'], p['settings'], p['uuid'], p['source'], template)
        if check is None:
            check = this
        require(this == check and p['seed'] not in sources, 'one seed, budget, platform, method and phase')
        sources[p['seed']] = digest(pair/'paired.json')
        tests = dict(all=None, template=template, local_gpu=local, F50=5.e-5, F20=2.e-5, F10=1.e-5, F5=5.e-6)
        draw = min(map(len, series.values()))
        for key, items in series.items():
            merged[key].extend(items)
            for physical in (False, True):
                for line in census(items, physical, tests, draw):
                    rows.append(dict(seed=p['seed'], side=key, **line))
    require(check is not None, 'nonempty series')
    if len(sources) > 1:
        draw = min(map(len, merged.values()))
        for key, items in merged.items():
            for physical in (False, True):
                for line in census(items, physical, tests, draw):
                    rows.append(dict(seed='union', side=key, **line))
    info = dict(pairs=sources, code=digest(__file__), comparator=digest(ROOT/'gpu_compare.py'),
                local_reference=digest(ref), development=check[0], budget=check[1], settings=check[2],
                uuid=check[3], upstream=check[4], thresholds=tests, rows=rows,
                scope='F only, equal-size expectation is illustrative. Local GPU cutoff is not the PPSN reference.')
    save(dest/'richness.json', info)
    with (dest/'richness.csv').open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r['descriptor'] == 'sign+ior' and r['cutoff'] in ('all','local_gpu','F5'):
            print(r['seed'], r['side'], r['cutoff'], r['unique'], r['sign_patterns'], r['glass_sequences'],
                  'expected at', r['draw'], round(r['expected_unique'], 2))
    return info


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    parser.add_argument('pairs', type=Path, nargs='+')
    a = parser.parse_args()
    run(a.dest, a.pairs)

