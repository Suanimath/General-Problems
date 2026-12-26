"""Post-hoc envelope test from paid CUDA archive audits. No re-tracing or search.

Radii use measured heights on two pupils. Gap checks concern the sampled
envelope and four common lens radii, with no barrel or mount.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np
from base_dg import DATA, CODE_F, EPD, CURVED, FIXED, read, save, require
from gpu_runtime import digest
from gpu_lengths import read_candidates
from numpy_field import separation

GROUPS = ((0, 2), (2, 5), (6, 9), (9, 11))
TOL = 1.e-9

def geometry(q, audit):
    """Join both clear apertures, then group by physical lens, excluding stop 5."""
    r = dict(diameter_mm=None, union_min_gap_mm=None, union_ok=False,
             reason='missing_pupil', group_radii_mm=None)
    fields = (audit['grid41'], audit['real21'])
    if any('issue' in x for x in fields):
        return r
    q = np.asarray(q, dtype=float)
    require(q.shape == (19,) and np.isfinite(q).all() and (q[:10] != 0.).all(), 'prescription')
    c = np.zeros(11)
    c[CURVED] = 1. / q[:10]
    d = np.r_[q[10:14], FIXED, q[14:18]]
    hh = []
    for x in fields:
        h = 1.006 * np.asarray(x['h_max'], dtype=np.float64)
        require(h.shape == (11,) and np.isfinite(h).all() and min(h) > 0., 'measured heights')
        hh.append(h)
        try:
            g = float(min(separation(c, d, h, True)))
        except ArithmeticError:
            g = None
        expected = x['common_gap']
        require((g is None and expected is None) or
                (g is not None and expected is not None and abs(g - expected) < 1.e-9),
                'independent single-pupil gap')
    heights = np.maximum(*hh)
    radii = [float(max(heights[i:j])) for i, j in GROUPS]
    r.update(diameter_mm=2. * max(radii), group_radii_mm=radii)
    try:
        gaps = separation(c, d, heights, True)
    except ArithmeticError:
        r.update(reason='cap_too_small')
        return r
    r['union_min_gap_mm'] = float(min(gaps))
    if not audit['both_valid']:
        r.update(reason='failed_original_audits')
    elif r['union_min_gap_mm'] <= 0.:
        r.update(reason='nonpositive_union_gap')
    else:
        r.update(reason='ok', union_ok=True)
    return r

def best(rows):
    return min(rows, key=lambda v:(v['F'], v['track_mm'], v['diameter_mm'], v['name']), default=None)

def limits(by_side, track=None, diameter=None):
    res = dict(track_limit_mm=track, diameter_limit_mm=diameter)
    for side, rows in by_side.items():
        ok = [t for t in rows if t['union_ok'] and
              (track is None or t['track_mm'] <= track + TOL) and
              (diameter is None or t['diameter_mm'] <= diameter + TOL)]
        res[side] = dict(n=len(ok), new=sum(not t['name'].startswith('shared_') for t in ok),
                         best=best(ok), empty_reason=None if ok else
                         ('limits' if any(t['union_ok'] for t in rows) else 'no_valid_union'))
    a, b = (res[side]['best'] for side in ('original', 'joint'))
    res['ratios'] = None if a is None or b is None else {
        k:b[k]/a[k] for k in ('F', 'nominal_um', 'physical_um', 'track_mm', 'diameter_mm') if a[k] > 0.
    }
    return res

def test_cases(by_side):
    union = limits(by_side)
    cap = union['original']['best']
    return dict(valid=union, fixed=limits(by_side, 1.5*CODE_F, 2.*EPD),
                author_size=limits(by_side, cap['track_mm'], cap['diameter_mm']) if cap else None)

def run(pair, archive, dest):
    p, census, by_side = read_candidates(pair, archive)
    require(census['script'] == digest(Path(__file__).with_name('gpu_archive.py')), 'height-producing audit')
    root = DATA/p['groups']['author']
    branch = DATA/p['groups']['branch']
    members = read(root/'records.json')['records']
    candidates = read(branch/'candidates.json')
    rows = {}
    for key, score in census['records'].items():
        side, name = key.split('_', 1)
        q = (candidates[name] if side == 'joint' else members[int(name)-1]['after'])['q']
        rows[key] = geometry(q, score)
    winners = {}
    for side, values in by_side.items():
        for r in values:
            r.update(rows[r['name']])
        w = census['summary'][side]['winner']
        winners[side] = next(t for t in values if t['name'] == w)
        require(winners[side]['F'] == p[side]['F'], 'F nomination')
    tests = test_cases(by_side)
    if tests['author_size'] is not None:
        require(tests['author_size']['original']['best'] == tests['valid']['original']['best'], 'own cap')
    result = dict(seed=p['seed'], budget=p['budget'], pair=digest(pair/'paired.json'),
                  census=digest(archive/'census.json'), code=digest(__file__),
                  clearance_code=digest(Path(__file__).with_name('numpy_field.py')),
                  groups=GROUPS, excess=.006, tolerance_mm=TOL, raw=winners, tests=tests,
                  purpose='post-selection joint sampled envelope. Empty sets have no ratios.')
    save(dest/'envelope.json', result)
    with (dest/'envelope.csv').open('w', newline='') as f:
        keys = [k for k in winners['original'] if k != 'group_radii_mm']
        fields = ['group'] + keys + ['radius_mm_'+str(i+1) for i in range(len(GROUPS))]
        table = csv.writer(f)
        table.writerow(fields)
        for side, values in by_side.items():
            for r in values:
                table.writerow([side] + [r[k] for k in keys] + (r['group_radii_mm'] or [None]*4))
    for label, test in tests.items():
        if test:
            print(label, [(test[k]['n'], (test[k]['best'] or {}).get('F')) for k in by_side], test['ratios'])
        else:
            print(label, 'undefined because the reference pool was empty')
    return result

if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for field in ('pair', 'archive', 'dest'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    run(args.pair, args.archive, args.dest)

