"""Fixed paired perturbations. No search, no refocusing and no substitutions.

Only the logged CUDA worker can evaluate designs. All publication operations
are bookkeeping on existing outputs, with no training data access.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
import os
from pathlib import Path
import numpy as np
from scipy.stats import qmc

from base_dg import CNAMES, DATA, ROOT, inside, read, require, save
from gpu_runtime import digest
from gpu_volume import geometry

SEED = 20261226
SCALES = (.1, 1.)
N = 512
D = 19
SIDES = ('original', 'joint')
PUPILS = ('grid41', 'real21')


def directions():
    # The complementary points cancel all odd terms in the sample means.
    initial = qmc.Sobol(d=D, scramble=True, seed=SEED).random_base2(8)*2.-1.
    mask = np.r_[initial, -initial]
    require(mask.shape == (N,D) and np.unique(mask,axis=0).shape == mask.shape, 'paired net')
    yield 'zero', 0., np.zeros(D)
    for scale in SCALES:
        for e in np.eye(D):
            for sign in (1., -1.):
                yield 'axis', scale, sign*e
        for u in mask:
            yield 'net', scale, u


def vary(q0, u, s):
    # Preserve the location of the sensor relative to the first vertex
    # except for a specified independent sensor registration error.
    q = np.array(q0, dtype=np.float64)
    q[:10] *= 1.+(1.e-4*s)*u[:10]
    delta = (.01*s)*u[10:18]
    q[10:18] += delta
    q[18] += .01*s*u[18] - delta.sum()
    require(abs((sum(q[10:])-sum(q0[10:]))-.01*s*u[18]) < 1.e-10, 'axial displacement')
    return q


def sources(pair):
    p = read(pair/'paired.json')
    require(p['budget'] == 25000000 and p['training_caps_pass'], 'complete 25M comparison')
    lock = read(DATA/'GLOCK.json')
    require(p['settings'] == lock['choices']['25000000']['settings'], 'frozen methods')
    cases = {}
    for label, key in (('original','author'),('joint','branch')):
        folder = DATA/p['groups'][key]
        source = folder/'champion.json'
        record = folder/'gpu_audit'/label/'verification.json'
        require(digest(source) == p[label]['winner_sha'] and digest(record) == p[label]['audit_sha'], 'winner identity')
        v = read(source)[label]
        require(v['free'] and all(v[k] == p[label][k] for k in ('q','ids','F')), 'unchanged F champion')
        cases[label] = (v, read(record))
    return p, cases


def code():
    return {name:digest(ROOT/name) for name in (
        'gpu_stability.py','gpu_volume.py','gpu_verify.py','gpu_archive.py','gpu_archive.cu',
        'gpu_wave.cu','gpu_score.py','numpy_dg.py','numpy_field.py')}


def record(q, terms, x, y):
    require(terms.shape == (6,) and np.isfinite(terms).all(), 'author scalar')
    a = dict(inside=inside(q,1.e-9), positive_back=bool(q[18]>0.), back_mm=q[18], F=float(terms.sum()),
             six=dict(zip(CNAMES,terms)), dropped=float(terms[1]), grid41=x, real21=y)
    require(abs(a['six']['working'] - min(q[18]-3.,0.)**2) < 1.e-10, 'back clearance penalty')
    # Fabrication deviations may lie outside the design box. Keep that flag
    # separate and do not silently drop their results.
    a['both_valid'] = bool(a['positive_back'] and a['dropped'] == 0. and
                           x.get('valid_geometry') and y.get('valid_geometry'))
    a['union'] = geometry(q, a)
    return a


def check_center(item, v, audit):
    require(abs(v['F'] - item['F']) <= 1.e-10*max(1.,v['F']), 'unperturbed author score')
    for pupil in PUPILS:
        a, b = item[pupil], audit[pupil]
        if 'issue' in b or 'issue' in a:
            require('issue' in b and 'issue' in a, 'center pupil status')
            continue
        for key in ('poly_um','h_max','min_gap','min_forward'):
            require(np.max(np.abs(np.asarray(a[key])-b[key])) < 1.e-7, 'center '+key)


def evaluate(folder, pair):
    require(os.getenv('DG_GUARDED') == '1', 'guard required')
    from gpu_archive import Audit, Receipt, Scalar, jax
    p, cases = sources(pair)
    rc = Receipt(folder)
    require(p['uuid'] == rc.meta['uuid'], 'same GPU')
    plan = list(directions())
    require(len(plan) == 1101, 'number of directions')
    save(folder/'design.json', plan)
    verifier = Audit()
    _, full = Scalar(rc).setup(True)
    execute = jax.jit(jax.vmap(full))
    trials = [(i, side) for i in range(len(plan)) for side in SIDES]
    out = {side:[] for side in SIDES}
    for start in range(0, len(trials), 12):
        part = trials[start:start+12]
        models = {}
        for key in part:
            i, side = key
            v = cases[side][0]
            _, s, u = plan[i]
            models[key] = dict(q=vary(v['q'],u,s), ids=v['ids'], free=True)
        x = np.asarray([v['q'] for v in models.values()], dtype=np.float64)
        g = np.asarray([v['ids'] for v in models.values()], dtype=np.float64)
        values = execute(x,g)[0]
        rc.check('paired_tolerance', values, len(part))
        terms = np.asarray(values)
        require(terms.shape == (len(part),6), 'output dimensions')
        first = verifier.batch(models,False)
        second = verifier.batch(models,True)
        for j, key in enumerate(part):
            i, side = key
            row = record(x[j], terms[j], first[key], second[key])
            require(len(out[side]) == i, 'pair order')
            out[side].append(row)
            if i == 0:
                check_center(row,*cases[side])
        if start%240 == 0:
            print('verified',start+len(part),'of',len(trials),flush=True)
            rc.sync()
    rc.sync()
    save(folder/'observed.json',dict(rows=out, plan=digest(folder/'design.json'), code=code(),
         kernel=verifier.sha, ledger=verifier.ledger, pair=digest(pair/'paired.json'), uuid=p['uuid']))


def stats(values):
    q = [x for x in values if x is not None]
    if not q:
        return dict(n=0)
    require(np.isfinite(q).all(), 'finite observations')
    lower, mid, upper = np.quantile(q,[.05,.5,.95])
    return dict(n=len(q), p05=lower, median=mid, p95=upper, worst=max(q))


def model(center, axes, trials, directions_net, pupil):
    """Sensitivity of vectors of RMS values. Each pair of axis rows is +,-."""
    if 'issue' in center[pupil] or any('issue' in x[pupil] for x in axes):
        return dict(available=False,reason='missing center or axis')
    y = np.asarray(center[pupil]['poly_um'])
    a = np.asarray([r[pupil]['poly_um'] for r in axes])
    require(a.shape == (2*D, len(y)), 'directional fields')
    B = (a[::2]-a[1::2])*.5
    portions = np.mean(B*B,axis=1)/3.
    keep = [i for i,r in enumerate(trials) if 'issue' not in r[pupil]]
    result = dict(available=True, fields=len(y), n=len(keep), axes_um2=portions,
                  total_um2=portions.sum(), radii_um2=portions[:10].sum(),
                  internal_um2=portions[10:18].sum(), sensor_um2=portions[18])
    if keep:
        obs = np.asarray([trials[i][pupil]['poly_um'] for i in keep])
        delta = directions_net[keep] @ B
        res0 = float(np.sqrt(np.mean((obs-y)**2)))
        res = float(np.sqrt(np.mean((obs-y-delta)**2)))
        result.update(error_um=res, center_error_um=res0, fraction=res/res0 if res0 else None)
    return result


def analyze(rows, plan):
    report = {}
    for s in SCALES:
        axes = [i for i,(kind,scale,_) in enumerate(plan) if kind == 'axis' and scale == s]
        idx = [i for i,(kind,scale,_) in enumerate(plan) if kind == 'net' and scale == s]
        require(len(idx) == N and len(axes) == 2*D, 'sample counts')
        part = report[str(s)] = {}
        uv = np.stack([plan[i][2] for i in idx])
        for side in SIDES:
            r = rows[side]
            center, axis, trials = r[0], [r[i] for i in axes], [r[i] for i in idx]
            value = part[side] = dict(n=N, outside=sum(not x['inside'] for x in trials),
                missing_back=sum(not x['positive_back'] for x in trials),
                below_working_distance=sum(x['back_mm'] < 3. for x in trials),
                any_drop=sum(x['dropped']>0. for x in trials),
                F=stats(x['F'] for x in trials), focus_penalty=stats(x['six']['efl'] for x in trials),
                union_status=dict(Counter(x['union']['reason'] for x in trials)))
            for pupil in PUPILS:
                m = [x[pupil] for x in trials]
                value[pupil] = dict(maximum_um=stats(t.get('max_poly_um') for t in m),
                    failures=sum('issue' in t for t in m),
                    invalid_geometry=sum('issue' not in t and not t['valid_geometry'] for t in m),
                    model=model(center, axis, trials, uv, pupil))
        diffs = part['paired'] = dict(delta_F=stats(rows['joint'][i]['F']-rows['original'][i]['F'] for i in idx))
        for pupil in PUPILS:
            pairs = [(rows['original'][i], rows['joint'][i]) for i in idx
                     if all('issue' not in rows[k][i][pupil] for k in SIDES)]
            # Keep invalid-geometry but traceable cases visible separately.
            def compare(pairs):
                return dict(n=len(pairs), dual=sum(b['F']<a['F'] and b[pupil]['max_poly_um']<a[pupil]['max_poly_um']
                                         for a,b in pairs),
                            delta_um=stats(b[pupil]['max_poly_um']-a[pupil]['max_poly_um'] for a,b in pairs))
            valid = [(a,b) for a,b in pairs if a['union']['union_ok'] and b['union']['union_ok']]
            limited = [(a,b) for a,b in valid if a['inside'] and b['inside'] and
                       min(a['back_mm'], b['back_mm']) >= 3.]
            diffs[pupil] = dict(traceable=compare(pairs), both_mechanical=compare(valid),
                                both_in_box_and_working_distance=compare(limited))
    return report


def publish(folder, pair, dest):
    from gpu_post import compact
    p, cases = sources(pair)
    data = read(folder/'observed.json')
    plan = list(directions())
    require(data['code'] == code() and data['pair'] == digest(pair/'paired.json') and
            digest(folder/'design.json') == data['plan'], 'unchanged inputs')
    saved = read(folder/'design.json')
    require(len(plan) == len(saved) and all(a == y and b == z and np.array_equal(c,h)
            for (a,b,c),(y,z,h) in zip(plan,saved)), 'paired net')
    gpu = compact(folder,dest)
    n = 2*len(plan)
    require(data['uuid'] == p['uuid'] == gpu['uuid'] and
            gpu['counts']['paired_tolerance']['designs'] == n, 'GPU usage')
    for physical, cost in ((False,168510),(True,49455)):
        log = [x for x in data['ledger'] if x['physical_stop'] == physical]
        require(all(t['dtype']=='float64' and t['cuda_id']==0 for t in log) and
                sum(t['requests'] for t in log) == n*cost, 'independent GPU rays')
    rows = data['rows']
    for side in SIDES:
        r = rows[side]
        require(len(r)==len(plan) and all(abs(v['F']-sum(v['six'].values()))<1.e-10*max(1.,v['F']) for v in r),
                'unrounded scalar')
        check_center(r[0],*cases[side])
    report = analyze(rows,plan)
    save(dest/'stability.json',dict(seed=p['seed'], plan=data['plan'], pair=data['pair'], code=code(),
        source=digest(folder/'observed.json'), simulated_per_side=len(plan), report=report,
        independent_rays=n*(168510+49455), note='Conditional on a synthetic perturbation set, no production yield.'))
    with (dest/'samples.csv').open('w', newline='') as f:
        table = csv.writer(f)
        table.writerow(['index','kind','scale','side','inside','back_mm','F',*CNAMES,
                        'grid41_um','real21_um','union_status','diameter_mm','clearance_mm'])
        for i, (kind,scale,u) in enumerate(plan):
            for side in SIDES:
                v = rows[side][i]
                table.writerow([i,kind,scale,side,v['inside'],v['back_mm'],v['F'],
                    *(v['six'][k] for k in CNAMES),*(v[k].get('max_poly_um') for k in PUPILS),
                    v['union']['reason'],v['union']['diameter_mm'],v['union']['union_min_gap_mm']])
    print(p['seed'], {k:v['paired']['grid41']['traceable'] for k,v in report.items()})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('pair', type=Path)
    parser.add_argument('--publish', type=Path)
    args = parser.parse_args()
    if args.publish:
        publish(args.folder,args.pair,args.publish)
    else:
        evaluate(args.folder,args.pair)

