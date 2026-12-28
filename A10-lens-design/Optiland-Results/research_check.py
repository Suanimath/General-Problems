"""Check published numbers against original records. Standard library, no ray tracing."""
from collections import Counter
from pathlib import Path
from statistics import fmean, median
import csv
import json
import math
import re

from assemble import SOURCES
from verify import check, compare, sha

HERE = Path(__file__).resolve().parent
KIT = HERE / 'Optiland-verified-04'
RUN = HERE / 'runs'
S = {c: HERE.parent / d for c, d in SOURCES.items()}
RMS, WIDE, DOUBLET = [S[k] / 'runs' for k in ('rms', 'wide_angle', 'doublet')]


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def close(a, b, tol=1e-12):
    check(math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tol, f'{a} != {b}')


def digest(c, key):
    return sha((S[c] / 'models' / (key + '.optiland.json')).read_bytes())


def scores():
    history = read(KIT / 'leaderboard.json')
    check(history == read(HERE / 'snapshots/20261227T1047Z.json'), 'snapshot')
    captured = (RUN / 'rescore_04.log').read_text()
    fresh = re.findall(r'^(\w+) fresh judge score (\S+)$', captured, flags=re.M)
    check([k for k, _ in fresh] == list(S), 'fresh CLI log')
    output = {}
    for record in rows(KIT / 'scores.csv'):
        c, key = record['challenge'], record['candidate']
        raw = (KIT / 'submit' / (c + '.optiland.json')).read_bytes()
        report = (KIT / 'reports' / (c + '.report.json')).read_bytes()
        value, rays, h = compare(c, raw, report)
        check(h == record['sha256'] == digest(c, key), 'identity ' + c)
        check(report == (S[c] / 'models' / (key + '.report.json')).read_bytes(), 'report ' + c)
        check(value == float(record['local_score']) == float(dict(fresh)[c]), 'score ' + c)
        check(int(record['verification_and_fft_rays']) == rays, 'ray count ' + c)
        leader = history[c]['scores'][0]
        check(leader == float(record['leader_snapshot']) and value < leader-5.e-11, 'rounding ' + c)
        close(100*(1-value/leader), float(record['reduction_percent']))
        output[c] = value
        print(c, key, value, 'reduction %', round(100*(1-value/leader), 8))
    check(list(output) == list(S), 'three challenges')
    return output


def intervals():
    for c, key, lo in [('rms','fixed20',2938), ('rms','haf54',2885), ('doublet','plane',1243),
                       ('wide_angle','e1_0',19652), ('wide_angle','pol1',20009),
                       ('wide_angle','clear1',19925), ('wide_angle','ring3',19935)]:
        h = digest(c, key)
        diag = read(RUN / f'{key}_chief.json')
        check(diag['sha256'] == h and lo < diag['peak_percent']*1e4 < lo+1, key + ' peak')
        check(diag['chief_agreement_mm'] < 1e-8 and diag['judge_max_percent'] < diag['limit_percent'], key + ' chief')
        for suffix, outcome, limit in [('', 'counterexample' if key == 'pol1' else 'enclosed', round(1e4*diag['limit_percent'])),
                                        (str(lo),'counterexample',lo), (str(lo+1),'enclosed',lo+1)]:
            item = read(RUN / f'{key}_enclosure{suffix}.json')
            check((item['challenge'],item['key'],item['sha256']) == (c,key,h), key + ' interval identity')
            check((item['result'],item['limit_ppm']) == (outcome,limit), key + ' limit')
            if outcome == 'enclosed':
                check(item['end_slope'][0] > item['required_slope'][1], key + ' covered')
                check(item['lower_d_slope_dp'] > 0 and item['accepted'] == item['splits']+1, key + ' boxes')
            else:
                lo_d, hi_d = item['witness_signed_distortion']
                check(hi_d < -limit/1e6 or lo_d > limit/1e6, key + ' witness')
                check(abs(item['forward_value']) > limit/1e6, key + ' forward')
                check(0 < item['witness_angle_approx_deg'] <= item['max_field_deg'] + 1e-9, key + ' angle')
    print('Continuous-field report checks passed for 7 prescriptions, including the rejected pol1.')


def wide_checks(value):
    for n in (256,512):
        data = read(RUN / f'phase_e1_0_ring3_{n}.json')
        for d in data['cases']:
            key = d['key']
            check(d['sha256'] == digest('wide_angle', key), key)
            report = read(S['wide_angle'] / 'models' / (key+'.report.json'))
            grid = rows(RUN / f'{key}_phase_{n}.csv')
            check(len(grid) == 8 and {(int(float(q['degrees'])),q['axis']) for q in grid} ==
                  {(x,a) for x in [0,10,20,30] for a in ['sagittal','tangential']}, key + ' samples')
            for q in grid:
                m, b, a = (float(q[k]) for k in ['mtf','aligned_colour_ceiling','zero_phase_ceiling'])
                check(0 <= m <= b+1e-12 and b <= a+1e-12 and a <= 1+1e-12, 'phase order')
                close(float(q['fixed_amplitude_score']), (1-a)**2)
                close(float(q['intracolour_score']), (a-b)*(2-a-b))
                close(float(q['colour_registration_score']), (b-m)*(2-b-m))
                axis = q['axis']
                pos = int(float(q['degrees'])/10)
                ref = report['mtf'][axis] if n == 256 else report['mtf_convergence']['dense_'+axis]
                close(m, ref[pos], 2e-10)
            for k,v in d['terms'].items():
                close(v, fmean(float(q[k]) for q in grid))
            close(d['calculated'],sum(d['terms'].values()))
            close(d['calculated'],fmean((1-float(q['mtf']))**2 for q in grid))
            close(d['mean_mtf'],fmean(float(q['mtf']) for q in grid))
            if n == 256:
                close(d['calculated'],report['score'],1e-11)
        first,last = data['cases']
        for k,v in data['first_minus_last'].items():
            close(v, first['terms'][k]-last['terms'][k])
        print('wide-angle',n,'loss',last['calculated'],'loss decomposition',list(last['terms'].values()))
    found = rows(WIDE/'ring3_sweep_256.csv')
    check([float(r['angle_deg']) for r in found] == [j/8 for j in range(241)], 'sweep sampling')
    low = min((float(r['tangential']),float(r['angle_deg'])) for r in found)
    check(low[1] == 27.25 and 0.90769 < low[0] < 0.90770, 'off-grid contrast')
    close(fmean((1-float(r[axis]))**2 for r in found[::80] for axis in ['tangential','sagittal']),value,1e-10)
    close(read(WIDE/'ring3_audit.json')['autocorrelation'],value,1e-11)
    check(read(WIDE/'clear1_mount.json')['minimum_mm'] < 0. < .02049 < read(WIDE/'ring3_mount.json')['minimum_mm'], 'mount')


def material_checks():
    key = lambda item: (item['anchor'],item['schedule'])
    first = read(RMS/'sub2_sublevel.json')
    second = read(RMS/'sub3_sublevel.json')
    a = {key(x): x for x in first if x['finished']}
    b = {key(x): x for x in second}
    check((len(first),len(a),len(b),len(second)) == (90,79,17,17), 'passes')
    check(all(x['earlier_complete'] == (key(x) in a) for x in second), 'repeat labels')
    check({key(x) for x in first if not x['finished']} == b.keys()-a.keys(), 'recovered models')
    check(len(a.keys() & b.keys()) == 6, 'repeat count')
    for k in a.keys() & b.keys():
        for name in ('count','best','top_64_glass_ids','top_64_cost_um'):
            check(a[k][name] == b[k][name], f'duplicate {k} {name}')
    models = a | b
    check(len(models) == 90 and len({k[0] for k in models}) == 30, 'coverage')
    for k,item in models.items():
        check(item['cut'] == .1757 and k[1] in (0,1,2), 'local model settings')
        values = item.get('top_64_cost_um', [])
        check(len(values) == len(item.get('top_64_glass_ids', [])) == min(item['count'],64), 'top list')
        check(values == sorted(values) and all(0 <= v <= .1757001 for v in values), 'threshold')
        check(item['best'] == (values[0] if values else None), 'best cost')
    count = sum(t['count'] for t in models.values())
    positive = sum(t['count'] > 0 for t in models.values())
    check((count,positive) == (182321,24), 'sublevel counts')
    cpu = read(RMS/'local_material_check.json')
    gpu = [x for x in read(RMS/'sub1_sublevel.json') if x['anchor']=='bassarab']
    for i,(c,g) in enumerate(zip(cpu,gpu,strict=True)):
        check(c['starts'] == c['gpu_count'] == g['count'] == [10,10,4][i], 'CPU-GPU count')
        close(c['first_rms_um'],g['best'],2.403e-8)
    print('Local quadratic models', len(models), 'nonempty', positive, 'hits including cross-model duplicates', count)


def rms_checks(value):
    table = {r['key']: r for r in rows(S['rms'] / 'performance.csv')}
    close(float(table['fixed20']['RMS_um']),25*math.sqrt(value))
    shifted = float((RMS / 'phys_fixed20.log').read_text().split('shifted grid ')[1].split()[0])
    close(shifted,25*math.sqrt(value),1e-10)
    rim = read(RMS / 'rim_fixed20.json')
    check(rim['rays'] == rim['angles_deg'] * rim['azimuths'] * rim['wavelengths'] == 609120 and rim['min_nonstop_mm'] > 0, 'rim')
    d = read(RMS/'ensemble_haf54_tol_expect_fixed20.json')
    check(d['scrambles']*d['per_scramble'] == 512, 'ensemble size')
    samples = {}
    for key,stats in d['designs'].items():
        r = rows(RMS/f'ensemble_{key}.csv')
        check([int(x['id']) for x in r] == list(range(512)),key+' trial IDs')
        check(Counter(x['status'] for x in r) == Counter(stats['counts']), key+' status')
        samples[key] = {int(x['id']):float(x['rms_if_traced_um']) for x in r if x['status']=='sampled_pass'}
        check(len(samples[key]) == (61 if key == 'fixed20' else 512),key+' passed')
        close(median(samples[key].values()), stats['pass_RMS_um']['median'])
    for key in ['expect','tol','fixed20']:
        target = d['paired'][key+'_minus_haf54']
        common = samples[key].keys() & samples['haf54'].keys()
        pairs = [(samples[key][j],samples['haf54'][j]) for j in common]
        check(len(pairs) == target['n'] and sum(x<y for x,y in pairs) == target['wins'],key+' wins')
        close(median(x-y for x,y in pairs),target['delta_um']['median'])
        close(fmean(x*x-y*y for x,y in pairs),target['mean_squared_error_change_um2'])
    print('RMS perturbation sampled pass counts', {k:len(v) for k,v in samples.items()})


def doublet_checks(value):
    r = read(DOUBLET/'independent_plane.json')
    close(r['independent_score'],value,1e-13)
    close(r['EPD_mm'],12.5)
    ablation = {(q['geometry'],q['stop']):float(q['estimated_score']) for q in rows(DOUBLET/'ablation.csv')}
    check(len(ablation)==4 and all(ablation[k,'plane']<ablation[k,'curved'] for k in ('nominal','plane')), 'matched stop test')
    close(ablation['plane','plane'],value,1e-13)
    print('Doublet independent score', r['independent_score'])


if __name__ == '__main__':
    results = scores()
    intervals()
    wide_checks(results['wide_angle'])
    doublet_checks(results['doublet'])
    material_checks()
    rms_checks(results['rms'])
    print('Research record checks passed.')

