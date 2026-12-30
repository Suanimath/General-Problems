"""Paired GPU-only RMS experiment. Run in round3 from the parent's guarded GPUQ job.
All glass filtering, quadrature, initialization, ray tracing, differentiation,
constrained steps, candidate selection and score arithmetic run in CUDA kernels.
The host is responsible for I/O, allocating buffers, dispatching and pacing.
"""
import argparse
from pathlib import Path
import json
import time

import cupy as cp
from o6host import ident, pulse
from r6gpu import module, read, upload, exported, launch, check


def labels(names):
    # A fixed-width UTF-8 serialization only. Comparisons are performed by legal().
    return cp.asarray(bytearray(b''.join(k.encode('utf-8').ljust(192, b'\0') for k in names)),
                      dtype=cp.uint8)


def empty(*shape):
    return cp.empty(shape, dtype=cp.float64)


def down(a):
    return a.get().tolist()


def kernel(mod, name, blocks, args, threads=128, shared=0):
    mod.get_function(name)((blocks,), (threads,), args, shared_mem=shared)


def budget(mod):
    counters = cp.empty((3, 8), dtype=cp.uint64)
    kernel(mod, 'budget', 1, (counters,), threads=32)
    pulse()
    return dict(routes=['control', 'intervention', 'common_screen'],
                fields=['forward_calls', 'jacobian_calls', 'requested_rays',
                        'started_rays', 'completed_rays', 'requested_peak_retraces',
                        'started_peak_retraces', 'completed_peak_retraces'],
                counters=down(counters))


def catalog(mod):
    data = read('glass.json')
    data.update(read('runs/q4_catalog.json')['new'])
    excluded = read('excluded.json')
    lens = read('models/f4n5.json')
    g = upload(list(data.values()))
    names = labels(data)
    banned = labels(excluded)
    anchor = labels(lens['ids'])
    m = len(data)
    mask = cp.zeros(m, cp.int32)
    use = cp.zeros(m, cp.int32)
    count = cp.zeros(1, cp.int32)
    pick = cp.full(6, -1, dtype=cp.int32)
    near = cp.full((6, 64), -1, dtype=cp.int32)
    launch(mod, 'legal', m, (names, banned, anchor, m, len(excluded), mask, pick))
    launch(mod, 'spectra', m, (g, mask, m, use, count))
    kernel(mod, 'nearest', 6, (g, use, pick, m, near), shared=m*8)
    pulse()
    print('GPU catalog unique, anchor row ids', down(count), down(pick), flush=True)
    return g, pick, near, dict(order=list(data), unique=down(count), anchor=down(pick), near=down(near))


class Batch:
    def __init__(self, mod, sw, size, grid, weight, protect):
        self.m, self.stop, self.size = mod, sw, size
        rings, spokes, rim = grid
        self.N = n = rings*spokes + rim + 2
        self.p = empty(n, 3)
        self.weight = weight
        self.protect = protect
        launch(mod, 'pupil', n, (rings, spokes, rim, self.p))

    def evaluate(self, z, jac=False, retain=False):
        batch = z.shape[0]
        n = self.N
        r = 24 if jac else 1
        m = 30*n + 12
        bad = cp.zeros(batch, cp.int32)
        S = empty(batch, r, 47)
        peaks = cp.empty((batch, 12), cp.int32)
        rad = empty(batch, 12, 15*n)
        Y = empty(batch, 45 if jac else 1, m)
        X = empty(batch, r, m)
        W = empty(batch, r, 30*n)
        A = empty(batch, 40, r)
        value = empty(batch, 4)
        launch(self.m, 'geometry', batch*r, (z, batch, r, self.stop, S, bad))
        ray_args = (S, self.p, batch, r, n, self.stop+6, 8)
        launch(self.m, 'rays', batch*n*15, (*ray_args, 0, Y, rad, peaks, bad, z))
        kernel(self.m, 'peaks', batch*12, (rad, n, bad, peaks))
        if jac:
            launch(self.m, 'rays', batch*12, (*ray_args, 1, Y, rad, peaks, bad, z))
        launch(self.m, 'chainR6', batch*r*m, (Y, S, batch, r, n, bad, peaks, rad, X))
        kernel(self.m, 'residual', batch*r*5, (X, self.p, r, n, bad, W))
        if getattr(self, 'penalize_mode', None) is not None:
            self.penalize_mode(z, W)
        launch(self.m, 'inequalities', batch*r*40, (X, S, batch, r, n, bad, self.protect, A))
        kernel(self.m, 'loss', batch, (W, A, bad, r, n, self.weight, value))
        pulse()
        if retain:
            return S, X, bad, value
        return W, A, bad, value

    def optimize(self, z, steps, trials, trust):
        n = self.N
        b = self.size
        H = empty(b, 24, 24)
        d = empty(b, 24)
        report = empty(b, 4)
        search = empty(b*trials, 64)
        history = empty(steps, b, 8)
        for i in range(steps):
            W, A, bad, value = self.evaluate(z, True)
            launch(self.m, 'gram', b*24*24*32, (W, b, n, H))
            kernel(self.m, 'schur', b, (H, A, z, bad, trust, d, report))
            launch(self.m, 'line_search', b*trials*64, (z, d, b, trials, search))
            pulse()
            _, _, _, trial_score = self.evaluate(search)
            launch(self.m, 'accept', b, (z, search, value, trial_score, report, b, trials,
                                          history[i]))
        pulse(force=True)
        S, X, bad, score = self.evaluate(z, retain=True)
        return history, score

    def finite_difference(self, z, eps=2.e-7):
        W, A, bad, value = self.evaluate(z[:1], True)
        pert = empty(46, 64)
        launch(self.m, 'perturb', 46*64, (z, pert, eps))
        Wp, Ap, badp, _ = self.evaluate(pert)
        result = empty(23, 2)
        kernel(self.m, 'verify_jac', 23, (W, A, Wp, Ap, self.N, eps, result))
        pulse()
        return dict(eps=eps, base=down(value), failed=down(badp), relative_L2=down(result))

    def shortlist(self, z, score, keep):
        top = empty(keep*2, 64)
        stats = empty(2, 12)
        kernel(self.m, 'shortlist', 2, (z, score, self.size, keep, top, stats),
               shared=self.size*8)
        pulse()
        return top, down(stats)

    def physical(self, z):
        S, X, bad, score = self.evaluate(z, retain=True)
        data = empty(z.shape[0], 60)
        launch(self.m, 'convert', z.shape[0], (S, X, z.shape[0], self.N, self.stop,
                                             self.protect, bad, data))
        pulse()
        return data, score


def run(args):
    start = time.monotonic()
    audit = module('r6gpu_audit.cu')
    opt = cp.RawModule(code='#define R6_METER 1\n' + Path('r6gpu_rays.cu').read_text() + '\n' +
                       Path('r6gpu_opt.cu').read_text(), backend='nvrtc',
                       options=('--std=c++17',))
    report = read('models/f4n5.report.json')
    state, orig_stop = exported(report, audit)
    sw = args.stop
    b = args.pairs * 2
    retain = args.keep * 2
    print('R6 paired experiment', ident(), vars(args), flush=True)
    g, pick, near, cat = catalog(opt)
    z = empty(b, 64)
    launch(opt, 'seed', b, (state, g, pick, near, b, args.offset, args.seed, z, sw, args.amp))
    pulse()
    data = dict(options=vars(args), device=ident(), catalog=cat, source='models/f4n5.report.json',
                source_score=report['score'], original_stop=orig_stop,
                stats_names=['traced', 'slack_ge_minus_1e-7', 'changed_glass_feas',
                             'joint_feas', 'strict_wins', 'failed_steps',
                             'best_proxy', 'best_changed_glass_proxy',
                             'best_pair', 'best_changed_pair', 'max_ABCD_mismatch',
                             'successful_redistributions'],
                history_names=['merit', 'spot_um2', 'min_slack_mm_or_cap', 'trial_index',
                               'damping', 'pivots', 'step_length', 'min_linearized_slack'],
                initial=down(z))
    coarse = Batch(opt, sw, b, (3, 6, 16), 1.e3, 3.e-6)
    if args.verify:
        data['fd'] = coarse.finite_difference(z)
        data['fd']['budget'] = budget(opt)
        print('CUDA derivative check', data['fd'], flush=True)
    history, score = coarse.optimize(z, args.steps, args.trials, 2.)
    top, stats = coarse.shortlist(z, score, args.keep)
    data['coarse'] = dict(stats=stats, history=down(history), final=down(z), score=down(score),
                          budget=budget(opt))
    print('coarse [direct, ABCD]', stats, flush=True)
    fine = Batch(opt, sw, retain, (6, 12, 32), 1.e5, 5.e-7)
    h, v = fine.optimize(top, args.polish, args.trials, .65)
    finals, stats = fine.shortlist(top, v, args.keep)
    data['fine'] = dict(stats=stats, history=down(h), final=down(top), score=down(v),
                        budget=budget(opt))
    print('fine [direct, ABCD]', stats, flush=True)
    full = Batch(opt, sw, retain, (12, 24, 128), 1.e6, 2.e-7)
    phys, vs = full.physical(finals)
    data['selected'] = dict(states=down(finals), physical=down(phys), score=down(vs), audits=[],
                            budget=budget(opt))
    for j in range(retain):
        f = phys[j]
        launch(audit, 'setup', 1, (f, f, 0., sw, f, 1), 1)
        rows = []
        for grid in ((16, 64, 0., 256, .999999, 15), (32, 128, .351, 1440, 1., 15)):
            val = check(audit, f, sw, report['score'], *grid)
            print('independent', j, val['rings'], val['score'], val['cuda_checks_passed'],
                  val['min_clearance_mm'], val['minimum_separation_mm'], flush=True)
            rows.append(val)
        data['selected']['audits'].append(rows)
    data['elapsed_including_guard_s'] = time.monotonic() - start
    Path(args.out).write_text(json.dumps(data, allow_nan=False, ensure_ascii=False) + '\n')
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=16)
    ap.add_argument('--keep', type=int, default=2)
    ap.add_argument('--steps', type=int, default=24)
    ap.add_argument('--polish', type=int, default=24)
    ap.add_argument('--trials', type=int, choices=[2, 3, 4], default=3)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--seed', type=int, default=72493)
    ap.add_argument('--stop', type=int, choices=range(12), default=5)
    ap.add_argument('--amp', type=float, default=.11)
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--out', required=True)
    options = ap.parse_args()
    if not (1 <= options.keep <= options.pairs <= 128):
        ap.error('require 1 <= keep <= pairs <= 128')
    run(options)
