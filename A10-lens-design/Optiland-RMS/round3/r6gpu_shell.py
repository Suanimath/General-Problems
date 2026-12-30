"""Reversal of the E4-E5 shell, including continuation in both aperture and field.
Launch just as r6gpu_search.py from inside a guarded GPUQ job.
"""
import argparse
import json
import time
from pathlib import Path

import cupy as cp
from o6host import ident, pulse
from r6gpu import check, exported, launch, module, read
from r6gpu_search import Batch, budget, catalog, down, empty, kernel


def stage_stats(opt, z, v):
    summary = empty(2, 8)
    kernel(opt, 'stage_stats', 2, (v, z, z.shape[0], summary), threads=1)
    pulse()
    return down(summary)


def program():
    body = '\n'.join(Path(f).read_text() for f in
                      ('r6gpu_rays.cu', 'r6gpu_opt.cu', 'r6gpu_shell.cu'))
    return cp.RawModule(code='#define R6_CONTINUATION 1\n#define R6_METER 1\n' + body, backend='nvrtc',
                        options=('--std=c++17',))


def run(args):
    started = time.monotonic()
    audit, opt = module('r6gpu_audit.cu'), program()
    report = read('models/f4n5.report.json')
    state, stop = exported(report, audit)
    b, kept = 2*args.pairs, 2*args.keep
    g, pick, ids, cat = catalog(opt)
    print('R6 reversed shell GPU', ident(), vars(args), flush=True)
    bank, detail = empty(args.pairs*8, 64), empty(args.pairs*8, 8)
    launch(opt, 'shellbank', args.pairs*8, (state, g, pick, ids, args.pairs, args.offset,
                                             args.seed, args.left, bank, detail))
    pulse()
    coarse = Batch(opt, stop, args.pairs*8, (3, 6, 16), 1.e3, 2.e-6)
    screening = []
    for opening in (1., .78, .56):
        launch(opt, 'aperture', 1, (opening,), 1)
        _, _, _, v = coarse.evaluate(bank)
        screening.append(v)
    z, method = empty(b, 64), empty(args.pairs, 3)
    launch(opt, 'selectshell', args.pairs, (bank, *screening, args.pairs, z, method))
    pulse()
    data = dict(source='models/f4n5.report.json', source_score=report['score'],
                options=vars(args), catalog=cat, device=ident(), initial=down(z), choices=down(method),
                candidates=down(bank), construction=down(detail), screening=[down(v) for v in screening],
                stats=['traced', 'proxy_feasible', 'nonzero_alpha', 'best_traced_proxy',
                       'best_feasible_proxy', 'best_feasible_pair', 'joint_feasible', 'strict_wins'],
                stages=[], screening_budget=budget(opt))
    if args.slide:
        # Preserve the same selected rear shell on both tracks. One track
        # additionally redistributes power at the two surfaces bracketing the stop.
        launch(opt, 'slidebank', args.pairs*8, (z, args.pairs, bank, detail))
        pulse()
        screening = []
        for opening in (1., .78, .56):
            launch(opt, 'aperture', 1, (opening,), 1)
            _, _, _, v = coarse.evaluate(bank)
            screening.append(v)
        launch(opt, 'selectshell', args.pairs, (bank, *screening, args.pairs, z, method))
        pulse()
        data['slide'] = dict(initial=down(z), choices=down(method), candidates=down(bank),
                             construction=down(detail), screening=[down(v) for v in screening],
                             screening_budget=budget(opt))
    coarse = Batch(opt, stop, b, (3, 6, 16), 1.e3, 2.e-6)
    for opening in (.56, .72, .86, .945, 1.):
        launch(opt, 'aperture', 1, (opening,), 1)
        launch(opt, 'damping', b, (z, b, .03))
        hist, score = coarse.optimize(z, args.steps, args.trials, 2.5)
        stats = stage_stats(opt, z, score)
        print('opening', opening, 'proxy only', stats, flush=True)
        data['stages'].append(dict(opening=opening, stats=stats, history=down(hist),
                                   score=down(score), z=down(z), budget=budget(opt)))
    top, _ = coarse.shortlist(z, score, args.keep)
    launch(opt, 'damping', kept, (top, kept, .025))
    fine = Batch(opt, stop, kept, (6, 12, 32), 1.e5, 4.e-7)
    hist, v = fine.optimize(top, args.polish, args.trials, 1.)
    stats = stage_stats(opt, top, v)
    final, _ = fine.shortlist(top, v, args.keep)
    data['fine'] = dict(stats=stats, history=down(hist), final=down(top), score=down(v),
                        budget=budget(opt))
    print('fine', stats, flush=True)
    full = Batch(opt, stop, kept, (12, 24, 128), 1.e6, 2.e-7)
    phys, vs = full.physical(final)
    data['selected'] = dict(states=down(final), physical=down(phys), score=down(vs), audits=[],
                            budget=budget(opt))
    for j in range(kept):
        f = phys[j]
        launch(audit, 'setup', 1, (f, f, 0., stop, f, 1), 1)
        rows = []
        for grid in ((16, 64, 0., 256, .999999, 15), (32, 128, .351, 1440, 1., 15)):
            row = check(audit, f, stop, report['score'], *grid)
            print('verified in CUDA only', j, row['rings'], row['score'], row['cuda_checks_passed'],
                  row['min_clearance_mm'], row['minimum_separation_mm'], flush=True)
            rows.append(row)
        data['selected']['audits'].append(rows)
    data['elapsed_including_guard_s'] = time.monotonic() - started
    Path(args.out).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=16)
    ap.add_argument('--keep', type=int, default=2)
    ap.add_argument('--steps', type=int, default=18)
    ap.add_argument('--polish', type=int, default=36)
    ap.add_argument('--trials', type=int, choices=[2, 3, 4], default=3)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--seed', type=int, default=17623)
    ap.add_argument('--left', type=int, choices=[0, 1, 3, 4], default=3)
    ap.add_argument('--slide', action='store_true')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if not (1 <= args.keep <= args.pairs <= 48):
        ap.error('require 1 <= keep <= pairs <= 48')
    if args.slide and args.left != 3:
        ap.error('the E3 stop transfer requires the E4-E5 reversal')
    run(args)
