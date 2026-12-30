"""Six-element RMS R6. CUDA FP64 only. Host handles file IO, launches and monitoring.
Run inside the parent gpuq job with A10-lens-design in PYTHONPATH.
"""
import argparse
import json
from pathlib import Path

import cupy as cp
from o6host import pulse


def read(path):
    return json.loads(Path(path).read_bytes())


def launch(mod, name, n, args, threads=128):
    mod.get_function(name)(((n + threads - 1) // threads,), (threads,), args)


def module(name):
    return cp.RawModule(code=Path(name).read_text(), backend='nvrtc', options=('--std=c++17',))


def upload(data):
    return cp.asarray(data, dtype=cp.float64)


def exported(report, mod):
    p = report['prescription']
    assert len(p['surfaces']) == 12 and len(report['geometry']['elements']) == 6
    r = upload([[f['radius_mm'], f['thickness_after_mm'], f['clear_radius_mm']]
                for f in p['surfaces']])
    n = upload([g['refractive_indices_FdC'] for g in report['geometry']['elements']])
    s = cp.empty(60, dtype=cp.float64)
    stop = p['stop_surface']
    launch(mod, 'setup', 1, (r, n, p['stop_radius_mm'], stop, s, 0), 1)
    return s, stop


HEAD = ('score difference_to_f4n5 projected_focus_shift_mm projected_focus_score '
        'failed_rays min_clearance_mm min_travel_mm max_aim_mm max_abs_distortion '
        'minimum_center_mm minimum_edge_mm min_cap_slack minimum_separation_mm '
        'EFL_mm Fno TTL_mm RMS0_um RMS7_um RMS10_um RMS12_um RMS14_um '
        'astig14_F_um astig14_d_um astig14_C_um high_order_fraction '
        'direction_fraction axial_color_fraction common_focus_fraction '
        'lateral_color_fraction cuda_checks_passed BFD_mm unconstrained_shift_mm').split()


def check(mod, s, stop, known, rings, spokes, offset, rim, scale, fields):
    ng = rings * spokes
    nrays = fields * 3 * (ng + rim + 1)
    full = int(fields != 5)
    xyw = cp.empty((ng, 3), cp.float64)
    h = cp.empty((nrays, 8), cp.float64)
    bundles = cp.empty((fields, 3, 14), cp.float64)
    results = cp.empty(len(HEAD), cp.float64)
    launch(mod, 'nodes', ng, (rings, spokes, offset, xyw))
    launch(mod, 'raycheck', nrays, (s, xyw, stop, ng, rim, fields, scale, full, h))
    pulse()
    mod.get_function('bundle')((fields * 3,), (128,), (s, xyw, h, ng, rim, fields, full, bundles))
    launch(mod, 'combine', 1, (s, bundles, fields, full, known, results), 1)
    pulse(force=True)
    return dict(rings=rings, spokes=spokes, offset=offset, rim=rim, scale=scale, fields=fields,
                rays=nrays, **dict(zip(HEAD, results.get().tolist())))


def pilot(args):
    m = module('r6gpu_audit.cu')
    report = read('models/f4n5.report.json')
    s, stop = exported(report, m)
    print('R6 FP64 CUDA', cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'], flush=True)
    rows = []
    for config in ((16, 64, 0., 256, .999999, 15), (32, 128, .351, 1440, 1., 15)):
        row = check(m, s, stop, report['score'], *config)
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(dict(source='models/f4n5.report.json',
                    known=report['score'], cuda=rows), allow_nan=False, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out')
    p.add_argument('--pilot', action='store_true')
    args = p.parse_args()
    pilot(args)


if __name__ == '__main__':
    main()
